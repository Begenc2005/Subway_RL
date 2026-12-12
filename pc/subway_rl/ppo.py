"""Gerçek oyunda PPO ile pekiştirmeli öğrenme ince ayarı (BC politikasından başlayarak).

Neden saf RL değil de BC + PPO?
 Gerçek oyun hızlandırılamaz/paralelleştirilemez (saatte ~72.000 adım). Sıfırdan
 pikselden RL milyonlarca adım ister (haftalar). BC ile iyi bir başlangıç politikası
 alınır, PPO onu gerçek ödülle (hayatta kalma) iyileştirir. Politikanın BC'den
 aşırı uzaklaşıp çökmesini önlemek için KL(π || π_BC) cezası kullanılır.

Ödül: her adım +alive_reward, ölüm -death_penalty, her swipe -action_cost.
Ölüm algılama gecikmesi (death_lag_steps) kadar son adımlar atılır, ceza
gerçek çarpışma anına konur.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .constants import HIST, N_ACTIONS, NOOP, PLAYING, STACK, STATES
from .models import load_policy
from .runner import AutoRestarter, Clock
from .states import StateTracker


class Episode:
    def __init__(self):
        self.frames, self.actions, self.logp, self.values = [], [], [], []
        self.rewards, self.done, self.truncated = [], False, False

    def __len__(self):
        return len(self.actions)


def _stack_idx(n: int) -> np.ndarray:
    i = np.arange(n)[:, None] + np.arange(-STACK + 1, 1)[None]
    return np.clip(i, 0, None)


def _hist(actions: np.ndarray) -> np.ndarray:
    n = len(actions)
    H = np.zeros((n, HIST, N_ACTIONS), np.float32)
    padded = np.concatenate([np.full(HIST, NOOP), actions])
    for h in range(HIST):
        H[np.arange(n), h, padded[h:h + n]] = 1.0
    return H.reshape(n, -1)


def collect_episode(dev, net, clf, tracker, restarter, clock, device, temperature=1.0,
                    max_steps=20000, cfg=None) -> Episode:
    cfg = cfg or {}
    ep = Episode()
    # oyun başlayana kadar bekle
    while True:
        fr = dev.next_frame()
        st = tracker.update(clf.predict(fr.image) if clf else PLAYING)
        if st == PLAYING:
            break
        restarter.step(st, clock.now(fr))
    hist = [NOOP] * HIST
    stack = [fr.image] * STACK
    while True:
        fx = torch.from_numpy(np.stack(stack)[None]).to(device)
        hv = np.zeros((HIST, N_ACTIONS), np.float32)
        hv[np.arange(HIST), hist] = 1
        with torch.no_grad():
            logits, v = net.ppo_forward(fx, torch.from_numpy(hv.reshape(1, -1)).to(device))
            # Örnekleme ve log-olasılık AYNI dağılımdan (sıcaklıklı) olmalı; aksi halde
            # PPO'nun önem oranı (ratio) T != 1 iken yanlış hesaplanır.
            lsm = torch.log_softmax(logits[0] / temperature, -1)
            a = int(torch.distributions.Categorical(logits=lsm).sample())
            lp = float(lsm[a])
        ep.frames.append(fr.image)
        ep.actions.append(a)
        ep.logp.append(lp)
        ep.values.append(float(v[0]))
        if a != NOOP:
            dev.act(a)
        hist = hist[1:] + [a]
        fr = dev.next_frame()
        st = tracker.update(clf.predict(fr.image) if clf else PLAYING)
        stack = stack[1:] + [fr.image]
        r = cfg.get("alive_reward", 0.1) - (cfg.get("action_cost", 0.005) if a != NOOP else 0.0)
        ep.rewards.append(r)
        if st != PLAYING:
            ep.done = True
            lag = cfg.get("death_lag_steps", 4)
            k = max(1, len(ep) - lag)
            for lst in (ep.frames, ep.actions, ep.logp, ep.values, ep.rewards):
                del lst[k:]
            ep.rewards[-1] = -cfg.get("death_penalty", 5.0)
            ep.end_state = STATES[st]
            return ep
        if len(ep) >= max_steps:
            ep.truncated = True
            ep.boot_frame = fr.image
            return ep


def gae(ep: Episode, gamma: float, lam: float, last_v: float = 0.0):
    r = np.array(ep.rewards, np.float32)
    v = np.array(ep.values + [last_v if ep.truncated else 0.0], np.float32)
    adv = np.zeros_like(r)
    g = 0.0
    for t in reversed(range(len(r))):
        delta = r[t] + gamma * v[t + 1] - v[t]
        g = delta + gamma * lam * g
        adv[t] = g
    return adv, adv + v[:-1]


def finetune(dev, init: str, out: str, clf=None, taps: dict | None = None, iters: int = 50,
             rollout_steps: int = 2048, epochs: int = 4, minibatch: int = 256, lr: float = 1e-5,
             clip: float = 0.1, gamma: float = 0.98, lam: float = 0.95, ent_coef: float = 0.002,
             kl_coef: float = 0.2, vf_coef: float = 0.5, value_warmup_epochs: int = 8,
             temperature: float = 0.5, reward_cfg: dict | None = None, device: str | None = None,
             log_path: str | None = None, seed: int = 0) -> list[dict]:
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    net = load_policy(init).to(device)
    min_conf_hint = torch.load(init, map_location="cpu", weights_only=False).get("metrics", {}).get("min_conf", 0.35)
    ref = copy.deepcopy(net).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    # BatchNorm istatistiklerini sabit tut (küçük RL partileri onları bozar)
    net.eval()
    opt = torch.optim.Adam(net.parameters(), lr)
    tracker = StateTracker(4)
    restarter = AutoRestarter(dev, taps or {})
    clock = Clock(dev)
    rcfg = {"alive_reward": 0.1, "death_penalty": 5.0, "action_cost": 0.005, "death_lag_steps": 4,
            **(reward_cfg or {})}
    log, best = [], -1.0
    for it in range(iters):
        t0 = time.time()
        eps: list[Episode] = []
        n = 0
        while n < rollout_steps:
            ep = collect_episode(dev, net, clf, tracker, restarter, clock, device, temperature, cfg=rcfg)
            if len(ep) < 2:
                continue
            eps.append(ep)
            n += len(ep)
            print(f"  [ppo] bölüm {len(eps)}: {len(ep)} adım ({len(ep) / 20:.1f} sn)")
        # --- tamponu kur
        frames, acts, logp, adv, ret, hist, sidx = [], [], [], [], [], [], []
        off = 0
        for ep in eps:
            last_v = 0.0
            if ep.truncated:
                with torch.no_grad():
                    st = np.stack((ep.frames + [ep.boot_frame])[-STACK:])[None]
                    a_hist = _hist(np.array(ep.actions + [NOOP]))[-1:]
                    last_v = float(net(torch.from_numpy(st).to(device), torch.from_numpy(a_hist).to(device))[1][0])
            a, r = gae(ep, gamma, lam, last_v)
            m = len(ep)
            frames.extend(ep.frames)
            acts.extend(ep.actions)
            logp.extend(ep.logp)
            adv.append(a)
            ret.append(r)
            # geçmiş: o adımdan ÖNCEKİ eylemler
            prev = np.concatenate([[NOOP], np.array(ep.actions[:-1])]).astype(np.int64)
            H = np.zeros((m, HIST, N_ACTIONS), np.float32)
            padded = np.concatenate([np.full(HIST - 1, NOOP), prev])
            for h in range(HIST):
                H[np.arange(m), h, padded[h:h + m]] = 1
            hist.append(H.reshape(m, -1))
            sidx.append(_stack_idx(m) + off)
            off += m
        F_all = torch.from_numpy(np.stack(frames))
        A = torch.tensor(acts)
        LP = torch.tensor(logp)
        ADV = torch.from_numpy(np.concatenate(adv))
        RET = torch.from_numpy(np.concatenate(ret))
        HI = torch.from_numpy(np.concatenate(hist))
        SI = torch.from_numpy(np.concatenate(sidx))
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        N = len(A)

        def batch(idx):
            return F_all[SI[idx]].to(device), HI[idx].to(device)

        stats = {"pi": 0.0, "v": 0.0, "kl_bc": 0.0, "ent": 0.0, "clipfrac": 0.0, "n": 0}
        n_epochs = value_warmup_epochs if it == 0 else epochs
        for _ in range(n_epochs):
            perm = torch.randperm(N)
            for i in range(0, N, minibatch):
                idx = perm[i:i + minibatch]
                fr, hi = batch(idx)
                logits, v = net.ppo_forward(fr, hi)
                vloss = F.mse_loss(v, RET[idx].to(device))
                if it == 0:  # ilk iterasyon: sadece değer başı ısınması
                    loss = vf_coef * vloss
                    pl = kl = en = cf = torch.zeros(())
                else:
                    lsm = torch.log_softmax(logits / temperature, -1)
                    nlp = lsm.gather(1, A[idx].to(device)[:, None]).squeeze(1)
                    ratio = torch.exp(nlp - LP[idx].to(device))
                    adv_b = ADV[idx].to(device)
                    pl = -torch.min(ratio * adv_b, ratio.clamp(1 - clip, 1 + clip) * adv_b).mean()
                    with torch.no_grad():
                        ref_lsm = torch.log_softmax(ref(fr, hi)[0] / temperature, -1)
                    p = lsm.exp()
                    kl = (p * (lsm - ref_lsm)).sum(-1).mean()
                    en = -(p * lsm).sum(-1).mean()
                    cf = ((ratio - 1).abs() > clip).float().mean()
                    loss = pl + vf_coef * vloss + kl_coef * kl - ent_coef * en
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
                for k_, v_ in (("pi", pl), ("v", vloss), ("kl_bc", kl), ("ent", en), ("clipfrac", cf)):
                    stats[k_] += float(v_.detach()) if torch.is_tensor(v_) else float(v_)
                stats["n"] += 1
        lens = [len(e) / 20 for e in eps]
        rec = {"iter": it, "episodes": len(eps), "mean_len_s": round(float(np.mean(lens)), 2),
               "max_len_s": round(float(np.max(lens)), 2), "steps": N, "sec": round(time.time() - t0, 1),
               **{k: round(v / max(1, stats["n"]), 4) for k, v in stats.items() if k != "n"}}
        log.append(rec)
        print(f"[ppo] iter {it}: ort. bölüm {rec['mean_len_s']} sn, maks {rec['max_len_s']} sn, "
              f"KL_bc={rec['kl_bc']}, entropi={rec['ent']}")
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        ck = {"model": net.state_dict(), "arch": {"use_history": net.use_history, "width": net.width}, "ppo_log": log,
              "metrics": {"min_conf": min_conf_hint}}
        torch.save(ck, str(out).replace(".pt", "_last.pt"))
        if rec["mean_len_s"] >= best:
            best = rec["mean_len_s"]
            torch.save(ck, out)
        if log_path:
            Path(log_path).write_text(json.dumps(log, indent=2))
    return log
