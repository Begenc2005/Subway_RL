"""Davranış klonlama (taklit öğrenme) eğitimi."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from .constants import ACTIONS, CONTROL_HZ, DOWN, HIST, LEFT, N_ACTIONS, NOOP, RIGHT, UP
from .dataset import LabelCfg, split
from .models import PolicyNet, load_policy
from .session import list_sessions

FLIP_MAP = torch.tensor([NOOP, RIGHT, LEFT, UP, DOWN, 5])


def augment(frames: torch.Tensor, hist: torch.Tensor, y: torch.Tensor, flip: bool = True):
    """frames [B,K,H,W,3] uint8. Tüm yığına aynı dönüşüm uygulanır."""
    b = frames.shape[0]
    dev = frames.device  # GPU'da çağrılırsa tüm artırma GPU'da yapılır (CPU darboğazı olmaz)
    x = frames.float()
    gain = torch.empty(b, 1, 1, 1, 3, device=dev).uniform_(0.8, 1.2)
    bias = torch.empty(b, 1, 1, 1, 1, device=dev).uniform_(-18, 18)
    x = x * gain + bias
    dy, dx = np.random.randint(-4, 5), np.random.randint(-3, 4)
    x = torch.roll(x, (dy, dx), (2, 3))
    if flip:
        m = torch.rand(b, device=dev) < 0.5
        if m.any():
            fm = FLIP_MAP.to(dev)
            x[m] = torch.flip(x[m], (3,))
            y = y.clone()
            y[m] = fm[y[m]]
            h = hist.view(b, HIST, N_ACTIONS).clone()
            h[m] = h[m][:, :, fm.argsort()]
            hist = h.view(b, -1)
    return x.clamp(0, 255).to(torch.uint8), hist, y


@torch.no_grad()
def predict_all(net, loader, device):
    net.eval()
    P, Y = [], []
    for fr, hi, y in loader:
        logits, _ = net(fr.to(device), hi.to(device))
        P.append(torch.softmax(logits.float(), -1).cpu())
        Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def decide_batch(probs: np.ndarray, min_conf: float) -> np.ndarray:
    """Ajanın karar kuralı (cooldown hariç): en olası NOOP-dışı eylem >= min_conf ise o."""
    best = probs[:, 1:].argmax(1) + 1
    return np.where(probs[np.arange(len(probs)), best] >= min_conf, best, NOOP)


def metrics(probs: np.ndarray, y: np.ndarray, tol: int = 2, min_conf: float | None = None) -> dict:
    if min_conf is None:  # en iyi eşiği tara
        best = None
        for mc in (0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6):
            m = metrics(probs, y, tol, mc)
            if best is None or m["event_f1"] > best["event_f1"]:
                best = m
        return best
    pred = decide_batch(probs, min_conf)
    out = {"acc": float((pred == y).mean()), "min_conf": min_conf}
    f1s, ev_f1s = [], []
    for a in range(1, N_ACTIONS):
        tp = int(((pred == a) & (y == a)).sum())
        fp = int(((pred == a) & (y != a)).sum())
        fn = int(((pred != a) & (y == a)).sum())
        if tp + fn == 0:
            continue
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = 2 * p * r / max(1e-9, p + r)
        # toleranslı olay F1: ±tol kare içinde doğru eylem
        yi = np.where(y == a)[0]
        pi = np.where(pred == a)[0]
        hit_y = sum(1 for i in yi if np.any(np.abs(pi - i) <= tol)) if len(pi) else 0
        hit_p = sum(1 for i in pi if np.any(np.abs(yi - i) <= tol)) if len(yi) else 0
        er = hit_y / len(yi)
        ep = hit_p / max(1, len(pi))
        ef1 = 2 * ep * er / max(1e-9, ep + er)
        out[f"{ACTIONS[a]}_f1"] = round(f1, 4)
        out[f"{ACTIONS[a]}_evf1"] = round(ef1, 4)
        f1s.append(f1)
        ev_f1s.append(ef1)
    out["macro_f1"] = float(np.mean(f1s)) if f1s else 0.0
    out["event_f1"] = float(np.mean(ev_f1s)) if ev_f1s else 0.0
    return out


def train(sessions_dir: str, out: str, epochs: int = 30, batch: int = 128, lr: float = 1e-3,
          init: str | None = None, cfg: LabelCfg | None = None, device: str | None = None,
          workers: int = 2, flip: bool = True, seed: int = 0, kinds=("demo", "dagger"),
          max_steps_per_epoch: int | None = None, log_path: str | None = None, use_history: bool = False,
          kind_weights: dict | None = None, time_balance: float = 0.0, resume: bool = True,
          snapshot_every: int = 0, width: int = 32, warmup_pct: float = 0.15) -> dict:
    """kind_weights: oturum türüne göre örnekleme ağırlığı, ör. {"dagger": 3.0}. DAgger verisi
    gösterim verisine göre az olduğu için (ve tam da ajanın hata yaptığı durumları içerdiği
    için) daha sık örneklenmesi yararlıdır. Sınıf ağırlıkları/kalibrasyon ağırlıklı sayımlarla
    hesaplanır.

    resume: her epoch sonunda `<out>.resume` dosyasına tam eğitim durumu (model, optimizer,
    zamanlayıcı, epoch) yazılır. Eğitim yarıda kesilirse aynı komut kaldığı yerden devam eder.
    Eğitim tamamlanınca dosya silinir.

    time_balance (0..1): bölüm içi zamana göre örnekleme dengesi. Uzun bölümler verinin çoğunu
    yüksek hızlı (geç) oyun anlarından oluşturur; ajan ise önce oyunun başında hayatta kalmayı
    öğrenmelidir (simülatörde BC ajanı erken oyunda zıplama/yuvarlanmayı ~0.5 sn erken yapıyordu:
    düşük hızda engel mesafesi farklı anlama gelir). 10 sn'lik zaman dilimlerinin ağırlığı
    (1/sıklık)^time_balance ile çarpılır; 0 = kapalı, 1 = tam eşitleme.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = cfg or LabelCfg()
    sessions = list_sessions(sessions_dir, kinds)
    if not sessions:
        raise FileNotFoundError(f"{sessions_dir} altında kayıt yok. Önce 'record' çalıştırın.")
    missing = [s.dir.name for s in sessions if s.states is None]
    if missing:
        print(f"[uyarı] durum etiketi olmayan oturumlar (hepsi PLAYING sayılacak): {missing}")
    full, tr, va = split(sessions, cfg)
    y_tr = np.array([full.label_of(k) for k in tr])
    sw = np.ones(len(tr), np.float64)
    if kind_weights:
        sw *= np.array([kind_weights.get(sessions[si].kind, 1.0) for si in full.items[tr, 0]], np.float64)
    if time_balance > 0:
        t_s = (full.items[tr, 1] - full.items[tr, 2]) / CONTROL_HZ
        bucket = np.minimum((t_s // 10).astype(int), 17)
        freq = np.bincount(bucket, minlength=18).astype(np.float64)
        sw *= (1.0 / np.maximum(freq[bucket], 1)) ** time_balance
    if np.allclose(sw, sw[0]):
        sw = None
    counts = np.bincount(y_tr, minlength=N_ACTIONS) if sw is None else \
        np.bincount(y_tr, weights=sw * len(sw) / sw.sum(), minlength=N_ACTIONS)
    print(f"[bc] {len(sessions)} oturum, eğitim {len(tr)} / doğrulama {len(va)} kare")
    print("[bc] eylem sayıları:", dict(zip(ACTIONS, np.round(counts).astype(int).tolist())))
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    w = 1.0 / np.sqrt(np.maximum(counts, 1).astype(np.float64))
    w = w / w[counts > 0].mean()
    w[counts == 0] = 0.0 if counts[NOOP] else 1.0
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device), label_smoothing=0.05)

    net = load_policy(init) if init else PolicyNet(use_history=use_history, width=width)
    arch = {"use_history": net.use_history, "width": net.width}
    net.logit_bias.zero_()  # ham logitler ağırlıklı kayıpla eğitilir
    net = net.to(device)
    bias = torch.tensor(np.log(np.maximum(w, 1e-6)), dtype=torch.float32)
    bias = -(bias - bias[NOOP])  # NOOP'a göre göreli düzeltme
    bias[torch.tensor(counts == 0)] = -20.0  # veride hiç olmayan eylem asla seçilmesin
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(tr) / batch)
    if max_steps_per_epoch:
        steps_per_epoch = min(steps_per_epoch, max_steps_per_epoch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * steps_per_epoch, pct_start=warmup_pct)
    pin = device == "cuda"
    sampler = None
    if sw is not None:
        from torch.utils.data import WeightedRandomSampler
        sampler = WeightedRandomSampler(torch.as_tensor(sw), num_samples=len(tr), replacement=True)
    dl_tr = DataLoader(Subset(full, tr), batch, shuffle=sampler is None, sampler=sampler, num_workers=workers,
                       drop_last=True, pin_memory=pin, persistent_workers=workers > 0)
    dl_va = DataLoader(Subset(full, va), 256, shuffle=False, num_workers=workers, pin_memory=pin)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    best, best_m = -1.0, {}
    log = []
    start_ep = 0
    rpath = Path(str(out) + ".resume")
    if resume and rpath.exists():
        st = torch.load(rpath, map_location=device, weights_only=False)
        if st.get("epochs") == epochs and st.get("steps_per_epoch") == steps_per_epoch:
            net.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            scaler.load_state_dict(st["scaler"])
            start_ep, best, best_m, log = st["epoch"], st["best"], st["best_m"], st["log"]
            torch.set_rng_state(st["rng"].cpu())  # map_location=cuda ile GPU'ya taşınmış olabilir
            np.random.set_state(st["np_rng"])
            print(f"[bc] {rpath.name} bulundu: epoch {start_ep + 1}'den devam ediliyor")
        else:
            print("[bc] devam dosyası farklı ayarlarla oluşturulmuş, sıfırdan başlanıyor")
    for ep in range(start_ep, epochs):
        net.train()
        net.logit_bias.zero_()
        t0, tot, nb = time.time(), 0.0, 0
        for step, (fr, hi, y) in enumerate(dl_tr):
            if step >= steps_per_epoch:
                break
            fr, hi, y = fr.to(device, non_blocking=True), hi.to(device), y.to(device)
            fr, hi, y = augment(fr, hi, y, flip)
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                logits, _ = net(fr, hi)
                loss = lossf(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
            nb += 1
        net.logit_bias.copy_(bias.to(device))  # doğrulama kalibre olasılıklarla
        probs, yv = predict_all(net, dl_va, device)
        m = metrics(probs, yv)
        m.update(epoch=ep + 1, train_loss=round(tot / max(1, nb), 4), sec=round(time.time() - t0, 1))
        log.append(m)
        print(f"[bc] ep {ep + 1}/{epochs} loss={m['train_loss']:.4f} acc={m['acc']:.3f} "
              f"macroF1={m['macro_f1']:.3f} olayF1={m['event_f1']:.3f} eşik={m['min_conf']} ({m['sec']}s)")
        if m["event_f1"] >= best:
            best, best_m = m["event_f1"], m
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": net.state_dict(), "arch": arch, "metrics": m, "label_cfg": cfg.__dict__,
                        "class_weights": w.tolist()}, out)
        if snapshot_every and (ep + 1) % snapshot_every == 0:
            torch.save({"model": net.state_dict(), "arch": arch, "metrics": m, "label_cfg": cfg.__dict__,
                        "class_weights": w.tolist()}, str(out).replace(".pt", f"_ep{ep + 1}.pt"))
        if log_path:
            Path(log_path).write_text(json.dumps(log, indent=2))
        if resume:
            tmp = Path(str(rpath) + ".tmp")
            torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": ep + 1, "best": best, "best_m": best_m,
                        "log": log, "epochs": epochs, "steps_per_epoch": steps_per_epoch,
                        "rng": torch.get_rng_state(), "np_rng": np.random.get_state()}, tmp)
            tmp.replace(rpath)
    if resume and rpath.exists():
        rpath.unlink()
    if log_path:
        Path(log_path).write_text(json.dumps(log, indent=2))
    print(f"[bc] en iyi olay-F1={best:.3f} -> {out}")
    return best_m
