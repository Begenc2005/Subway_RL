"""Tüm boru hattını simülatörde uçtan uca çalıştırır (telefon gerekmez).

Gerçek telefonla yapılacak adımların birebir aynısıdır; sadece cihaz SimDevice'tır
ve 'insan' oyuncu simülatörün uzman oyuncusudur. Hem testtir hem de tezde
yöntemin kontrollü ortamda doğrulanması (ablation) için kullanılabilir.
"""
from __future__ import annotations

import json
import time

from .agent import AgentRuntime, make_backend
from .dataset import LabelCfg
from .runner import play, record_demo, summarize, write_summary
from .session import Session, SessionWriter, list_sessions
from .sim import SimDevice
from .states import StateClassifier, collect_sim, label_sessions
from .states import train as train_states
from .train_bc import train as train_bc

SIM_TAPS = {"SAVE_ME": [[0.5, 0.9]], "GAME_OVER": [[0.5, 0.85]], "MENU": [[0.5, 0.5]], "OTHER": [[0.5, 0.5]]}


def evaluate(ws, model, clf, episodes, seed, tag, min_conf=None):
    import torch
    if min_conf is None and not str(model).endswith(".onnx"):
        min_conf = torch.load(model, map_location="cpu", weights_only=False).get("metrics", {}).get("min_conf", 0.35)
    agent = AgentRuntime(make_backend(str(model)), min_conf=min_conf or 0.35)
    res = play(SimDevice(seed=seed), agent, clf, SIM_TAPS, episodes=episodes, show=False, max_episode_s=600)
    write_summary(ws.results / f"eval_{tag}.json", res, {"model": str(model), "sim": True})
    s = summarize(res)
    print(f"=== {tag}: {json.dumps(s, ensure_ascii=False)}")
    return s


def expert_baseline(episodes, seed, skill=0.97):
    dev = SimDevice(seed=seed, human="expert", skill=skill, auto_restart=True)
    lens, cur = [], 0
    while len(lens) < episodes:
        dev.next_frame()
        if dev.sim.state == 0:
            cur += 1
        elif cur:
            lens.append(cur / 20)
            cur = 0
        if cur > 600 * 20:
            lens.append(cur / 20)
            cur = 0
    import numpy as np
    return {"episodes": episodes, "mean_s": round(float(np.mean(lens)), 2), "max_s": round(float(np.max(lens)), 2)}


def dagger_round(ws, model, clf, episodes, seed, tag):
    """Gerçekçi DAgger: ajan oynar, 'insan' (uzman) yalnızca ajan hata yapacakken müdahale eder."""
    import torch
    mc = torch.load(model, map_location="cpu", weights_only=False).get("metrics", {}).get("min_conf", 0.35)
    agent = AgentRuntime(make_backend(str(model)), min_conf=mc)
    w = SessionWriter(ws.sessions, "dagger", {"label_shift_ms": 0}, name=f"dagger_{tag}")
    res = play(SimDevice(seed=seed, human="intervene"), agent, clf, SIM_TAPS, episodes=episodes, show=False,
               writer=w, dagger=True, max_episode_s=180)
    w.close()
    label_sessions([Session(w.dir)], clf)
    iv, st = sum(r["interventions"] for r in res), sum(r["steps"] for r in res)
    out = {**summarize(res), "interventions_per_min": round(iv / max(1e-9, st / 20 / 60), 2)}
    print(f"=== DAgger {tag}: {json.dumps(out, ensure_ascii=False)}")
    return out


def run(ws, quick: bool = False, dagger_rounds: int = 2, ppo_iters: int | None = None):
    """Önerilen tarif (simülatörde doğrulandı, 2 çekirdekli CPU'da tam sürüm birkaç saat sürer):
    uzman gösterimleri -> BC -> DAgger turları -> PPO (+KL) -> ONNX."""
    t0 = time.time()
    q = quick
    summary = {}
    # 1) durum sınıflandırıcısı
    collect_sim(ws.states, n=3000 if q else 8000, seed=1)
    train_states(ws.states, ws.models / "state.pt", epochs=3 if q else 8)
    clf = StateClassifier(ws.models / "state.pt")
    # 2) uzman (insan) gösterimleri
    n_sess, frames = (2, 4000) if q else (16, 12000)
    for i in range(n_sess):
        dev = SimDevice(seed=100 + i, human="expert", skill=0.99, auto_restart=True)
        record_demo(dev, ws.sessions, max_frames=frames, minutes=1e9, show=False, clf=clf)
    summary["expert"] = expert_baseline(5 if q else 20, seed=7, skill=0.99)
    print("=== uzman:", summary["expert"])
    # 3) BC
    cfg = LabelCfg(death_trim_s=0.5)
    train_bc(str(ws.sessions), str(ws.models / "policy_bc.pt"), epochs=4 if q else 7, cfg=cfg, workers=0,
             log_path=str(ws.results / "bc_log.json"), max_steps_per_epoch=60 if q else 400)
    summary["bc"] = evaluate(ws, ws.models / "policy_bc.pt", clf, 3 if q else 20, 999, "sim_bc")
    # 4) DAgger turları (her tur: ajanın hatalı olduğu durumlardan yeni etiket + ince ayar)
    prev = ws.models / "policy_bc.pt"
    for r in range(1 if q else dagger_rounds):
        summary[f"dagger{r + 1}_collect"] = dagger_round(ws, prev, clf, 3 if q else 12, 555 + r, f"r{r + 1}")
        cur = ws.models / f"policy_dagger{r + 1}.pt"
        train_bc(str(ws.sessions), str(cur), epochs=2 if q else 3, cfg=cfg, workers=0, init=str(prev), lr=3e-4,
                 max_steps_per_epoch=60 if q else 300, kind_weights={"dagger": 3.0})
        summary[f"dagger{r + 1}"] = evaluate(ws, cur, clf, 3 if q else 20, 999, f"sim_dagger{r + 1}")
        prev = cur
    # 5) PPO ince ayarı (sıcaklıklı örnekleme: dağıtılan deterministik karar kuralına yakın)
    from .ppo import finetune
    finetune(SimDevice(seed=321), str(prev), str(ws.models / "policy_ppo.pt"), clf=clf,
             taps=SIM_TAPS, iters=ppo_iters or (2 if q else 10), rollout_steps=600 if q else 2048,
             log_path=str(ws.results / "ppo_log.json"))
    summary["ppo"] = evaluate(ws, ws.models / "policy_ppo.pt", clf, 3 if q else 20, 999, "sim_ppo")
    # 6) dışa aktarım + ONNX eşdeğerlik
    from .export import export_all
    export_all(str(ws.models / "policy_ppo.pt"), str(ws.models / "state.pt"), SIM_TAPS, str(ws.exports))
    summary["onnx"] = evaluate(ws, ws.exports / "policy.onnx", clf, 2 if q else 5, 999, "sim_onnx",
                               min_conf=json.loads((ws.exports / "meta.json").read_text())["min_conf"])
    from .report import report
    report(ws)
    summary["minutes"] = round((time.time() - t0) / 60, 1)
    (ws.results / "sim_pipeline_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary
