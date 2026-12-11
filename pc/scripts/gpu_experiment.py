"""GPU ölçekli simülatör deneyi (Google Colab / herhangi bir CUDA makinesi).

CPU'da (2 çekirdek) yapılan deneylerde ajan ~30-39 sn'de tıkandı (uzman ~104 sn), hiçbir yöntem
anlamlı iyileşme getirmedi (docs/ARCHITECTURE.md, "Simülatör doğrulaması 2"). Bu betik aynı soruları
~10 kat hesapla tekrar sorar:

  Q1  Daha uzun eğitim / daha büyük model BC tavanını aşar mı?   (BC w32 tam epoch, BC w64)
  Q2  Çok turlu DAgger, düzgün öğrenme oranıyla işe yarar mı?    (6 tur, tur başına 30 bölüm)
  Q3  Uzun PPO (~600 bin adım) işe yarar mı?

Tüm değerlendirmeler 100 bölüm, seed 7000 (CPU sonuçlarıyla aynı oyun dizisi).
Kaldığı yerden devam eder: her aşamanın sonucu <out>/results/gpu_experiment.json içindedir.

Kullanım:
    python scripts/gpu_experiment.py --out /content/run          # tümü
    python scripts/gpu_experiment.py --out /content/run --only bc # sadece bir aşama
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

EVAL_SEED, EVAL_N = 7000, 100
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:7.1f} dk]", *a, flush=True)


def _record_worker(args):
    root, state_path, i, frames = args
    import torch
    torch.set_num_threads(1)
    from subway_rl.runner import record_demo
    from subway_rl.sim import SimDevice
    from subway_rl.states import StateClassifier
    name = f"demo_{i:03d}"
    d = Path(root) / name
    if d.exists():
        if json.loads((d / "meta.json").read_text()).get("n_frames"):
            return name
        shutil.rmtree(d)
    record_demo(SimDevice(seed=100 + i, human="expert", skill=0.99, auto_restart=True), root, max_frames=frames,
                minutes=1e9, show=False, clf=StateClassifier(state_path), name=name)
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/content/run")
    ap.add_argument("--sessions", type=int, default=16)
    ap.add_argument("--only", default=None, help="state|record|bc|dagger|ppo")
    ap.add_argument("--quick", action="store_true", help="duman testi: her şey çok küçük")
    ap.add_argument("--widths", default="32,64", help="eğitilecek BC genişlikleri")
    ap.add_argument("--stages", default="record,bc,dagger,ppo", help="aşama sırası")
    ap.add_argument("--skip-bc-eval", action="store_true",
                    help="ham BC değerlendirmesini atla (ince ayarlı taban yine ölçülür)")
    ap.add_argument("--base", default=None, help="DAgger/PPO taban modeli (ör. bc_w32_full_ft)")
    a = ap.parse_args()
    Q = a.quick
    global EVAL_N
    if Q:
        EVAL_N = 2

    import numpy as np
    import torch
    from subway_rl.cli import WS
    from subway_rl.dataset import LabelCfg
    from subway_rl.sim_pipeline import SIM_TAPS, dagger_round, evaluate
    from subway_rl.states import StateClassifier, collect_sim
    from subway_rl.states import train as train_states
    from subway_rl.train_bc import train as train_bc

    ws = WS(a.out)
    R = ws.results / "gpu_experiment.json"
    res = json.loads(R.read_text()) if R.exists() else {}

    def save():
        R.write_text(json.dumps(res, indent=2, ensure_ascii=False))

    def ev(key, model, **kw):
        if key not in res:
            res[key] = evaluate(ws, model, clf, EVAL_N, EVAL_SEED, key, **kw)
            save()
        log("SONUÇ", key, json.dumps(res[key], ensure_ascii=False))
        return res[key]

    stages = a.stages.split(",")

    def want(stage):
        return (a.only is None and stage in stages) or a.only == stage

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res.setdefault("env", {"device": dev, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None,
                           "cpus": os.cpu_count(), "torch": torch.__version__})
    save()
    log("ortam", res["env"])

    # ---------------------------------------------------------------- durum modeli
    if not (ws.models / "state.pt").exists():
        collect_sim(ws.states, n=3000 if Q else 8000, seed=1)
        train_states(ws.states, ws.models / "state.pt", epochs=3 if Q else 8)
    clf = StateClassifier(ws.models / "state.pt")

    # ---------------------------------------------------------------- gösterimler (paralel)
    if want("record"):
        n = 2 if Q else a.sessions
        jobs = [(str(ws.sessions), str(ws.models / "state.pt"), i, 600 if Q else 12000) for i in range(n)]
        procs = max(1, (os.cpu_count() or 2))
        log(f"{n} gösterim oturumu kaydediliyor ({procs} süreç)")
        with mp.get_context("spawn").Pool(procs) as pool:
            for nm in pool.imap_unordered(_record_worker, jobs):
                log("kayıt bitti", nm)

    cfg = LabelCfg(death_trim_s=0.5)

    def stage_bc():
        widths = [int(w) for w in a.widths.split(",")]
        cfgs = [c for c in (("bc_w32_full", 32, 24, 128), ("bc_w64_full", 64, 24, 256)) if c[1] in widths]
        for key, width, epochs, batch in cfgs:
            out = ws.models / f"{key}.pt"
            if f"{key}_trained" not in res:
                t = time.time()
                m = train_bc(str(ws.sessions), str(out), epochs=1 if Q else epochs, batch=batch,
                             lr=1e-3 * batch / 128, cfg=cfg, workers=min(4, os.cpu_count() or 2), width=width,
                             kinds=("demo",), log_path=str(ws.results / f"{key}_log.json"),
                             max_steps_per_epoch=2 if Q else None)
                res[f"{key}_trained"] = {"event_f1": m.get("event_f1"), "minutes": round((time.time() - t) / 60, 1)}
                save()
            log(key, res[f"{key}_trained"])
            if not a.skip_bc_eval:
                ev(key, out)
            # kontrol ince ayarı (CPU deneyleriyle aynı tarif)
            ft = ws.models / f"{key}_ft.pt"
            if f"{key}_ft_trained" not in res:
                train_bc(str(ws.sessions), str(ft), epochs=3, batch=128, workers=min(4, os.cpu_count() or 2),
                         init=str(out), lr=3e-4, cfg=cfg, max_steps_per_epoch=2 if Q else 300, kinds=("demo",))
                res[f"{key}_ft_trained"] = True
                save()
            ev(f"{key}_ft", ft)  # taban modelin kendisi her zaman ölçülür (PPO/DAgger ile adil karşılaştırma)

    def best_bc():
        if a.base:
            return a.base, ws.models / f"{a.base}.pt"
        cands = [k for k in ("bc_w32_full_ft", "bc_w64_full_ft", "bc_w32_full", "bc_w64_full") if k in res]
        k = max(cands, key=lambda k: res[k]["mean_s"])
        return k, ws.models / f"{k}.pt"

    # ---------------------------------------------------------------- Q2: çok turlu DAgger
    def stage_dagger():
        base_key, prev = best_bc()
        res.setdefault("dagger_base", base_key)
        save()
        log("DAgger tabanı", base_key)
        dcfg = LabelCfg(death_trim_s=0.5, dagger_mode="windows")
        for r in range(1, 2 if Q else 7):
            k = f"dagger_r{r}"
            cur = ws.models / f"{k}.pt"
            if f"{k}_collect" not in res:
                shutil.rmtree(ws.sessions / f"dagger_{k}", ignore_errors=True)
                res[f"{k}_collect"] = dagger_round(ws, prev, clf, 1 if Q else 30, 555 + r, k)
                save()
            if f"{k}_trained" not in res:
                # her tur: sabit düşük öğrenme oranı (yeniden ısınma yok), tüm veri birikimli
                train_bc(str(ws.sessions), str(cur), epochs=2, batch=128, workers=min(4, os.cpu_count() or 2),
                         init=str(prev), lr=1e-4, cfg=dcfg, max_steps_per_epoch=2 if Q else 600,
                         kind_weights={"dagger": 3.0}, warmup_pct=0.01)
                res[f"{k}_trained"] = True
                save()
            ev(k, cur)
            log(k, "müdahale/dk", res[f"{k}_collect"].get("interventions_per_min"))
            prev = cur

    # ---------------------------------------------------------------- Q3: uzun PPO
    def stage_ppo():
        from subway_rl.ppo import finetune
        from subway_rl.sim import SimDevice
        base_key, init = best_bc()
        res.setdefault("ppo_base", base_key)
        save()
        mc = torch.load(init, map_location="cpu", weights_only=False)["metrics"]["min_conf"]
        out = ws.models / "ppo_long.pt"
        if "ppo_trained" not in res:
            finetune(SimDevice(seed=321), str(init), str(out), clf=clf, taps=SIM_TAPS, iters=2 if Q else 150,
                     rollout_steps=150 if Q else 4096, lr=1e-5, kl_coef=0.2, temperature=0.5, value_warmup_epochs=1 if Q else 20,
                     log_path=str(ws.results / "ppo_long_log.json"))
            res["ppo_trained"] = True
            save()
        ev("ppo_long_last", ws.models / "ppo_long_last.pt", min_conf=mc)
        ev("ppo_long_best", out, min_conf=mc)

    for st in stages if a.only is None else [a.only]:
        {"bc": stage_bc, "dagger": stage_dagger, "ppo": stage_ppo}.get(st, lambda: None)()

    log("TÜM AŞAMALAR BİTTİ")
    print("FINAL_JSON " + json.dumps({k: v for k, v in res.items() if isinstance(v, dict) and "mean_s" in v},
                                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
