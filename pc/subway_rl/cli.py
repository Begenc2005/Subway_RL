"""Komut satırı: python -m subway_rl <komut> --help"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

SIM_TAPS = {"SAVE_ME": [[0.5, 0.9]], "GAME_OVER": [[0.5, 0.85]], "MENU": [[0.5, 0.5]], "OTHER": [[0.5, 0.5]]}


class WS:
    """Çalışma alanı klasör düzeni."""

    def __init__(self, root: str):
        self.root = Path(root)
        self.sessions = self.root / "data" / "sessions"
        self.states = self.root / "data" / "states"
        self.models = self.root / "models"
        self.exports = self.root / "export"
        self.results = self.root / "results"
        self.taps = self.root / "taps.json"
        self.swipe = self.root / "swipe.json"   # calibrate ile bulunan swipe geometrisi
        for p in (self.sessions, self.states, self.models, self.exports, self.results):
            p.mkdir(parents=True, exist_ok=True)

    @property
    def policy(self):
        for n in ("policy_ppo.pt", "policy_ft.pt", "policy_bc.pt"):
            if (self.models / n).exists():
                return self.models / n
        return self.models / "policy_bc.pt"


def _dev(a, human=None, auto_restart=False):
    from .device import AppDevice
    from .sim import SimDevice
    if a.sim:
        return SimDevice(seed=a.seed, human=human, auto_restart=auto_restart)
    dev = AppDevice(host=a.host, port=a.port, serial=a.serial, use_adb=not a.no_adb)
    sw = _swipe(WS(a.ws))
    if sw:
        dev.configure(sw)  # kalibre edilmiş swipe geometrisi öğrenme modunda da kullanılır
    return dev


SWIPE_DEFAULT = {"swipe_cx": 0.5, "swipe_cy": 0.55, "swipe_dx": 0.22, "swipe_dy": 0.12, "swipe_ms": 50}


def _swipe(ws) -> dict:
    return json.loads(ws.swipe.read_text()) if ws.swipe.exists() else {}


def _taps(a, ws):
    from .states import load_taps
    return SIM_TAPS if a.sim else load_taps(ws.taps)


def _clf(ws, required=True):
    from .states import StateClassifier
    p = ws.models / "state.pt"
    if not p.exists():
        if required:
            sys.exit("state.pt yok. Önce: collect-states ve train-states")
        return None
    return StateClassifier(p)


def _agent(a, ws):
    import torch
    from .agent import AgentRuntime, make_backend
    path = a.model or str(ws.policy)
    mc = a.min_conf
    if mc is None and not path.endswith(".onnx"):
        mc = torch.load(path, map_location="cpu", weights_only=False).get("metrics", {}).get("min_conf")
    if mc is None:
        mc = 0.35
    print(f"[ajan] model={path} min_conf={mc} cooldown={a.cooldown}")
    return AgentRuntime(make_backend(path), min_conf=mc, cooldown_steps=a.cooldown)


# ------------------------------------------------------------------ komutlar
def cmd_doctor(a, ws):
    from . import adb
    ok = True
    try:
        print("adb:", adb.adb_path())
        ds = adb.devices()
        print("cihazlar:", ds or "YOK")
        ok &= bool(ds)
        td = adb.find_touch_device(a.serial)
        print(f"dokunmatik: {td.path} ({td.name}) max=({td.max_x},{td.max_y})")
        print("ekran:", adb.screen_size(a.serial))
    except Exception as e:
        ok = False
        print("HATA:", e)
    try:
        dev = _dev(a)
        print("uygulama bilgisi:", json.dumps(dev.info))
        t0, n = time.time(), 0
        while time.time() - t0 < 3:
            dev.next_frame()
            n += 1
        print(f"kare hızı: {n / 3:.1f} fps (hedef 20)")
        lat = dev.measure_latency()
        if lat.get("ok"):
            print(f"gecikme: USB gidiş-dönüş {lat['rtt_ms']} ms, kare yaşı (yakalama -> PC) medyan "
                  f"{lat['frame_age_ms_median']} ms, %90 {lat['frame_age_ms_p90']} ms")
            if lat["frame_age_ms_median"] > 120:
                print("  UYARI: kare gecikmesi yüksek. USB 3 kablo/port deneyin, Wi-Fi yerine USB kullanın.")
        else:
            print("gecikme:", lat.get("note"))
        if not _swipe(ws):
            print("not: swipe kalibrasyonu yapılmamış (varsayılan geometri). Önerilen: python -m subway_rl calibrate")
        dev.close()
    except Exception as e:
        ok = False
        print("Uygulamaya bağlanılamadı:", e)
    print("SONUÇ:", "HER ŞEY HAZIR" if ok else "sorun var (yukarıya bakın)")


def cmd_view(a, ws):
    from .viewer import Viewer
    dev = _dev(a)
    clf = _clf(ws, required=False)
    v = Viewer("Canli goruntu (sol tik = dokun, q = cik)")
    from .constants import ACTIONS, STATES
    try:
        while True:
            fr = dev.next_frame()
            lines = [f"kare {fr.idx}"]
            if clf:
                lines.append("durum: " + STATES[clf.predict(fr.image)])
            for t, act in dev.human_actions():
                print("swipe:", ACTIONS[act])
            if v.show(fr.image, lines) == ord("q"):
                break
            for x, y, _ in v.pop_clicks():
                dev.tap(x, y)
    finally:
        dev.close()


def cmd_collect_states(a, ws):
    from . import states
    if a.sim:
        states.collect_sim(ws.states, n=a.frames or 6000, seed=a.seed)
        return
    dev = _dev(a)
    try:
        states.collect_live(dev, ws.states, ws.taps, show=not a.no_show, max_minutes=a.minutes)
    finally:
        dev.close()


def cmd_train_states(a, ws):
    from . import states
    states.train(ws.states, ws.models / "state.pt", epochs=a.epochs)


def cmd_record(a, ws):
    from .runner import record_demo
    dev = _dev(a, human="expert" if a.sim else None, auto_restart=a.sim)
    try:
        record_demo(dev, ws.sessions, minutes=a.minutes, max_frames=a.frames, show=not a.no_show,
                    clf=_clf(ws, required=a.disturb > 0), disturb_s=a.disturb, seed=a.seed)
    finally:
        dev.close()


def cmd_label(a, ws):
    from .session import list_sessions
    from .states import label_sessions
    label_sessions(list_sessions(ws.sessions), _clf(ws), force=a.force)


def cmd_train_bc(a, ws):
    from .dataset import LabelCfg
    from .train_bc import train
    cfg = LabelCfg(label_shift_ms=a.label_shift_ms, death_trim_s=a.death_trim_s, dagger_mode=a.dagger_mode)
    out = a.out or str(ws.models / "policy_bc.pt")
    m = train(str(ws.sessions), out, epochs=a.epochs, batch=a.batch, lr=a.lr, init=a.init, cfg=cfg,
              workers=a.workers, flip=not a.no_flip, log_path=str(ws.results / "bc_log.json"),
              max_steps_per_epoch=a.max_steps, kind_weights={"dagger": a.dagger_weight},
              time_balance=a.time_balance)
    print(json.dumps(m, indent=2))


def cmd_play(a, ws, dagger=False):
    from .runner import play, summarize, write_summary
    from .session import SessionWriter
    dev = _dev(a, human="intervene" if (dagger and a.sim) else None)
    agent = _agent(a, ws)
    writer = SessionWriter(ws.sessions, "dagger" if dagger else "agent",
                           {"label_shift_ms": 0} if a.sim else {}) if (dagger or a.save) else None
    tag = time.strftime("%Y%m%d_%H%M%S")
    try:
        res = play(dev, agent, _clf(ws), _taps(a, ws), episodes=a.episodes, show=not a.no_show,
                   writer=writer, dagger=dagger, csv_path=str(ws.results / "episodes.csv"))
    finally:
        if writer:
            writer.close()
            from .session import Session
            from .states import label_sessions
            label_sessions([Session(writer.dir)], _clf(ws))
        dev.close()
    write_summary(ws.results / f"{'dagger' if dagger else 'eval'}_{tag}.json", res,
                  {"model": a.model or str(ws.policy), "sim": a.sim})
    print("ÖZET:", json.dumps(summarize(res), ensure_ascii=False))


def cmd_ppo(a, ws):
    from .ppo import finetune
    dev = _dev(a)
    init = a.init or str(next((ws.models / n for n in ("policy_ft.pt", "policy_bc.pt") if (ws.models / n).exists()),
                              ws.models / "policy_bc.pt"))
    try:
        finetune(dev, init, str(ws.models / "policy_ppo.pt"), clf=_clf(ws), taps=_taps(a, ws), iters=a.iters,
                 rollout_steps=a.rollout, lr=a.lr, kl_coef=a.kl, temperature=a.temperature,
                 log_path=str(ws.results / "ppo_log.json"))
    finally:
        dev.close()


def cmd_export(a, ws):
    from .export import export_all
    from .states import load_taps
    export_all(a.model or str(ws.policy), str(ws.models / "state.pt"), load_taps(ws.taps), str(ws.exports),
               min_conf=a.min_conf, cooldown_steps=a.cooldown, swipe=_swipe(ws))


def cmd_calibrate(a, ws):
    """Ajanın swipe'larının oyunda algılandığını doğrular ve geometriyi ayarlar."""
    from .constants import ACTIONS, DOWN, HOVER, LEFT, RIGHT, UP
    from .viewer import Viewer
    cfg = {**SWIPE_DEFAULT, **_swipe(ws)}
    dev = _dev(a)
    dev.configure(cfg)
    keys = {ord("a"): LEFT, ord("d"): RIGHT, ord("w"): UP, ord("s"): DOWN, ord("h"): HOVER}
    print("Oyunu başlatın. Pencerede:\n"
          "  a/d/w/s/h : SOL/SAĞ/YUKARI/AŞAĞI/KAYKAY gönder\n"
          "  t         : otomatik test (SOL, SAĞ, YUKARI, AŞAĞI, 1.5 sn arayla, döngü)\n"
          "  + / -     : swipe uzunluğu (dx/dy) %10 artır/azalt\n"
          "  ] / [     : swipe süresi +10/-10 ms\n"
          "  p         : kaydet (workspace/swipe.json)     q: çık\n"
          "Her swipe'ta karakter TEK şerit kaymalı / bir kez zıplamalı. Kaymıyorsa uzunluğu artırın,\n"
          "iki şerit kayıyorsa azaltın. Ayar sonraki export/deploy ile uygulama moduna da geçer.")
    v = Viewer("Kalibrasyon")
    auto, k_auto, t_last = False, 0, 0.0
    seq = [LEFT, RIGHT, UP, DOWN]
    try:
        while True:
            fr = dev.next_frame()
            k = v.show(fr.image, [f"dx={cfg['swipe_dx']:.3f} dy={cfg['swipe_dy']:.3f} ms={cfg['swipe_ms']}",
                                  "OTOMATIK TEST" if auto else "a/d/w/s/h  t  +/-  [/]  p  q"])
            if k == ord("q"):
                break
            if k in keys:
                dev.act(keys[k])
                print("gönderildi:", ACTIONS[keys[k]])
            elif k == ord("t"):
                auto = not auto
            elif k in (ord("+"), ord("=")):
                cfg["swipe_dx"] = round(min(0.6, cfg["swipe_dx"] * 1.1), 4)
                cfg["swipe_dy"] = round(min(0.4, cfg["swipe_dy"] * 1.1), 4)
                dev.configure(cfg)
            elif k == ord("-"):
                cfg["swipe_dx"] = round(max(0.03, cfg["swipe_dx"] / 1.1), 4)
                cfg["swipe_dy"] = round(max(0.02, cfg["swipe_dy"] / 1.1), 4)
                dev.configure(cfg)
            elif k == ord("]"):
                cfg["swipe_ms"] = min(300, cfg["swipe_ms"] + 10)
                dev.configure(cfg)
            elif k == ord("["):
                cfg["swipe_ms"] = max(10, cfg["swipe_ms"] - 10)
                dev.configure(cfg)
            elif k == ord("p"):
                ws.swipe.write_text(json.dumps(cfg, indent=2))
                print("kaydedildi:", ws.swipe, cfg)
            if auto and time.time() - t_last > 1.5:
                a_ = seq[k_auto % len(seq)]
                dev.act(a_)
                print("otomatik:", ACTIONS[a_])
                k_auto += 1
                t_last = time.time()
            for x, y, _ in v.pop_clicks():
                dev.tap(x, y)
    finally:
        dev.close()


def cmd_phone_stats(a, ws):
    """Uygulama modunda telefonun kaydettiği bölüm sürelerini çeker ve özetler."""
    import csv
    import subprocess
    from . import adb
    out = ws.results / "phone_episodes.csv"
    src = "/sdcard/Android/data/com.subwayrl.agent/files/episodes.csv"
    cmd = [adb.adb_path()] + (["-s", a.serial] if a.serial else []) + ["pull", src, str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"Dosya alınamadı ({r.stderr.strip()}). Uygulama modunda en az bir bölüm oynandı mı?")
    rows = list(csv.DictReader(open(out)))
    if a.since:
        rows = [r_ for r_ in rows if r_["time"] >= a.since]
    import numpy as np
    s = np.array([float(r_["seconds"]) for r_ in rows]) if rows else np.zeros(0)
    if not len(s):
        sys.exit("kayıt yok")
    print(f"{len(s)} bölüm: ort {s.mean():.1f} sn, medyan {np.median(s):.1f}, maks {s.max():.1f}, "
          f"çıkarım ~{np.mean([float(r_['infer_ms']) for r_ in rows]):.0f} ms, "
          f"karar gecikmesi ~{np.mean([float(r_['decision_latency_ms']) for r_ in rows]):.0f} ms")
    print("->", out)


def cmd_deploy(a, ws):
    from .export import deploy
    dev = _dev(a)
    try:
        deploy(dev, str(ws.exports))
    finally:
        dev.close()


def cmd_report(a, ws):
    from .report import report
    report(ws)


def cmd_sim_pipeline(a, ws):
    from .sim_pipeline import run
    run(ws, quick=a.quick)


def main(argv=None):
    p = argparse.ArgumentParser(prog="subway_rl", description="Subway Surfers RL ajanı - PC tarafı")
    p.add_argument("--ws", default="workspace", help="çalışma alanı klasörü")
    p.add_argument("--sim", action="store_true", help="telefon yerine simülatörü kullan")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--serial", default=None, help="adb cihaz seri no (birden çok cihaz varsa)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7777)
    p.add_argument("--no-adb", action="store_true", help="Wi-Fi ile doğrudan bağlan (adb forward yok)")
    p.add_argument("--no-show", action="store_true", help="pencere gösterme")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="kurulum kontrolü")
    sub.add_parser("view", help="canlı görüntü / PC'den dokunma")
    s = sub.add_parser("collect-states", help="durum sınıflandırıcısı için etiketli kare topla")
    s.add_argument("--minutes", type=float, default=30)
    s.add_argument("--frames", type=int, default=None)
    s = sub.add_parser("train-states", help="durum sınıflandırıcısını eğit")
    s.add_argument("--epochs", type=int, default=15)
    s = sub.add_parser("record", help="insan oyununu kaydet (taklit verisi)")
    s.add_argument("--minutes", type=float, default=15)
    s.add_argument("--frames", type=int, default=None)
    s.add_argument("--disturb", type=float, default=0.0,
                   help="DART bozucu: ortalama her N sn'de rastgele swipe enjekte et (0 = kapalı)")
    s = sub.add_parser("label", help="kayıtları durum modeliyle etiketle")
    s.add_argument("--force", action="store_true")
    s = sub.add_parser("train-bc", help="taklit öğrenme (BC) eğitimi")
    s.add_argument("--epochs", type=int, default=30)
    s.add_argument("--batch", type=int, default=128)
    s.add_argument("--lr", type=float, default=1e-3)
    s.add_argument("--init", default=None, help="başlangıç checkpoint'i (DAgger sonrası ince ayar)")
    s.add_argument("--out", default=None)
    s.add_argument("--label-shift-ms", type=float, default=80)
    s.add_argument("--death-trim-s", type=float, default=0.5)
    s.add_argument("--workers", type=int, default=2)
    s.add_argument("--no-flip", action="store_true")
    s.add_argument("--max-steps", type=int, default=None)
    s.add_argument("--dagger-mode", choices=["all", "windows"], default="windows",
                   help="DAgger oturumlarında: all = tüm kareler, windows = sadece müdahale çevresi (HG-DAgger)")
    s.add_argument("--dagger-weight", type=float, default=1.0,
                   help="DAgger oturumlarının örnekleme ağırlığı (ör. 3: üç kat sık örneklenir)")
    s.add_argument("--time-balance", type=float, default=0.0,
                   help="0..1: bölüm içi zamana göre örnekleme dengesi (erken oyun anlarını öne çıkarır)")
    for name, h in (("play", "ajanı PC'den oynat / değerlendir"), ("dagger", "müdahaleli oynatma (DAgger verisi)")):
        s = sub.add_parser(name, help=h)
        s.add_argument("--model", default=None)
        s.add_argument("--episodes", type=int, default=10)
        s.add_argument("--min-conf", type=float, default=None)
        s.add_argument("--cooldown", type=int, default=3)
        s.add_argument("--save", action="store_true", help="oynanışı oturum olarak kaydet")
    s = sub.add_parser("ppo", help="gerçek oyunda PPO ince ayarı")
    s.add_argument("--init", default=None)
    s.add_argument("--iters", type=int, default=50)
    s.add_argument("--rollout", type=int, default=2048)
    s.add_argument("--lr", type=float, default=1e-5)
    s.add_argument("--kl", type=float, default=0.2)
    s.add_argument("--temperature", type=float, default=0.5,
                   help="örnekleme sıcaklığı; <1, dağıtılan deterministik karar kuralına daha yakın")
    s = sub.add_parser("export", help="ONNX'e aktar (telefon modu için)")
    s.add_argument("--model", default=None)
    s.add_argument("--min-conf", type=float, default=None)
    s.add_argument("--cooldown", type=int, default=3)
    sub.add_parser("deploy", help="aktarılan modelleri telefona yükle")
    sub.add_parser("calibrate", help="ajanın swipe'larını oyunda test et / ayarla")
    s = sub.add_parser("phone-stats", help="uygulama modunun bölüm kayıtlarını telefondan çek")
    s.add_argument("--since", default=None, help="bu zamandan sonraki bölümler, ör. '2026-12-10 18:00'")
    sub.add_parser("report", help="sonuç grafikleri / tablo")
    s = sub.add_parser("sim-pipeline", help="tüm boru hattını simülatörde uçtan uca çalıştır")
    s.add_argument("--quick", action="store_true")

    a = p.parse_args(argv)
    ws = WS(a.ws)
    fn = {
        "doctor": cmd_doctor, "view": cmd_view, "collect-states": cmd_collect_states,
        "train-states": cmd_train_states, "record": cmd_record, "label": cmd_label,
        "train-bc": cmd_train_bc, "play": cmd_play, "dagger": lambda a, ws: cmd_play(a, ws, True),
        "ppo": cmd_ppo, "export": cmd_export, "deploy": cmd_deploy,
        "calibrate": cmd_calibrate, "phone-stats": cmd_phone_stats, "report": cmd_report,
        "sim-pipeline": cmd_sim_pipeline,
    }[a.cmd]
    fn(a, ws)


if __name__ == "__main__":
    main()
