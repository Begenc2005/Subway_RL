"""Oyun döngüleri: insan kaydı, ajan oynatma, DAgger (müdahaleli), değerlendirme."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from .agent import AgentRuntime
from .constants import ACTIONS, CONTROL_HZ, NOOP, PLAYING, STATES
from .session import Session, SessionWriter
from .states import StateClassifier, StateTracker, load_taps


class AutoRestarter:
    """Oyun PLAYING değilse taps.json'daki noktalara dokunarak yeni oyun başlatır."""

    def __init__(self, dev, taps: dict, interval_s: float = 1.2, first_delay_s: float = 0.8):
        self.dev, self.taps = dev, taps
        self.interval, self.first_delay = interval_s, first_delay_s
        self.since_state: dict[int, float] = {}
        self.last_tap = 0.0
        self.k = 0

    def step(self, state: int, now: float):
        if state == PLAYING:
            self.since_state.clear()
            return
        t_in = self.since_state.setdefault(state, now)
        if now - t_in < self.first_delay or now - self.last_tap < self.interval:
            return
        pts = self.taps.get(STATES[state]) or self.taps.get("DEFAULT") or [[0.5, 0.5]]
        x, y = pts[self.k % len(pts)]
        self.k += 1
        self.dev.tap(x, y)
        self.last_tap = now


class Clock:
    """Gerçek cihazda duvar saati, simülatörde kare zamanı."""

    def __init__(self, dev):
        self.dev = dev
        self.t_sim = 0.0

    def now(self, fr) -> float:
        return time.monotonic() if self.dev.realtime else fr.mono_ns / 1e9


# --------------------------------------------------------------------- kayıt
def record_demo(dev, root: str, minutes: float = 10, max_frames: int | None = None, show: bool = True,
                clf: StateClassifier | None = None, kind: str = "demo", meta: dict | None = None,
                disturb_s: float = 0.0, seed: int = 0, name: str | None = None) -> Session:
    """İnsan oyununu kaydeder.

    disturb_s > 0 ise DART tarzı bozucu enjeksiyonu (Laskey ve ark. 2017): oyun sırasında ortalama
    her disturb_s saniyede bir PC rastgele bir swipe gönderir, oyuncu hatayı düzeltir. Enjekte edilen
    swipe'lar ETİKET OLMAZ (olay kaynağı "disturb"); sadece oyuncunun düzeltmesi öğrenilir. Böylece
    gösterim verisi taklit öğrenmenin en zayıf olduğu "hatadan kurtulma" durumlarını da içerir.
    Gerçek oyunda durum modeli (clf) gerekir: bozucu sadece PLAYING durumunda ve oyuncunun son
    swipe'ından 1 sn sonra gönderilir.
    """
    from .viewer import Viewer
    from .constants import DOWN, LEFT, RIGHT, UP
    rng = np.random.default_rng(seed)
    m = {"device_info": dev.info, "control_hz": CONTROL_HZ, "disturb_s": disturb_s, **(meta or {})}
    if not dev.realtime:
        m["label_shift_ms"] = 0
    w = SessionWriter(root, kind, m, name=name)
    v = Viewer("Kayit - oynamaya baslayin (q: bitir)", enabled=show)
    t0 = time.time()
    counts = np.zeros(len(ACTIONS), int)
    n_dist = 0
    last_human_t = -1e18
    next_dist = rng.exponential(disturb_s) if disturb_s > 0 else float("inf")
    if disturb_s > 0 and clf is None:
        print("[uyarı] bozucu enjeksiyonu için durum modeli gerekli (train-states); kapatıldı")
        next_dist = float("inf")
    print(f"[kayıt] {w.dir}  -- telefonda normal şekilde oynayın. Bitirmek için pencerede 'q' veya Ctrl+C.")
    if disturb_s > 0:
        print(f"[kayıt] BOZUCU MODU: ortalama her {disturb_s:.0f} sn'de bir rastgele swipe gönderilecek; düzeltin.")
    try:
        while True:
            fr = dev.next_frame()
            w.add_frame(fr.image, fr.mono_ns)
            for t, a in dev.human_actions():
                w.add_event(t, a, "human")
                counts[a] += 1
                last_human_t = fr.mono_ns
            if next_dist != float("inf"):
                next_dist -= 1.0 / CONTROL_HZ
                if next_dist <= 0 and fr.mono_ns - last_human_t > 1e9 and clf.predict(fr.image) == PLAYING:
                    a = int(rng.choice([LEFT, RIGHT, UP, DOWN]))
                    dev.act(a)
                    w.add_event(fr.mono_ns, a, "disturb")
                    n_dist += 1
                    next_dist = rng.exponential(disturb_s)
            if w.n % (CONTROL_HZ * 5) == 0:
                w.flush()
            el = time.time() - t0 if dev.realtime else w.n / CONTROL_HZ
            k = v.show(fr.image, [f"{el / 60:.1f} dk  kare={w.n}",
                                  " ".join(f"{ACTIONS[i][:2]}:{c}" for i, c in enumerate(counts) if i)])
            if k == ord("q") or el > minutes * 60 or (max_frames and w.n >= max_frames):
                break
    except KeyboardInterrupt:
        pass
    finally:
        v.close()
        w.close({"duration_s": round(time.time() - t0, 1), "action_counts": counts.tolist(), "disturbances": n_dist})
    s = Session(w.dir)
    if clf is not None:
        from .states import label_sessions
        label_sessions([s], clf)
    print(f"[kayıt] bitti: {w.n} kare, {int(counts.sum())} swipe" + (f", {n_dist} bozucu" if n_dist else ""))
    return s


# --------------------------------------------------------------------- oynatma
def play(dev, agent: AgentRuntime, clf: StateClassifier | None, taps: dict | None = None,
         episodes: int = 5, show: bool = True, writer: SessionWriter | None = None, dagger: bool = False,
         handover_s: float = 0.5, max_episode_s: float = 1800, csv_path: str | None = None,
         on_transition=None) -> list[dict]:
    """Ajanı oynatır. dagger=True ise insan swipe'ları ajanı geçersiz kılar ve kaydedilir.

    Dönüş: her bölüm için {"steps", "seconds", "actions", "interventions"}.
    """
    from .viewer import Viewer
    v = Viewer("Ajan (q: dur)", enabled=show)
    tracker = StateTracker(4)
    restart = AutoRestarter(dev, taps or {}) if taps is not None else None
    clock = Clock(dev)
    results: list[dict] = []
    cur = None
    last_human = -1e9
    try:
        while len(results) < episodes:
            fr = dev.next_frame()
            now = clock.now(fr)
            raw = clf.predict(fr.image) if clf else PLAYING
            st = tracker.update(raw)
            human = dev.human_actions()
            if writer:
                writer.add_frame(fr.image, fr.mono_ns)
                for t, a in human:
                    writer.add_event(t, a, "human")
            if human:
                last_human = now
            if st == PLAYING:
                if cur is None:
                    cur = {"t0": now, "steps": 0, "actions": 0, "interventions": 0}
                    agent.reset()
                if dagger and human:
                    cur["interventions"] += len(human)
                    agent.step(fr.image, override=human[-1][1])
                    a = NOOP  # insan zaten uyguladı
                elif dagger and now - last_human < handover_s:
                    agent.step(fr.image, override=NOOP)
                    a = NOOP
                else:
                    a, _ = agent.step(fr.image)
                    if a != NOOP:
                        dev.act(a)
                        cur["actions"] += 1
                        if writer:
                            writer.add_event(fr.mono_ns, a, "agent")
                cur["steps"] += 1
                if now - cur["t0"] > max_episode_s:
                    st = -1
            if st != PLAYING and cur is not None:
                cur["seconds"] = round(now - cur["t0"], 2)
                del cur["t0"]
                cur["death_state"] = STATES[st] if st >= 0 else "TIMEOUT"
                results.append(cur)
                print(f"[bölüm {len(results)}] {cur['seconds']} sn, {cur['actions']} eylem, "
                      f"{cur['interventions']} müdahale")
                if csv_path:
                    _append_csv(csv_path, cur)
                if on_transition:
                    on_transition(cur)
                cur = None
            if restart and st != PLAYING:
                restart.step(st if st >= 0 else PLAYING, now)
            k = v.show(fr.image, [f"durum: {STATES[st] if st >= 0 else '-'}",
                                  f"bölüm {len(results) + 1}/{episodes}"])
            if k == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        v.close()
    return results


def _append_csv(path, row: dict):
    p = Path(path)
    new = not p.exists()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["time", "steps", "seconds", "actions", "interventions", "death_state"])
        if new:
            w.writeheader()
        w.writerow({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **row})


def summarize(results: list[dict]) -> dict:
    if not results:
        return {"episodes": 0}
    s = np.array([r["seconds"] for r in results], float)
    return {"episodes": len(results), "mean_s": round(float(s.mean()), 2), "median_s": round(float(np.median(s)), 2),
            "max_s": round(float(s.max()), 2), "min_s": round(float(s.min()), 2),
            "std_s": round(float(s.std()), 2)}


def write_summary(path, results, extra=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"summary": summarize(results), "episodes": results, **(extra or {})},
                                     indent=2, ensure_ascii=False))
