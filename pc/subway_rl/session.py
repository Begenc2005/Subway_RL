"""Kayıt oturumları (diskte): kareler + zaman damgaları + eylem olayları.

data/sessions/<isim>/
    meta.json      oturum bilgisi
    frames.u8      ham kareler (N x H x W x 3, uint8) - append
    ts.i64         kare zaman damgaları (telefon CLOCK_MONOTONIC ns) - append
    events.jsonl   {"t": ns, "a": eylem, "src": "human"|"agent"}
    states.u8      (isteğe bağlı) durum sınıflandırıcısı tahminleri
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from .constants import FRAME_BYTES, OBS_C, OBS_H, OBS_W


class SessionWriter:
    def __init__(self, root: str | Path, kind: str, meta: dict | None = None, name: str | None = None):
        name = name or time.strftime(f"{kind}_%Y%m%d_%H%M%S")
        self.dir = Path(root) / name
        self.dir.mkdir(parents=True, exist_ok=False)
        self.meta = {"kind": kind, "created": time.time(), "obs_w": OBS_W, "obs_h": OBS_H,
                     **(meta or {})}
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=2))
        self.f_frames = open(self.dir / "frames.u8", "ab")
        self.f_ts = open(self.dir / "ts.i64", "ab")
        self.f_ev = open(self.dir / "events.jsonl", "a")
        self.n = 0
        self.n_events = 0

    def add_frame(self, img: np.ndarray, t_ns: int):
        assert img.shape == (OBS_H, OBS_W, OBS_C), img.shape
        self.f_frames.write(np.ascontiguousarray(img, np.uint8).tobytes())
        self.f_ts.write(np.int64(t_ns).tobytes())
        self.n += 1

    def add_event(self, t_ns: int, action: int, src: str):
        self.f_ev.write(json.dumps({"t": int(t_ns), "a": int(action), "src": src}) + "\n")
        self.n_events += 1

    def flush(self):
        for f in (self.f_frames, self.f_ts, self.f_ev):
            f.flush()

    def close(self, extra_meta: dict | None = None):
        self.flush()
        for f in (self.f_frames, self.f_ts, self.f_ev):
            f.close()
        self.meta.update({"n_frames": self.n, "n_events": self.n_events, **(extra_meta or {})})
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=2))


class Session:
    def __init__(self, path: str | Path):
        self.dir = Path(path)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        ts = np.fromfile(self.dir / "ts.i64", dtype=np.int64)
        nbytes = os.path.getsize(self.dir / "frames.u8")
        n = min(len(ts), nbytes // FRAME_BYTES)
        self.ts = ts[:n]
        self.frames = np.memmap(self.dir / "frames.u8", dtype=np.uint8, mode="r",
                                shape=(n, OBS_H, OBS_W, OBS_C)) if n else np.zeros((0, OBS_H, OBS_W, OBS_C), np.uint8)
        self.events = []
        evp = self.dir / "events.jsonl"
        if evp.exists():
            for line in evp.read_text().splitlines():
                if line.strip():
                    self.events.append(json.loads(line))
        sp = self.dir / "states.u8"
        self.states = np.fromfile(sp, dtype=np.uint8)[:n] if sp.exists() else None

    @property
    def kind(self) -> str:
        return self.meta.get("kind", "demo")

    def __len__(self):
        return len(self.ts)

    def save_states(self, states: np.ndarray):
        states.astype(np.uint8).tofile(self.dir / "states.u8")
        self.states = states.astype(np.uint8)


def list_sessions(root: str | Path, kinds: tuple[str, ...] | None = None) -> list[Session]:
    root = Path(root)
    out = []
    if not root.exists():
        return out
    for d in sorted(root.iterdir()):
        if (d / "meta.json").exists():
            s = Session(d)
            if kinds is None or s.kind in kinds:
                if len(s):
                    out.append(s)
    return out
