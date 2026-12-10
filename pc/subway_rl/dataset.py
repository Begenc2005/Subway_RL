"""Kayıtlı oturumlardan davranış klonlama (BC) veri kümesi oluşturma.

Etiketleme kuralları (docs/ARCHITECTURE.md'de ayrıntılı):
 * İnsan swipe'ı t anında olduysa, etiket ts <= t - label_shift olan SON kareye konur.
   label_shift ~ ajanın kendi gecikmesi (yakalama + çıkarım + jest), böylece
   ajanın swipe'ı insanınkiyle aynı anda oyuna ulaşır.
 * Sadece PLAYING karelerinden örnek alınır; ölümden hemen önceki kareler
   (death_trim_s) atılır, çünkü o anlardaki kararlar muhtemelen hatalıdır.
 * DAgger oturumlarında: insan müdahalesinden önceki veto_s içindeki ajan
   eylemleri yanlış kabul edilip atılır; müdahale edilmeyen ajan eylemleri kabul edilir.
 * Geçmiş eylem girdisi (history) gerçekte UYGULANAN eylemlerden üretilir.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import CONTROL_HZ, HIST, N_ACTIONS, NOOP, PLAYING, STACK
from .session import Session


@dataclass
class LabelCfg:
    label_shift_ms: float = 80.0
    death_trim_s: float = 0.5
    veto_s: float = 0.6
    use_agent_events: bool = True
    # DAgger oturumlarında hangi kareler örnek olur:
    #  "all"     : bölümün tüm kareleri (müdahale edilmeyen ajan eylemleri doğru sayılır)
    #  "windows" : sadece insan müdahalelerinin çevresi [t - before, t + after] (HG-DAgger, Kelly 2019).
    #              Ajanın kendi davranışı etiket olarak geri beslenmez.
    dagger_mode: str = "windows"
    window_before_s: float = 1.0
    window_after_s: float = 0.3


def _assign(ts: np.ndarray, times: list[int], acts: list[int], shift_ns: int) -> np.ndarray:
    lab = np.full(len(ts), NOOP, np.int64)
    for t, a in sorted(zip(times, acts)):
        j = int(np.searchsorted(ts, t - shift_ns, side="right")) - 1
        if j < 0:
            continue
        for jj in (j, j + 1, j + 2):  # çakışma olursa sonraki kareye kaydır
            if jj < len(lab) and lab[jj] == NOOP:
                lab[jj] = a
                break
    return lab


def segments(states: np.ndarray) -> list[tuple[int, int, bool]]:
    """PLAYING bölümleri: (başlangıç, bitiş_hariç, ölümle_bitti_mi)."""
    out = []
    n = len(states)
    i = 0
    while i < n:
        if states[i] != PLAYING:
            i += 1
            continue
        j = i
        while j < n and states[j] == PLAYING:
            j += 1
        out.append((i, j, j < n))
        i = j
    return out


class SessionLabels:
    def __init__(self, s: Session, cfg: LabelCfg):
        self.s = s
        ts = s.ts
        # oturum kendi kaydırmasını belirtebilir (ör. simülatör: 0)
        shift = int(s.meta.get("label_shift_ms", cfg.label_shift_ms) * 1e6)
        human = [(e["t"], e["a"]) for e in s.events if e["src"] == "human"]
        agent = [(e["t"], e["a"]) for e in s.events if e["src"] == "agent" and e["a"] != NOOP]
        if s.kind == "dagger":
            veto = int(cfg.veto_s * 1e9)
            ht = np.array(sorted(t for t, _ in human), np.int64)

            def vetoed(t):
                k = np.searchsorted(ht, t, side="left")
                return k < len(ht) and ht[k] - t <= veto
            agent_ok = [(t, a) for t, a in agent if not vetoed(t)] if cfg.use_agent_events else []
        elif s.kind == "demo":
            agent_ok = []
        else:  # saf ajan oturumu: BC etiketi olarak kullanılmaz
            agent_ok, human = [], []
        # insan olayı: gerçek swipe zamanı -> kaydırılır
        # ajan olayı: zaten karar verilen karenin zamanı -> kaydırılmaz
        lab_ev = [(t - shift, a) for t, a in human] + agent_ok
        self.labels = _assign(ts, [t for t, _ in lab_ev], [a for _, a in lab_ev], 0)
        all_ev = [(e["t"], e["a"]) for e in s.events if e["a"] != NOOP]
        self.executed = _assign(ts, [t for t, _ in all_ev], [a for _, a in all_ev], 0)
        states = s.states if s.states is not None else np.full(len(ts), PLAYING, np.uint8)
        self.segs = segments(states)
        trim = int(cfg.death_trim_s * CONTROL_HZ)
        idx, seg_start = [], []
        for a, b, died in self.segs:
            end = b - trim if died else b
            for j in range(a, max(a, end)):
                idx.append(j)
                seg_start.append(a)
        self.idx = np.array(idx, np.int64)
        self.seg_start = np.array(seg_start, np.int64)
        if s.kind == "dagger" and cfg.dagger_mode == "windows":
            ht = np.array(sorted(t - shift for t, _ in human), np.int64)
            if len(ht) == 0:
                keep = np.zeros(len(self.idx), bool)
            else:
                tj = ts[self.idx]
                k = np.searchsorted(ht, tj)
                nxt = ht[np.minimum(k, len(ht) - 1)]      # sonraki müdahale
                prv = ht[np.maximum(k - 1, 0)]            # önceki müdahale
                keep = ((nxt >= tj) & (nxt - tj <= int(cfg.window_before_s * 1e9))) | \
                       ((prv <= tj) & (tj - prv <= int(cfg.window_after_s * 1e9)))
            self.idx, self.seg_start = self.idx[keep], self.seg_start[keep]


class BCDataset(Dataset):
    def __init__(self, sessions: list[Session], cfg: LabelCfg | None = None, subset=None):
        self.cfg = cfg or LabelCfg()
        self.sl = [SessionLabels(s, self.cfg) for s in sessions]
        items = []
        for si, L in enumerate(self.sl):
            for j, a in zip(L.idx, L.seg_start):
                items.append((si, j, a))
        self.items = np.array(items, np.int64).reshape(-1, 3)
        if subset is not None:
            self.items = self.items[subset]

    def __len__(self):
        return len(self.items)

    def label_of(self, k) -> int:
        si, j, _ = self.items[k]
        return int(self.sl[si].labels[j])

    def labels(self) -> np.ndarray:
        return np.array([self.sl[si].labels[j] for si, j, _ in self.items], np.int64)

    def __getitem__(self, k):
        si, j, a = self.items[k]
        L = self.sl[si]
        fi = np.clip(np.arange(j - STACK + 1, j + 1), a, None)
        frames = np.asarray(L.s.frames[fi])
        hist = np.zeros((HIST, N_ACTIONS), np.float32)
        for h in range(HIST):
            jj = j - HIST + h
            if jj >= a:
                hist[h, L.executed[jj]] = 1.0
            else:
                hist[h, NOOP] = 1.0
        return torch.from_numpy(frames), torch.from_numpy(hist.reshape(-1)), int(L.labels[j])

    def stats(self) -> dict:
        y = self.labels()
        return {"n": int(len(y)), "counts": np.bincount(y, minlength=N_ACTIONS).tolist()}


def split(sessions: list[Session], cfg: LabelCfg, val_frac: float = 0.15, seed: int = 0):
    """Oturumların her birinin SON %val_frac'ı doğrulama (zamansal ayrım, sızıntı yok)."""
    full = BCDataset(sessions, cfg)
    tr, va = [], []
    for si in range(len(sessions)):
        ks = np.where(full.items[:, 0] == si)[0]
        cut = int(len(ks) * (1 - val_frac))
        tr.extend(ks[:cut])
        va.extend(ks[cut:])
    return full, np.array(tr, np.int64), np.array(va, np.int64)
