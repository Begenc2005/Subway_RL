"""Oyun durumu sınıflandırıcısı: veri toplama, eğitim, tahmin.

Neden gerekli?
 * Eğitim verisinden menü/reklam/ölüm ekranlarını ayıklamak
 * Ölümü (bölüm sonunu) algılamak -> RL ödülü ve değerlendirme
 * Otomatik yeniden başlatma (hangi ekranda nereye dokunulacak: taps.json)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .constants import N_STATES, PLAYING, STATES
from .models import StateNet, load_state_net


# ----------------------------------------------------------------- toplama
def collect_live(dev, out_dir: str | Path, taps_path: str | Path, show: bool = True, max_minutes: float = 30):
    """Telefondan canlı kare alır, klavye ile etiketler.

    Tuşlar: 1=PLAYING 2=SAVE_ME 3=GAME_OVER 4=MENU 5=OTHER  0=kaydı durdur  q=çık
    Sol tık: telefona dokunma gönderir (menülerde PC'den gezinebilirsiniz)
    Sağ tık: o noktayı, seçili durum için 'otomatik dokunma' noktası olarak kaydeder
    """
    from .viewer import Viewer
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    taps = load_taps(taps_path)
    v = Viewer("Durum toplama", enabled=show)
    X, Y = [], []
    label = -1
    sel = PLAYING
    t0 = time.time()
    try:
        while time.time() - t0 < max_minutes * 60:
            fr = dev.next_frame()
            if label >= 0:
                X.append(fr.image.copy())
                Y.append(label)
            counts = np.bincount(np.array(Y, int), minlength=N_STATES) if Y else np.zeros(N_STATES, int)
            k = v.show(fr.image, [f"etiket: {STATES[label] if label >= 0 else 'KAPALI'}",
                                  " ".join(f"{s[:4]}:{c}" for s, c in zip(STATES, counts))])
            if k == ord("q"):
                break
            if ord("1") <= k <= ord(str(N_STATES)):
                label = sel = k - ord("1")
            elif k == ord("0"):
                label = -1
            for x, y, b in v.pop_clicks():
                dev.tap(x, y)
                if b == 1:
                    taps.setdefault(STATES[sel], [])
                    taps[STATES[sel]] = [[round(x, 4), round(y, 4)]]
                    save_taps(taps_path, taps)
                    print(f"[taps] {STATES[sel]} -> ({x:.3f}, {y:.3f}) kaydedildi")
    finally:
        v.close()
        if X:
            p = out_dir / time.strftime("states_%Y%m%d_%H%M%S.npz")
            np.savez_compressed(p, X=np.stack(X), y=np.array(Y, np.uint8))
            print(f"{len(X)} kare kaydedildi -> {p}")


def collect_sim(out_dir: str | Path, n: int = 4000, seed: int = 0):
    from .sim import SimDevice
    dev = SimDevice(seed=seed, human="expert", skill=0.9, auto_restart=False)
    X, Y = [], []
    rng = np.random.default_rng(seed)
    for _ in range(n):
        fr = dev.next_frame()
        X.append(fr.image)
        Y.append(dev.sim.state)
        s = dev.sim.state
        if s != PLAYING and rng.random() < 0.15:
            dev.tap(0.5, {1: 0.9, 2: 0.85}.get(s, 0.5))
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p / f"sim_states_{seed}.npz", X=np.stack(X), y=np.array(Y, np.uint8))


def load_taps(path) -> dict:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else {}


def save_taps(path, taps: dict):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(taps, indent=2))


# ----------------------------------------------------------------- eğitim
def _augment(x: torch.Tensor) -> torch.Tensor:
    """x: [B,H,W,3] uint8 -> uint8, parlaklık/kontrast + küçük kaydırma."""
    xf = x.float()
    b = xf.shape[0]
    gain = torch.empty(b, 1, 1, 1).uniform_(0.75, 1.25)
    bias = torch.empty(b, 1, 1, 1).uniform_(-20, 20)
    xf = xf * gain + bias
    dx, dy = np.random.randint(-3, 4), np.random.randint(-4, 5)
    xf = torch.roll(xf, (dy, dx), (1, 2))
    return xf.clamp(0, 255).to(torch.uint8)


def train(data_dir: str | Path, out: str | Path, epochs: int = 15, device: str | None = None, seed: int = 0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    files = sorted(Path(data_dir).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"{data_dir} içinde .npz yok. Önce 'collect-states' çalıştırın.")
    X = np.concatenate([np.load(f)["X"] for f in files])
    y = np.concatenate([np.load(f)["y"] for f in files]).astype(np.int64)
    n = len(X)
    idx = np.random.permutation(n)
    # zaman içinde komşu kareler çok benzer -> bloklar halinde ayır
    blocks = np.arange(n) // 200
    val_blocks = set(np.random.permutation(blocks.max() + 1)[: max(1, (blocks.max() + 1) // 6)])
    val_mask = np.array([b in val_blocks for b in blocks])
    tr, va = np.where(~val_mask)[0], np.where(val_mask)[0]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    net = StateNet().to(device)
    counts = np.bincount(y[tr], minlength=N_STATES).astype(np.float32)
    w = torch.tensor(1.0 / np.sqrt(np.maximum(counts, 1)), dtype=torch.float32)
    w = (w / w.mean()).to(device)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss(weight=w)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    best = -1.0
    for ep in range(epochs):
        net.train()
        perm = np.random.permutation(tr)
        for i in range(0, len(perm), 128):
            bi = perm[i:i + 128]
            xb = _augment(Xt[bi]).to(device)
            loss = lossf(net(xb), yt[bi].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc, per = evaluate(net, X[va], y[va], device)
        print(f"[state] epoch {ep + 1}/{epochs} val_acc={acc:.4f} " +
              " ".join(f"{STATES[k][:4]}={v:.2f}" for k, v in per.items()))
        if acc >= best:
            best = acc
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": net.state_dict(), "classes": STATES, "val_acc": acc}, out)
    print(f"[state] en iyi val_acc={best:.4f} -> {out}")
    return best


@torch.no_grad()
def evaluate(net, X, y, device):
    net.eval()
    pred = []
    for i in range(0, len(X), 256):
        pred.append(net(torch.from_numpy(np.ascontiguousarray(X[i:i + 256])).to(device)).argmax(1).cpu().numpy())
    pred = np.concatenate(pred) if pred else np.zeros(0, int)
    acc = float((pred == y).mean()) if len(y) else 0.0
    per = {k: float((pred[y == k] == k).mean()) for k in range(N_STATES) if (y == k).any()}
    return acc, per


# ----------------------------------------------------------------- tahmin
class StateClassifier:
    def __init__(self, path: str | Path, device: str = "cpu"):
        self.net = load_state_net(path).to(device).eval()
        self.device = device

    @torch.no_grad()
    def probs(self, frame: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(frame)[None]).to(self.device)
        return torch.softmax(self.net(x), -1)[0].cpu().numpy()

    def predict(self, frame: np.ndarray) -> int:
        return int(self.probs(frame).argmax())

    @torch.no_grad()
    def predict_many(self, frames, bs: int = 512) -> np.ndarray:
        out = []
        for i in range(0, len(frames), bs):
            x = torch.from_numpy(np.ascontiguousarray(frames[i:i + bs])).to(self.device)
            out.append(self.net(x).argmax(1).cpu().numpy())
        return np.concatenate(out).astype(np.uint8) if out else np.zeros(0, np.uint8)


def smooth_states(states: np.ndarray, k: int = 3) -> np.ndarray:
    """Tek karelik hatalı geçişleri temizler (k-medyan benzeri çoğunluk oyu)."""
    if len(states) == 0:
        return states
    out = states.copy()
    pad = np.pad(states, (k, k), mode="edge")
    for i in range(len(states)):
        win = pad[i:i + 2 * k + 1]
        out[i] = np.bincount(win, minlength=N_STATES).argmax()
    return out


class StateTracker:
    """Gerçek zamanlı: son n karede tutarlı durum değişimi olursa kabul eder."""

    def __init__(self, n_confirm: int = 4):
        self.n = n_confirm
        self.state = None  # ilk tahmin doğrudan kabul edilir
        self.cand = None
        self.cnt = 0

    def reset(self, state: int = PLAYING):
        self.state = self.cand = state
        self.cnt = 0

    def update(self, s: int) -> int:
        if self.state is None:
            self.state = self.cand = s
            return s
        if s == self.state:
            self.cnt = 0
            return self.state
        if s == self.cand:
            self.cnt += 1
        else:
            self.cand, self.cnt = s, 1
        if self.cnt >= self.n:
            self.state, self.cnt = s, 0
        return self.state


def label_sessions(sessions, clf: StateClassifier, force: bool = False):
    for s in sessions:
        if s.states is not None and not force:
            continue
        st = smooth_states(clf.predict_many(s.frames))
        s.save_states(st)
        frac = float((st == PLAYING).mean()) if len(st) else 0
        print(f"[label] {s.dir.name}: {len(st)} kare, PLAYING oranı {frac:.2f}")
