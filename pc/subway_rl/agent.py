"""Ajan çalışma zamanı: kare yığını + eylem geçmişi (model varsayılan olarak yok sayar) + karar kuralı.

Aynı mantık Android tarafında `AgentRunner.kt` içinde birebir uygulanır.
Karar kuralı:
  1. p = (kalibre) politika olasılıkları, a = NOOP dışındaki en olası eylem
  2. p[a] < min_conf  ->  NOOP
  3. a, son eylemle aynıysa ve cooldown_steps içinde tekrarlanıyorsa -> NOOP
     (aynı swipe'ın iki kez gönderilip iki şerit kaymasını önler)
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .constants import HIST, N_ACTIONS, NOOP, STACK


class TorchBackend:
    def __init__(self, path: str, device: str | None = None):
        import torch
        from .models import load_policy
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = load_policy(path).to(self.device).eval()

    def __call__(self, frames: np.ndarray, hist: np.ndarray) -> np.ndarray:
        t = self.torch
        with t.no_grad():
            logits, _ = self.net(t.from_numpy(frames[None]).to(self.device), t.from_numpy(hist[None]).to(self.device))
            return t.softmax(logits, -1)[0].cpu().numpy()


class OnnxBackend:
    def __init__(self, path: str):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    def __call__(self, frames: np.ndarray, hist: np.ndarray) -> np.ndarray:
        probs, _ = self.sess.run(None, {"frames": frames[None], "history": hist[None]})
        return probs[0]


class FlipTTA:
    """Test zamanı ayna artırması: kare ve aynası için tahminlerin ortalaması (SOL<->SAĞ eşlenir)."""
    PERM = [0, 2, 1, 3, 4, 5]  # aynalı tahminde SOL olasılığı = orijinalde SAĞ

    def __init__(self, backend):
        self.b = backend

    def __call__(self, frames: np.ndarray, hist: np.ndarray) -> np.ndarray:
        p = self.b(frames, hist)
        h = hist.reshape(-1, len(self.PERM))[:, self.PERM].reshape(-1)
        pf = self.b(np.ascontiguousarray(frames[:, :, ::-1]), np.ascontiguousarray(h))
        return 0.5 * (p + pf[self.PERM])


def make_backend(path: str, tta: bool = False):
    b = OnnxBackend(path) if str(path).endswith(".onnx") else TorchBackend(path)
    return FlipTTA(b) if tta else b



class AgentRuntime:
    def __init__(self, backend, min_conf: float = 0.4, cooldown_steps: int = 3):
        self.backend = backend
        self.min_conf = min_conf
        self.cooldown = cooldown_steps
        self.reset()

    def reset(self):
        self.frames: deque[np.ndarray] = deque(maxlen=STACK)
        self.hist = deque([NOOP] * HIST, maxlen=HIST)
        self.last_a, self.since = NOOP, 999

    def hist_vec(self) -> np.ndarray:
        h = np.zeros((HIST, N_ACTIONS), np.float32)
        h[np.arange(HIST), list(self.hist)] = 1.0
        return h.reshape(-1)

    def observe(self, img: np.ndarray):
        if not self.frames:
            for _ in range(STACK):
                self.frames.append(img)
        else:
            self.frames.append(img)

    def decide(self, probs: np.ndarray) -> int:
        a = int(probs[1:].argmax()) + 1
        if probs[a] < self.min_conf:
            a = NOOP
        if a != NOOP and a == self.last_a and self.since < self.cooldown:
            a = NOOP
        return a

    def step(self, img: np.ndarray, override: int | None = None) -> tuple[int, np.ndarray]:
        """Kareyi gözlemle, eylem seç. override verilirse (insan müdahalesi) o uygulanır."""
        self.observe(img)
        probs = self.backend(np.stack(self.frames), self.hist_vec())
        a = self.decide(probs) if override is None else override
        self.record(a)
        return a, probs

    def record(self, a: int):
        self.hist.append(a)
        if a != NOOP:
            self.last_a, self.since = a, 0
        else:
            self.since += 1
