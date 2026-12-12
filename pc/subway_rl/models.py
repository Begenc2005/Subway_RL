"""Sinir ağları.

PolicyNet: son STACK kare + son HIST eylem -> eylem logitleri + değer (PPO için)
StateNet : tek kare -> oyun durumu (PLAYING / SAVE_ME / GAME_OVER / MENU / OTHER)

Girdiler ham uint8 olarak alınır, normalizasyon modelin İÇİNDE yapılır;
böylece ONNX'e aktarılan model telefonda doğrudan bayt dizisiyle çalışır.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import HIST, N_ACTIONS, N_STATES, OBS_C, OBS_H, OBS_W, STACK


def conv_bn(cin, cout, k=3, s=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = conv_bn(cin, cout, 3, stride)
        self.c2 = nn.Sequential(nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
        self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return F.relu(self.c2(self.c1(x)) + self.skip(x))


def _prep(frames: torch.Tensor) -> torch.Tensor:
    """[B,K,H,W,3] uint8 -> [B,K*3,H,W] float, ~[-1,1]."""
    b, k, h, w, c = frames.shape
    x = frames.permute(0, 1, 4, 2, 3).reshape(b, k * c, h, w).float()
    return x / 127.5 - 1.0


class PolicyNet(nn.Module):
    def __init__(self, stack: int = STACK, hist: int = HIST, n_actions: int = N_ACTIONS, width: int = 32,
                 use_history: bool = False):
        super().__init__()
        self.stack, self.hist, self.n_actions = stack, hist, n_actions
        # use_history=False (varsayılan): geçmiş eylem girdisi YOK SAYILIR.
        # Neden: taklit öğrenmede "nedensel karışıklık" (de Haan ve ark. 2019) - model ekrana
        # bakmak yerine "az önce eylem yaptıysam yine yap" kısayolunu öğreniyor (simülatörde
        # ölçüldü: geçmiş sıfırlanınca olay-F1 0.89 -> 0.34). Çift swipe'ı cooldown kuralı önler.
        # Girdi ONNX arayüzünde korunur, böylece telefon kodu değişmez.
        self.use_history = use_history
        self.width = width
        w = width
        self.enc = nn.Sequential(
            conv_bn(stack * OBS_C, w, 5, 2),        # 80x48
            ResBlock(w, 2 * w, 2),                  # 40x24
            ResBlock(2 * w, 2 * w, 2),              # 20x12
            ResBlock(2 * w, 4 * w, 2),              # 10x6
        )
        feat = 4 * w * (OBS_H // 16) * (OBS_W // 16)
        self.fc = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(feat, 256), nn.ReLU(inplace=True))
        self.hfc = nn.Sequential(nn.Linear(hist * n_actions, 64), nn.ReLU(inplace=True))
        self.trunk = nn.Sequential(nn.Linear(256 + 64, 256), nn.ReLU(inplace=True))
        self.pi = nn.Linear(256, n_actions)
        self.v = nn.Linear(256, 1)
        # Sınıf ağırlıklı eğitimin olasılıklara getirdiği sapmayı düzelten sabit
        # (BC sonunda -log(w) olarak ayarlanır; böylece çıktılar kalibre olur)
        self.register_buffer("logit_bias", torch.zeros(n_actions))

    def features(self, frames, history):
        z = self.fc(self.enc(_prep(frames)))
        if not self.use_history:
            history = history * 0.0
        return self.trunk(torch.cat([z, self.hfc(history)], 1))

    def forward(self, frames, history):
        h = self.features(frames, history)
        return self.pi(h) + self.logit_bias, self.v(h).squeeze(-1)

    def ppo_forward(self, frames, history):
        """PPO için: değer başlığı gövdeden AYRILMIŞ (detach) özelliklerle çalışır.

        Önceden eğitilmiş (BC) politikada değer kaybının gradyanı paylaşılan gövdeye akarsa
        politika bozulur (ölçüldü: 20 epoch değer ısınmasından sonra ilk iterasyonda bölüm
        süresi 28 -> 4 sn, KL(π||π_BC) 0.17). Gövde yalnızca politika kaybıyla güncellenir.
        """
        h = self.features(frames, history)
        return self.pi(h) + self.logit_bias, self.v(h.detach()).squeeze(-1)


class StateNet(nn.Module):
    def __init__(self, n_states: int = N_STATES):
        super().__init__()
        self.net = nn.Sequential(
            nn.AvgPool2d(2),                        # 80x48
            conv_bn(3, 16, 3, 2),                   # 40x24
            conv_bn(16, 32, 3, 2),                  # 20x12
            conv_bn(32, 64, 3, 2),                  # 10x6
            nn.AdaptiveAvgPool2d((5, 3)), nn.Flatten(),
            nn.Linear(64 * 15, 64), nn.ReLU(inplace=True), nn.Linear(64, n_states))

    def forward(self, frame):
        """frame: [B,H,W,3] uint8"""
        x = frame.permute(0, 3, 1, 2).float() / 127.5 - 1.0
        return self.net(x)


class PolicyExport(nn.Module):
    """ONNX için: olasılık çıktısı da üretir."""

    def __init__(self, net: PolicyNet):
        super().__init__()
        self.net = net

    def forward(self, frames, history):
        logits, v = self.net(frames, history)
        return torch.softmax(logits, -1), v


class StateExport(nn.Module):
    def __init__(self, net: StateNet):
        super().__init__()
        self.net = net

    def forward(self, frame):
        return torch.softmax(self.net(frame), -1)


def load_policy(path, map_location="cpu") -> PolicyNet:
    ck = torch.load(path, map_location=map_location, weights_only=False)
    net = PolicyNet(**ck.get("arch", {}))
    sd = ck["model"]
    if "logit_bias" not in sd:
        sd = {**sd, "logit_bias": torch.zeros(net.n_actions)}
    net.load_state_dict(sd)
    return net


def load_state_net(path, map_location="cpu") -> StateNet:
    ck = torch.load(path, map_location=map_location, weights_only=False)
    net = StateNet()
    net.load_state_dict(ck["model"])
    return net
