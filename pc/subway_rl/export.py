"""Modelleri ONNX'e aktarma, doğrulama ve telefona yükleme."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .constants import (ACTIONS, CONTROL_HZ, HIST, N_ACTIONS, OBS_C, OBS_H, OBS_W, STACK, STATES)
from .models import PolicyExport, StateExport, load_policy, load_state_net


def export_policy(ckpt: str, out: str) -> None:
    net = load_policy(ckpt).eval()
    m = PolicyExport(net).eval()
    fr = torch.randint(0, 255, (1, STACK, OBS_H, OBS_W, OBS_C), dtype=torch.uint8)
    hi = torch.zeros(1, HIST * N_ACTIONS)
    torch.onnx.export(m, (fr, hi), out, input_names=["frames", "history"], output_names=["probs", "value"],
                      opset_version=17, dynamo=False)
    _verify(out, lambda f, h: m(torch.from_numpy(f), torch.from_numpy(h))[0].detach().numpy(),
            {"frames": fr.numpy(), "history": hi.numpy()})


def export_state(ckpt: str, out: str) -> None:
    net = load_state_net(ckpt).eval()
    m = StateExport(net).eval()
    fr = torch.randint(0, 255, (1, OBS_H, OBS_W, OBS_C), dtype=torch.uint8)
    torch.onnx.export(m, (fr,), out, input_names=["frame"], output_names=["probs"], opset_version=17, dynamo=False)
    _verify(out, lambda f: m(torch.from_numpy(f)).detach().numpy(), {"frame": fr.numpy()})


def _verify(path, torch_fn, inputs):
    import onnxruntime as ort
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    a = s.run(None, inputs)[0]
    b = torch_fn(*inputs.values())
    err = float(np.abs(a - b).max())
    if err > 1e-3:
        raise RuntimeError(f"ONNX doğrulaması başarısız: maks fark {err}")
    print(f"[export] {path} doğrulandı (maks fark {err:.2e})")


def export_all(policy_ckpt: str, state_ckpt: str, taps: dict, out_dir: str, min_conf: float | None = None,
               cooldown_steps: int = 3, swipe: dict | None = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    export_policy(policy_ckpt, str(out / "policy.onnx"))
    export_state(state_ckpt, str(out / "state.onnx"))
    ck = torch.load(policy_ckpt, map_location="cpu", weights_only=False)
    if min_conf is None:
        min_conf = float(ck.get("metrics", {}).get("min_conf", 0.35))
    meta = {
        "obs_w": OBS_W, "obs_h": OBS_H, "stack": STACK, "hist": HIST, "n_actions": N_ACTIONS,
        "actions": ACTIONS, "states": STATES, "control_hz": CONTROL_HZ,
        "min_conf": min_conf, "cooldown_steps": cooldown_steps,
        "state_confirm": 4, "tap_interval_ms": 1200, "tap_first_delay_ms": 800,
        "taps": taps,
        "swipe": swipe or {},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[export] {out}/ (policy.onnx, state.onnx, meta.json) hazır. min_conf={min_conf}")
    return out


def deploy(dev, export_dir: str) -> None:
    d = Path(export_dir)
    for name in ("policy.onnx", "state.onnx", "meta.json"):
        data = (d / name).read_bytes()
        dev.upload(name, data)
        print(f"[deploy] {name} ({len(data) / 1e6:.2f} MB) telefona yüklendi")
