"""Sonuçları özetler: tez için tablo (Markdown) ve grafikler (PNG)."""
from __future__ import annotations

import json
from pathlib import Path


def report(ws) -> Path:
    res = Path(ws.results)
    lines = ["# Sonuç raporu", ""]
    evals = sorted(res.glob("eval_*.json")) + sorted(res.glob("dagger_*.json"))
    if evals:
        lines += ["## Bölüm süreleri (saniye)", "", "| dosya | model | bölüm | ort. | medyan | maks |",
                  "|---|---|---|---|---|---|"]
        for f in evals:
            d = json.loads(f.read_text())
            s = d.get("summary", {})
            lines.append(f"| {f.stem} | {Path(str(d.get('model', '-'))).name} | {s.get('episodes', 0)} | "
                         f"{s.get('mean_s', '-')} | {s.get('median_s', '-')} | {s.get('max_s', '-')} |")
        lines.append("")
    bc = res / "bc_log.json"
    ppo = res / "ppo_log.json"
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if bc.exists():
            log = json.loads(bc.read_text())
            fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
            ax[0].plot([r["epoch"] for r in log], [r["train_loss"] for r in log])
            ax[0].set_title("BC eğitim kaybı")
            ax[0].set_xlabel("epoch")
            ax[1].plot([r["epoch"] for r in log], [r["event_f1"] for r in log], label="olay F1")
            ax[1].plot([r["epoch"] for r in log], [r["macro_f1"] for r in log], label="makro F1")
            ax[1].legend()
            ax[1].set_title("BC doğrulama")
            fig.tight_layout()
            fig.savefig(res / "bc_curves.png", dpi=130)
            lines += ["![BC](bc_curves.png)", ""]
        if ppo.exists():
            log = json.loads(ppo.read_text())
            fig, ax = plt.subplots(figsize=(6, 3.5))
            ax.plot([r["iter"] for r in log], [r["mean_len_s"] for r in log], label="ortalama")
            ax.plot([r["iter"] for r in log], [r["max_len_s"] for r in log], label="maks")
            ax.set_xlabel("PPO iterasyonu")
            ax.set_ylabel("bölüm süresi (sn)")
            ax.legend()
            fig.tight_layout()
            fig.savefig(res / "ppo_curve.png", dpi=130)
            lines += ["![PPO](ppo_curve.png)", ""]
    except ImportError:
        lines.append("(grafikler için `pip install matplotlib`)")
    out = res / "REPORT.md"
    out.write_text("\n".join(lines))
    print(f"[rapor] {out}")
    return out
