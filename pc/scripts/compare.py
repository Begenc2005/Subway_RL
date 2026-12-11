"""Değerlendirme sonuçlarını karşılaştırır (100 bölümlük eval_*.json dosyaları).

    python scripts/compare.py --base cpu:eval_big_policy_control_ft  ../docs/results/cpu  /content/run/results
Her klasördeki eval_*.json için ortalama ± standart hata, medyan, >60 sn oranı ve
tabana göre tek yönlü Mann-Whitney U p değeri (daha iyi mi?) yazdırır.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def mwu_greater(x, y):
    """Mann-Whitney U, tek yönlü (x > y), normal yaklaşım + bağ düzeltmesi (scipy gerektirmez)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n1, n2 = len(x), len(y)
    allv = np.concatenate([x, y])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    u = ranks[:n1].sum() - n1 * (n1 + 1) / 2
    _, counts = np.unique(allv, return_counts=True)
    n = n1 + n2
    sd = np.sqrt(n1 * n2 / 12 * ((n + 1) - (counts ** 3 - counts).sum() / (n * (n - 1))))
    z = (u - n1 * n2 / 2 - 0.5) / sd
    from math import erf, sqrt
    return 0.5 * (1 - erf(z / sqrt(2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="etiket:klasör veya klasör")
    ap.add_argument("--base", default=None, help="etiket:dosya_adı (uzantısız)")
    a = ap.parse_args()
    runs = {}
    for d in a.dirs:
        tag, path = d.split(":", 1) if ":" in d and not d.startswith("/") else (Path(d).parent.name, d)
        for f in sorted(Path(path).glob("eval_*.json")):
            eps = json.loads(f.read_text())["episodes"]
            if len(eps) >= 50:
                runs[f"{tag}:{f.stem}"] = np.array([e["seconds"] for e in eps])
    base = runs.get(a.base) if a.base else None
    print(f"{'model':48s} {'n':>4s} {'ort':>6s} {'±SH':>5s} {'medyan':>7s} {'>60sn':>6s} {'p':>6s}")
    for k, x in runs.items():
        p = f"{mwu_greater(x, base):.3f}" if base is not None and k != a.base else "-"
        print(f"{k:48s} {len(x):4d} {x.mean():6.1f} {x.std() / np.sqrt(len(x)):5.1f} {np.median(x):7.1f} "
              f"{(x > 60).mean() * 100:5.0f}% {p:>6s}")


if __name__ == "__main__":
    main()
