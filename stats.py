"""Paired bootstrap statistics over per-user AP@10 scores.

Usage: .venv/bin/python stats.py
Reads results/ap_per_user.csv; writes results/significance.csv.

Observations are (fold, user) pairs pooled across the six folds; resampling is
paired (same index resample for both models), 5000 replicates, 95% percentile CI.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

N_BOOT = 5000
SEED = 42

PAIRS = [
    ("06 Hybrid LGBM", "02 CityPop"),
    ("07 Hybrid RRF", "02 CityPop"),
    ("08 Hybrid+Weather", "06 Hybrid LGBM"),
    ("09 Hybrid+Weather RRF", "07 Hybrid RRF"),
    ("10 Hybrid+Context", "08 Hybrid+Weather"),
    ("12 Hybrid+Context+Schedule", "10 Hybrid+Context"),
    ("12 Hybrid+Context+Schedule", "02 CityPop"),
    ("13 Hybrid+Context+Schedule RRF", "02 CityPop"),
]


def main():
    ap = pd.read_csv("results/ap_per_user.csv")
    wide = ap.pivot_table(index=["fold", "user_id"], columns="model", values="ap")
    rng = np.random.default_rng(SEED)
    n = len(wide)
    idx = rng.integers(0, n, size=(N_BOOT, n))

    print(f"observations (fold,user): {n}\n")
    rows = []
    print("=== MAP@10 pooled across folds, 95% bootstrap CI ===")
    for model in sorted(wide.columns):
        v = wide[model].to_numpy()
        boots = v[idx].mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print(f"{model:34s} {v.mean():.4f}  [{lo:.4f}, {hi:.4f}]")
        rows.append({"kind": "map", "model": model, "baseline": "",
                     "value": round(v.mean(), 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                     "p_value": np.nan})

    print("\n=== Paired differences (model - baseline) ===")
    for a, b in PAIRS:
        if a not in wide.columns or b not in wide.columns:
            continue
        d = (wide[a] - wide[b]).to_numpy()
        boots = d[idx].mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        # two-sided p: share of bootstrap means on the other side of zero, doubled
        p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
        sig = "*" if (lo > 0 or hi < 0) else " "
        print(f"{a:34s} vs {b:20s} d={d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] p={p:.4f}{sig}")
        rows.append({"kind": "diff", "model": a, "baseline": b,
                     "value": round(d.mean(), 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                     "p_value": round(p, 4)})

    pd.DataFrame(rows).to_csv("results/significance.csv", index=False)
    print("\nSaved results/significance.csv")


if __name__ == "__main__":
    main()
