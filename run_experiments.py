"""Full model comparison on six temporal holdout folds (Sep 2023 - Feb 2024).

Usage: .venv/bin/python run_experiments.py
Outputs:
  results/comparison.csv                 - per-fold metrics for every model
  results/ap_per_user.csv                - per-user AP@10 (input for stats.py)
  results/feature_importance*.csv        - LightGBM gain importances (Feb fold)
  results/predictions_feb.csv            - deliverable user_id,item_ids for Feb
"""
from __future__ import annotations

import json
import os
import time

import pandas as pd

from src import common, models, hybrid, weather

EVAL_CUTOFFS = ["2023-09-01", "2023-10-01", "2023-11-01", "2023-12-01",
                "2024-01-01", "2024-02-01"]
TRAIN_START = pd.Timestamp("2023-07-01")

HYBRID_VARIANTS = [
    # (ranker label, RRF label, kwargs, importance file for Feb)
    ("06 Hybrid LGBM", "07 Hybrid RRF", {}, "results/feature_importance.csv"),
    ("08 Hybrid+Weather", "09 Hybrid+Weather RRF", {"weather": True},
     "results/feature_importance_weather.csv"),
    ("10 Hybrid+Context", "11 Hybrid+Context RRF", {"weather": True, "calendar": True},
     "results/feature_importance_context.csv"),
    ("12 Hybrid+Context+Schedule", "13 Hybrid+Context+Schedule RRF",
     {"weather": True, "calendar": True, "schedule": True},
     "results/feature_importance_schedule.csv"),
]


def train_cutoffs_for(eval_cutoff: str) -> list[str]:
    cuts = []
    c = TRAIN_START
    while c < pd.Timestamp(eval_cutoff):
        cuts.append(str(c.date()))
        c += pd.offsets.MonthBegin(1)
    return cuts


def main():
    os.makedirs("results", exist_ok=True)
    df = common.load_interactions()
    events = common.load_events()
    users_table = common.build_user_table(df)
    w = weather.load_weather()
    weather_ctx = {"clim": weather.climatology(w), "daily": weather.daily_lookup(w)}

    all_rows, ap_rows = [], []

    def record(fold, name, preds, gt, hist_users, elapsed):
        m = common.evaluate(gt, preds, hist_users)
        m["time_s"] = elapsed
        print(f"[{fold}] {name:34s} {json.dumps(m)}", flush=True)
        all_rows.append({"fold": fold, "model": name, **m})
        for u in gt:
            ap_rows.append({"fold": fold, "model": name, "user_id": u,
                            "ap": common.apk(gt[u], preds.get(u, []), 10)})

    for eval_cutoff in EVAL_CUTOFFS:
        hist, gt = common.temporal_split(df, eval_cutoff)
        users = list(gt)
        user_city = users_table["city"]
        pool = common.candidate_pool(hist, eval_cutoff)
        hist_users = set(hist.user_id)
        pool_set = set(pool)
        oracle = {u: [i for i in v if i in pool_set][:10] for u, v in gt.items()}
        record(eval_cutoff, "00 Oracle pool ceiling", oracle, gt, hist_users, 0.0)
        print(f"=== fold {eval_cutoff}: users={len(users)} pool={len(pool)}", flush=True)

        base_runs = {
            "01 GlobalPop": lambda: models.global_pop(hist, eval_cutoff, users, user_city, pool),
            "02 CityPop": lambda: models.city_pop(hist, eval_cutoff, users, user_city, pool),
            "03 ItemKNN": lambda: models.item_knn(hist, eval_cutoff, users, user_city, pool),
            "04 ALS": lambda: models.als(hist, eval_cutoff, users, user_city, pool),
            "05 ContentTFIDF": lambda: models.content_tfidf(hist, eval_cutoff, users, user_city, pool, events),
        }
        preds_store = {}
        for name, fn in base_runs.items():
            t0 = time.time()
            preds = fn()
            record(eval_cutoff, name, preds, gt, hist_users, round(time.time() - t0, 1))
            preds_store[name] = preds

        tc = train_cutoffs_for(eval_cutoff)
        for label_r, label_b, kw, imp_file in HYBRID_VARIANTS:
            t0 = time.time()
            preds, preds_rrf, ranker = hybrid.hybrid_lgbm(
                df, eval_cutoff, events, users_table, tc, users,
                weather_ctx=weather_ctx if kw.get("weather") else None,
                use_calendar=kw.get("calendar", False),
                use_schedule=kw.get("schedule", False),
            )
            elapsed = round(time.time() - t0, 1)
            record(eval_cutoff, label_r, preds, gt, hist_users, elapsed)
            record(eval_cutoff, label_b, preds_rrf, gt, hist_users, elapsed)
            preds_store[label_r] = preds
            if eval_cutoff == "2024-02-01":
                imp = pd.DataFrame({"feature": ranker.booster_.feature_name(),
                                    "gain": ranker.booster_.feature_importance("gain")})
                imp.sort_values("gain", ascending=False).to_csv(imp_file, index=False)

        if eval_cutoff == "2024-02-01":
            best = "12 Hybrid+Context+Schedule"
            rows = [{"user_id": u, "item_ids": ",".join(preds_store[best][u]),
                     "ground_truth": ",".join(gt[u])} for u in users]
            pd.DataFrame(rows).to_csv("results/predictions_feb.csv", index=False)

    pd.DataFrame(all_rows).to_csv("results/comparison.csv", index=False)
    pd.DataFrame(ap_rows).to_csv("results/ap_per_user.csv", index=False)
    res = pd.DataFrame(all_rows)
    print("\n=== MAP@10 by fold ===")
    print(res.pivot(index="model", columns="fold", values="MAP@10").to_string())


if __name__ == "__main__":
    main()
