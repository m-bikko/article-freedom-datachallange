"""Run the full model comparison on temporal holdout folds (Jan and Feb 2024).

Usage: .venv/bin/python run_experiments.py
Outputs: results/comparison.csv, results/feature_importance.csv, results/predictions_feb.csv
"""
from __future__ import annotations

import json
import os
import time

import pandas as pd

from src import common, models, hybrid, weather

FOLDS = {
    "2024-01-01": ["2023-07-01", "2023-08-01", "2023-09-01", "2023-10-01", "2023-11-01", "2023-12-01"],
    "2024-02-01": ["2023-07-01", "2023-08-01", "2023-09-01", "2023-10-01", "2023-11-01", "2023-12-01", "2024-01-01"],
}

def main():
    os.makedirs("results", exist_ok=True)
    df = common.load_interactions()
    events = common.load_events()
    users_table = common.build_user_table(df)
    w = weather.load_weather()
    weather_ctx = {"clim": weather.climatology(w), "daily": weather.daily_lookup(w)}

    all_rows = []
    for eval_cutoff, train_cutoffs in FOLDS.items():
        hist, gt = common.temporal_split(df, eval_cutoff)
        users = list(gt)
        user_city = users_table["city"]
        pool = common.candidate_pool(hist, eval_cutoff)
        hist_users = set(hist.user_id)

        # oracle ceiling of the candidate pool
        pool_set = set(pool)
        oracle = {u: [i for i in v if i in pool_set][:10] for u, v in gt.items()}
        ceiling = common.evaluate(gt, oracle, hist_users)
        print(f"\n=== fold {eval_cutoff} | users={len(users)} pool={len(pool)} "
              f"| oracle MAP@10={ceiling['MAP@10']} Recall@10={ceiling['Recall@10']}")
        all_rows.append({"fold": eval_cutoff, "model": "0. Oracle (candidate ceiling)", **ceiling})

        runs = {
            "1. GlobalPop (decayed)": lambda: models.global_pop(hist, eval_cutoff, users, user_city, pool),
            "2. CityPop (decayed)": lambda: models.city_pop(hist, eval_cutoff, users, user_city, pool),
            "3. ItemKNN CF": lambda: models.item_knn(hist, eval_cutoff, users, user_city, pool),
            "4. ALS (implicit)": lambda: models.als(hist, eval_cutoff, users, user_city, pool),
            "5. Content TF-IDF (RU/KZ)": lambda: models.content_tfidf(hist, eval_cutoff, users, user_city, pool, events),
        }
        preds_store = {}
        for name, fn in runs.items():
            t0 = time.time()
            preds = fn()
            m = common.evaluate(gt, preds, hist_users)
            m["time_s"] = round(time.time() - t0, 1)
            print(f"{name:32s} {json.dumps(m)}")
            all_rows.append({"fold": eval_cutoff, "model": name, **m})
            preds_store[name] = preds

        for label6, label7, wx, imp_file in [
            ("6. Hybrid LGBM (2-stage)", "7. Hybrid + PopPrior (RRF)", None, "results/feature_importance.csv"),
            ("8. Hybrid + Weather", "9. Hybrid + Weather (RRF)", weather_ctx, "results/feature_importance_weather.csv"),
        ]:
            t0 = time.time()
            preds, preds_rrf, ranker = hybrid.hybrid_lgbm(
                df, eval_cutoff, events, users_table, train_cutoffs, users, weather_ctx=wx)
            elapsed = round(time.time() - t0, 1)
            for name, p in [(label6, preds), (label7, preds_rrf)]:
                m = common.evaluate(gt, p, hist_users)
                m["time_s"] = elapsed
                print(f"{name:32s} {json.dumps(m)}")
                all_rows.append({"fold": eval_cutoff, "model": name, **m})
                preds_store[name] = p
            if eval_cutoff == "2024-02-01":
                imp = pd.DataFrame({"feature": ranker.booster_.feature_name(),
                                    "gain": ranker.booster_.feature_importance("gain")})
                imp.sort_values("gain", ascending=False).to_csv(imp_file, index=False)

        if eval_cutoff == "2024-02-01":
            best = "6. Hybrid LGBM (2-stage)"  # deliverable predictions
            rows = [{"user_id": u, "item_ids": ",".join(preds_store[best][u]),
                     "ground_truth": ",".join(gt[u])} for u in users]
            pd.DataFrame(rows).to_csv("results/predictions_feb.csv", index=False)

    res = pd.DataFrame(all_rows)
    res.to_csv("results/comparison.csv", index=False)
    print("\nSaved results/comparison.csv")
    print(res[res.fold == "2024-02-01"][["model", "MAP@10", "Recall@10", "HitRate@10", "MAP@10_warm", "MAP@10_cold"]].to_string(index=False))


if __name__ == "__main__":
    main()
