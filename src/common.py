"""Shared utilities: data loading, temporal splits, popularity scores, MAP@10.

Protocol
--------
The raw file contains interactions from 2023-03 to 2024-02 (all part_dataset='train').
The original hackathon target month (April 2024) is not present, so we evaluate on
the last available month: features are built strictly from history before the cutoff,
ground truth = PAID interactions of the cutoff month.

User attributes (city / gender / age) are treated as a static "users table" known in
advance (mirrors the hackathon setup where a users table is provided), so cold users
still have a city and demographics.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

DATA_DIR = "data"

# Interaction weights: a canceled/refunded booking still signals interest.
STATUS_WEIGHT = {
    "PAID": 1.0,
    "CANCELED": 0.4,
    "REFUNDED_OR_WILL_BE_REFUNDED": 0.4,
    "CREATED_BUT_NOT_PAID": 0.2,
}

HALF_LIFE_DAYS = 14.0          # popularity time-decay half-life
CANDIDATE_WINDOW_DAYS = 60     # items active within this window form the candidate pool


def load_interactions() -> pd.DataFrame:
    df = pd.read_csv(f"{DATA_DIR}/train_test.csv", parse_dates=["reservation_time"])
    df = df.dropna(subset=["user_id", "item_id"])
    df["weight"] = df["sale_status"].map(STATUS_WEIGHT).astype(float)
    return df


def load_events() -> pd.DataFrame:
    ev = pd.read_csv(f"{DATA_DIR}/events_description.csv")
    ev = ev.drop_duplicates("item_id").set_index("item_id")
    text = (
        ev["film_name"].fillna("") + " " + ev["film_genre"].fillna("") + " "
        + ev["film_type"].fillna("") + " " + ev["film_description"].fillna("")
    )
    ev["text"] = text.map(_clean_html)
    ev["kz_film"] = ev["text"].str.contains("страна производства: казахстан", regex=False).astype(float)
    year_name = ev["film_name"].astype(str).str.extract(r"\((\d{4})\)")[0]
    year_text = ev["text"].str.extract(r"год выпуска:\s*(\d{4})")[0]
    ev["film_year"] = pd.to_numeric(year_name.fillna(year_text), errors="coerce")
    return ev


def _clean_html(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", str(s))
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"&\w+;", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip().lower()


def build_user_table(df: pd.DataFrame) -> pd.DataFrame:
    """Static per-user attributes (registration-style data)."""
    grp = df.sort_values("reservation_time").groupby("user_id")
    users = pd.DataFrame({
        "city": grp["city"].agg(lambda s: s.mode().iat[0]),
        "gender": grp["gender_main"].agg(lambda s: s.dropna().iat[0] if s.notna().any() else np.nan),
        "age": grp["age"].agg(lambda s: s.dropna().iat[0] if s.notna().any() else np.nan),
    })
    return users


def temporal_split(df: pd.DataFrame, cutoff: str):
    """History strictly before cutoff; ground truth = PAID within the cutoff month."""
    cut = pd.Timestamp(cutoff)
    end = cut + pd.offsets.MonthBegin(1)
    hist = df[df.reservation_time < cut].copy()
    gt_rows = df[(df.reservation_time >= cut) & (df.reservation_time < end) & (df.sale_status == "PAID")]
    gt = gt_rows.groupby("user_id")["item_id"].agg(lambda s: list(dict.fromkeys(s))).to_dict()
    return hist, gt


def decayed_popularity(hist: pd.DataFrame, cutoff: str, by_city: bool = False) -> pd.Series:
    """Time-decayed, status-weighted item popularity as of the cutoff."""
    cut = pd.Timestamp(cutoff)
    days = (cut - hist["reservation_time"]).dt.total_seconds() / 86400.0
    score = hist["weight"] * np.power(0.5, days / HALF_LIFE_DAYS)
    tmp = hist.assign(score=score)
    keys = ["city", "item_id"] if by_city else ["item_id"]
    return tmp.groupby(keys)["score"].sum().sort_values(ascending=False)


def candidate_pool(hist: pd.DataFrame, cutoff: str) -> list[str]:
    """Items with any interaction in the last CANDIDATE_WINDOW_DAYS before cutoff."""
    cut = pd.Timestamp(cutoff)
    recent = hist[hist.reservation_time >= cut - pd.Timedelta(days=CANDIDATE_WINDOW_DAYS)]
    return recent["item_id"].unique().tolist()


def month_catalog(df: pd.DataFrame, cutoff: str) -> set[str]:
    """ORACLE: items on sale during the cutoff month (any status). Stands in for the
    next-month session schedule the platform would know in production; used only in
    the explicitly labelled 'value of schedule data' experiment."""
    cut = pd.Timestamp(cutoff)
    end = cut + pd.offsets.MonthBegin(1)
    m = df[(df.reservation_time >= cut) & (df.reservation_time < end)]
    return set(m["item_id"])


# ---------------------------------------------------------------- metrics
def apk(actual: list, predicted: list, k: int = 10) -> float:
    """Average precision at k — exactly the organizers' script."""
    if not actual:
        return 0.0
    predicted = predicted[:k]
    score, num_hits = 0.0, 0.0
    for i, p in enumerate(predicted):
        if p in actual and p not in predicted[:i]:
            num_hits += 1.0
            score += num_hits / (i + 1.0)
    return score / min(len(actual), k)


def mapk(gt: dict, preds: dict, k: int = 10) -> float:
    return float(np.mean([apk(gt[u], preds.get(u, []), k) for u in gt]))


def recall_at_k(gt: dict, preds: dict, k: int = 10) -> float:
    vals = []
    for u, actual in gt.items():
        pred = preds.get(u, [])[:k]
        vals.append(len(set(actual) & set(pred)) / len(actual) if actual else 0.0)
    return float(np.mean(vals))


def hitrate_at_k(gt: dict, preds: dict, k: int = 10) -> float:
    return float(np.mean([len(set(gt[u]) & set(preds.get(u, [])[:k])) > 0 for u in gt]))


def evaluate(gt: dict, preds: dict, hist_users: set, k: int = 10) -> dict:
    warm = {u: v for u, v in gt.items() if u in hist_users}
    cold = {u: v for u, v in gt.items() if u not in hist_users}
    return {
        "MAP@10": round(mapk(gt, preds, k), 4),
        "Recall@10": round(recall_at_k(gt, preds, k), 4),
        "HitRate@10": round(hitrate_at_k(gt, preds, k), 4),
        "MAP@10_warm": round(mapk(warm, preds, k), 4) if warm else float("nan"),
        "MAP@10_cold": round(mapk(cold, preds, k), 4) if cold else float("nan"),
        "n_users": len(gt),
        "n_warm": len(warm),
        "n_cold": len(cold),
    }
