"""Kazakhstan holiday calendar features.

Target-month features are fully known in advance (the calendar is deterministic),
so unlike weather no climatology proxy is needed. Item-side: share of the item's
historical bookings made within +/-2 days of a holiday ("holiday event" profile).
"""
from __future__ import annotations

import pandas as pd

# Official KZ holidays + commercially significant dates (Feb 14) for 2023-2024.
HOLIDAYS = [
    "2023-01-01", "2023-01-02", "2023-01-07", "2023-02-14", "2023-03-08",
    "2023-03-21", "2023-03-22", "2023-03-23", "2023-04-21", "2023-05-01",
    "2023-05-07", "2023-05-09", "2023-06-28", "2023-07-06", "2023-08-30",
    "2023-10-25", "2023-12-16",
    "2024-01-01", "2024-01-02", "2024-01-07", "2024-02-14", "2024-03-08",
    "2024-03-21", "2024-03-22", "2024-03-23", "2024-04-10",
]
# Highest-impact dates for the entertainment domain.
MAJOR = {"01-01", "02-14", "03-08", "03-21"}


def holiday_dates() -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(HOLIDAYS))


def month_features(cutoff: pd.Timestamp) -> dict:
    """Calendar features of the target month (the month starting at cutoff)."""
    hd = holiday_dates()
    end = cutoff + pd.offsets.MonthBegin(1)
    prev = cutoff - pd.offsets.MonthBegin(1)
    in_month = hd[(hd >= cutoff) & (hd < end)]
    in_prev = hd[(hd >= prev) & (hd < cutoff)]
    return {
        "cal_holiday_days": float(len(in_month)),
        "cal_has_major": float(any(d.strftime("%m-%d") in MAJOR for d in in_month)),
        "cal_delta": float(len(in_month) - len(in_prev)),
    }


def item_holiday_share(hist: pd.DataFrame) -> pd.Series:
    """Share of each item's bookings within +/-2 days of any holiday."""
    hd = holiday_dates()
    days = hist["reservation_time"].dt.normalize()
    near = pd.Series(False, index=hist.index)
    for h in hd:
        near |= (days - h).abs() <= pd.Timedelta(days=2)
    return near.groupby(hist["item_id"]).mean()
