"""Weather features (Open-Meteo archive, 4 cities).

Leak-free design for next-month prediction:
- target-month features use CLIMATOLOGICAL NORMALS computed on 2010-2022 only
  (known in advance, predates the interaction data);
- daily weather is joined to bookings only on the HISTORY side (booking-day weather
  is past information at the cutoff).

"Bad weather" day: daily min below -15C or precipitation >= 1 mm.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CLIM_YEARS = (2010, 2022)


def load_weather(path: str = "data/weather_daily.csv") -> pd.DataFrame:
    w = pd.read_csv(path, parse_dates=["date"])
    w["bad"] = ((w["temp_min"] < -15) | (w["precip"] >= 1.0)).astype(float)
    w["snowy"] = (w["snow"] > 0).astype(float)
    return w


def climatology(w: pd.DataFrame) -> pd.DataFrame:
    """Monthly normals per city from 2010-2022: mean temp, snow/bad-day shares."""
    hist = w[(w.date.dt.year >= CLIM_YEARS[0]) & (w.date.dt.year <= CLIM_YEARS[1])]
    g = hist.groupby(["city", hist.date.dt.month])
    clim = pd.DataFrame({
        "clim_temp": g["temp"].mean(),
        "clim_snow_share": g["snowy"].mean(),
        "clim_bad_share": g["bad"].mean(),
    })
    clim.index.names = ["city", "month"]
    return clim


def daily_lookup(w: pd.DataFrame) -> pd.DataFrame:
    return w.set_index(["city", w.date.dt.normalize()])[["temp", "bad"]]
