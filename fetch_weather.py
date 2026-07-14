"""Download daily weather for the four dataset cities from the Open-Meteo archive.

2010-2022 is used for leak-free monthly climatology (normals known in advance);
2023-2024 daily values are joined to booking timestamps (history-side features only).
Cached to data/weather_daily.csv — rerun only if the file is missing.
"""
import time

import pandas as pd
import requests

CITIES = {
    "Алматы": (43.2389, 76.8897),
    "Астана": (51.1694, 71.4491),
    "Шымкент": (42.3417, 69.5901),
    "Павлодар": (52.2871, 76.9674),
}

frames = []
for city, (lat, lon) in CITIES.items():
    r = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude": lat, "longitude": lon,
            "start_date": "2010-01-01", "end_date": "2024-02-29",
            "daily": "temperature_2m_mean,temperature_2m_min,precipitation_sum,snowfall_sum,windspeed_10m_max",
            "timezone": "Asia/Almaty",
        },
        timeout=60,
    )
    r.raise_for_status()
    d = r.json()["daily"]
    f = pd.DataFrame(d)
    f["city"] = city
    frames.append(f)
    print(city, len(f), "days")
    time.sleep(1)

out = pd.concat(frames)
out = out.rename(columns={
    "time": "date", "temperature_2m_mean": "temp", "temperature_2m_min": "temp_min",
    "precipitation_sum": "precip", "snowfall_sum": "snow", "windspeed_10m_max": "wind",
})
out.to_csv("data/weather_daily.csv", index=False)
print("saved", out.shape)
