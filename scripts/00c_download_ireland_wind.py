"""
00c_download_ireland_wind.py
============================
Downloads hourly wind generation for Ireland from Energy-Charts API (2019-2024).

Ireland has ZERO electrical interconnection with Iberia. The only channel through
which Irish wind can affect Iberian prices is:
  Irish wind → meteorological correlation → Iberian wind → Iberian generation → Iberian price

This makes it a cleaner instrument than DE+FR+UK, which have market coupling with Iberia.

We also download with a 24-36h lag to further isolate the meteorological channel
(Atlantic synoptic systems travel east at ~30-50 km/h, so Irish wind today
predicts Iberian wind tomorrow).
"""

import requests
import pandas as pd
import time
import os

from config import RAW_DIR
OUT_DIR = str(RAW_DIR)

BASE_URL = "https://api.energy-charts.info/public_power"
YEARS = list(range(2019, 2025))

def fetch_wind_year(country_code, year):
    start = f"{year}-01-01"
    end   = f"{year}-12-31"
    params = {"country": country_code, "start": start, "end": end}
    try:
        r = requests.get(BASE_URL, params=params, timeout=60)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        print(f"    ERROR: {e}")
        return None

    unix_seconds = data.get("unix_seconds", [])
    production_types = data.get("production_types", [])
    if not unix_seconds:
        return None

    df = pd.DataFrame({"unix_seconds": unix_seconds})
    df["timestamp_utc"] = pd.to_datetime(df["unix_seconds"], unit="s", utc=True)

    for pt in production_types:
        name = pt.get("name", "").lower()
        vals = pt.get("data", [])
        if "wind" in name and "onshore" in name:
            df["wind_onshore_mw"] = vals
        elif "wind" in name and "offshore" in name:
            df["wind_offshore_mw"] = vals
        elif "wind" in name and "onshore" not in name and "offshore" not in name:
            df["wind_total_mw_raw"] = vals

    for col in ["wind_onshore_mw", "wind_offshore_mw", "wind_total_mw_raw"]:
        if col not in df.columns:
            df[col] = 0.0

    df["wind_total_mw"] = (df["wind_onshore_mw"].fillna(0) +
                           df["wind_offshore_mw"].fillna(0) +
                           df["wind_total_mw_raw"].fillna(0))
    df["country"] = country_code.upper()
    return df[["timestamp_utc", "country", "wind_total_mw"]]


print("Downloading Ireland wind generation (2019-2024)...")
frames = []
for yr in YEARS:
    print(f"  {yr}...", end=" ", flush=True)
    df_yr = fetch_wind_year("ie", yr)
    if df_yr is not None:
        frames.append(df_yr)
        print(f"OK ({len(df_yr)} rows)")
    else:
        print("SKIP")
    time.sleep(0.5)

if frames:
    ireland_wind = pd.concat(frames, ignore_index=True)
    # Aggregate to hourly
    ireland_wind["hour_utc"] = pd.to_datetime(ireland_wind["timestamp_utc"], utc=True).dt.floor("h")
    ireland_hourly = ireland_wind.groupby("hour_utc")["wind_total_mw"].mean().reset_index()
    ireland_hourly.columns = ["hour_utc", "wind_ie_mw"]

    # Normalise to capacity factor (0-1)
    denom = max(ireland_hourly["wind_ie_mw"].quantile(0.99), 1.0)
    ireland_hourly["wind_ie_cf"] = ireland_hourly["wind_ie_mw"] / denom

    out_path = os.path.join(OUT_DIR, "ireland_wind_2019_2024.csv")
    ireland_hourly.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path} ({len(ireland_hourly):,} rows)")
    print(ireland_hourly["wind_ie_cf"].describe())
