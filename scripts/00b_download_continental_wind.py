"""
00b_download_continental_wind.py
=================================
Downloads hourly wind generation (onshore + offshore) for Germany, France, and UK
from the Energy-Charts API for 2019-2024.

These will be used as an Instrumental Variable for wind generation in Spain/Italy/Portugal.
The logic (Opción 3 from IV strategy): atmospheric pressure systems that drive wind turbines
in Central Europe are correlated with those in Iberia at synoptic scale (hours-days),
but the Iberian day-ahead price does not mechanically depend on wind in Hamburg —
interconnection capacity (~2.8 GW France-Spain) is small relative to Iberian demand (~40 GW peak).

This satisfies the exclusion restriction better than installed capacity, which is
confounded with post-2022 macro shocks.
"""

import requests
import pandas as pd
import time
import os

from config import RAW_DIR
OUT_DIR = str(RAW_DIR)

BASE_URL = "https://api.energy-charts.info/public_power"

COUNTRIES = {
    "de": "Germany",
    "fr": "France",
    "uk": "United Kingdom",
}

YEARS = list(range(2019, 2025))

def fetch_wind_year(country_code, year):
    """Fetch hourly wind generation for a country and year."""
    start = f"{year}-01-01"
    end   = f"{year}-12-31"
    params = {
        "country": country_code,
        "start": start,
        "end": end,
    }
    try:
        r = requests.get(BASE_URL, params=params, timeout=60)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        print(f"    ERROR fetching {country_code} {year}: {e}")
        return None

    # Parse response: data has 'unix_seconds' and 'production_types' list
    unix_seconds = data.get("unix_seconds", [])
    production_types = data.get("production_types", [])

    if not unix_seconds:
        print(f"    No data for {country_code} {year}")
        return None

    df = pd.DataFrame({"unix_seconds": unix_seconds})
    df["timestamp_utc"] = pd.to_datetime(df["unix_seconds"], unit="s", utc=True)

    # Extract wind onshore and offshore
    for pt in production_types:
        name = pt.get("name", "").lower()
        vals = pt.get("data", [])
        if "wind" in name and "onshore" in name:
            df["wind_onshore_mw"] = vals
        elif "wind" in name and "offshore" in name:
            df["wind_offshore_mw"] = vals
        elif "wind" in name and "onshore" not in name and "offshore" not in name:
            # Some countries report just "Wind" without onshore/offshore split
            df["wind_total_mw_raw"] = vals

    # Ensure columns exist
    if "wind_onshore_mw" not in df.columns:
        df["wind_onshore_mw"] = 0.0
    if "wind_offshore_mw" not in df.columns:
        df["wind_offshore_mw"] = 0.0
    if "wind_total_mw_raw" not in df.columns:
        df["wind_total_mw_raw"] = 0.0

    df["wind_total_mw"] = (df["wind_onshore_mw"].fillna(0) +
                           df["wind_offshore_mw"].fillna(0) +
                           df["wind_total_mw_raw"].fillna(0))
    df["country"] = country_code.upper()
    df["year"] = year

    return df[["timestamp_utc", "country", "year", "wind_onshore_mw", "wind_offshore_mw", "wind_total_mw"]]


all_frames = []
for cc, cname in COUNTRIES.items():
    print(f"\n  Downloading {cname} ({cc})...")
    country_frames = []
    for yr in YEARS:
        print(f"    {yr}...", end=" ", flush=True)
        df_yr = fetch_wind_year(cc, yr)
        if df_yr is not None:
            country_frames.append(df_yr)
            print(f"OK ({len(df_yr)} rows)")
        else:
            print("SKIP")
        time.sleep(0.5)  # be polite to the API

    if country_frames:
        df_cc = pd.concat(country_frames, ignore_index=True)
        all_frames.append(df_cc)
        print(f"  {cname}: {len(df_cc):,} rows total")

if all_frames:
    continental_wind = pd.concat(all_frames, ignore_index=True)
    out_path = os.path.join(OUT_DIR, "continental_wind_de_fr_uk.csv")
    continental_wind.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path} ({len(continental_wind):,} rows)")
    print(continental_wind.groupby("country")["wind_total_mw"].describe())
else:
    print("ERROR: No data downloaded")
