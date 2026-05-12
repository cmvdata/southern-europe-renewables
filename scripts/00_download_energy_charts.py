"""
Download hourly generation data from Energy-Charts API (Fraunhofer ISE)
for Spain (es), Portugal (pt), and Italy (it) — 2019 to 2024.

Energy-Charts API: https://api.energy-charts.info/public_power
- No API key required
- 15-min resolution, aggregated to hourly here
- Production types: Solar, Wind onshore, Fossil gas, Load, etc.
"""

import requests
import pandas as pd
import time
import os
from datetime import datetime, timedelta

from config import RAW_DIR
OUTPUT_DIR = str(RAW_DIR)

COUNTRIES = {
    "es": "Spain",
    "pt": "Portugal",
    "it": "Italy"
}

BASE_URL = "https://api.energy-charts.info/public_power"

TYPES_OF_INTEREST = ["Solar", "Wind onshore", "Wind offshore", "Fossil gas", "Load"]


def fetch_month(country_code: str, year: int, month: int) -> pd.DataFrame:
    """Fetch one month of data from Energy-Charts API."""
    start = f"{year}-{month:02d}-01"
    # Last day of month
    if month == 12:
        end = f"{year}-12-31"
    else:
        next_month = datetime(year, month + 1, 1) - timedelta(days=1)
        end = next_month.strftime("%Y-%m-%d")

    url = f"{BASE_URL}?country={country_code}&start={start}&end={end}"
    
    for attempt in range(3):
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200:
                return resp.json()
            else:
                print(f"  HTTP {resp.status_code} for {country_code} {year}-{month:02d}")
                time.sleep(2)
        except Exception as e:
            print(f"  Error: {e}, attempt {attempt+1}/3")
            time.sleep(5)
    return None


def parse_response(data: dict, country_code: str) -> pd.DataFrame:
    """Parse Energy-Charts response into a DataFrame."""
    if not data or "unix_seconds" not in data:
        return None
    
    timestamps = pd.to_datetime(data["unix_seconds"], unit="s", utc=True)
    
    df = pd.DataFrame({"timestamp_utc": timestamps})
    df["country"] = country_code.upper()
    
    for pt in data.get("production_types", []):
        name = pt.get("name", "")
        values = pt.get("data", [])
        if name in TYPES_OF_INTEREST:
            col = name.lower().replace(" ", "_").replace("-", "_")
            df[col] = values
    
    return df


def main():
    all_dfs = []
    
    for country_code, country_name in COUNTRIES.items():
        print(f"\n=== Downloading {country_name} ({country_code}) ===")
        country_dfs = []
        
        for year in range(2019, 2025):
            for month in range(1, 13):
                print(f"  {year}-{month:02d}...", end=" ", flush=True)
                data = fetch_month(country_code, year, month)
                
                if data:
                    df = parse_response(data, country_code)
                    if df is not None and len(df) > 0:
                        country_dfs.append(df)
                        print(f"OK ({len(df)} rows)")
                    else:
                        print("EMPTY")
                else:
                    print("FAILED")
                
                time.sleep(0.3)  # Be polite to the API
        
        if country_dfs:
            country_df = pd.concat(country_dfs, ignore_index=True)
            
            # Aggregate 15-min to hourly
            country_df["hour"] = country_df["timestamp_utc"].dt.floor("h")
            
            numeric_cols = [c for c in country_df.columns if c not in ["timestamp_utc", "country", "hour"]]
            hourly = country_df.groupby(["hour", "country"])[numeric_cols].mean().reset_index()
            hourly.rename(columns={"hour": "timestamp_utc"}, inplace=True)
            
            # Save
            out_path = os.path.join(OUTPUT_DIR, f"generation_{country_code}_2019_2024.csv")
            hourly.to_csv(out_path, index=False)
            print(f"\n  Saved {len(hourly)} hourly rows to {out_path}")
            
            all_dfs.append(hourly)
    
    # Combine all countries
    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        combined_path = os.path.join(OUTPUT_DIR, "generation_all_countries_2019_2024.csv")
        combined.to_csv(combined_path, index=False)
        print(f"\n=== Combined: {len(combined)} rows saved to {combined_path} ===")
        print(combined.groupby("country")[["solar", "wind_onshore", "fossil_gas", "load"]].describe())


if __name__ == "__main__":
    main()
