"""
Download hourly solar radiation and wind speed data from Open-Meteo Archive API
for representative locations in Spain, Portugal, and Italy (2019-2024).

These are used as generation proxies:
- shortwave_radiation (W/m²) → solar generation proxy
- windspeed_100m (km/h) → wind generation proxy

Multiple locations per country are averaged to reduce spatial noise.
"""

import requests
import pandas as pd
import time
import os

from config import RAW_WEATHER_DIR
OUTPUT_DIR = str(RAW_WEATHER_DIR)

# Representative locations for each country
# Spain: Madrid (central), Sevilla (south solar), Zaragoza (wind), Galicia (wind)
# Portugal: Lisboa, Porto, Alentejo (solar)
# Italy: Roma, Milano, Puglia (solar/wind), Sicilia
LOCATIONS = {
    "ES": [
        {"name": "Madrid",    "lat": 40.42, "lon": -3.70},
        {"name": "Sevilla",   "lat": 37.39, "lon": -5.99},
        {"name": "Zaragoza",  "lat": 41.65, "lon": -0.88},
        {"name": "Galicia",   "lat": 42.88, "lon": -8.54},
    ],
    "PT": [
        {"name": "Lisboa",    "lat": 38.72, "lon": -9.14},
        {"name": "Porto",     "lat": 41.15, "lon": -8.61},
        {"name": "Alentejo",  "lat": 38.57, "lon": -7.91},
    ],
    "IT": [
        {"name": "Roma",      "lat": 41.90, "lon": 12.50},
        {"name": "Milano",    "lat": 45.47, "lon": 9.19},
        {"name": "Puglia",    "lat": 40.63, "lon": 16.56},
        {"name": "Sicilia",   "lat": 37.50, "lon": 14.00},
    ],
}

START_DATE = "2019-01-01"
END_DATE   = "2024-12-31"

BASE_URL = "https://archive-api.open-meteo.com/v1/archive"

def fetch_location(lat, lon, name, country):
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": "shortwave_radiation,windspeed_100m,temperature_2m",
        "timezone": "UTC",
        "wind_speed_unit": "ms",
    }
    print(f"  Downloading {country} - {name} ({lat}, {lon})...")
    r = requests.get(BASE_URL, params=params, timeout=120)
    r.raise_for_status()
    d = r.json()
    df = pd.DataFrame(d["hourly"])
    df["datetime_utc"] = pd.to_datetime(df["time"])
    df = df.drop(columns=["time"])
    df["country"] = country
    df["location"] = name
    return df

all_dfs = []
for country, locations in LOCATIONS.items():
    print(f"\nCountry: {country}")
    country_dfs = []
    for loc in locations:
        try:
            df = fetch_location(loc["lat"], loc["lon"], loc["name"], country)
            country_dfs.append(df)
            time.sleep(0.5)  # be polite to the API
        except Exception as e:
            print(f"    ERROR: {e}")
    
    if country_dfs:
        # Average across locations to get country-level proxy
        combined = pd.concat(country_dfs)
        country_avg = combined.groupby(["datetime_utc", "country"])[
            ["shortwave_radiation", "windspeed_100m", "temperature_2m"]
        ].mean().reset_index()
        all_dfs.append(country_avg)
        print(f"  {country}: {len(country_avg)} hourly records")

# Combine all countries
final = pd.concat(all_dfs, ignore_index=True)
out_path = os.path.join(OUTPUT_DIR, "weather_proxies_2019_2024.csv")
final.to_csv(out_path, index=False)
print(f"\nSaved to {out_path}")
print(f"Total rows: {len(final)}")
print(final.head(10).to_string())
print("\nDate range:", final["datetime_utc"].min(), "→", final["datetime_utc"].max())
print("Countries:", final["country"].unique())
