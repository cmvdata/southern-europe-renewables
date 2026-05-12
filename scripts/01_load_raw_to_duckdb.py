"""
01_load_raw_to_duckdb.py
========================
Loads raw data into DuckDB:
  - Ember hourly prices (Spain, Portugal, Italy) 2019-2024
  - Energy-Charts hourly generation (Solar, Wind, Gas, Load) 2019-2024
    Source: https://api.energy-charts.info (Fraunhofer ISE, no API key required)

Data format: Parquet (compressed with snappy, ~85% smaller than CSV).
If Parquet files are not present, run scripts/00d_convert_to_parquet.py first,
or run scripts/00_download_data.py to download raw CSVs and then convert.

Output table: hourly_market_panel (hourly, long format, 3 countries)

Architecture: DuckDB local database mirroring a BigQuery structure.
To migrate to BigQuery: replace duckdb.connect() with bigquery.Client().
"""

import duckdb
import pandas as pd
import numpy as np
import os

from config import PROJECT_ROOT, DB_PATH, PARQUET_DIR
BASE_DIR    = str(PROJECT_ROOT)
DB_PATH     = str(DB_PATH)
PARQUET_DIR = str(PARQUET_DIR)

EMBER_PARQUET = {
    "ES": os.path.join(PARQUET_DIR, "ember_countries", "Spain.parquet"),
    "PT": os.path.join(PARQUET_DIR, "ember_countries", "Portugal.parquet"),
    "IT": os.path.join(PARQUET_DIR, "ember_countries", "Italy.parquet"),
}
GEN_PARQUET = os.path.join(PARQUET_DIR, "generation_all_countries.parquet")

# Fallback to CSV if Parquet not available
EMBER_CSV_DIR = os.path.join(BASE_DIR, "data", "local_cache", "ember_hourly")
EMBER_CSV = {
    "ES": os.path.join(EMBER_CSV_DIR, "Spain.csv"),
    "PT": os.path.join(EMBER_CSV_DIR, "Portugal.csv"),
    "IT": os.path.join(EMBER_CSV_DIR, "Italy.csv"),
}
GEN_CSV = os.path.join(BASE_DIR, "data", "raw", "generation_all_countries_2019_2024.csv")

print("=" * 65)
print("  Script 01: Load raw data into DuckDB (real hourly generation)")
print("=" * 65)

def load_ember_file(country_code):
    """Load Ember price file — Parquet preferred, CSV fallback."""
    parquet_path = EMBER_PARQUET[country_code]
    csv_path     = EMBER_CSV[country_code]

    if os.path.exists(parquet_path):
        df = pd.read_parquet(parquet_path)
        fmt = "parquet"
    elif os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        fmt = "csv"
    else:
        raise FileNotFoundError(
            f"No data file found for {country_code}.\n"
            f"  Expected: {parquet_path}\n"
            f"  Run scripts/00d_convert_to_parquet.py to generate Parquet files."
        )

    df.columns = [c.strip() for c in df.columns]
    dt_col  = [c for c in df.columns if "datetime" in c.lower() or "time" in c.lower()][0]
    prc_col = [c for c in df.columns if "price" in c.lower()][0]
    out = pd.DataFrame({
        "timestamp_utc": pd.to_datetime(df[dt_col], utc=True),
        "country":       country_code,
        "price_eur_mwh": pd.to_numeric(df[prc_col], errors="coerce"),
    })
    out = out[out["timestamp_utc"].dt.year.between(2019, 2024)].dropna(subset=["price_eur_mwh"])
    return out, fmt

def load_generation():
    """Load Energy-Charts generation — Parquet preferred, CSV fallback."""
    if os.path.exists(GEN_PARQUET):
        gen = pd.read_parquet(GEN_PARQUET)
        fmt = "parquet"
    elif os.path.exists(GEN_CSV):
        gen = pd.read_csv(GEN_CSV)
        fmt = "csv"
    else:
        raise FileNotFoundError(
            f"No generation data found.\n"
            f"  Expected: {GEN_PARQUET}\n"
            f"  Run scripts/00d_convert_to_parquet.py or scripts/00_download_data.py."
        )
    return gen, fmt

# ── 1. Load Ember hourly prices ───────────────────────────────────────────────
print("\n[1/3] Loading Ember hourly day-ahead prices...")
price_dfs = []
for country_code in ["ES", "PT", "IT"]:
    df, fmt = load_ember_file(country_code)
    price_dfs.append(df)
    print(f"  {country_code} [{fmt}]: {len(df):,} rows | "
          f"{df['timestamp_utc'].min().date()} → {df['timestamp_utc'].max().date()}")

prices = pd.concat(price_dfs, ignore_index=True)
print(f"  Total price rows: {len(prices):,}")

# ── 2. Load Energy-Charts hourly generation ───────────────────────────────────
print("\n[2/3] Loading Energy-Charts hourly generation (real metered)...")
gen, fmt = load_generation()
print(f"  Generation [{fmt}]: {len(gen):,} rows")

gen["timestamp_utc"] = pd.to_datetime(gen["timestamp_utc"], utc=True)
gen["country"] = gen["country"].str.upper()

# Standardise column names
rename = {}
for c in gen.columns:
    cl = c.lower()
    if cl == "solar":
        rename[c] = "solar_mw"
    elif "wind_onshore" in cl:
        rename[c] = "wind_onshore_mw"
    elif "wind_offshore" in cl:
        rename[c] = "wind_offshore_mw"
    elif "fossil_gas" in cl or cl == "fossil gas":
        rename[c] = "gas_mw"
    elif cl == "load":
        rename[c] = "load_mw"
gen.rename(columns=rename, inplace=True)

# Total wind
if "wind_onshore_mw" in gen.columns and "wind_offshore_mw" in gen.columns:
    gen["wind_total_mw"] = gen["wind_onshore_mw"].fillna(0) + gen["wind_offshore_mw"].fillna(0)
elif "wind_onshore_mw" in gen.columns:
    gen["wind_total_mw"] = gen["wind_onshore_mw"].fillna(0)
else:
    gen["wind_total_mw"] = 0.0

keep = ["timestamp_utc", "country"]
for c in ["solar_mw", "wind_total_mw", "wind_onshore_mw", "wind_offshore_mw", "gas_mw", "load_mw"]:
    if c in gen.columns:
        keep.append(c)
gen = gen[keep]
gen = gen[gen["timestamp_utc"].dt.year.between(2019, 2024)]
print(gen.groupby("country")[["solar_mw", "wind_total_mw"]].mean().round(1))

# ── 3. Merge and enrich ───────────────────────────────────────────────────────
print("\n[3/3] Merging and writing to DuckDB...")
panel = pd.merge(prices, gen, on=["timestamp_utc", "country"], how="inner")

# Time features
panel["year"]  = panel["timestamp_utc"].dt.year
panel["month"] = panel["timestamp_utc"].dt.month
panel["hour"]  = panel["timestamp_utc"].dt.hour
panel["dow"]   = panel["timestamp_utc"].dt.dayofweek

# Renewable share of load
if "load_mw" in panel.columns:
    panel["renew_share"] = (
        panel["solar_mw"].fillna(0) + panel["wind_total_mw"].fillna(0)
    ) / panel["load_mw"].replace(0, np.nan)

# Gas price proxy (TTF annual averages, EUR/MWh — public data)
ttf = {2019: 14.0, 2020: 9.5, 2021: 46.0, 2022: 130.0, 2023: 45.0, 2024: 35.0}
mf  = {1:1.15, 2:1.10, 3:1.00, 4:0.95, 5:0.90, 6:0.92,
       7:0.95, 8:1.00, 9:1.05, 10:1.10, 11:1.12, 12:1.18}
panel["gas_price_proxy"] = panel["year"].map(ttf) * panel["month"].map(mf)

print(f"  Panel shape: {panel.shape}")

# ── 4. Write to DuckDB ────────────────────────────────────────────────────────
if os.path.exists(DB_PATH):
    os.remove(DB_PATH)

con = duckdb.connect(DB_PATH)
con.execute("CREATE TABLE hourly_market_panel AS SELECT * FROM panel")
n = con.execute("SELECT COUNT(*) FROM hourly_market_panel").fetchone()[0]
print(f"  ✓ hourly_market_panel: {n:,} rows")

summary = con.execute("""
    SELECT country,
           COUNT(*) AS n_hours,
           ROUND(AVG(price_eur_mwh), 2)  AS avg_price,
           ROUND(AVG(solar_mw), 1)        AS avg_solar_mw,
           ROUND(AVG(wind_total_mw), 1)   AS avg_wind_mw,
           MIN(timestamp_utc)             AS start,
           MAX(timestamp_utc)             AS end
    FROM hourly_market_panel
    GROUP BY country ORDER BY country
""").df()
print("\nPanel summary:")
print(summary.to_string(index=False))
con.close()
print("\n✓ Script 01 complete. DB:", DB_PATH)
