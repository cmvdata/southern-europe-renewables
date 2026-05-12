"""
00d_convert_to_parquet.py
Convert all large CSV data files to Parquet format for GitHub storage efficiency.
Parquet uses columnar compression (snappy by default) — typically 5-10x smaller than CSV.
"""
import pandas as pd
import os
import glob

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

conversions = [
    # (input_csv, output_parquet, description)
    (
        os.path.join(DATA_DIR, "local_cache", "ember_hourly", "all_countries.csv"),
        os.path.join(DATA_DIR, "parquet", "ember_hourly_prices.parquet"),
        "Ember hourly prices (all countries)"
    ),
    (
        os.path.join(DATA_DIR, "raw", "generation_all_countries_2019_2024.csv"),
        os.path.join(DATA_DIR, "parquet", "generation_all_countries.parquet"),
        "Energy-Charts hourly generation (ES/PT/IT)"
    ),
    (
        os.path.join(DATA_DIR, "raw", "continental_wind_de_fr_uk.csv"),
        os.path.join(DATA_DIR, "parquet", "continental_wind_de_fr_uk.parquet"),
        "Continental wind generation (DE/FR/UK)"
    ),
    (
        os.path.join(DATA_DIR, "raw_weather", "weather_proxies_2019_2024.csv"),
        os.path.join(DATA_DIR, "parquet", "weather_proxies.parquet"),
        "Weather proxies"
    ),
]

# Also convert individual Ember country CSVs
ember_dir = os.path.join(DATA_DIR, "local_cache", "ember_hourly")
for csv_path in glob.glob(os.path.join(ember_dir, "*.csv")):
    if "all_countries" in csv_path:
        continue  # already handled above
    country = os.path.basename(csv_path).replace(".csv", "")
    parquet_path = os.path.join(DATA_DIR, "parquet", "ember_countries", f"{country}.parquet")
    conversions.append((csv_path, parquet_path, f"Ember hourly prices ({country})"))

os.makedirs(os.path.join(DATA_DIR, "parquet", "ember_countries"), exist_ok=True)
os.makedirs(os.path.join(DATA_DIR, "parquet"), exist_ok=True)

total_csv_mb = 0
total_parquet_mb = 0

print(f"{'File':<50} {'CSV MB':>8} {'Parquet MB':>10} {'Ratio':>7}")
print("-" * 80)

for csv_path, parquet_path, desc in conversions:
    if not os.path.exists(csv_path):
        print(f"  SKIP (not found): {csv_path}")
        continue

    csv_mb = os.path.getsize(csv_path) / 1e6

    try:
        df = pd.read_csv(csv_path, low_memory=False)
        # Optimize dtypes before saving
        for col in df.select_dtypes(include=["float64"]).columns:
            df[col] = df[col].astype("float32")
        df.to_parquet(parquet_path, index=False, compression="snappy")
        parquet_mb = os.path.getsize(parquet_path) / 1e6
        ratio = csv_mb / parquet_mb
        print(f"  {desc:<48} {csv_mb:>8.1f} {parquet_mb:>10.1f} {ratio:>6.1f}x")
        total_csv_mb += csv_mb
        total_parquet_mb += parquet_mb
    except Exception as e:
        print(f"  ERROR converting {csv_path}: {e}")

print("-" * 80)
print(f"  {'TOTAL':<48} {total_csv_mb:>8.1f} {total_parquet_mb:>10.1f} {total_csv_mb/total_parquet_mb:>6.1f}x")
print(f"\nParquet files saved to: {os.path.join(DATA_DIR, 'parquet')}")
print(f"Total savings: {total_csv_mb - total_parquet_mb:.1f} MB ({(1 - total_parquet_mb/total_csv_mb)*100:.0f}% reduction)")
