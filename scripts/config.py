"""Portable path configuration for all scripts.

Anchors paths to the project root (parent of this scripts/ directory) so the
project runs from any checkout location. Import via: `from config import ...`.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_WEATHER_DIR = DATA_DIR / "raw_weather"
PARQUET_DIR = DATA_DIR / "parquet"
DB_PATH = DATA_DIR / "market_intelligence.duckdb"
FIG_DIR = PROJECT_ROOT / "figures"
OUT_DIR = PROJECT_ROOT / "output"

for d in [DATA_DIR, RAW_DIR, RAW_WEATHER_DIR, PARQUET_DIR, FIG_DIR, OUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)
