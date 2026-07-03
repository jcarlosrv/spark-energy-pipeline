"""Central config: paths, canonical schema, country list, feature params."""
from pathlib import Path
from pyspark.sql.types import StructType, StructField, StringType, TimestampType, DoubleType

# --- paths ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SAMPLE_DIR = DATA_DIR / "sample"
OUTPUT_DIR = DATA_DIR / "output"
FEATURE_STORE_DIR = OUTPUT_DIR / "feature_store"
ROLLUP_DIR = OUTPUT_DIR / "rollups"
WAREHOUSE_DIR = PROJECT_ROOT / "spark-warehouse"

# --- canonical load schema (one source of truth for every stage) ---
LOAD_SCHEMA = StructType([
    StructField("timestamp", TimestampType(), nullable=False),
    StructField("country", StringType(), nullable=False),
    StructField("load_mw", DoubleType(), nullable=True),
])

# --- countries pulled from ENTSO-E (code -> metadata for broadcast join) ---
COUNTRIES = {
    "DE": {"name": "Germany",     "tz": "Europe/Berlin",  "region": "Central"},
    "FR": {"name": "France",      "tz": "Europe/Paris",   "region": "West"},
    "ES": {"name": "Spain",       "tz": "Europe/Madrid",  "region": "Iberia"},
    "IT": {"name": "Italy",       "tz": "Europe/Rome",    "region": "South"},
    "PL": {"name": "Poland",      "tz": "Europe/Warsaw",  "region": "Central"},
    "NL": {"name": "Netherlands", "tz": "Europe/Amsterdam","region": "West"},
}

# --- feature-engineering params ---
LAG_HOURS = [1, 24, 168]          # 1h, 1 day, 1 week
ROLLING_WINDOWS = [24, 168]       # trailing-hour means/stds
PLAUSIBLE_LOAD_MIN = 0.0          # MW; drop non-physical values
PLAUSIBLE_LOAD_MAX = 120_000.0    # MW; comfortably above any single-country peak