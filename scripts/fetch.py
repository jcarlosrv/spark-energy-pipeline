import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conf.config import COUNTRIES

load_dotenv()

import os

TOKEN = os.environ.get("ENTSOE_API_TOKEN")
if not TOKEN:
    raise SystemExit("ENTSOE_API_TOKEN not set (put it in .env or the environment).")

# Fixed, reproducible window so the committed sample is deterministic.
# Override on the CLI: python -m scripts.fetch 2024-01-01 2024-07-01
START_DATE = sys.argv[1] if len(sys.argv) > 1 else "2024-01-01"
END_DATE = sys.argv[2] if len(sys.argv) > 2 else "2024-07-01"

# ENTSO-E areas that differ from the bare 2-letter key.
ZONE_OVERRIDE = {"DE": "DE_LU"}

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"


def fetch_country(client, code, start, end):
    zone = ZONE_OVERRIDE.get(code, code)
    result = client.query_load(zone, start=start, end=end)

    # entsoe-py may return a Series or a 1-col DataFrame ("Actual Load").
    series = result.iloc[:, 0] if isinstance(result, pd.DataFrame) else result

    hourly = series.resample("1h").mean()
    hourly.index = hourly.index.tz_convert("UTC").tz_localize(None)

    return pd.DataFrame(
        {
            "timestamp": hourly.index,
            "country": code,
            "load_mw": hourly.values.astype("float64"),
        }
    )


def main():
    client = EntsoePandasClient(api_key=TOKEN)
    start = pd.Timestamp(START_DATE, tz="UTC")
    end = pd.Timestamp(END_DATE, tz="UTC")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Fetching Actual Total Load {START_DATE} -> {END_DATE}")

    for code in COUNTRIES:
        try:
            df = fetch_country(client, code, start, end)
        except NoMatchingDataError:
            print(f"  {code}: no data returned, skipping")
            continue

        out = OUT_DIR / f"{code}.csv"
        df.to_csv(out, index=False)
        print(f"  {code}: {len(df):>5} rows -> {out}")


if __name__ == "__main__":
    main()