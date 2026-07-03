"""End-to-end run: ingest -> features -> aggregate, persisted to Parquet.

Reads per-country CSVs from data/sample by default (pass another dir on the CLI,
e.g. data/dev). Writes the feature store partitioned by country+year and the
daily/weekly rollups alongside, under data/output.
"""
import sys

from pyspark.sql import functions as F

from conf.spark import get_spark
from conf.config import SAMPLE_DIR, FEATURE_STORE_DIR, ROLLUP_DIR
from pipeline.ingest import load_clean
from pipeline.features import build_features
from pipeline.aggregate import daily_rollup, weekly_rollup


def run(spark, input_dir) -> None:
    clean = load_clean(spark, input_dir)

    features = build_features(clean).withColumn("year", F.year("timestamp"))
    (features.write.mode("overwrite")
        .partitionBy("country", "year")
        .parquet(str(FEATURE_STORE_DIR)))

    daily = daily_rollup(clean)
    (daily.write.mode("overwrite")
        .partitionBy("country")
        .parquet(str(ROLLUP_DIR / "daily")))

    weekly = weekly_rollup(clean)
    (weekly.write.mode("overwrite")
        .partitionBy("country")
        .parquet(str(ROLLUP_DIR / "weekly")))

    print(f"feature rows : {features.count()}")
    print(f"daily rows   : {daily.count()}")
    print(f"weekly rows  : {weekly.count()}")


def main() -> None:
    input_dir = sys.argv[1] if len(sys.argv) > 1 else str(SAMPLE_DIR)
    spark = get_spark("energy-pipeline")
    try:
        run(spark, input_dir)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()