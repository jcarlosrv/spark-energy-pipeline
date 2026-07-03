from pyspark.sql import functions as F

from pipeline.forecast import time_split


def test_time_split_holds_out_latest_rows(spark):
    # 2 countries, 5 hourly rows each; hold out the last 2 per country.
    rows = []
    for country in ("DE", "FR"):
        for d in range(5):
            rows.append((f"2024-01-0{d + 1} 00:00:00", country, float(100 + d)))
    df = spark.createDataFrame(
        rows, "timestamp string, country string, load_mw double"
    ).withColumn("timestamp", F.to_timestamp("timestamp"))

    train, test = time_split(df, holdout_hours=2)

    assert train.count() == 6   # 3 per country
    assert test.count() == 4    # 2 per country

    # The held-out rows are the chronologically latest (days 04 & 05).
    assert sorted(r.load_mw for r in test.collect()) == [103.0, 103.0, 104.0, 104.0]