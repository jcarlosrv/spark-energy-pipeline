from datetime import datetime, timedelta, timezone
from pyspark.sql import functions as F
from pipeline.features import add_lags, add_rolling, add_calendar, build_features

SCHEMA = "timestamp timestamp, country string, load_mw double"


def _series(spark, country, loads, start="2023-03-06 00:00:00"):
    """Contiguous hourly series from `start`, one row per load value."""
    base = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
    rows = [(base + timedelta(hours=i), country, float(v)) for i, v in enumerate(loads)]
    return spark.createDataFrame(rows, SCHEMA)


def _by_hour(df):
    # key rows by Spark-side UTC hour to stay tz-independent across machines
    return {r["h"]: r for r in df.withColumn("h", F.hour("timestamp")).collect()}


def test_add_lags(spark):
    out = _by_hour(add_lags(_series(spark, "AA", [100, 110, 120, 130, 140])))
    assert out[0]["lag_1h"] is None       # nothing before the first hour
    assert out[1]["lag_1h"] == 100.0
    assert out[4]["lag_1h"] == 130.0
    assert out[4]["lag_24h"] is None      # only 5 rows -> 24h back doesn't exist


def test_add_rolling_is_trailing(spark):
    out = _by_hour(add_rolling(_series(spark, "AA", [100, 110, 120, 130, 140])))
    assert out[0]["roll_mean_24h"] is None            # no prior rows
    assert out[4]["roll_mean_24h"] == 115.0           # mean of hrs 0..3, current excluded


def test_add_calendar_flags(spark):
    # 2023-01-01 00:00 UTC is a Sunday AND New Year's Day
    r = add_calendar(_series(spark, "AA", [100, 110], start="2023-01-01 00:00:00")) \
        .orderBy("timestamp").first()
    assert r["hour"] == 0
    assert r["month"] == 1
    assert r["dow"] == 1              # Spark: 1 = Sunday
    assert r["is_weekend"] == 1
    assert r["is_holiday"] == 1       # 01-01


def test_build_features_zscore_and_broadcast_meta(spark):
    # DE loads [100,110,120] -> sample std 10, mean 110 -> z(120) = +1.0
    out = {int(r["load_mw"]): r for r in build_features(_series(spark, "DE", [100, 110, 120])).collect()}
    assert out[110]["load_z"] == 0.0
    assert out[120]["load_z"] == 1.0
    assert out[100]["load_z"] == -1.0
    # broadcast metadata join resolved DE -> Germany / Central
    assert out[120]["country_name"] == "Germany"
    assert out[120]["region"] == "Central"