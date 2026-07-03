from pyspark.sql import functions as F
from pipeline.ingest import clean

SCHEMA = "timestamp string, country string, load_mw double"


def test_clean_dedup_filter_and_gapfill(spark):
    rows = [
        ("2023-01-01 00:00:00+00:00", "AA", 100.0),
        ("2023-01-01 00:00:00+00:00", "AA", 200.0),  # duplicate hour -> averaged
        ("2023-01-01 01:00:00+00:00", "AA", -5.0),   # implausible -> dropped
        ("2023-01-01 03:00:00+00:00", "AA", 120.0),  # hour 02 missing entirely
    ]
    out = (
        clean(spark.createDataFrame(rows, SCHEMA))
        .withColumn("hr", F.hour("timestamp"))
        .orderBy("timestamp")
        .collect()
    )

    # grid spans 00..03 -> 4 contiguous hourly rows, deduped
    assert [r["hr"] for r in out] == [0, 1, 2, 3]
    loads = [r["load_mw"] for r in out]
    assert loads[0] == 150.0   # duplicate hour averaged: (100 + 200) / 2
    assert loads[1] is None    # implausible -5 dropped -> null gap
    assert loads[2] is None    # missing hour -> null gap
    assert loads[3] == 120.0   # untouched


def test_clean_normalizes_to_utc(spark):
    rows = [("2023-06-01 10:00:00+02:00", "BB", 500.0)]  # 10:00 +02:00 == 08:00 UTC
    out = (
        clean(spark.createDataFrame(rows, SCHEMA))
        .withColumn("hr", F.hour("timestamp"))
        .collect()
    )
    assert len(out) == 1
    assert out[0]["hr"] == 8