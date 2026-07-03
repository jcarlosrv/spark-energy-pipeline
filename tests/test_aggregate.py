from datetime import datetime, timedelta, timezone
from pipeline.aggregate import daily_rollup, weekly_rollup

SCHEMA = "timestamp timestamp, country string, load_mw double"


def _rows(spark, country, loads, start="2023-01-02 00:00:00"):
    base = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
    rows = [
        (base + timedelta(hours=i), country, (None if v is None else float(v)))
        for i, v in enumerate(loads)
    ]
    return spark.createDataFrame(rows, SCHEMA)


def test_daily_rollup_stats_and_peak(spark):
    df = _rows(spark, "AA", [100, 300, 200, 100, None])  # hour 4 null -> filtered out
    r = daily_rollup(df).first()
    assert r["n_hours"] == 4
    assert r["mean_load_mw"] == 175.0          # (100+300+200+100)/4
    assert r["min_load_mw"] == 100.0
    assert r["total_load_mwh"] == 700.0
    assert r["peak_load_mw"] == 300.0
    assert r["peak_hour"] == 1                  # 300 MW occurred at hour 1


def test_weekly_rollup_groups_by_iso_week(spark):
    df = _rows(spark, "AA", [100, 200, 300])   # 2023-01-02 is Mon of ISO week 1
    r = weekly_rollup(df).first()
    assert r["year"] == 2023
    assert r["week"] == 1
    assert r["n_hours"] == 3
    assert r["total_load_mwh"] == 600.0
    assert r["max_load_mw"] == 300.0