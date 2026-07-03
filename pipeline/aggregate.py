"""Aggregate: daily and weekly rollups from the cleaned hourly frame.

Daily  = per country per calendar day: mean/min/total load, hours present,
         plus the daily peak load and the hour it occurred.
Weekly = per country per ISO (year, week): mean/min/max/total load.
"""
from pyspark.sql import DataFrame, functions as F


def daily_rollup(df: DataFrame) -> DataFrame:
    """One row per (country, date): summary stats + daily peak load & peak hour."""
    hourly = (
        df.filter(F.col("load_mw").isNotNull())
        .withColumn("date", F.to_date("timestamp"))
        .withColumn("hour", F.hour("timestamp"))
    )
    return (
        hourly.groupBy("country", "date").agg(
            F.avg("load_mw").alias("mean_load_mw"),
            F.min("load_mw").alias("min_load_mw"),
            F.sum("load_mw").alias("total_load_mwh"),
            F.count(F.lit(1)).alias("n_hours"),
            # max() over struct(load, hour) picks the hour that owns the peak load
            F.max(F.struct("load_mw", "hour")).alias("_peak"),
        )
        .withColumn("peak_load_mw", F.col("_peak.load_mw"))
        .withColumn("peak_hour", F.col("_peak.hour"))
        .drop("_peak")
    )


def weekly_rollup(df: DataFrame) -> DataFrame:
    """One row per (country, year, ISO week): mean/min/max/total load."""
    hourly = df.filter(F.col("load_mw").isNotNull())
    return (
        hourly.groupBy(
            "country",
            F.year("timestamp").alias("year"),
            F.weekofyear("timestamp").alias("week"),
        ).agg(
            F.avg("load_mw").alias("mean_load_mw"),
            F.min("load_mw").alias("min_load_mw"),
            F.max("load_mw").alias("max_load_mw"),
            F.sum("load_mw").alias("total_load_mwh"),
            F.count(F.lit(1)).alias("n_hours"),
        )
    )