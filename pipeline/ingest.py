"""Ingest: raw per-country CSVs -> one tidy, cleaned, gap-filled hourly frame.

Output is the single source of truth (timestamp UTC, country, load_mw) that the
feature, aggregate, and forecast stages all consume.
"""
from pyspark.sql import DataFrame, SparkSession, functions as F
from pyspark.sql.types import StructType, StructField, StringType, DoubleType

from conf.config import PLAUSIBLE_LOAD_MIN, PLAUSIBLE_LOAD_MAX

_RAW_SCHEMA = StructType([
    StructField("timestamp", StringType(), True),
    StructField("country", StringType(), True),
    StructField("load_mw", DoubleType(), True),
])


def read_raw(spark: SparkSession, input_dir) -> DataFrame:
    """Read every per-country CSV in input_dir with an explicit schema."""
    return (
        spark.read
        .option("header", True)
        .schema(_RAW_SCHEMA)
        .csv(str(input_dir))
    )


def clean(df: DataFrame) -> DataFrame:
    """Type, dedup, filter, and gap-fill to a contiguous hourly series per country."""
    # parse to real timestamps, floor to the hour so dedup keys line up
    parsed = (
        df.withColumn("timestamp", F.date_trunc("hour", F.to_timestamp("timestamp")))
        .filter(F.col("timestamp").isNotNull() & F.col("country").isNotNull())
    )

    # drop nulls and physically implausible loads
    valid = parsed.filter(
        F.col("load_mw").isNotNull()
        & (F.col("load_mw") >= PLAUSIBLE_LOAD_MIN)
        & (F.col("load_mw") <= PLAUSIBLE_LOAD_MAX)
    )

    # collapse duplicate (country, hour) rows by averaging
    tidy = valid.groupBy("country", "timestamp").agg(
        F.avg("load_mw").alias("load_mw")
    )

    # build a complete hourly grid per country, then left-join so missing hours
    # survive as null load_mw — keeps lag/rolling windows positionally correct
    bounds = tidy.groupBy("country").agg(
        F.min("timestamp").alias("start"),
        F.max("timestamp").alias("end"),
    )
    grid = bounds.select(
        "country",
        F.explode(F.expr("sequence(start, end, interval 1 hour)")).alias("timestamp"),
    )

    return (
        grid.join(tidy, on=["country", "timestamp"], how="left")
            .select("timestamp", "country", "load_mw")
    )


def load_clean(spark: SparkSession, input_dir) -> DataFrame:
    """Convenience: read + clean in one call."""
    return clean(read_raw(spark, input_dir))