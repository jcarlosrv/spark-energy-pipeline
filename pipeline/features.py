"""Feature engineering: turn the tidy hourly load frame into a model-ready
feature table — positional lags, trailing rolling stats, calendar parts, a
within-country z-score, and broadcast-joined country metadata.
"""

from pyspark.sql import DataFrame, functions as F, Window
from pyspark.sql.functions import broadcast

from conf.config import LAG_HOURS, ROLLING_WINDOWS, COUNTRIES


def _country_meta_df(spark):
    """The tiny 6-row country-metadata frame, sized for a broadcast join."""
    rows = [(code, m["name"], m["tz"], m["region"]) for code, m in COUNTRIES.items()]
    return spark.createDataFrame(
        rows, "country string, country_name string, tz string, region string"
    )


def add_lags(df: DataFrame) -> DataFrame:
    """Positional lag features per country, ordered by hour."""
    w = Window.partitionBy("country").orderBy("timestamp")
    for h in LAG_HOURS:
        df = df.withColumn(f"lag_{h}h", F.lag("load_mw", h).over(w))
    return df


def add_rolling(df: DataFrame) -> DataFrame:
    """Trailing mean/std over the previous n hours — current row excluded so a
    feature never peeks at the value it will help predict."""
    for n in ROLLING_WINDOWS:
        w = (
            Window.partitionBy("country")
            .orderBy("timestamp")
            .rowsBetween(-n, -1)          # previous n rows, current excluded
        )
        df = df.withColumn(f"roll_mean_{n}h", F.avg("load_mw").over(w))
        df = df.withColumn(f"roll_std_{n}h", F.stddev("load_mw").over(w))
    return df


def add_calendar(df: DataFrame) -> DataFrame:
    """Calendar parts + a fixed-date holiday flag (New Year / Christmas)."""
    df = (
        df.withColumn("hour", F.hour("timestamp"))
        .withColumn("dow", F.dayofweek("timestamp"))          # 1=Sun .. 7=Sat
        .withColumn("month", F.month("timestamp"))
        .withColumn("is_weekend", F.dayofweek("timestamp").isin(1, 7).cast("int"))
    )
    md = F.date_format("timestamp", "MM-dd")
    return df.withColumn("is_holiday", md.isin("01-01", "12-25").cast("int"))


def add_zscore(df: DataFrame) -> DataFrame:
    """Within-country z-score over the whole history (unbounded grouped window —
    the other window flavour, no ordering/framing)."""
    w = Window.partitionBy("country")
    mean = F.avg("load_mw").over(w)
    std = F.stddev("load_mw").over(w)
    return df.withColumn(
        "load_z",
        F.when(std > 0, (F.col("load_mw") - mean) / std).otherwise(F.lit(0.0)),
    )


def build_features(df: DataFrame) -> DataFrame:
    """Full feature pipeline. Caches the cleaned base (reused across several
    independent window passes) and broadcast-joins the 6-row country metadata."""
    base = df.cache()
    feat = add_lags(base)
    feat = add_rolling(feat)
    feat = add_calendar(feat)
    feat = add_zscore(feat)
    meta = _country_meta_df(df.sparkSession)
    return feat.join(broadcast(meta), on="country", how="left")