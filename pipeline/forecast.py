"""Forecasting baseline: a Spark MLlib gradient-boosted-tree regressor for
hourly load, scored against a previous-week-same-hour naive baseline on a
strictly chronological, per-country hold-out.
"""

import sys
from pathlib import Path

from pyspark.sql import DataFrame, functions as F, Window
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conf.spark import get_spark

FEATURE_STORE = Path(__file__).resolve().parents[1] / "data" / "output" / "feature_store"

HOLDOUT_HOURS = 14 * 24  # last 14 days per country

TARGET = "load_mw"

# Numeric predictors. Deliberately excludes `load_z` (a function of the current
# target — including it would leak) and the string metadata columns.
NUMERIC_FEATURES = [
    "lag_1h", "lag_24h", "lag_168h",
    "roll_mean_24h", "roll_std_24h", "roll_mean_168h", "roll_std_168h",
    "hour", "dow", "month", "is_weekend", "is_holiday",
]


def time_split(df: DataFrame, holdout_hours: int = HOLDOUT_HOURS):
    """Chronological per-country split: the most recent `holdout_hours` rows of
    each country are the test set, everything earlier is train. No shuffling —
    a forecaster must never see the future during training."""
    w = Window.partitionBy("country").orderBy(F.col("timestamp").desc())
    ranked = df.withColumn("_rn", F.row_number().over(w))
    train = ranked.filter(F.col("_rn") > holdout_hours).drop("_rn")
    test = ranked.filter(F.col("_rn") <= holdout_hours).drop("_rn")
    return train, test


def build_pipeline() -> Pipeline:
    """One-hot the country, assemble numeric + categorical features, fit a GBT.
    `handleInvalid="skip"` drops warm-up rows whose long lags/rollings are still
    null (the first 168 h of each country)."""
    indexer = StringIndexer(inputCol="country", outputCol="country_idx")
    encoder = OneHotEncoder(inputCol="country_idx", outputCol="country_ohe")
    assembler = VectorAssembler(
        inputCols=NUMERIC_FEATURES + ["country_ohe"],
        outputCol="features",
        handleInvalid="skip",
    )
    gbt = GBTRegressor(
        featuresCol="features",
        labelCol=TARGET,
        maxIter=40,
        maxDepth=5,
        seed=42,
    )
    return Pipeline(stages=[indexer, encoder, assembler, gbt])


def _score(df: DataFrame, pred_col: str):
    mae = RegressionEvaluator(labelCol=TARGET, predictionCol=pred_col, metricName="mae")
    rmse = RegressionEvaluator(labelCol=TARGET, predictionCol=pred_col, metricName="rmse")
    return mae.evaluate(df), rmse.evaluate(df)


def main():
    spark = get_spark()
    df = spark.read.parquet(str(FEATURE_STORE))

    train, test = time_split(df)
    train.cache()

    model = build_pipeline().fit(train)
    gbt_pred = model.transform(test)
    gbt_mae, gbt_rmse = _score(gbt_pred, "prediction")

    # Naive: same hour, one week ago.
    naive = test.filter(F.col("lag_168h").isNotNull()).withColumn(
        "naive_pred", F.col("lag_168h")
    )
    naive_mae, naive_rmse = _score(naive, "naive_pred")

    print(f"hold-out hours/country : {HOLDOUT_HOURS}")
    print(f"train rows             : {train.count()}")
    print(f"test rows              : {test.count()}")
    print()
    print(f"{'model':<14}{'MAE (MW)':>12}{'RMSE (MW)':>12}")
    print(f"{'naive (168h)':<14}{naive_mae:>12.1f}{naive_rmse:>12.1f}")
    print(f"{'GBT':<14}{gbt_mae:>12.1f}{gbt_rmse:>12.1f}")
    print()
    print(f"GBT improves MAE over naive by {100 * (naive_mae - gbt_mae) / naive_mae:.1f}%")


if __name__ == "__main__":
    main()