"""Local SparkSession factory tuned for laptop-scale runs."""
import os
import sys
import platform

from pyspark.sql import SparkSession
from conf.config import WAREHOUSE_DIR

# On Windows, Spark launches its Python workers with a bare `python`, which the
# OS intercepts with the Microsoft Store alias stub ("Python was not found").
# Pin both driver and workers to this venv's exact interpreter to avoid that.
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

if platform.system() == "Windows":
    os.environ.setdefault("HADOOP_HOME", r"C:\hadoop")
    _hadoop_bin = os.path.join(os.environ["HADOOP_HOME"], "bin")
    if _hadoop_bin.lower() not in os.environ.get("PATH", "").lower():
        os.environ["PATH"] = _hadoop_bin + os.pathsep + os.environ.get("PATH", "")


def get_spark(app_name: str = "spark-energy-pipeline") -> SparkSession:
    return (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")   # laptop scale, not a cluster
        .config("spark.sql.session.timeZone", "UTC")    # deterministic tz handling
        .config("spark.sql.warehouse.dir", WAREHOUSE_DIR.as_uri())
        .getOrCreate()
    )