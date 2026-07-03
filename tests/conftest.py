import pytest
from conf.spark import get_spark


@pytest.fixture(scope="session")
def spark():
    spark = get_spark("tests")
    yield spark
    spark.stop()