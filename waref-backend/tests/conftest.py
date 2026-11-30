import pytest

from src.config import load_config
from src.spark_session import get_spark


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def spark(cfg):
    return get_spark(cfg, app_name="WAREF-tests")
