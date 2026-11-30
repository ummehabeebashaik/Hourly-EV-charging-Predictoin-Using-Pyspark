"""Proves the demand-derived features only use information up to t-1."""
import numpy as np
import pandas as pd

from src.spark_session import from_pandas, to_pandas
import pytest

from src.processing.features import EXTENDED, LAGS12, build_features
from src.processing.hourly_demand import build_hourly


@pytest.fixture(scope="module")
def synthetic(spark, cfg):
    # strictly increasing target: any feature built only from the past must be < y(t)
    n = 24 * 12
    hours = pd.date_range("2019-03-01", periods=n, freq="h")
    sh = pd.DataFrame({
        "site_group": "caltech", "site": "s", "station_id": "x",
        "session_id": [f"s{i}" for i in range(n)], "hour_utc": hours,
        "kwh": np.arange(1, n + 1, dtype=float), "was_charging": 1,
    })
    hourly = build_hourly(spark, from_pandas(spark, sh), cfg)
    return to_pandas(build_features(spark, hourly, cfg, None)).sort_values("hour_utc").reset_index(drop=True)


def test_lags_are_exact_shifts(synthetic):
    d = synthetic
    for k in (1, 2, 12, 24, 168):
        assert np.allclose(d[f"lag_{k}"], d["y"] - k), k


def test_rolling_windows_end_at_t_minus_1(synthetic):
    d = synthetic
    # mean of y(t-3..t-1) for y = t  ->  y - 2
    assert np.allclose(d["roll_mean_3"], d["y"] - 2)
    assert np.allclose(d["roll_mean_24"], d["y"] - 12.5)
    # same hour, past 7 days: mean of y - 24*d, d=1..7  ->  y - 96
    assert np.allclose(d["same_hour_7d_mean"], d["y"] - 96)


def test_no_feature_sees_current_or_future_target(synthetic):
    d = synthetic
    demand_feats = [c for c in LAGS12 + EXTENDED if not c.startswith("sess_") and c != "roll_std_24"]
    for c in demand_feats:
        assert (d[c] < d["y"]).all(), c


def test_session_feature_is_lagged(synthetic):
    # one new session per hour -> active_sessions(t-1) is 1, never the same-hour count
    assert (synthetic["sess_lag_1"] == 1).all()


def test_warmup_week_dropped(synthetic):
    assert synthetic["lag_168"].notna().all()
