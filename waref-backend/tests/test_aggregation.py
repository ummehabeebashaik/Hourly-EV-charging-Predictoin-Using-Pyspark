"""Hourly aggregation: missing hours become 0 kWh, energy sums are preserved."""
import numpy as np
import pandas as pd

from src.spark_session import from_pandas, to_pandas

from src.ingest.acn_timeseries import session_hour_energy
from src.models.evaluate import regression_metrics
from src.models.train import chrono_split
from src.processing.hourly_demand import build_hourly


def test_gap_hours_filled_with_zero(spark, cfg):
    sh = pd.DataFrame({
        "site_group": ["jpl", "jpl", "jpl"], "site": "a", "station_id": "x",
        "session_id": ["a", "a", "b"],
        "hour_utc": pd.to_datetime(["2019-01-01 08:00", "2019-01-01 09:00", "2019-01-01 13:00"]),
        "kwh": [2.0, 3.0, 4.0], "was_charging": 1,
    })
    out = to_pandas(build_hourly(spark, from_pandas(spark, sh), cfg)).sort_values("hour_utc")
    assert len(out) == 6  # 08..13 inclusive
    assert out["kwh"].tolist() == [2.0, 3.0, 0.0, 0.0, 0.0, 4.0]
    assert out["kwh"].sum() == 9.0


def test_cumulative_energy_to_hourly(spark):
    # two readings per hour, cumulative counter; hourly kWh = increase of the max per hour
    raw = pd.DataFrame({
        "site_group": "caltech", "site": "s", "station_id": "x", "session_id": "s1",
        "ts": pd.to_datetime(["2019-01-01 08:10", "2019-01-01 08:50", "2019-01-01 09:20", "2019-01-01 09:40"]),
        "energy_kwh": [0.5, 2.0, 3.5, 6.0], "current_a": 10.0,
    })
    out = to_pandas(session_hour_energy(from_pandas(spark, raw))).sort_values("hour_utc")
    assert np.allclose(out["kwh"], [2.0, 4.0])


def test_chrono_split_preserves_order():
    df = pd.DataFrame({"hour_utc": pd.date_range("2019-01-01", periods=100, freq="h"), "y": range(100)})
    tr, va, te = chrono_split(df.sample(frac=1, random_state=0), {"train": 0.7, "val": 0.15, "test": 0.15})
    assert tr.hour_utc.max() < va.hour_utc.min() and va.hour_utc.max() < te.hour_utc.min()
    assert (len(tr), len(va), len(te)) == (70, 15, 15)


def test_metrics():
    m = regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
    assert m["R2"] == 1.0 and m["MAE"] == 0.0 and m["WAPE"] == 0.0


def test_current_integration_when_energy_missing(spark):
    # JPL-style session: no energy column, constant 30 A for one hour sampled every 4 s
    ts = pd.date_range("2019-01-01 08:00:00", "2019-01-01 08:59:56", freq="4s")
    raw = pd.DataFrame({"site_group": "jpl", "site": "s", "station_id": "x", "session_id": "s1",
                        "ts": ts, "energy_kwh": np.nan, "current_a": 30.0})
    out = to_pandas(session_hour_energy(from_pandas(spark, raw)))
    assert out["energy_method"].iloc[0] == "current_x_208V"
    assert abs(out["kwh"].iloc[0] - 30 * 208 / 1000) < 0.01   # 6.24 kWh
