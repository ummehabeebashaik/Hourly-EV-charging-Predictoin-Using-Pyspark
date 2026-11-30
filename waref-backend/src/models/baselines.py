"""Naive baselines. They put every R^2 in context: a model is only useful if it beats these."""
from __future__ import annotations

import pandas as pd

BASELINES = {
    "persistence": "lag_1",            # y(t) = y(t-1)
    "seasonal_naive_24h": "lag_24",    # y(t) = y(t-24)
    "seasonal_naive_168h": "lag_168",  # y(t) = y(t-168)
    "historical_avg_12h": "roll_mean_12",  # base paper's HA baseline (mean of past 12 h)
}


def baseline_predictions(test: pd.DataFrame) -> dict[str, pd.Series]:
    return {name: test[col].astype(float) for name, col in BASELINES.items()}
