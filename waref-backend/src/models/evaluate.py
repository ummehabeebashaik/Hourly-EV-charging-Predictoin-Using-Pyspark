"""Comparative Evaluation Module: metrics on the original kWh scale."""
from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    err = y - yhat
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    denom = float(np.sum(np.abs(y)))
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "R2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        # WAPE replaces MAPE: MAPE is undefined on the many zero-demand hours.
        "WAPE": float(np.sum(np.abs(err)) / denom) if denom > 0 else float("nan"),
        "n": int(len(y)),
    }


def full_metrics(df: pd.DataFrame, daytime: tuple[int, int]) -> dict[str, float]:
    """df needs columns y, yhat, hour (local)."""
    m = regression_metrics(df["y"].to_numpy(), df["yhat"].to_numpy())
    lo, hi = daytime
    day = df[(df["hour"] >= lo) & (df["hour"] <= hi)]
    m["R2_daytime"] = regression_metrics(day["y"].to_numpy(), day["yhat"].to_numpy())["R2"]
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}
