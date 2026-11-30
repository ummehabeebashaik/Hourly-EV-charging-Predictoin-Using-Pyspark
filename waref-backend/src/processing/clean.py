"""Data quality + regime checks: per-region summary and daily demand plot."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

log = logging.getLogger(__name__)


def region_summary(hourly_pdf: pd.DataFrame) -> pd.DataFrame:
    g = hourly_pdf.groupby("region")
    out = pd.DataFrame(
        {
            "start_local": g["hour_local"].min(),
            "end_local": g["hour_local"].max(),
            "hours": g.size(),
            "pct_zero_hours": g["kwh"].apply(lambda s: round(100 * (s == 0).mean(), 1)),
            "mean_kwh": g["kwh"].mean().round(2),
            "median_kwh": g["kwh"].median().round(2),
            "max_kwh": g["kwh"].max().round(2),
            "total_mwh": (g["kwh"].sum() / 1000).round(1),
        }
    )
    return out.reset_index()


def daily_plot(hourly_pdf: pd.DataFrame, cfg: dict[str, Any], path: Path) -> None:
    daily = (
        hourly_pdf.assign(date=pd.to_datetime(hourly_pdf["hour_local"]).dt.floor("D"))
        .groupby(["region", "date"])["kwh"].sum().reset_index()
    )
    regions = list(cfg["regions"])
    fig, axes = plt.subplots(len(regions), 1, figsize=(12, 2.8 * len(regions)), sharex=True)
    covid = pd.Timestamp(cfg["experiments"]["covid_start"])
    for ax, r in zip(axes, regions):
        d = daily[daily.region == r]
        ax.plot(d["date"], d["kwh"], lw=0.7, color="#2b6cb0")
        ax.plot(d["date"], d["kwh"].rolling(14, min_periods=1).mean(), lw=1.6, color="#1a202c")
        ax.axvline(covid, color="#c53030", ls="--", lw=1)
        ax.axvline(pd.Timestamp(cfg["regions"][r]["main_start"]), color="#2f855a", ls="--", lw=1)
        ax.set_title(cfg["regions"][r]["label"], fontsize=10, loc="left")
        ax.set_ylabel("kWh / day")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("green = main-window start, red = COVID start (2020-03-01)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    log.info("Saved %s", path)
