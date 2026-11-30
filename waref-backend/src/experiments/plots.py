"""Report figures (matplotlib, PNG)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

log = logging.getLogger(__name__)
COLORS = {"linear": "#718096", "lasso": "#a0aec0", "random_forest": "#2f855a", "gbt": "#2b6cb0",
          "seasonal_naive_168h": "#dd6b20", "seasonal_naive_24h": "#ed8936", "persistence": "#c53030",
          "historical_avg_12h": "#805ad5"}


def r2_bars(results: pd.DataFrame, fs: str, path: Path) -> None:
    d = results[(results.experiment == "main") & (results.feature_set.isin([fs, "baseline"]))]
    regions = list(d.region.unique())
    models = list(d.model.unique())
    x = np.arange(len(regions))
    wdt = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, m in enumerate(models):
        vals = [d[(d.region == r) & (d.model == m)]["R2"].mean() for r in regions]
        ax.bar(x + i * wdt, vals, wdt, label=m, color=COLORS.get(m, None))
    ax.set_xticks(x + wdt * (len(models) - 1) / 2, regions)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Test R²")
    ax.set_title(f"Test R² by model and region (feature set: {fs})", loc="left")
    ax.legend(ncol=4, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def actual_vs_pred(preds: pd.DataFrame, best: dict[str, Any], fs: str, path: Path) -> None:
    regions = list(best)
    fig, axes = plt.subplots(len(regions), 1, figsize=(12, 3 * len(regions)))
    for ax, r in zip(np.atleast_1d(axes), regions):
        d = preds[(preds.region == r)]
        a = d[(d.model == best[r]["model"]) & (d.feature_set == fs)].sort_values("hour_local")
        sn = d[d.model == "seasonal_naive_168h"].sort_values("hour_local")
        start = a.hour_local.min() + pd.Timedelta(days=7)
        start = start.normalize() + pd.Timedelta(days=(7 - start.dayofweek) % 7)  # a Monday
        end = start + pd.Timedelta(days=7)
        sel = lambda z: z[(z.hour_local >= start) & (z.hour_local < end)]  # noqa: E731
        ax.plot(sel(a).hour_local, sel(a).y, color="black", lw=1.4, label="actual")
        ax.plot(sel(a).hour_local, sel(a).yhat, color="#2b6cb0", lw=1.2, label=f"{best[r]['model']} (WAREF)")
        ax.plot(sel(sn).hour_local, sel(sn).yhat, color="#dd6b20", lw=0.9, ls="--", label="seasonal naive (t-168)")
        ax.set_title(f"{r}: one test week", loc="left", fontsize=10)
        ax.set_ylabel("kWh / hour")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def importance_plot(importances: dict[str, Any], best: dict[str, Any], path: Path, top: int = 15) -> None:
    regions = list(best)
    fig, axes = plt.subplots(1, len(regions), figsize=(5 * len(regions), 5))
    for ax, r in zip(np.atleast_1d(axes), regions):
        m = best[r]["model"] if best[r]["model"] in ("gbt", "random_forest") else "gbt"
        imp = importances[r][m][:top][::-1]
        ax.barh([i["feature"] for i in imp], [i["importance"] for i in imp], color="#2b6cb0")
        ax.set_title(f"{r} — {m}", fontsize=10, loc="left")
        ax.tick_params(labelsize=8)
    fig.suptitle("Feature importance (top 15)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def residual_by_hour(preds: pd.DataFrame, best: dict[str, Any], fs: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    for r in best:
        d = preds[(preds.region == r) & (preds.model == best[r]["model"]) & (preds.feature_set == fs)]
        g = (d.y - d.yhat).abs().groupby(d.hour).mean()
        ax.plot(g.index, g.values, marker="o", ms=3, label=r)
    ax.set_xlabel("local hour of day")
    ax.set_ylabel("mean |residual| (kWh)")
    ax.set_title("Absolute error by hour of day (best model, test set)", loc="left")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def make_all(results, preds, importances, metrics, cfg, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    fs = metrics["main"]["feature_set"]
    best = metrics["main"]["best_model"]
    r2_bars(results, fs, outdir / "r2_by_model_region.png")
    actual_vs_pred(preds, best, fs, outdir / "actual_vs_predicted_week.png")
    importance_plot(importances, best, outdir / "feature_importance.png")
    residual_by_hour(preds, best, fs, outdir / "residual_by_hour.png")
    log.info("Saved plots to %s", outdir)
