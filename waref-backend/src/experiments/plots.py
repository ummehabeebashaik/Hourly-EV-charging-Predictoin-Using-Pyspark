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
        ax.plot(sel(a).hour_local, sel(a).yhat, color="#2b6cb0", lw=1.2, label=f"{best[r]['model']} (proposed)")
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


# ---------------------------------------------------------------------------------------------
# Extra report figures
# ---------------------------------------------------------------------------------------------
REGION_LABEL = {"caltech": "Caltech", "jpl": "JPL", "office_01": "Office-01"}
REGION_COLOR = {"caltech": "#2a78d6", "jpl": "#eb6834", "office_01": "#1baf7a"}
MODEL_NAME = {"persistence": "Persistence (t-1)", "seasonal_naive_24h": "Seasonal naive (t-24)",
              "seasonal_naive_168h": "Seasonal naive (t-168)", "historical_avg_12h": "Historical avg. 12 h",
              "linear": "Linear regression", "lasso": "LASSO", "random_forest": "Random Forest", "gbt": "GBT"}


def model_comparison(results: pd.DataFrame, best: dict[str, Any], fs: str, path: Path) -> None:
    """Report Fig. 3: test R2 of the 4 naive baselines and 4 ML models, one panel per region."""
    order = list(MODEL_NAME)
    regions = list(best)
    fig, axes = plt.subplots(1, len(regions), figsize=(10, 3.4), sharey=True)
    for ax, r in zip(np.atleast_1d(axes), regions):
        d = results[(results.experiment == "main") & (results.region == r) &
                    (results.feature_set.isin([fs, "baseline"]))].set_index("model").loc[order]
        colors = ["#b4b2a9" if m in order[:4] else ("#0d366b" if m == best[r]["model"] else "#86b6ef")
                  for m in order]
        ax.barh(range(len(order)), d["R2"].clip(lower=-0.25), color=colors, height=0.7)
        for i, v in enumerate(d["R2"]):
            ax.text(max(v, 0) + 0.02 if v > -0.25 else 0.02, i, f"{v:.3f}", va="center", fontsize=7)
        ax.set_yticks(range(len(order)), [MODEL_NAME[m] for m in order])
        ax.invert_yaxis()
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlim(-0.3, 1.15)
        ax.set_title(REGION_LABEL.get(r, r), loc="left", fontsize=10)
        ax.set_xlabel("test R²")
        ax.grid(axis="x", alpha=0.3)
    fig.text(0.5, -0.03, "grey = naive baselines, light blue = ML models, dark blue = model selected on "
             "validation (bars clipped at -0.25)", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def ablation_plot(ablation_csv: Path, path: Path) -> None:
    """Report Fig. 5: effect of each feature group on test R2 (left) and on MAE relative to 12-lag input (right)."""
    ab = pd.read_csv(ablation_csv)
    ab = ab[ab["status"] == "ok"]
    steps = ["paper_baseline", "calendar_lags12", "calendar_lags"]
    labels = ["12-lag input\n(lags only)", "+ calendar\nfeatures", "+ extended lags\n& rolling (proposed)"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for r in ab["region"].unique():
        x = ab[ab.region == r].set_index("step").loc[steps]
        c = REGION_COLOR.get(r)
        axes[0].plot(range(3), x["R2"], marker="o", ms=6, lw=2, color=c, label=REGION_LABEL.get(r, r))
        axes[1].plot(range(3), x["MAE"] / x["MAE"].iloc[0] * 100, marker="o", ms=6, lw=2, color=c,
                     label=REGION_LABEL.get(r, r))
        axes[0].annotate(f"{x['R2'].iloc[-1]:.3f}", (2, x["R2"].iloc[-1]), xytext=(6, 0),
                         textcoords="offset points", va="center", fontsize=8)
        axes[1].annotate(f"{x['MAE'].iloc[-1] / x['MAE'].iloc[0] * 100:.0f}%",
                         (2, x["MAE"].iloc[-1] / x["MAE"].iloc[0] * 100), xytext=(6, 0),
                         textcoords="offset points", va="center", fontsize=8)
    for ax, t in zip(axes, ["Test R²", "Test MAE (% of 12-lag input)"]):
        ax.set_xticks(range(3), labels, fontsize=8)
        ax.set_title(t, loc="left", fontsize=10)
        ax.set_xlim(-0.2, 2.5)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_all(results, preds, importances, metrics, cfg, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    fs = metrics["main"]["feature_set"]
    best = metrics["main"]["best_model"]
    r2_bars(results, fs, outdir / "r2_by_model_region.png")
    actual_vs_pred(preds, best, fs, outdir / "actual_vs_predicted_week.png")
    importance_plot(importances, best, outdir / "feature_importance.png")
    residual_by_hour(preds, best, fs, outdir / "residual_by_hour.png")
    # --- new report figures ---
    model_comparison(results, best, fs, outdir / "model_comparison_r2.png")
    abl = outdir.parent / "ablation_table.csv"
    if abl.exists():
        ablation_plot(abl, outdir / "ablation_effect.png")
    else:
        log.warning("ablation_table.csv not found - skipped ablation_effect.png")
    log.info("Saved plots to %s", outdir)


if __name__ == "__main__":
    # Regenerate every figure from the saved artifacts (no Spark, takes a few seconds):
    #   python -m src.experiments.plots
    import json
    import yaml

    logging.basicConfig(level=logging.INFO)
    art = Path("artifacts")
    cfg = yaml.safe_load(open("config/config.yaml", encoding="utf-8"))
    make_all(pd.read_csv(art / "results_table.csv"),
             pd.read_parquet(art / "predictions.parquet"),
             json.load(open(art / "feature_importance.json", encoding="utf-8")),
             json.load(open(art / "metrics.json", encoding="utf-8")),
             cfg, art / "plots")
    hp = Path(cfg["paths"]["processed"]) / "hourly_demand.parquet"
    if hp.exists():  # Fig. 2 (daily energy per region) is drawn by clean.daily_plot
        from src.processing.clean import daily_plot
        daily_plot(pd.read_parquet(hp), cfg, art / "plots" / "daily_demand.png")
    print("Figures written to", art / "plots")