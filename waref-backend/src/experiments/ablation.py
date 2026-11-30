"""Ablation study: paper baseline -> +calendar -> +extended lags/rolling -> +weather (= full WAREF).

Uses the best model per region (selected on VALIDATION RMSE of the main feature set) with its
tuned hyper-parameters, so differences come from the features only.

CLI (re-runs only the ablation from saved features + metrics):
    python -m src.experiments.ablation --config config/config.yaml
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from pyspark.sql import SparkSession

from src.models.evaluate import full_metrics
from src.models.train import chrono_split, tune_and_fit
from src.processing.features import WEATHER_GROUPS, feature_columns

log = logging.getLogger(__name__)

STEPS = [
    ("paper_baseline", "Base paper: past 12 h of demand"),
    ("calendar_lags12", "+ calendar (hour/dow/month cyclic, weekend, holiday)"),
    ("calendar_lags", "+ extended lags & rolling (t-24, t-48, t-168, rolling means, sessions)"),
    ("full_waref", "+ weather at t (= full WAREF)"),
    ("full_waref_weather_lag1", "WAREF with weather lagged 1 h (strict, no forecast)"),
]


def run_ablation(
    spark: SparkSession,
    region_data: dict[str, pd.DataFrame],
    best: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
    weather_available: bool,
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    daytime = tuple(cfg["daytime_hours"])
    for region, pdf in region_data.items():
        b = best[region]
        log.info("Ablation %s with %s", region, b["model"])
        train, val, test = chrono_split(pdf, cfg["split"])
        rows: list[dict[str, Any]] = []
        prev: dict[str, float] | None = None
        for fs, desc in STEPS:
            groups = cfg["feature_sets"][fs]
            if WEATHER_GROUPS & set(groups) and not weather_available:
                rows.append({"step": fs, "description": desc, "status": "skipped: weather data unavailable"})
                continue
            feats = feature_columns(groups)
            fit = tune_and_fit(spark, b["model"], feats, train, val, test, cfg,
                               grid=[b["params"]], transforms=[b["transform"]])
            m = full_metrics(test.assign(yhat=fit.test_pred), daytime)
            row = {"step": fs, "description": desc, "status": "ok", "n_features": len(feats), **m}
            ref = prev if fs != "full_waref_weather_lag1" else None
            if ref:
                row.update({
                    "dMAE": round(m["MAE"] - ref["MAE"], 4),
                    "dRMSE": round(m["RMSE"] - ref["RMSE"], 4),
                    "dR2": round(m["R2"] - ref["R2"], 4),
                })
            rows.append(row)
            if fs != "full_waref_weather_lag1":
                prev = m
        out[region] = rows
    return out


def main() -> None:
    from src.config import load_config, setup_logging
    from src.ingest.weather import load_weather  # noqa: F401
    from src.spark_session import get_spark

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    setup_logging()
    cfg = load_config(args.config)
    art = Path(cfg["paths"]["artifacts"])
    metrics = json.loads((art / "metrics.json").read_text())
    feats = pd.read_parquet(Path(cfg["paths"]["processed"]) / "features.parquet")
    weather_available = "temp_c" in feats.columns and feats["temp_c"].notna().any()
    from src.experiments.run_all import main_window

    region_data = {r: main_window(feats, r, cfg) for r in cfg["regions"]}
    best = {r: metrics["main"]["best_model"][r] for r in cfg["regions"]}
    spark = get_spark(cfg)
    abl = run_ablation(spark, region_data, best, cfg, weather_available)
    (art / "ablation.json").write_text(json.dumps(abl, indent=2))
    rows = [{"region": r, **row} for r, rs in abl.items() for row in rs]
    pd.DataFrame(rows).to_csv(art / "ablation_table.csv", index=False)
    print(pd.DataFrame(rows)[["region", "step", "status", "MAE", "RMSE", "R2", "dR2"]].to_string(index=False))


if __name__ == "__main__":
    main()
