"""End-to-end WAREF pipeline.

    python -m src.experiments.run_all --config config/config.yaml [--force-ingest] [--quick]

Stages: ingest (Spark) -> hourly demand -> weather -> features (Spark) -> baselines ->
MLlib model comparison per region (tuned on validation) -> global model -> ablation ->
COVID/full-range robustness run -> artifacts (metrics.json, results_table.csv, plots, models).
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_config, setup_logging
from src.experiments import plots
from src.experiments.ablation import run_ablation
from src.ingest.acn_timeseries import ingest
from src.ingest.weather import load_weather
from src.models.baselines import baseline_predictions
from src.models.evaluate import full_metrics
from src.models.train import MODEL_NAMES, chrono_split, feature_importance, tune_and_fit
from src.processing import clean, hourly_demand
from src.processing.features import build_features, feature_columns
from src.spark_session import get_spark, to_pandas

log = logging.getLogger("waref")
STATUS_FILE = "pipeline_status.json"


def _status(art: Path, stage: str, **kw: Any) -> None:
    (art / STATUS_FILE).write_text(json.dumps({"stage": stage, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **kw}))


def energy_calibration(sh, art: Path) -> None:
    """Which energy method was used per region, and how well current x 208 V matches the counter."""
    from pyspark.sql import functions as F

    by = sh.groupBy("site_group", "energy_method").agg(
        F.countDistinct("session_id").alias("sessions"), F.sum("kwh").alias("kwh")).collect()
    cal = sh.filter((F.col("energy_method") == "counter")).groupBy("site_group").agg(
        F.sum("kwh_counter").alias("counter"), F.sum("kwh_integrated").alias("integrated")).collect()
    out = {
        "methods": [{"site_group": r.site_group, "method": r.energy_method, "sessions": r.sessions,
                     "kwh": round(r.kwh, 1)} for r in by],
        "integrated_over_counter_ratio": {r.site_group: round(r.integrated / r.counter, 4) for r in cal if r.counter},
        "note": "ratio = (current x 208 V integrated) / (energy counter) on sessions that have both; "
                "close to 1.0 validates the fallback used for sessions without an energy column.",
    }
    (art / "energy_calibration.json").write_text(json.dumps(out, indent=2))
    log.info("Energy calibration: %s", out["integrated_over_counter_ratio"])


def main_window(feats: pd.DataFrame, region: str, cfg: dict[str, Any], experiment: str = "main") -> pd.DataFrame:
    start = pd.Timestamp(cfg["regions"][region]["main_start"])
    end = pd.Timestamp(cfg["experiments"][experiment]["end"])
    d = feats[(feats.region == region) & (feats.hour_local >= start) & (feats.hour_local <= end)]
    return d.sort_values("hour_utc").reset_index(drop=True)


def run(cfg: dict[str, Any], force_ingest: bool = False, quick: bool = False) -> dict[str, Any]:
    t_start = time.time()
    art = Path(cfg["paths"]["artifacts"])
    (art / "plots").mkdir(parents=True, exist_ok=True)
    proc = Path(cfg["paths"]["processed"])
    daytime = tuple(cfg["daytime_hours"])
    if quick:  # small grids for a fast smoke run
        cfg["models"] = {"linear": {}, "lasso": {"regParam": [0.01]},
                         "random_forest": {"numTrees": [50], "maxDepth": [10]},
                         "gbt": {"maxIter": [30], "maxDepth": [5], "stepSize": [0.1]}}

    spark = get_spark(cfg)

    # ---------- 1. Regional Data Integration ----------
    _status(art, "ingest")
    sh = ingest(spark, cfg, force=force_ingest)
    energy_calibration(sh, art)
    hourly_path = proc / "hourly_demand.parquet"
    hourly = hourly_demand.run(spark, sh, cfg) if (force_ingest or not hourly_path.exists()) \
        else spark.read.parquet(str(hourly_path))
    hourly_pdf = to_pandas(hourly.select("region", "hour_utc", "hour_local", "kwh", "active_sessions"))
    summary = clean.region_summary(hourly_pdf)
    summary.to_csv(art / "data_summary.csv", index=False)
    log.info("Per-region summary (full data):\n%s", summary.to_string(index=False))
    clean.daily_plot(hourly_pdf, cfg, art / "plots" / "daily_demand.png")

    weather = load_weather(cfg)
    weather_available = weather is not None

    # ---------- 2. Preprocessing & Feature Engineering ----------
    _status(art, "features")
    feats_sdf = build_features(spark, hourly, cfg, weather)
    feats = to_pandas(feats_sdf.drop("local_date"))
    feats["hour_utc"] = pd.to_datetime(feats["hour_utc"])
    feats["hour_local"] = pd.to_datetime(feats["hour_local"])
    feats.to_parquet(proc / "features.parquet", index=False)
    log.info("Features: %d rows x %d cols (weather=%s)", *feats.shape, weather_available)

    main_fs = "full_waref" if weather_available else "calendar_lags"
    main_feats = feature_columns(cfg["feature_sets"][main_fs])
    region_data = {r: main_window(feats, r, cfg) for r in cfg["regions"]}

    metrics: dict[str, Any] = {
        "main": {"feature_set": main_fs, "weather_available": weather_available, "regions": {},
                 "best_model": {}, "split": {}},
    }
    rows: list[dict[str, Any]] = []
    preds: list[pd.DataFrame] = []
    importances: dict[str, dict[str, Any]] = {}
    tuned: dict[str, dict[str, Any]] = {}

    # ---------- 3. ML Forecasting + 4. Comparative Evaluation (per region) ----------
    for region, pdf in region_data.items():
        _status(art, "train", region=region)
        train, val, test = chrono_split(pdf, cfg["split"])
        metrics["main"]["split"][region] = {
            k: {"rows": len(d), "start": str(d.hour_local.min()), "end": str(d.hour_local.max())}
            for k, d in (("train", train), ("val", val), ("test", test))
        }
        log.info("=== %s: train %d | val %d | test %d (test %s -> %s)", region, len(train), len(val),
                 len(test), test.hour_local.min(), test.hour_local.max())
        reg_m: dict[str, Any] = {}
        base_keep = test[["hour_utc", "hour_local", "hour", "y"]].copy()
        for bname, bpred in baseline_predictions(test).items():
            m = full_metrics(test.assign(yhat=bpred.to_numpy()), daytime)
            reg_m[bname] = {"baseline": m}
            rows.append({"experiment": "main", "region": region, "model": bname, "feature_set": "baseline",
                         "kind": "baseline", **m})
            preds.append(base_keep.assign(region=region, model=bname, feature_set="baseline", yhat=bpred.to_numpy()))

        tuned[region] = {}
        for model in MODEL_NAMES:
            fit = tune_and_fit(spark, model, main_feats, train, val, test, cfg)
            m = full_metrics(test.assign(yhat=fit.test_pred), daytime)
            tuned[region][model] = {"params": fit.params, "transform": fit.transform, "val_rmse": fit.val_rmse}
            reg_m.setdefault(model, {})[main_fs] = {**m, "best_params": fit.params, "transform": fit.transform,
                                                    "val_RMSE": round(fit.val_rmse, 4)}
            rows.append({"experiment": "main", "region": region, "model": model, "feature_set": main_fs,
                         "kind": "ml", "transform": fit.transform, "best_params": json.dumps(fit.params),
                         "val_RMSE": round(fit.val_rmse, 4), **m})
            preds.append(base_keep.assign(region=region, model=model, feature_set=main_fs, yhat=fit.test_pred))
            importances.setdefault(region, {})[model] = feature_importance(fit, main_feats)
            mdir = art / "models" / region / model
            if mdir.exists():
                shutil.rmtree(mdir)
            fit.pipeline.write().overwrite().save(str(mdir))
            (mdir / "meta.json").write_text(json.dumps({"features": main_feats, "transform": fit.transform,
                                                        "params": fit.params, "feature_set": main_fs}))

            # same tuned model on the base paper's input (12 past hours) for a direct comparison
            pfeats = feature_columns(cfg["feature_sets"]["paper_baseline"])
            pfit = tune_and_fit(spark, model, pfeats, train, val, test, cfg,
                                grid=[fit.params], transforms=[fit.transform])
            pm = full_metrics(test.assign(yhat=pfit.test_pred), daytime)
            reg_m[model]["paper_baseline"] = pm
            rows.append({"experiment": "main", "region": region, "model": model, "feature_set": "paper_baseline",
                         "kind": "ml", "transform": fit.transform, "best_params": json.dumps(fit.params), **pm})
            preds.append(base_keep.assign(region=region, model=model, feature_set="paper_baseline",
                                          yhat=pfit.test_pred))

        best_model = min(tuned[region], key=lambda k: tuned[region][k]["val_rmse"])  # chosen on VALIDATION
        metrics["main"]["best_model"][region] = {"model": best_model, **tuned[region][best_model]}
        metrics["main"]["regions"][region] = reg_m
        log.info("Best on validation for %s: %s", region, best_model)

    # ---------- global model (all regions, one-hot region) ----------
    _status(art, "global_model")
    regions = list(cfg["regions"])
    parts = {"train": [], "val": [], "test": []}
    for r, pdf in region_data.items():
        tr, va, te = chrono_split(pdf, cfg["split"])
        for k, d in (("train", tr), ("val", va), ("test", te)):
            d = d.copy()
            for rr in regions:
                d[f"region_{rr}"] = (d["region"] == rr).astype(float)
            parts[k].append(d)
    gtr, gva, gte = (pd.concat(parts[k], ignore_index=True) for k in ("train", "val", "test"))
    gfeats = main_feats + [f"region_{r}" for r in regions]
    metrics["global"] = {}
    big = max(region_data, key=lambda r: len(region_data[r]))
    for model in MODEL_NAMES:
        g = tuned[big][model]
        fit = tune_and_fit(spark, model, gfeats, gtr, gva, gte, cfg, grid=[g["params"]], transforms=[g["transform"]])
        gte_pred = gte.assign(yhat=fit.test_pred)
        metrics["global"][model] = {}
        for r in regions:
            m = full_metrics(gte_pred[gte_pred.region == r], daytime)
            metrics["global"][model][r] = m
            rows.append({"experiment": "global", "region": r, "model": model, "feature_set": main_fs + "+region",
                         "kind": "ml", "transform": g["transform"], "best_params": json.dumps(g["params"]), **m})

    # ---------- ablation ----------
    _status(art, "ablation")
    best = metrics["main"]["best_model"]
    abl = run_ablation(spark, region_data, best, cfg, weather_available)
    (art / "ablation.json").write_text(json.dumps(abl, indent=2))
    pd.DataFrame([{"region": r, **row} for r, rs in abl.items() for row in rs]).to_csv(
        art / "ablation_table.csv", index=False)

    # ---------- robustness: full range incl. COVID ----------
    _status(art, "covid_robustness")
    metrics["full_range"] = {}
    ffeats = main_feats + ["is_covid_period"]
    for region in regions:
        pdf = main_window(feats, region, cfg, experiment="full")
        tr, va, te = chrono_split(pdf, cfg["split"])
        b = best[region]
        fit = tune_and_fit(spark, b["model"], ffeats, tr, va, te, cfg, grid=[b["params"]], transforms=[b["transform"]])
        m = full_metrics(te.assign(yhat=fit.test_pred), daytime)
        sn = full_metrics(te.assign(yhat=te["lag_168"].to_numpy()), daytime)
        metrics["full_range"][region] = {"model": b["model"], "test_start": str(te.hour_local.min()),
                                         "test_end": str(te.hour_local.max()), "model_metrics": m,
                                         "seasonal_naive_168h": sn}
        rows.append({"experiment": "full_range_covid", "region": region, "model": b["model"],
                     "feature_set": main_fs + "+covid_flag", "kind": "ml", **m})

    # ---------- save ----------
    _status(art, "saving")
    metrics["runtime_minutes"] = round((time.time() - t_start) / 60, 1)
    metrics["config"] = {"split": cfg["split"], "models": cfg["models"], "seed": cfg["seed"],
                         "main_windows": {r: [cfg["regions"][r]["main_start"], cfg["experiments"]["main"]["end"]]
                                          for r in regions}}
    (art / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    (art / "tuning.json").write_text(json.dumps(tuned, indent=2, default=str))
    (art / "feature_importance.json").write_text(json.dumps(importances, indent=2))
    results = pd.DataFrame(rows)
    results.to_csv(art / "results_table.csv", index=False)
    pred_df = pd.concat(preds, ignore_index=True)
    pred_df.to_parquet(art / "predictions.parquet", index=False)
    plots.make_all(results, pred_df, importances, metrics, cfg, art / "plots")
    _status(art, "done", runtime_minutes=metrics["runtime_minutes"])

    main_rows = results[(results.experiment == "main") & (results.feature_set.isin([main_fs, "baseline"]))]
    log.info("\n=== TEST-SET RESULTS (%s) ===\n%s", main_fs,
             main_rows[["region", "model", "MAE", "RMSE", "R2", "R2_daytime", "WAPE"]].to_string(index=False))
    for r in regions:
        log.info("Winner (chosen on validation) for %s: %s", r, best[r]["model"])
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--force-ingest", action="store_true")
    ap.add_argument("--quick", action="store_true", help="tiny grids, for a smoke test")
    args = ap.parse_args()
    setup_logging()
    run(load_config(args.config), force_ingest=args.force_ingest, quick=args.quick)


if __name__ == "__main__":
    main()
