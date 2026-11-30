"""Machine Learning Forecasting Module: Spark MLlib pipelines + time-ordered grid search.

Protocol (no leakage):
  1. chronological split per region (70/15/15, no shuffling)
  2. every (hyper-params, target transform) candidate is fit on TRAIN and scored on VAL (RMSE)
  3. the winner is refit on TRAIN+VAL and evaluated exactly once on TEST
StandardScaler (linear models only) lives inside the Pipeline, so it is fit on training rows only.
"""
from __future__ import annotations

import itertools
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


log = logging.getLogger(__name__)

MODEL_NAMES = ["linear", "lasso", "random_forest", "gbt"]
LINEAR_MODELS = {"linear", "lasso"}


def chrono_split(pdf: pd.DataFrame, ratios: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pdf = pdf.sort_values("hour_utc").reset_index(drop=True)
    n = len(pdf)
    a = int(n * ratios["train"])
    b = int(n * (ratios["train"] + ratios["val"]))
    return pdf.iloc[:a], pdf.iloc[a:b], pdf.iloc[b:]


def param_grid(model: str, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    grid = cfg["models"].get(model) or {}
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def make_pipeline(model: str, params: dict[str, Any], features: list[str], seed: int) -> Pipeline:
    stages: list[Any] = [VectorAssembler(inputCols=features, outputCol="raw_features", handleInvalid="keep")]
    if model in LINEAR_MODELS:
        stages.append(StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True))
        fcol = "features"
    else:
        fcol = "raw_features"
    if model == "linear":
        est = LinearRegression(featuresCol=fcol, labelCol="label", regParam=0.0, maxIter=200)
    elif model == "lasso":
        est = LinearRegression(featuresCol=fcol, labelCol="label", elasticNetParam=1.0, maxIter=200, **params)
    elif model == "random_forest":
        est = RandomForestRegressor(featuresCol=fcol, labelCol="label", seed=seed, subsamplingRate=0.8,
                                    featureSubsetStrategy="onethird", **params)
    elif model == "gbt":
        est = GBTRegressor(featuresCol=fcol, labelCol="label", seed=seed, subsamplingRate=0.8, **params)
    else:
        raise ValueError(model)
    stages.append(est)
    return Pipeline(stages=stages)


def _to_spark(spark: SparkSession, pdf: pd.DataFrame, features: list[str], transform: str):
    cols = ["y"] + features
    sub = pdf[cols].astype("float64").reset_index(drop=True)
    sub.insert(0, "_rid", range(len(sub)))  # row id keeps predictions aligned (no timestamp joins)
    sdf = spark.createDataFrame(sub)
    label = F.log1p("y") if transform == "log1p" else F.col("y")
    return sdf.withColumn("label", label)


def predict(model: PipelineModel, spark: SparkSession, pdf: pd.DataFrame, features: list[str],
            transform: str) -> np.ndarray:
    sdf = _to_spark(spark, pdf, features, transform)
    out = model.transform(sdf).select("_rid", "prediction").toPandas().sort_values("_rid")
    assert len(out) == len(pdf)
    p = out["prediction"].to_numpy(dtype=float)
    if transform == "log1p":
        p = np.expm1(p)
    return np.clip(p, 0.0, None)


def _rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - p) ** 2)))


@dataclass
class FitResult:
    model: str
    params: dict[str, Any]
    transform: str
    val_rmse: float
    pipeline: PipelineModel
    test_pred: np.ndarray
    search_log: list[dict[str, Any]] = field(default_factory=list)
    fit_seconds: float = 0.0


def tune_and_fit(
    spark: SparkSession,
    model: str,
    features: list[str],
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    cfg: dict[str, Any],
    grid: list[dict[str, Any]] | None = None,
    transforms: list[str] | None = None,
) -> FitResult:
    seed = cfg["seed"]
    grid = grid if grid is not None else param_grid(model, cfg)
    transforms = transforms or cfg["target_transforms"]
    t0 = time.time()
    best: tuple[float, dict[str, Any], str] | None = None
    search: list[dict[str, Any]] = []
    for tr in transforms:
        tr_sdf = _to_spark(spark, train, features, tr).cache()
        for params in grid:
            pm = make_pipeline(model, params, features, seed).fit(tr_sdf)
            score = _rmse(val["y"].to_numpy(), predict(pm, spark, val, features, tr))
            search.append({"params": params, "transform": tr, "val_rmse": round(score, 4)})
            if best is None or score < best[0]:
                best = (score, params, tr)
        tr_sdf.unpersist()
    assert best is not None
    score, params, tr = best
    trval = pd.concat([train, val], ignore_index=True)
    final = make_pipeline(model, params, features, seed).fit(_to_spark(spark, trval, features, tr))
    test_pred = predict(final, spark, test, features, tr)
    secs = time.time() - t0
    log.info("  %-13s best=%s %s val_RMSE=%.3f (%d candidates, %.0fs)", model, params, tr, score, len(search), secs)
    return FitResult(model, params, tr, score, final, test_pred, search, secs)


def feature_importance(fit: FitResult, features: list[str]) -> list[dict[str, Any]]:
    est = fit.pipeline.stages[-1]
    if hasattr(est, "featureImportances"):
        imp = est.featureImportances.toArray()
    elif hasattr(est, "coefficients"):
        imp = np.abs(est.coefficients.toArray())  # standardized coefficients
    else:
        return []
    s = imp.sum() or 1.0
    pairs = sorted(zip(features, imp / s), key=lambda x: -x[1])
    return [{"feature": f, "importance": round(float(v), 5)} for f, v in pairs]
