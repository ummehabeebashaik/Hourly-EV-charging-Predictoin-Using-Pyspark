"""Artifact loading + inference for the API. Spark is started at most once (lazily, on first /predict)."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
from functools import cached_property
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, load_config


class ArtifactsMissing(RuntimeError):
    pass


class WarefService:
    def __init__(self, config_path: str | None = None) -> None:
        self.cfg = load_config(config_path)
        self.art = Path(self.cfg["paths"]["artifacts"])
        self.proc = Path(self.cfg["paths"]["processed"])
        self._lock = threading.Lock()
        self._models: dict[tuple[str, str], Any] = {}
        self._proc: Optional[subprocess.Popen] = None

    # ---------- artifacts ----------
    def _json(self, name: str) -> Any:
        p = self.art / name
        if not p.exists():
            raise ArtifactsMissing(f"{name} not found - run the pipeline first (POST /pipeline/run)")
        return json.loads(p.read_text())

    @property
    def ready(self) -> bool:
        return (self.art / "metrics.json").exists()

    @cached_property
    def metrics(self) -> dict[str, Any]:
        return self._json("metrics.json")

    @cached_property
    def ablation(self) -> dict[str, Any]:
        return self._json("ablation.json")

    @cached_property
    def importances(self) -> dict[str, Any]:
        return self._json("feature_importance.json")

    @cached_property
    def results(self) -> pd.DataFrame:
        p = self.art / "results_table.csv"
        if not p.exists():
            raise ArtifactsMissing("results_table.csv not found")
        return pd.read_csv(p)

    @cached_property
    def summary(self) -> pd.DataFrame:
        p = self.art / "data_summary.csv"
        return pd.read_csv(p) if p.exists() else pd.DataFrame()

    @cached_property
    def predictions(self) -> pd.DataFrame:
        p = self.art / "predictions.parquet"
        if not p.exists():
            raise ArtifactsMissing("predictions.parquet not found")
        return pd.read_parquet(p)

    @cached_property
    def features(self) -> pd.DataFrame:
        p = self.proc / "features.parquet"
        if not p.exists():
            raise ArtifactsMissing("features.parquet not found")
        return pd.read_parquet(p)

    def reload(self) -> None:
        for k in ("metrics", "ablation", "importances", "results", "summary", "predictions", "features"):
            self.__dict__.pop(k, None)
        self._models.clear()

    def regions(self) -> list[str]:
        return list(self.cfg["regions"])

    def check_region(self, region: str) -> None:
        if region not in self.cfg["regions"]:
            raise KeyError(region)

    def sites(self, region: str) -> list[str]:
        root = Path(self.cfg["paths"]["acn_root"]) / self.cfg["regions"][region]["site_group"]
        return sorted(p.name for p in root.iterdir() if p.is_dir()) if root.exists() else []

    # ---------- inference ----------
    def _load_model(self, region: str, model: str):
        key = (region, model)
        if key not in self._models:
            mdir = self.art / "models" / region / model
            if not mdir.exists():
                raise ArtifactsMissing(f"model {region}/{model} not found")
            from pyspark.ml import PipelineModel

            from src.spark_session import get_spark

            with self._lock:
                get_spark(self.cfg, app_name="WAREF-API")
                pm = PipelineModel.load(str(mdir))
            meta = json.loads((mdir / "meta.json").read_text())
            self._models[key] = (pm, meta)
        return self._models[key]

    def predict_row(self, region: str, model: str, row: dict[str, float]) -> float:
        from src.models.train import predict
        from src.spark_session import get_spark

        pm, meta = self._load_model(region, model)
        missing = [f for f in meta["features"] if f not in row]
        if missing:
            raise ValueError(f"missing features: {missing}")
        pdf = pd.DataFrame([{**{f: float(row[f]) for f in meta["features"]}, "y": 0.0}])
        with self._lock:
            p = predict(pm, get_spark(self.cfg), pdf, meta["features"], meta["transform"])
        return float(np.round(p[0], 4))

    def model_features(self, region: str, model: str) -> list[str]:
        return json.loads((self.art / "models" / region / model / "meta.json").read_text())["features"]

    # ---------- pipeline control ----------
    def pipeline_status(self) -> dict[str, Any]:
        p = self.art / "pipeline_status.json"
        st = json.loads(p.read_text()) if p.exists() else {"stage": "never_run"}
        st["running"] = self._proc is not None and self._proc.poll() is None
        if self._proc is not None and self._proc.poll() is not None:
            st["exit_code"] = self._proc.returncode
        return st

    def start_pipeline(self, quick: bool, force_ingest: bool) -> bool:
        if self._proc is not None and self._proc.poll() is None:
            return False
        cmd = [sys.executable, "-m", "src.experiments.run_all"]
        if quick:
            cmd.append("--quick")
        if force_ingest:
            cmd.append("--force-ingest")
        log = open(self.art / "pipeline.log", "w")
        self._proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT)
        return True
