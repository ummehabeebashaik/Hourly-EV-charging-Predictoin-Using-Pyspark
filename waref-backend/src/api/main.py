"""WAREF FastAPI backend.

    uvicorn src.api.main:app --reload --port 8000      # docs at http://localhost:8000/docs
"""
from __future__ import annotations

import os
import platform
from datetime import datetime
from typing import Optional

import pandas as pd
from fastapi import BackgroundTasks, Body, FastAPI, HTTPException, Path, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.schemas import (
    DemandPoint,
    FeatureImportance,
    ForecastPoint,
    Health,
    LeaderboardRow,
    PipelineRunRequest,
    PredictRequest,
    PredictResponse,
    Region,
)
from src.api.service import ArtifactsMissing, WarefService

app = FastAPI(
    title="EV Charging Demand Forecasting API",
    description="Hourly EV charging demand forecasting at public charging stations using PySpark (ACN-Data, Spark MLlib)",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)
svc = WarefService(os.environ.get("WAREF_CONFIG"))


@app.exception_handler(ArtifactsMissing)
async def _missing(_, exc: ArtifactsMissing):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


def _region(region: str) -> None:
    try:
        svc.check_region(region)
    except KeyError:
        raise HTTPException(404, f"unknown region '{region}'. Options: {svc.regions()}")


def _f(v) -> Optional[float]:
    return None if v is None or pd.isna(v) else float(v)


@app.get("/health", response_model=Health, tags=["meta"])
def health():
    import fastapi
    import pyspark

    return Health(
        status="ok",
        pipeline_stage=svc.pipeline_status().get("stage"),
        artifacts_ready=svc.ready,
        versions={"python": platform.python_version(), "pyspark": pyspark.__version__,
                  "fastapi": fastapi.__version__, "pandas": pd.__version__},
    )


@app.get("/regions", response_model=list[Region], tags=["data"])
def regions():
    out = []
    summ = svc.summary.set_index("region") if not svc.summary.empty else None
    for rid, rc in svc.cfg["regions"].items():
        s = summ.loc[rid] if summ is not None and rid in summ.index else None
        out.append(Region(
            id=rid, label=rc["label"], lat=rc["lat"], lon=rc["lon"], sites=svc.sites(rid),
            data_start=str(s["start_local"]) if s is not None else None,
            data_end=str(s["end_local"]) if s is not None else None,
            main_window=[rc["main_start"], svc.cfg["experiments"]["main"]["end"]],
            hours=int(s["hours"]) if s is not None else None,
            pct_zero_hours=float(s["pct_zero_hours"]) if s is not None else None,
            mean_kwh=float(s["mean_kwh"]) if s is not None else None,
        ))
    return out


@app.get("/demand/{region}", response_model=list[DemandPoint], tags=["data"])
def demand(region: str = Path(..., openapi_examples={"example": {"value": 'jpl'}}),
           start: Optional[datetime] = Query(None, openapi_examples={"example": {"value": '2019-06-03T00:00:00'}}),
           end: Optional[datetime] = Query(None, openapi_examples={"example": {"value": '2019-06-09T23:00:00'}}),
           limit: int = Query(2000, le=20000)):
    _region(region)
    f = svc.features
    d = f[f.region == region]
    if start:
        d = d[d.hour_local >= pd.Timestamp(start).tz_localize(None)]
    if end:
        d = d[d.hour_local <= pd.Timestamp(end).tz_localize(None)]
    d = d.sort_values("hour_local").head(limit)
    wcols = [c for c in ["temp_c", "humidity", "precip_mm", "cloud_cover", "wind_kmh", "solar_wm2"] if c in d]
    return [
        DemandPoint(hour_local=r.hour_local, kwh=float(r.y), active_sessions=int(r.active_sessions),
                    weather={c: _f(getattr(r, c)) for c in wcols} if wcols else None)
        for r in d.itertuples()
    ]


@app.get("/metrics", tags=["results"])
def metrics():
    return svc.metrics


@app.get("/metrics/{region}", tags=["results"])
def metrics_region(region: str = Path(..., openapi_examples={"example": {"value": 'jpl'}})):
    _region(region)
    m = svc.metrics
    return {
        "region": region,
        "feature_set": m["main"]["feature_set"],
        "weather_available": m["main"]["weather_available"],
        "selected_model": m["main"]["best_model"][region],
        "split": m["main"]["split"][region],
        "main": m["main"]["regions"][region],
        "global_model": {k: v[region] for k, v in m.get("global", {}).items()},
        "full_range_covid": m.get("full_range", {}).get(region),
    }


@app.get("/models/compare", response_model=list[LeaderboardRow], tags=["results"])
def compare(region: str = Query(..., openapi_examples={"example": {"value": 'jpl'}}),
            feature_set: Optional[str] = Query(None, openapi_examples={"example": {"value": 'calendar_lags'}})):
    _region(region)
    fs = feature_set or svc.metrics["main"]["feature_set"]
    r = svc.results
    d = r[(r.experiment == "main") & (r.region == region) & (r.feature_set.isin([fs, "baseline"]))]
    if d.empty:
        raise HTTPException(404, f"no results for feature_set '{fs}'")
    d = d.sort_values("RMSE").reset_index(drop=True)
    sel = svc.metrics["main"]["best_model"][region]["model"]
    return [
        LeaderboardRow(rank=i + 1, model=x.model, kind=x.kind, feature_set=x.feature_set, MAE=x.MAE, RMSE=x.RMSE,
                       R2=x.R2, R2_daytime=_f(x.R2_daytime), WAPE=_f(x.WAPE),
                       is_selected=(x.model == sel and x.feature_set == fs))
        for i, x in enumerate(d.itertuples())
    ]


@app.get("/ablation/{region}", tags=["results"])
def ablation(region: str = Path(..., openapi_examples={"example": {"value": 'jpl'}})):
    _region(region)
    return {"region": region, "model": svc.metrics["main"]["best_model"][region]["model"],
            "steps": svc.ablation[region]}


@app.get("/feature-importance/{region}", response_model=list[FeatureImportance], tags=["results"])
def importance(region: str = Path(..., openapi_examples={"example": {"value": 'jpl'}}),
               model: Optional[str] = Query(None, openapi_examples={"example": {"value": 'random_forest'}}),
               top: int = Query(15, ge=1, le=100)):
    _region(region)
    model = model or svc.metrics["main"]["best_model"][region]["model"]
    imp = svc.importances.get(region, {}).get(model)
    if imp is None:
        raise HTTPException(404, f"no importances for model '{model}'")
    return imp[:top]


@app.get("/forecast/{region}", response_model=list[ForecastPoint], tags=["results"])
def forecast(region: str = Path(..., openapi_examples={"example": {"value": 'jpl'}}),
             start: Optional[datetime] = Query(None, openapi_examples={"example": {"value": '2020-02-03T00:00:00'}}),
             end: Optional[datetime] = Query(None, openapi_examples={"example": {"value": '2020-02-09T23:00:00'}}),
             model: Optional[str] = Query(None, openapi_examples={"example": {"value": 'random_forest'}}),
             feature_set: Optional[str] = None,
             limit: int = Query(5000, le=20000)):
    """Actual vs predicted on the held-out TEST period."""
    _region(region)
    model = model or svc.metrics["main"]["best_model"][region]["model"]
    fs = feature_set or ("baseline" if model in {"persistence", "seasonal_naive_24h", "seasonal_naive_168h",
                                                 "historical_avg_12h"} else svc.metrics["main"]["feature_set"])
    p = svc.predictions
    d = p[(p.region == region) & (p.model == model) & (p.feature_set == fs)]
    if d.empty:
        raise HTTPException(404, f"no predictions for model '{model}' / feature_set '{fs}'")
    if start:
        d = d[d.hour_local >= pd.Timestamp(start).tz_localize(None)]
    if end:
        d = d[d.hour_local <= pd.Timestamp(end).tz_localize(None)]
    d = d.sort_values("hour_local").head(limit)
    return [ForecastPoint(hour_local=r.hour_local, actual=float(r.y), predicted=round(float(r.yhat), 4))
            for r in d.itertuples()]


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
def predict(req: PredictRequest = Body(..., openapi_examples={"example": {"value": {"region": "jpl", "model": "random_forest", "timestamp": "2020-02-05T10:00:00"}}})):
    _region(req.region)
    model = req.model or svc.metrics["main"]["best_model"][req.region]["model"]
    feats = svc.model_features(req.region, model)
    actual = None
    ts = None
    if req.timestamp is not None:
        ts = pd.Timestamp(req.timestamp).tz_localize(None).floor("h")
        f = svc.features
        row = f[(f.region == req.region) & (f.hour_local == ts)]
        if row.empty:
            raise HTTPException(404, f"no history to build features for {ts} in {req.region}")
        r = row.iloc[0]
        values = {c: float(r[c]) for c in feats}
        actual = float(r["y"])
    else:
        values = req.features or {}
    try:
        yhat = svc.predict_row(req.region, model, values)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    return PredictResponse(region=req.region, model=model, hour_local=ts, predicted_kwh=yhat,
                           actual_kwh=actual, features_used=values)


@app.post("/pipeline/run", tags=["pipeline"], status_code=202)
def pipeline_run(req: PipelineRunRequest, background: BackgroundTasks):
    started = svc.start_pipeline(req.quick, req.force_ingest)
    if not started:
        raise HTTPException(409, "pipeline already running")
    return {"started": True, "status_url": "/pipeline/status"}


@app.get("/pipeline/status", tags=["pipeline"])
def pipeline_status():
    st = svc.pipeline_status()
    if st.get("stage") == "done" and not st["running"]:
        svc.reload()
    return st


from fastapi.responses import RedirectResponse


@app.on_event("startup")
def _show_link():
    print("\n  >>> Open the API here:  http://127.0.0.1:8000/docs\n", flush=True)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")



@app.exception_handler(Exception)
async def _any_error(_, exc: Exception):
    import traceback
    traceback.print_exc()
    msg = str(exc)
    lines = [ln.strip() for ln in msg.splitlines() if ln.strip()]
    java = [ln for ln in lines if ln.startswith(("java.", "Caused by", "org.", "py4j.protocol.Py4JError"))
            and ("Exception" in ln or "Error" in ln)]
    other = [ln for ln in lines if "Exception" in ln or "Error" in ln]
    short = (java or other[-1:] or [msg])[0]
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {short[:400]}"})
