"""Pydantic schemas for the WAREF API."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator

ModelName = Literal["linear", "lasso", "random_forest", "gbt"]


class Health(BaseModel):
    status: str
    pipeline_stage: Optional[str] = None
    artifacts_ready: bool
    versions: dict[str, str]


class Region(BaseModel):
    id: str
    label: str
    lat: float
    lon: float
    sites: list[str]
    data_start: Optional[str] = None
    data_end: Optional[str] = None
    main_window: list[str]
    hours: Optional[int] = None
    pct_zero_hours: Optional[float] = None
    mean_kwh: Optional[float] = None


class DemandPoint(BaseModel):
    hour_local: datetime
    kwh: float
    active_sessions: int
    weather: Optional[dict[str, Optional[float]]] = None


class LeaderboardRow(BaseModel):
    rank: int
    model: str
    kind: str
    feature_set: str
    MAE: float
    RMSE: float
    R2: float
    R2_daytime: Optional[float] = None
    WAPE: Optional[float] = None
    is_selected: bool = False


class ForecastPoint(BaseModel):
    hour_local: datetime
    actual: float
    predicted: float


class FeatureImportance(BaseModel):
    feature: str
    importance: float


class PredictRequest(BaseModel):
    region: str = Field(examples=["caltech"])
    model: Optional[ModelName] = Field(None, description="defaults to the region's selected model")
    timestamp: Optional[datetime] = Field(
        None, description="local time (America/Los_Angeles) of the hour to forecast; features are built from history"
    )
    features: Optional[dict[str, float]] = Field(None, description="explicit feature values (all model features)")

    @model_validator(mode="after")
    def one_of(self) -> "PredictRequest":
        if (self.timestamp is None) == (self.features is None):
            raise ValueError("provide exactly one of `timestamp` or `features`")
        return self


class PredictResponse(BaseModel):
    region: str
    model: str
    hour_local: Optional[datetime] = None
    predicted_kwh: float
    actual_kwh: Optional[float] = None
    features_used: dict[str, Any]


class PipelineRunRequest(BaseModel):
    quick: bool = Field(False, description="tiny grids (smoke test)")
    force_ingest: bool = False
