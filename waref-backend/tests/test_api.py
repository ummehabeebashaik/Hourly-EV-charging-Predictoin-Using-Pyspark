"""API tests. Most need the pipeline artifacts; they are skipped if it has not been run."""
import pytest
from fastapi.testclient import TestClient

from src.api.main import app, svc

client = TestClient(app)
needs_artifacts = pytest.mark.skipif(not svc.ready, reason="run the pipeline first")


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_unknown_region_404():
    assert client.get("/ablation/mars").status_code == 404


def test_predict_validation_422():
    assert client.post("/predict", json={"region": "caltech"}).status_code == 422


@needs_artifacts
def test_regions():
    r = client.get("/regions")
    assert r.status_code == 200 and {x["id"] for x in r.json()} == {"caltech", "jpl", "office_01"}


@needs_artifacts
def test_metrics_and_leaderboard():
    assert client.get("/metrics").status_code == 200
    m = client.get("/metrics/jpl").json()
    assert "selected_model" in m
    lb = client.get("/models/compare", params={"region": "jpl"}).json()
    assert lb[0]["rank"] == 1 and lb == sorted(lb, key=lambda x: x["RMSE"])


@needs_artifacts
def test_forecast_ablation_importance():
    f = client.get("/forecast/caltech", params={"limit": 48}).json()
    assert len(f) == 48 and {"actual", "predicted"} <= set(f[0])
    assert client.get("/ablation/caltech").json()["steps"]
    assert len(client.get("/feature-importance/caltech", params={"top": 5}).json()) == 5
    assert client.get("/demand/caltech", params={"limit": 24}).status_code == 200


@needs_artifacts
def test_predict_by_timestamp():
    test_start = svc.metrics["main"]["split"]["caltech"]["test"]["start"]
    r = client.post("/predict", json={"region": "caltech", "timestamp": test_start})
    assert r.status_code == 200, r.text
    assert r.json()["predicted_kwh"] >= 0
