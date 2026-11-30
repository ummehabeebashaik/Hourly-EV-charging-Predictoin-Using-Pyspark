"""Pre-fill the Swagger (/docs) boxes with ready-to-run example values.
Run once from the waref-backend folder:   python fill_examples.py
"""
from pathlib import Path

p = Path("src/api/main.py")
s = p.read_text(encoding="utf-8")
if "openapi_examples" in s:
    print("Examples are already added - nothing to do.")
    raise SystemExit

def ex(v):
    return '{"example": {"value": %r}}' % v

R = f'Path(..., openapi_examples={ex("jpl")})'
REPL = [
    ("from fastapi import BackgroundTasks, FastAPI, HTTPException, Query",
     "from fastapi import BackgroundTasks, Body, FastAPI, HTTPException, Path, Query"),
    # /demand
    ("def demand(region: str, start: Optional[datetime] = None, end: Optional[datetime] = None,\n           limit: int = Query(2000, le=20000)):",
     f"def demand(region: str = {R},\n           start: Optional[datetime] = Query(None, openapi_examples={ex('2019-06-03T00:00:00')}),\n           end: Optional[datetime] = Query(None, openapi_examples={ex('2019-06-09T23:00:00')}),\n           limit: int = Query(2000, le=20000)):"),
    # /metrics/{region}
    ("def metrics_region(region: str):", f"def metrics_region(region: str = {R}):"),
    # /models/compare
    ("def compare(region: str, feature_set: Optional[str] = None):",
     f"def compare(region: str = Query(..., openapi_examples={ex('jpl')}),\n            feature_set: Optional[str] = Query(None, openapi_examples={ex('calendar_lags')})):"),
    # /ablation
    ("def ablation(region: str):", f"def ablation(region: str = {R}):"),
    # /feature-importance
    ("def importance(region: str, model: Optional[str] = None, top: int = Query(15, ge=1, le=100)):",
     f"def importance(region: str = {R},\n               model: Optional[str] = Query(None, openapi_examples={ex('random_forest')}),\n               top: int = Query(15, ge=1, le=100)):"),
    # /forecast
    ("def forecast(region: str, start: Optional[datetime] = None, end: Optional[datetime] = None,\n             model: Optional[str] = None, feature_set: Optional[str] = None,",
     f"def forecast(region: str = {R},\n             start: Optional[datetime] = Query(None, openapi_examples={ex('2020-02-03T00:00:00')}),\n             end: Optional[datetime] = Query(None, openapi_examples={ex('2020-02-09T23:00:00')}),\n             model: Optional[str] = Query(None, openapi_examples={ex('random_forest')}),\n             feature_set: Optional[str] = None,"),
    # /predict
    ("def predict(req: PredictRequest):",
     "def predict(req: PredictRequest = Body(..., openapi_examples={\"example\": {\"value\": "
     "{\"region\": \"jpl\", \"model\": \"random_forest\", \"timestamp\": \"2020-02-05T10:00:00\"}}})):"),
]
missing = []
for old, new in REPL:
    if old in s:
        s = s.replace(old, new, 1)
    else:
        missing.append(old.split("(")[0])
p.write_text(s, encoding="utf-8")
print("Done. Examples added." if not missing else f"Done, but these were not found: {missing}")
