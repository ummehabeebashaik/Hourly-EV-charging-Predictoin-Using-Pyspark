# EV Charging Demand Forecasting – Dashboard (React)

React + Vite + Recharts frontend for the PySpark backend.

Pages: Overview · Hourly demand · Model comparison · Actual vs predicted · Ablation study ·
Feature importance · Live prediction · Robustness.

## Requirements
* Node.js 18 or newer (`node -v`)
* The backend running on port 8000 (`uvicorn src.api.main:app --reload --port 8000`)

## Run
```bash
npm install        # first time only
npm run dev        # opens http://localhost:5173
```
The dev server forwards every `/api/...` request to `http://127.0.0.1:8000`, so no CORS setup is needed.
