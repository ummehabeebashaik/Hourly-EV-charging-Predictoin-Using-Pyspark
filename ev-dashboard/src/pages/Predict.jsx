import React from "react";
import { api } from "../api.js";
import { Card, Stat, RegionSelect, ErrorBox } from "../components.jsx";
import { fmt, modelName, regionName, ML_MODELS } from "../labels.js";

export default function Predict({ region, setRegion }) {
  const [model, setModel] = React.useState("random_forest");
  const [day, setDay] = React.useState("2020-02-05");
  const [hour, setHour] = React.useState(10);
  const ts = `${day}T${String(hour).padStart(2, "0")}:00`;
  const [busy, setBusy] = React.useState(false);
  const [res, setRes] = React.useState(null);
  const [err, setErr] = React.useState(null);
  const [showFeat, setShowFeat] = React.useState(false);

  const run = async () => {
    setBusy(true);
    setErr(null);
    setRes(null);
    try {
      setRes(await api.predict({ region, model, timestamp: ts }));
    } catch (e) {
      setErr(e);
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <header className="page-head">
        <h1>Live prediction</h1>
        <p className="muted">
          Pick a region and an hour. The backend builds the 33 features from the history before that hour and runs the
          saved Spark MLlib model. The first prediction takes 30–60 seconds while Spark starts.
        </p>
      </header>
      <Card title="Request">
        <div className="form">
          <div>
            <div className="field-label">Region</div>
            <RegionSelect value={region} onChange={setRegion} />
          </div>
          <label>
            <div className="field-label">Model</div>
            <select value={model} onChange={(e) => setModel(e.target.value)}>
              {ML_MODELS.map((m) => (
                <option key={m} value={m}>
                  {modelName(m)}
                </option>
              ))}
            </select>
          </label>
          <label>
            <div className="field-label">Date</div>
            <input type="date" value={day} min="2018-11-01" max="2020-11-30" onChange={(e) => setDay(e.target.value)} />
          </label>
          <label>
            <div className="field-label">Hour (local time)</div>
            <select value={hour} onChange={(e) => setHour(Number(e.target.value))}>
              {Array.from({ length: 24 }, (_, h) => (
                <option key={h} value={h}>
                  {String(h).padStart(2, "0")}:00
                </option>
              ))}
            </select>
          </label>
          <button className="btn" onClick={run} disabled={busy}>
            {busy ? "Predicting…" : "Predict"}
          </button>
        </div>
      </Card>
      <ErrorBox error={err} />
      {busy && <div className="state">Running the Spark model… (the first call can take up to a minute)</div>}
      {res && (
        <Card title={`${regionName(res.region)} · ${new Date(res.hour_local).toLocaleString("en-GB", { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" })}`} subtitle={modelName(res.model)}>
          <div className="stats4">
            <Stat label="Predicted demand" value={fmt(res.predicted_kwh, 2)} unit="kWh" />
            <Stat label="Actual demand" value={fmt(res.actual_kwh, 2)} unit="kWh" />
            <Stat label="Absolute error" value={res.actual_kwh == null ? "–" : fmt(Math.abs(res.predicted_kwh - res.actual_kwh), 2)} unit="kWh" />
            <Stat label="Features used" value={Object.keys(res.features_used).length} />
          </div>
          <button className="btn-ghost" onClick={() => setShowFeat(!showFeat)}>
            {showFeat ? "Hide" : "Show"} feature values
          </button>
          {showFeat && (
            <div className="feat-grid">
              {Object.entries(res.features_used).map(([k, v]) => (
                <div key={k}>
                  <code>{k}</code>
                  <span>{fmt(v, 3)}</span>
                </div>
              ))}
            </div>
          )}
        </Card>
      )}
    </>
  );
}
