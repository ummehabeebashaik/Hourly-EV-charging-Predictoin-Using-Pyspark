import React from "react";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from "recharts";
import { api } from "../api.js";
import { Card, Stat, RegionSelect, Loading, ErrorBox, useApi } from "../components.jsx";
import { COLORS, fmt, shortTime, modelName, regionName, ML_MODELS } from "../labels.js";

const MODELS = [...ML_MODELS, "persistence"];

export default function Forecast({ region, setRegion }) {
  const [model, setModel] = React.useState("random_forest");
  const [week, setWeek] = React.useState(0);
  const all = useApi(() => api.forecast(region, model), [region, model]);

  React.useEffect(() => setWeek(0), [region]);

  const weeks = all.data ? Math.max(1, Math.ceil(all.data.length / 168)) : 1;
  const w = Math.min(week, weeks - 1);
  const slice = all.data ? all.data.slice(w * 168, w * 168 + 168) : [];
  const mae = slice.length ? slice.reduce((s, d) => s + Math.abs(d.actual - d.predicted), 0) / slice.length : null;
  const tot = slice.reduce((s, d) => s + d.actual, 0);

  return (
    <>
      <header className="page-head">
        <h1>Actual vs predicted</h1>
        <p className="muted">One-hour-ahead predictions on the held-out test period, one week at a time.</p>
      </header>
      <div className="toolbar">
        <RegionSelect value={region} onChange={setRegion} />
        <select value={model} onChange={(e) => setModel(e.target.value)}>
          {MODELS.map((m) => (
            <option key={m} value={m}>
              {modelName(m)}
            </option>
          ))}
        </select>
        <div className="pager">
          <button disabled={w === 0} onClick={() => setWeek(w - 1)}>
            ← Previous
          </button>
          <span>
            Week {w + 1} of {weeks}
          </span>
          <button disabled={w >= weeks - 1} onClick={() => setWeek(w + 1)}>
            Next →
          </button>
        </div>
      </div>
      <ErrorBox error={all.error} />
      {all.loading ? (
        <Loading />
      ) : (
        slice.length > 0 && (
          <>
            <div className="stats4 band">
              <Stat label="Period" value={`${shortTime(slice[0].hour_local).slice(0, 6)} – ${shortTime(slice[slice.length - 1].hour_local).slice(0, 6)}`} />
              <Stat label="MAE this week" value={fmt(mae, 2)} unit="kWh" />
              <Stat label="Actual energy" value={fmt(tot, 0)} unit="kWh" />
              <Stat label="Test hours (all weeks)" value={all.data.length} />
            </div>
            <Card title={`${regionName(region)} — ${modelName(model)}`}>
              <ResponsiveContainer width="100%" height={360}>
                <LineChart data={slice} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
                  <CartesianGrid vertical={false} stroke={COLORS.grid} />
                  <XAxis dataKey="hour_local" tickFormatter={shortTime} minTickGap={60} tick={{ fill: COLORS.axis, fontSize: 12 }} />
                  <YAxis tick={{ fill: COLORS.axis, fontSize: 12 }} axisLine={false} tickLine={false} unit=" kWh" width={70} />
                  <Tooltip labelFormatter={shortTime} formatter={(v, n) => [`${fmt(v, 2)} kWh`, n]} />
                  <Legend />
                  <Line type="monotone" dataKey="actual" name="Actual" stroke={COLORS.actual} strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="predicted" name="Predicted" stroke={COLORS.predicted} strokeWidth={2} strokeDasharray="5 3" dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </Card>
          </>
        )
      )}
    </>
  );
}
