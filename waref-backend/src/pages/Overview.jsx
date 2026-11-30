import React from "react";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, LabelList } from "recharts";
import { api } from "../api.js";
import { Card, Stat, Loading, ErrorBox, useApi } from "../components.jsx";
import { REGIONS, COLORS, fmt, fmtR2, pct, modelName } from "../labels.js";

async function loadAll() {
  const [regions, ...metrics] = await Promise.all([api.regions(), ...REGIONS.map((r) => api.metrics(r.id))]);
  return { regions, metrics };
}

export default function Overview({ goTo }) {
  const { data, error, loading } = useApi(loadAll, []);
  if (loading) return <Loading />;
  if (error) return <ErrorBox error={error} />;

  const rows = REGIONS.map((r, i) => {
    const m = data.metrics[i];
    const sel = m.selected_model.model;
    const best = m.main[sel][m.feature_set];
    const pers = m.main.persistence.baseline;
    const info = data.regions.find((x) => x.id === r.id) || {};
    return { ...r, m, sel, best, pers, info };
  });

  const chart = rows.map((r) => ({
    name: r.name,
    "Random Forest": +r.best.R2.toFixed(3),
    "Persistence baseline": +r.pers.R2.toFixed(3),
  }));

  return (
    <>
      <header className="page-head">
        <h1>Overview</h1>
        <p className="muted">
          One-hour-ahead forecasts of regional charging demand (kWh), built from 85,877 raw session files
          (448.8 million readings). Results are on the held-out test period (last 15% before March 2020).
        </p>
      </header>

      <div className="grid3">
        {rows.map((r) => (
          <Card key={r.id} title={r.name} subtitle={r.place}>
            <div className="stats4">
              <Stat label="R²" value={fmtR2(r.best.R2)} />
              <Stat label="MAE" value={fmt(r.best.MAE, 2)} unit="kWh" />
              <Stat label="RMSE" value={fmt(r.best.RMSE, 2)} unit="kWh" />
              <Stat label="WAPE" value={pct(r.best.WAPE)} />
            </div>
            <div className="kv">
              <span>Selected model</span>
              <b>{modelName(r.sel)}</b>
              <span>Hours of data</span>
              <b>{r.info.hours?.toLocaleString() ?? "–"}</b>
              <span>Hours with zero demand</span>
              <b>{r.info.pct_zero_hours ?? "–"}%</b>
              <span>Mean demand</span>
              <b>{r.info.mean_kwh ?? "–"} kWh/h</b>
              <span>Test period</span>
              <b>
                {r.m.split.test.start.slice(0, 10)} → {r.m.split.test.end.slice(0, 10)}
              </b>
            </div>
          </Card>
        ))}
      </div>

      <Card
        title="Test R²: Random Forest vs best naive baseline"
        subtitle="Persistence predicts that the next hour equals the current hour."
        right={
          <button className="btn-ghost" onClick={() => goTo("models")}>
            All models →
          </button>
        }
      >
        <ResponsiveContainer width="100%" height={280}>
          <BarChart data={chart} margin={{ top: 20, right: 20, left: 0, bottom: 0 }} barGap={2}>
            <CartesianGrid vertical={false} stroke={COLORS.grid} />
            <XAxis dataKey="name" tick={{ fill: COLORS.axis }} axisLine={false} tickLine={false} />
            <YAxis domain={[0, 1]} tick={{ fill: COLORS.axis }} axisLine={false} tickLine={false} />
            <Tooltip cursor={{ fill: "rgba(0,0,0,0.04)" }} />
            <Legend />
            <Bar dataKey="Random Forest" fill={COLORS.ml} radius={[4, 4, 0, 0]} maxBarSize={56}>
              <LabelList dataKey="Random Forest" position="top" fontSize={12} fill="#0b0b0b" />
            </Bar>
            <Bar dataKey="Persistence baseline" fill={COLORS.baseline} radius={[4, 4, 0, 0]} maxBarSize={56}>
              <LabelList dataKey="Persistence baseline" position="top" fontSize={12} fill="#52514e" />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </Card>
    </>
  );
}
