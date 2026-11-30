import React from "react";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, LabelList } from "recharts";
import { api } from "../api.js";
import { Card, RegionSelect, Loading, ErrorBox, useApi } from "../components.jsx";
import { COLORS, fmt, fmtR2, pct, stepName, regionName } from "../labels.js";

export default function Ablation({ region, setRegion }) {
  const { data, error, loading } = useApi(() => api.ablation(region), [region]);
  const steps = data ? data.steps.filter((s) => s.status === "ok") : [];
  const base = steps[0];
  const chart = steps.map((s) => ({ name: stepName(s.step), MAE: +s.MAE.toFixed(3) }));

  return (
    <>
      <header className="page-head">
        <h1>Ablation study</h1>
        <p className="muted">
          The tuned Random Forest is kept fixed and one feature group is added at a time, starting from the past 12 hours
          of demand.
        </p>
      </header>
      <div className="toolbar">
        <RegionSelect value={region} onChange={setRegion} />
      </div>
      <ErrorBox error={error} />
      {loading ? (
        <Loading />
      ) : (
        steps.length > 0 && (
          <>
            <Card title={`${regionName(region)} — test MAE after each step`} subtitle="Lower is better">
              <ResponsiveContainer width="100%" height={300}>
                <BarChart data={chart} margin={{ top: 24, right: 20, left: 0, bottom: 0 }}>
                  <CartesianGrid vertical={false} stroke={COLORS.grid} />
                  <XAxis dataKey="name" tick={{ fill: COLORS.axis, fontSize: 13 }} axisLine={false} tickLine={false} />
                  <YAxis tick={{ fill: COLORS.axis, fontSize: 12 }} axisLine={false} tickLine={false} unit=" kWh" width={70} />
                  <Tooltip cursor={{ fill: "rgba(0,0,0,0.04)" }} formatter={(v) => [`${fmt(v, 3)} kWh`, "MAE"]} />
                  <Bar dataKey="MAE" fill={COLORS.ml} radius={[4, 4, 0, 0]} maxBarSize={80}>
                    <LabelList dataKey="MAE" position="top" fontSize={12} fill="#0b0b0b" />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </Card>
            <Card title="Step-by-step results">
              <table className="table">
                <thead>
                  <tr>
                    <th>Input</th>
                    <th className="num">Features</th>
                    <th className="num">MAE (kWh)</th>
                    <th className="num">RMSE (kWh)</th>
                    <th className="num">R²</th>
                    <th className="num">WAPE</th>
                    <th className="num">MAE vs 12 lags</th>
                  </tr>
                </thead>
                <tbody>
                  {steps.map((s) => (
                    <tr key={s.step}>
                      <td>{stepName(s.step)}</td>
                      <td className="num">{s.n_features}</td>
                      <td className="num">{fmt(s.MAE, 3)}</td>
                      <td className="num">{fmt(s.RMSE, 3)}</td>
                      <td className="num">{fmtR2(s.R2)}</td>
                      <td className="num">{pct(s.WAPE)}</td>
                      <td className="num">{s === base ? "–" : `${(((s.MAE - base.MAE) / base.MAE) * 100).toFixed(1)}%`}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Card>
          </>
        )
      )}
    </>
  );
}
