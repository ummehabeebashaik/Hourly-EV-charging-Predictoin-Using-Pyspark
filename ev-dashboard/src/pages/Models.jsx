import React from "react";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell, LabelList } from "recharts";
import { api } from "../api.js";
import { Card, RegionSelect, Loading, ErrorBox, useApi } from "../components.jsx";
import { COLORS, fmt, fmtR2, pct, modelName, regionName } from "../labels.js";

export default function Models({ region, setRegion }) {
  const [metric, setMetric] = React.useState("MAE");
  const { data, error, loading } = useApi(() => api.compare(region), [region]);

  const chart = data
    ? [...data].sort((a, b) => (metric === "R2" ? b.R2 - a.R2 : a[metric] - b[metric])).map((r) => ({
        name: modelName(r.model),
        value: metric === "R2" ? Math.max(0, +r.R2.toFixed(3)) : +r[metric].toFixed(3),
        label: metric === "R2" ? fmtR2(r.R2) : +r[metric].toFixed(3),
        kind: r.kind,
      }))
    : [];

  return (
    <>
      <header className="page-head">
        <h1>Model comparison</h1>
        <p className="muted">
          Four Spark MLlib models (blue) and four naive baselines (grey) on the same test hours. The selected model was
          chosen on validation RMSE, not on the test set.
        </p>
      </header>
      <div className="toolbar">
        <RegionSelect value={region} onChange={setRegion} />
        <div className="seg">
          {["MAE", "RMSE", "R2", "WAPE"].map((m) => (
            <button key={m} className={metric === m ? "seg-on" : ""} onClick={() => setMetric(m)}>
              {m === "R2" ? "R²" : m}
            </button>
          ))}
        </div>
      </div>
      <ErrorBox error={error} />
      {loading ? (
        <Loading />
      ) : (
        data && (
          <>
            <Card title={`${regionName(region)} — test ${metric === "R2" ? "R²" : metric}`} subtitle={metric === "R2" ? "Higher is better" : "Lower is better"}>
              <ResponsiveContainer width="100%" height={340}>
                <BarChart data={chart} layout="vertical" margin={{ top: 0, right: 60, left: 20, bottom: 0 }}>
                  <CartesianGrid horizontal={false} stroke={COLORS.grid} />
                  <XAxis type="number" tick={{ fill: COLORS.axis, fontSize: 12 }} domain={metric === "R2" ? [0, 1] : [0, "auto"]} />
                  <YAxis type="category" dataKey="name" width={170} tick={{ fill: COLORS.axis, fontSize: 13 }} axisLine={false} tickLine={false} />
                  <Tooltip cursor={{ fill: "rgba(0,0,0,0.04)" }} />
                  <Bar dataKey="value" name={metric} radius={[0, 4, 4, 0]} maxBarSize={26}>
                    {chart.map((c) => (
                      <Cell key={c.name} fill={c.kind === "ml" ? COLORS.ml : COLORS.baseline} />
                    ))}
                    <LabelList dataKey="label" position="right" fontSize={12} fill="#0b0b0b" />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </Card>
            <Card title="Leaderboard (sorted by RMSE)">
              <table className="table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Model</th>
                    <th>Type</th>
                    <th className="num">MAE (kWh)</th>
                    <th className="num">RMSE (kWh)</th>
                    <th className="num">R²</th>
                    <th className="num">WAPE</th>
                  </tr>
                </thead>
                <tbody>
                  {data.map((r) => (
                    <tr key={r.model} className={r.is_selected ? "row-sel" : ""}>
                      <td>{r.rank}</td>
                      <td>
                        {modelName(r.model)} {r.is_selected && <span className="tag">selected</span>}
                      </td>
                      <td>{r.kind === "ml" ? "ML model" : "Naive baseline"}</td>
                      <td className="num">{fmt(r.MAE, 2)}</td>
                      <td className="num">{fmt(r.RMSE, 2)}</td>
                      <td className="num">{fmtR2(r.R2)}</td>
                      <td className="num">{pct(r.WAPE)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="muted small">
                R² is shown on a 0–1 scale. "&lt; 0" means the method is worse than always predicting the average demand.
              </p>
            </Card>
          </>
        )
      )}
    </>
  );
}
