import React from "react";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, LabelList } from "recharts";
import { api } from "../api.js";
import { Card, RegionSelect, Loading, ErrorBox, useApi } from "../components.jsx";
import { COLORS, modelName, regionName, ML_MODELS } from "../labels.js";

export default function Features({ region, setRegion }) {
  const [model, setModel] = React.useState("random_forest");
  const { data, error, loading } = useApi(() => api.importance(region, model, 15), [region, model]);
  const linear = model === "linear" || model === "lasso";
  const chart = data ? data.map((d) => ({ feature: d.feature, value: +d.importance.toFixed(4) })) : [];

  return (
    <>
      <header className="page-head">
        <h1>Feature importance</h1>
        <p className="muted">
          {linear
            ? "Absolute standardised coefficients of the linear model."
            : "Impurity-based importance from the tree model (sums to 1 over all 33 features)."}{" "}
          Showing the top 15 features.
        </p>
      </header>
      <div className="toolbar">
        <RegionSelect value={region} onChange={setRegion} />
        <select value={model} onChange={(e) => setModel(e.target.value)}>
          {ML_MODELS.map((m) => (
            <option key={m} value={m}>
              {modelName(m)}
            </option>
          ))}
        </select>
      </div>
      <ErrorBox error={error} />
      {loading ? (
        <Loading />
      ) : (
        data && (
          <Card title={`${regionName(region)} — ${modelName(model)}`}>
            <ResponsiveContainer width="100%" height={460}>
              <BarChart data={chart} layout="vertical" margin={{ top: 0, right: 60, left: 20, bottom: 0 }}>
                <CartesianGrid horizontal={false} stroke={COLORS.grid} />
                <XAxis type="number" tick={{ fill: COLORS.axis, fontSize: 12 }} />
                <YAxis type="category" dataKey="feature" width={150} tick={{ fill: COLORS.axis, fontSize: 12, fontFamily: "ui-monospace, Consolas, monospace" }} axisLine={false} tickLine={false} />
                <Tooltip cursor={{ fill: "rgba(0,0,0,0.04)" }} />
                <Bar dataKey="value" name="Importance" fill={COLORS.ml} radius={[0, 4, 4, 0]} maxBarSize={20}>
                  <LabelList dataKey="value" position="right" fontSize={11} fill="#0b0b0b" />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
            <p className="muted small">
              lag_k = demand k hours ago · sess_lag_k = active sessions k hours ago · roll_mean_k / roll_std_k = rolling
              statistics over the past k hours · *_sin / *_cos = cyclic calendar encodings.
            </p>
          </Card>
        )
      )}
    </>
  );
}
