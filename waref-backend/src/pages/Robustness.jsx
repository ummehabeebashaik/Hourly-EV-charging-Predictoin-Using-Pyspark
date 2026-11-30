import React from "react";
import { api } from "../api.js";
import { Card, Loading, ErrorBox, useApi } from "../components.jsx";
import { REGIONS, fmt, fmtR2 } from "../labels.js";

const load = () => Promise.all(REGIONS.map((r) => api.metrics(r.id)));

export default function Robustness() {
  const { data, error, loading } = useApi(load, []);
  if (loading) return <Loading />;
  if (error) return <ErrorBox error={error} />;

  const rows = REGIONS.map((r, i) => {
    const m = data[i];
    const sel = m.selected_model.model;
    const reg = m.main[sel][m.feature_set];
    const glob = m.global_model?.random_forest;
    const cov = m.full_range_covid;
    return { r, reg, glob, cov };
  });

  return (
    <>
      <header className="page-head">
        <h1>Robustness</h1>
        <p className="muted">Two extra checks: one global model for all regions, and a test period during COVID-19.</p>
      </header>
      <Card title="Regional models vs one global model" subtitle="The global Random Forest is trained on all three regions together, with the region as an input.">
        <table className="table">
          <thead>
            <tr>
              <th>Region</th>
              <th className="num">Regional R²</th>
              <th className="num">Global R²</th>
              <th className="num">Regional MAE (kWh)</th>
              <th className="num">Global MAE (kWh)</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ r, reg, glob }) => (
              <tr key={r.id}>
                <td>{r.name}</td>
                <td className="num">{fmtR2(reg.R2)}</td>
                <td className="num">{fmtR2(glob?.R2)}</td>
                <td className="num">{fmt(reg.MAE, 2)}</td>
                <td className="num">{fmt(glob?.MAE, 2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
      <Card title="COVID-19 period test" subtitle="Model trained on the full range (to Nov 2020) with a COVID flag; the test set falls in the post-March 2020 period.">
        <table className="table">
          <thead>
            <tr>
              <th>Region</th>
              <th>Test period</th>
              <th className="num">Random Forest R²</th>
              <th className="num">Baseline R² (last week)</th>
              <th className="num">Random Forest MAE (kWh)</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ r, cov }) => (
              <tr key={r.id}>
                <td>{r.name}</td>
                <td>{cov ? `${cov.test_start.slice(0, 10)} → ${cov.test_end.slice(0, 10)}` : "–"}</td>
                <td className="num">{fmtR2(cov?.model_metrics?.R2)}</td>
                <td className="num">{fmtR2(cov?.seasonal_naive_168h?.R2)}</td>
                <td className="num">{fmt(cov?.model_metrics?.MAE, 2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted small">Accuracy drops when demand collapses in March 2020, but stays above the naive baseline in every region. "&lt; 0" means R² below zero (worse than predicting the average).</p>
      </Card>
    </>
  );
}
