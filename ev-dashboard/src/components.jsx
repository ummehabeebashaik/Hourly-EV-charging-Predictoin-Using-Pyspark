import React from "react";
import { REGIONS } from "./labels.js";

export function Card({ title, subtitle, children, right }) {
  return (
    <section className="card">
      {(title || right) && (
        <div className="card-head">
          <div>
            {title && <h3>{title}</h3>}
            {subtitle && <p className="muted">{subtitle}</p>}
          </div>
          {right}
        </div>
      )}
      {children}
    </section>
  );
}

export function Stat({ label, value, unit, hint }) {
  return (
    <div className="stat">
      <div className="stat-label">{label}</div>
      <div className="stat-value">
        {value}
        {unit && <span className="stat-unit"> {unit}</span>}
      </div>
      {hint && <div className="stat-hint">{hint}</div>}
    </div>
  );
}

export function RegionSelect({ value, onChange }) {
  return (
    <div className="seg" role="tablist">
      {REGIONS.map((r) => (
        <button key={r.id} className={value === r.id ? "seg-on" : ""} onClick={() => onChange(r.id)}>
          {r.name}
        </button>
      ))}
    </div>
  );
}

export function Loading({ text = "Loading…" }) {
  return <div className="state">{text}</div>;
}

export function ErrorBox({ error }) {
  if (!error) return null;
  return (
    <div className="error">
      <strong>Could not load data.</strong> {String(error.message || error)}
      <div className="muted small">Check that the backend is running: uvicorn src.api.main:app --port 8000</div>
    </div>
  );
}

export function useApi(fn, deps) {
  const key = JSON.stringify(deps);
  const [state, setState] = React.useState({ key: null, data: null, error: null });
  React.useEffect(() => {
    let alive = true;
    fn()
      .then((data) => alive && setState({ key, data, error: null }))
      .catch((error) => alive && setState({ key, data: null, error }));
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  if (state.key !== key) return { data: null, error: null, loading: true };
  return { data: state.data, error: state.error, loading: false };
}
