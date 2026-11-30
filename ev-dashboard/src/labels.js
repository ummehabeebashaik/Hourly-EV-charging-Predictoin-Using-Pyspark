export const REGIONS = [
  { id: "caltech", name: "Caltech", place: "Pasadena, CA" },
  { id: "jpl", name: "JPL", place: "La Cañada Flintridge, CA" },
  { id: "office_01", name: "Office-01", place: "Silicon Valley, CA" },
];
export const regionName = (id) => REGIONS.find((r) => r.id === id)?.name ?? id;

export const ML_MODELS = ["random_forest", "gbt", "linear", "lasso"];

const MODEL_NAMES = {
  random_forest: "Random Forest",
  gbt: "Gradient-boosted trees",
  linear: "Linear regression",
  lasso: "LASSO",
  persistence: "Persistence (t−1)",
  seasonal_naive_24h: "Same hour yesterday",
  seasonal_naive_168h: "Same hour last week",
  historical_avg_12h: "12-hour average",
};
export const modelName = (m) => MODEL_NAMES[m] ?? m;

const STEP_NAMES = {
  paper_baseline: "12 hourly lags",
  calendar_lags12: "+ calendar features",
  calendar_lags: "+ extended history (proposed)",
};
export const stepName = (s) => STEP_NAMES[s] ?? s;

// Fixed categorical order (validated palette): region colour never changes with filters.
export const COLORS = {
  caltech: "#2a78d6",
  jpl: "#eb6834",
  office_01: "#1baf7a",
  actual: "#2a78d6",
  predicted: "#eb6834",
  ml: "#2a78d6",
  baseline: "#b9b8b3",
  grid: "#e6e5e1",
  axis: "#52514e",
};

export const fmt = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
export const pct = (v, d = 1) => (v === null || v === undefined ? "–" : `${(v * 100).toFixed(d)}%`);
export const shortTime = (iso) => {
  const d = new Date(iso);
  return d.toLocaleString("en-GB", { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" });
};

// R² is shown on a 0–1 scale. A negative R² (model worse than always predicting the mean)
// is displayed as "< 0" instead of a negative number; the true value stays in the tooltip.
export const fmtR2 = (v) => (v === null || v === undefined ? "–" : v < 0 ? "< 0" : Number(v).toFixed(3));
