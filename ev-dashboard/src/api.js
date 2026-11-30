// All calls go through the Vite proxy (/api -> http://127.0.0.1:8000).
const BASE = "/api";

async function request(path, options = {}) {
  const res = await fetch(BASE + path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const text = await res.text();
  let body;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    body = text;
  }
  if (!res.ok) {
    const detail = body && body.detail ? body.detail : res.statusText;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return body;
}

const qs = (params) => {
  const p = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== "") p.append(k, v);
  });
  const s = p.toString();
  return s ? `?${s}` : "";
};

export const api = {
  health: () => request("/health"),
  regions: () => request("/regions"),
  metrics: (region) => request(`/metrics/${region}`),
  demand: (region, start, end) => request(`/demand/${region}${qs({ start, end, limit: 5000 })}`),
  compare: (region, featureSet) => request(`/models/compare${qs({ region, feature_set: featureSet })}`),
  ablation: (region) => request(`/ablation/${region}`),
  importance: (region, model, top = 15) => request(`/feature-importance/${region}${qs({ model, top })}`),
  forecast: (region, model, start, end) => request(`/forecast/${region}${qs({ model, start, end })}`),
  predict: (body) => request("/predict", { method: "POST", body: JSON.stringify(body) }),
};
