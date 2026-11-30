import React from "react";
import { api } from "./api.js";
import Overview from "./pages/Overview.jsx";
import Demand from "./pages/Demand.jsx";
import Models from "./pages/Models.jsx";
import Forecast from "./pages/Forecast.jsx";
import Ablation from "./pages/Ablation.jsx";
import Features from "./pages/Features.jsx";
import Predict from "./pages/Predict.jsx";
import Robustness from "./pages/Robustness.jsx";

const PAGES = [
  { id: "overview", label: "Overview", el: Overview },
  { id: "demand", label: "Hourly demand", el: Demand },
  { id: "models", label: "Model comparison", el: Models },
  { id: "forecast", label: "Actual vs predicted", el: Forecast },
  { id: "ablation", label: "Ablation study", el: Ablation },
  { id: "features", label: "Feature importance", el: Features },
  { id: "predict", label: "Live prediction", el: Predict },
  { id: "robustness", label: "Robustness", el: Robustness },
];

export default function App() {
  const [page, setPage] = React.useState("overview");
  const [region, setRegion] = React.useState("jpl");
  const [health, setHealth] = React.useState(null);

  React.useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth({ status: "down" }));
  }, []);

  const Page = PAGES.find((p) => p.id === page).el;
  const ok = health && health.status === "ok";

  return (
    <div className="layout">
      <aside className="side">
        <div className="brand">
          <div className="brand-title">EV Charging Demand</div>
          <div className="brand-sub">Hourly forecasting with PySpark</div>
        </div>
        <nav>
          {PAGES.map((p) => (
            <button key={p.id} className={page === p.id ? "nav nav-on" : "nav"} onClick={() => setPage(p.id)}>
              {p.label}
            </button>
          ))}
        </nav>
        <div className="side-foot">
          <span className={ok ? "dot dot-ok" : "dot dot-bad"} />
          {health === null ? "Checking API…" : ok ? "API connected" : "API not reachable"}
          {ok && <div className="muted small">PySpark {health.versions?.pyspark}</div>}
        </div>
      </aside>
      <main className="main">
        <Page region={region} setRegion={setRegion} goTo={setPage} />
        <footer className="foot muted small">
          ACN-Data-Static · Caltech, JPL, Office-01 (2018–2020) · Spark MLlib models · DSC 502 Big Data Analytics, SRM
          University–AP
        </footer>
      </main>
    </div>
  );
}
