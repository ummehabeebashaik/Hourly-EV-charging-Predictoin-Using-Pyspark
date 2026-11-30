import React from "react";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from "recharts";
import { api } from "../api.js";
import { Card, Stat, RegionSelect, Loading, ErrorBox, useApi } from "../components.jsx";
import { COLORS, fmt, shortTime, regionName } from "../labels.js";

export default function Demand({ region, setRegion }) {
  const [start, setStart] = React.useState("2019-06-03");
  const [end, setEnd] = React.useState("2019-06-09");
  const { data, error, loading } = useApi(
    () => api.demand(region, `${start}T00:00`, `${end}T23:00`),
    [region, start, end]
  );

  const total = data ? data.reduce((s, d) => s + d.kwh, 0) : 0;
  const peak = data && data.length ? data.reduce((a, b) => (b.kwh > a.kwh ? b : a)) : null;
  const zero = data ? data.filter((d) => d.kwh === 0).length : 0;

  return (
    <>
      <header className="page-head">
        <h1>Hourly demand</h1>
        <p className="muted">Energy delivered per hour (kWh), summed over all chargers in the region, in local time.</p>
      </header>
      <div className="toolbar">
        <RegionSelect value={region} onChange={setRegion} />
        <label>
          From <input type="date" value={start} min="2018-10-01" max="2020-11-30" onChange={(e) => setStart(e.target.value)} />
        </label>
        <label>
          To <input type="date" value={end} min="2018-10-01" max="2020-11-30" onChange={(e) => setEnd(e.target.value)} />
        </label>
      </div>
      <ErrorBox error={error} />
      {loading ? (
        <Loading />
      ) : (
        data && (
          <>
            <div className="stats4 band">
              <Stat label="Hours shown" value={data.length} />
              <Stat label="Total energy" value={fmt(total, 0)} unit="kWh" />
              <Stat label="Peak hour" value={peak ? fmt(peak.kwh, 1) : "–"} unit="kWh" hint={peak ? shortTime(peak.hour_local) : ""} />
              <Stat label="Zero-demand hours" value={data.length ? `${Math.round((zero / data.length) * 100)}%` : "–"} />
            </div>
            <Card title={`${regionName(region)} — hourly charging demand`}>
              {data.length === 0 ? (
                <div className="state">No data in this date range.</div>
              ) : (
                <ResponsiveContainer width="100%" height={340}>
                  <LineChart data={data} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
                    <CartesianGrid vertical={false} stroke={COLORS.grid} />
                    <XAxis dataKey="hour_local" tickFormatter={shortTime} minTickGap={60} tick={{ fill: COLORS.axis, fontSize: 12 }} />
                    <YAxis tick={{ fill: COLORS.axis, fontSize: 12 }} axisLine={false} tickLine={false} unit=" kWh" width={70} />
                    <Tooltip labelFormatter={shortTime} formatter={(v) => [`${fmt(v, 2)} kWh`, "Demand"]} />
                    <Line type="monotone" dataKey="kwh" stroke={COLORS[region]} strokeWidth={2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              )}
            </Card>
          </>
        )
      )}
    </>
  );
}
