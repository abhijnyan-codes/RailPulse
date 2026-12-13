
import { useState } from "react";
import Plotly from "plotly.js-basic-dist-min";
import createPlotlyComponent from "react-plotly.js/factory";
import { api, useApi } from "./api";
import Heatmap from "./Heatmap";

const Plot = createPlotlyComponent(Plotly);

export const COLORS = [
  "#B3262E",
  "#1F4E79",
  "#4A5568",
  "#C2703D",
  "#4C8C5A"
];

const DIMS = [
  "Month",
  "Weekday",
  "Hour",
  "Stop number",
  "Station",
  "Delay category",
  "Origin delay band"
];

const NUMERIC_X = ["Hour", "Stop number", "Arrival delay (min)"];

const ORDERS = {
  Weekday: [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
  ],
  "Delay category": [
    "Early",
    "On time (0-15)",
    "Minor (16-60)",
    "Major (61-180)",
    "Severe (180+)"
  ],
  "Origin delay band": [
    "On time or early",
    "1-15 min late",
    "16-60 min late",
    "Over 60 min late"
  ]
};

const METRICS = {
  punct: "Punctuality, all stops (%)",
  dest: "Destination punctuality (%)",
  avg: "Average delay (min)",
  med: "Median delay (min)",
  p90: "P90 delay (min)",
  arrivals: "Arrivals",
  journeys: "Journeys",
  share: "Share of arrivals (%)"
};

const TYPES = [
  "Line",
  "Bar",
  "Horizontal bar",
  "Histogram",
  "Heatmap"
];

const PERIODS = [
  { value: "full", label: "Full period" },
  { value: "complete", label: "Complete months (Mar 2025 – Jan 2026)" },
  { value: "last6", label: "Last 6 months" },
  { value: "last3", label: "Last 3 months" }
];

const PRESETS = {
  "Monthly punctuality trend": ["Month", "punct", "Line"],
  "Monthly average delay": ["Month", "avg", "Bar"],
  "Punctuality by weekday": ["Weekday", "punct", "Bar"],
  "Punctuality by scheduled arrival hour": ["Hour", "punct", "Bar"],
  "Average delay along the route": ["Stop number", "avg", "Line"],
  "Station comparison": ["Station", "avg", "Horizontal bar"],
  "Delay category split": ["Delay category", "arrivals", "Bar"],
  "Delay distribution": ["Arrival delay (min)", "arrivals", "Histogram"],
  "Destination punctuality by origin delay": ["Origin delay band", "dest", "Bar"]
};

function metricsFor(x, type) {
  if (type === "Heatmap") return ["punct"];
  if (type === "Histogram") return ["arrivals"];
  if (x === "Delay category") return ["arrivals", "share"];

  const m = ["punct", "avg", "med", "p90", "arrivals"];

  if (["Month", "Weekday", "Hour", "Origin delay band", "Train"].includes(x)) {
    m.splice(1, 0, "dest");
  }

  if (["Month", "Weekday", "Origin delay band", "Train"].includes(x)) {
    m.push("journeys");
  }

  return m;
}

function sortRows(rows, x) {
  const order = ORDERS[x];

  if (order) {
    return [...rows].sort(
      (a, b) => order.indexOf(a.x) - order.indexOf(b.x)
    );
  }

  return [...rows].sort((a, b) =>
    a.x > b.x ? 1 : a.x < b.x ? -1 : 0
  );
}

function buildTraces(data, trains, type, x, metricLabel) {
  const horiz = type === "Horizontal bar";

  const hov =
    "%{x}<br>%{y:.1f}<br>n = %{customdata}<extra></extra>";

  const hovH =
    "%{y}<br>%{x:.1f}<br>n = %{customdata}<extra></extra>";

  if (x === "Train") {
    const rows = trains
      .map((t) => data.find((r) => r.train === t))
      .filter(Boolean);

    return [{
      type: "bar",
      orientation: horiz ? "h" : "v",
      [horiz ? "y" : "x"]: rows.map((r) => r.train),
      [horiz ? "x" : "y"]: rows.map((r) => r.value),
      marker: {
        color: rows.map((r) => COLORS[trains.indexOf(r.train)])
      },
      customdata: rows.map((r) => r.arrivals),
      hovertemplate: horiz ? hovH : hov,
      name: metricLabel
    }];
  }

  return trains.map((t, i) => {
    let rows = sortRows(
      data.filter((r) => r.train === t),
      x
    );

    if (horiz) {
      rows = [...rows].sort((a, b) => a.value - b.value);
    }

    const xs = rows.map((r) => r.x);
    const ys = rows.map((r) => r.value);

    const base = {
      name: t,
      customdata: rows.map((r) => r.arrivals),
      marker: { color: COLORS[i] },
      line: { color: COLORS[i] }
    };

    if (type === "Line") {
      return {
        ...base,
        type: "scatter",
        mode: "lines+markers",
        x: xs,
        y: ys,
        hovertemplate: hov
      };
    }

    if (horiz) {
      return {
        ...base,
        type: "bar",
        orientation: "h",
        x: ys,
        y: xs.map(String),
        hovertemplate: hovH
      };
    }

    return {
      ...base,
      type: "bar",
      x: xs,
      y: ys,
      hovertemplate: hov
    };
  });
}

function Field({ label, value, onChange, options, disabled }) {
  return (
    <label className="field">
      <span>{label}</span>

      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        disabled={disabled}
      >
        {options.map((o) => {
          const v = o.value ?? o;

          return (
            <option key={v} value={v}>
              {o.label ?? o}
            </option>
          );
        })}
      </select>
    </label>
  );
}

export default function Explorer({ trains }) {
  const single = trains.length === 1;

  const [preset, setPreset] = useState(
    Object.keys(PRESETS)[0]
  );

  const [type, setType] = useState(
    single ? "Line" : "Bar"
  );

  const [x, setX] = useState(
    single ? "Month" : "Train"
  );

  const [metric, setMetric] = useState("punct");
  const [period, setPeriod] = useState("full");
  const [station, setStation] = useState("");

  // Valid chart variables
  const xs =
    type === "Histogram"
      ? ["Arrival delay (min)"]
      : [...(single ? [] : ["Train"]), ...DIMS];

  const xv = xs.includes(x) ? x : xs[0];

  const ms = metricsFor(xv, type);
  const mv = ms.includes(metric) ? metric : ms[0];

  // Station filter options
  const stations = useApi(
    () => (
      single
        ? api.stations(trains[0])
        : Promise.resolve([])
    ),
    [trains.join()]
  );

  // Main chart data
  // Heatmap uses its own API request inside Heatmap.jsx
  const { data, error, loading } = useApi(
    () => {
      if (type === "Heatmap") {
        return Promise.resolve([]);
      }

      if (type === "Histogram") {
        return api.histogram({ trains, period, station });
      }

      return api.chart({
        trains,
        x: xv,
        metric: mv,
        period,
        station
      });
    },
    [trains.join(), type, xv, mv, period, station]
  );

  const applyPreset = (name) => {
    const [px, pm, pt] = PRESETS[name];

    setPreset(name);
    setX(px);
    setMetric(pm);
    setType(pt);
  };

  const horiz = type === "Horizontal bar";

  const metricLabel =
    type === "Histogram"
      ? "% of arrivals"
      : METRICS[mv];

  const xTitle =
    type === "Histogram"
      ? "Arrival delay (min), −30 to 300 shown"
      : xv;

  const axis = (title, cat) => ({
    title: { text: title },
    gridcolor: "#EEF1F5",
    type: cat ? "category" : undefined,
    automargin: true
  });

  const catX = !NUMERIC_X.includes(xv);

  return (
    <section className="card">

      <h2>
        {single
          ? "Interactive graph explorer"
          : "Comparison graph explorer"}
      </h2>

      {/* Chart controls */}
      <div className="controls">

        {single && (
          <Field
            label="Analysis view"
            value={preset}
            onChange={applyPreset}
            options={Object.keys(PRESETS)}
          />
        )}

        <Field
          label="Chart type"
          value={type}
          onChange={setType}
          options={TYPES}
        />

        {/* Hide X and Y controls for Heatmap */}
        {type !== "Heatmap" && (
          <>
            <Field
              label="X variable"
              value={xv}
              onChange={setX}
              options={xs}
              disabled={type === "Histogram"}
            />

            <Field
              label="Y metric"
              value={mv}
              onChange={setMetric}
              disabled={type === "Histogram"}
              options={ms.map((k) => ({
                value: k,
                label: METRICS[k]
              }))}
            />
          </>
        )}

        <Field
          label="Date range"
          value={period}
          onChange={setPeriod}
          options={PERIODS}
        />

        {single && (
          <Field
            label="Station filter"
            value={station}
            onChange={setStation}
            options={[
              {
                value: "",
                label: `All route stations (${(stations.data || []).length})`
              },
              ...(stations.data || [])
            ]}
          />
        )}

      </div>

      <p className="hint">
        {type === "Heatmap"
          ? "Explore historical punctuality by weekday and scheduled arrival hour."
          : "Only valid X, Y and chart combinations are offered."}
      </p>

      {/* Chart display area */}
      {type === "Heatmap" ? (

        <Heatmap
          trains={trains}
          period={period}
          station={station}
        />

      ) : (

        <>
          {error && (
            <p className="note">{error}</p>
          )}

          {!error && data && data.length === 0 && (
            <p className="note">
              No data for this selection.
            </p>
          )}

          {!error && data && data.length > 0 && (
            <Plot
              data={
                type === "Histogram"
                  ? trains.map((t, i) => {
                      const rows = data.filter(
                        (r) => r.train === t
                      );

                      return {
                        type: "bar",
                        name: t,
                        x: rows.map((r) => r.x),
                        y: rows.map((r) => r.value),
                        customdata: rows.map(
                          (r) => r.arrivals
                        ),
                        opacity: 0.65,
                        marker: { color: COLORS[i] },
                        hovertemplate:
                          "%{x} min and above<br>%{y:.1f}%<br>n = %{customdata}<extra></extra>"
                      };
                    })
                  : buildTraces(
                      data,
                      trains,
                      type,
                      xv,
                      metricLabel
                    )
              }

              layout={{
                autosize: true,
                height: 420,
                margin: {
                  l: 60,
                  r: 20,
                  t: 20,
                  b: 50
                },
                paper_bgcolor: "#fff",
                plot_bgcolor: "#fff",
                font: {
                  family: "Inter, system-ui, sans-serif",
                  size: 12,
                  color: "#1F2933"
                },
                xaxis: horiz
                  ? axis(metricLabel)
                  : axis(
                      xTitle,
                      catX && type !== "Histogram"
                    ),
                yaxis: horiz
                  ? axis(xTitle, true)
                  : axis(metricLabel),
                barmode:
                  type === "Histogram"
                    ? "overlay"
                    : "group",
                showlegend:
                  trains.length > 1 && xv !== "Train",
                legend: {
                  orientation: "h",
                  y: -0.25
                }
              }}

              config={{
                displaylogo: false,
                responsive: true
              }}

              style={{
                width: "100%",
                opacity: loading ? 0.5 : 1
              }}

              useResizeHandler
            />
          )}
        </>

      )}

      <p className="hint">
        Arrival delays accumulate along a journey and do not show
        that a station caused them. Sample of 300 trains,
        not all-India statistics.
      </p>

    </section>
  );
}
