
import Plotly from "plotly.js-dist-min";
import createPlotlyComponent from "react-plotly.js/factory";
import { api, useApi } from "./api";

const Plot = createPlotlyComponent(Plotly);

const DAYS = [
  "Monday",
  "Tuesday",
  "Wednesday",
  "Thursday",
  "Friday",
  "Saturday",
  "Sunday",
];



export default function Heatmap({
  trains,
  period = "full",
  station = "",
}) {
  const { data, loading, error } = useApi(
    () => api.heatmap({ trains, period, station }),
    [trains.join(","), period, station]
  );

  if (loading && !data) {
    return <p className="note">Loading heatmap…</p>;
  }

  if (error) {
    return <p className="note">{error}</p>;
  }

  if (!data?.length) {
    return <p className="note">No heatmap data available.</p>;
  }

  const HOURS = [...new Set(data.map((r) => Number(r.Hour)))].sort((a, b) => a - b);

  const lookup = new Map(
    data.map((r) => [`${r.Weekday}-${r.Hour}`, r])
  );

  const z = DAYS.map((day) =>
    HOURS.map((hour) => {
      const row = lookup.get(`${day}-${hour}`);
      return row ? row.punctuality : null;
    })
  );

  const counts = DAYS.map((day) =>
    HOURS.map((hour) => {
      const row = lookup.get(`${day}-${hour}`);
      return row ? row.arrivals : null;
    })
  );

  return (
    <div className="heatmap-container">
      <h3>Reliability heatmap</h3>

        <p className="hint">
            Historical punctuality across station-level arrival observations,
            grouped by scheduled arrival hour (IST) and weekday.
            Blank cells indicate no observations.
        </p>

      <Plot
        data={[
          {
            type: "heatmap",
            x: HOURS,
            y: DAYS,
            z,
            customdata: counts,
            zmin: 0,
            zmax: 100,
            colorscale: [
              [0, "#B3262E"],
              [0.5, "#F0BE72"],
              [1, "#247A55"],
            ],
            colorbar: {
              title: { text: "Punctuality %" },
              ticksuffix: "%",
            },
            hovertemplate:
              "%{y}<br>" +
              "Hour: %{x}:00 IST<br>" +
              "Punctuality: %{z:.1f}%<br>" +
              "Arrivals: %{customdata}<extra></extra>",
          },
        ]}
        layout={{
          autosize: true,
          height: 400,
          margin: {
            l: 95,
            r: 35,
            t: 20,
            b: 55,
          },
          paper_bgcolor: "#fff",
          plot_bgcolor: "#fff",
          font: {
            family: "Inter, system-ui, sans-serif",
            size: 11,
            color: "#20252d",
          },
          xaxis: {
            title: "Scheduled arrival hour (IST)",
            dtick: 1,
            range: [Math.min(...HOURS) - 0.5, Math.max(...HOURS) + 0.5]
            },
          yaxis: {
            autorange: "reversed",
            type: "category",
            categoryorder: "array",
            categoryarray: DAYS,
          },
        }}
        config={{
          responsive: true,
          displaylogo: false,
        }}
        style={{ width: "100%" }}
        useResizeHandler
      />
    </div>
  );
}
