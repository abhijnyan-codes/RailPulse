
import { api, useApi } from "./api";
import Explorer, { COLORS } from "./Explorer";

import {
  TrainFront,
  MapPin,
  CircleCheck,
  Flag,
  Clock,
  Timer,
  ChartNoAxesCombined,
} from "lucide-react";

const f1 = (v) => (v == null ? "–" : v.toFixed(1));
const n0 = (v) => (v == null ? "–" : v.toLocaleString());

const KPI_ICONS = [
  TrainFront,
  MapPin,
  CircleCheck,
  Flag,
  Clock,
  Timer,
  ChartNoAxesCombined,
];

const KPI_COLORS = [
  "#3976B9",
  "#7655A5",
  "#247A55",
  "#247A55",
  "#C27A29",
  "#3976B9",
  "#C27A29",
];

export function TrainAnalysis({ tn, onCompare }) {
  const { data, error, loading } = useApi(
    () => api.kpis([tn]),
    [tn]
  );

  if (error) return <p className="note">{error}</p>;
  if (loading || !data) return <p className="note">Loading…</p>;

  const t = data.trains[0];

  if (!t) {
    return <p className="note">No arrival data for this train.</p>;
  }

  const s = data.sample;

  const cards = [
    ["Journeys", n0(t.journeys), "Recorded runs"],
    ["Arrivals", n0(t.arrivals), "Observations"],
    ["Overall punct.", `${f1(t.punct)}%`, `Sample ${f1(s.punct)}%`],
    ["Dest. punct.", `${f1(t.dest)}%`, `Sample ${f1(s.dest)}%`],
    ["Avg delay", `${f1(t.avg)} min`, `Sample ${f1(s.avg)} min`],
    ["Median delay", `${f1(t.med)} min`, "50th percentile"],
    ["P90 delay", `${f1(t.p90)} min`, "90th percentile"],
  ];

  return (
    <>
      <section className="card head">
        <div>
          <span className="badge red">{t.train_number}</span>{" "}
          <span className="badge">{t.category}</span>{" "}
          <span className="muted">
            {t.origin} → {t.destination} · {t.stops} stops
          </span>

          <h1>{t.train_name}</h1>

          <p className="muted">
            Observed {t.first_date} to {t.last_date} ·
            source: PostgreSQL arrivals view
          </p>
        </div>

        <button className="btn compare-btn" onClick={onCompare}>
          <ChartNoAxesCombined size={15} />
          Compare this train
        </button>
      </section>

      <div className="kpis">
        {cards.map(([label, value, sub], i) => {
          const Icon = KPI_ICONS[i];

          return (
            <div className="kpi" key={label}>
              <div className="kpi-heading">
                <span className="l">{label}</span>

                <span
                  className="kpi-icon"
                  style={{
                    color: KPI_COLORS[i],
                    background: `${KPI_COLORS[i]}15`,
                  }}
                >
                  <Icon size={17} strokeWidth={2} />
                </span>
              </div>

              <div className="v">{value}</div>
              <div className="s">{sub}</div>
            </div>
          );
        })}
      </div>

      {t.journeys < 30 && (
        <div className="warn">
          Fewer than 30 journeys: treat these figures as indicative only.
        </div>
      )}

      <Explorer trains={[tn]} />
    </>
  );
}

export function Comparison({ cohort }) {
  const { data, error } = useApi(
    () =>
      cohort.length >= 2
        ? api.kpis(cohort)
        : Promise.resolve(null),
    [cohort.join()]
  );

  const head = (
    <section className="card head">
      <div>
        <h1>Multi-train comparison</h1>
        <p className="muted">
          Side-by-side reliability benchmarking across selected trains.
        </p>
      </div>

      <span className="badge">Min 2 trains required</span>
    </section>
  );

  if (cohort.length < 2) {
    return (
      <>
        {head}
        <p className="note">
          Add at least 2 trains from the sidebar.
        </p>
      </>
    );
  }

  if (error) {
    return (
      <>
        {head}
        <p className="note">{error}</p>
      </>
    );
  }

  if (!data) {
    return (
      <>
        {head}
        <p className="note">Loading…</p>
      </>
    );
  }

  const rows = cohort
    .map((id) =>
      data.trains.find((t) => t.train_number === id)
    )
    .filter(Boolean);

  const j = rows.map((r) => r.journeys);
  const st = rows.map((r) => r.stops);

  const spread = Math.round(
    (100 * (Math.max(...j) - Math.min(...j))) /
      Math.max(...j)
  );

  return (
    <>
      {head}

      <div className="warn">
        <b>Sample size and route comparability.</b>{" "}
        Journey counts range from n = {Math.min(...j)} to
        n = {Math.max(...j)} ({spread}% difference) and route
        stops from {Math.min(...st)} to {Math.max(...st)}.
        Trains with more stops have more chances to be late,
        so compare destination punctuality, median and P90
        delay, not raw averages alone.

        {Math.min(...j) < 30 &&
          " At least one train has fewer than 30 journeys."}
      </div>

      <Explorer trains={cohort} />

      <section className="card">
        <h2>
          <ChartNoAxesCombined
            size={17}
            style={{ verticalAlign: "middle", marginRight: 7 }}
          />
          Cohort reliability breakdown
        </h2>

        <div className="scroll">
          <table>
            <thead>
              <tr>
                {[
                  "Train",
                  "Category",
                  "Stops",
                  "Journeys",
                  "Arrivals",
                  "Punctuality %",
                  "Dest. punct. %",
                  "Avg delay",
                  "Median",
                  "P90",
                ].map((h) => (
                  <th key={h}>{h}</th>
                ))}
              </tr>
            </thead>

            <tbody>
              {rows.map((r) => (
                <tr key={r.train_number}>
                  <td>
                    <span
                      className="sw"
                      style={{
                        background: COLORS[
                          cohort.indexOf(r.train_number)
                        ],
                      }}
                    />
                    <b>{r.train_number}</b> {r.train_name}
                  </td>

                  <td>{r.category}</td>
                  <td>{r.stops}</td>
                  <td>{n0(r.journeys)}</td>
                  <td>{n0(r.arrivals)}</td>
                  <td>{f1(r.punct)}</td>
                  <td>{f1(r.dest)}</td>
                  <td>{f1(r.avg)}</td>
                  <td>{f1(r.med)}</td>
                  <td>{f1(r.p90)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}
