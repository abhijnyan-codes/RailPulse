
import { useMemo, useState } from "react";
import {
  TrainFront,
  Search,
  GitCompareArrows,
  Plus,
  X,
  Database,
  ChartNoAxesCombined,
  BrainCircuit,
} from "lucide-react";

import { api, useApi } from "./api";
import { COLORS } from "./Explorer";
import { TrainAnalysis, Comparison } from "./Views";
import Prediction from "./Prediction";
import { History as HistoryIcon } from "lucide-react";
import PredictionHistory from "./PredictionHistory";

const MAX = 5;

export default function App() {
  const { data: trains, error } = useApi(api.trains, []);

  const [mode, setMode] = useState("single");
  const [selected, setSelected] = useState(null);
  const [cohort, setCohort] = useState([]);
  const [text, setText] = useState("");
  const [cat, setCat] = useState("All");
  const [minJ, setMinJ] = useState(0);

  const cats = useMemo(
    () => [
      "All",
      ...[...new Set((trains || []).map((t) => t.category))].sort(),
    ],
    [trains]
  );

  const byId = useMemo(
    () =>
      Object.fromEntries(
        (trains || []).map((t) => [t.train_number, t])
      ),
    [trains]
  );

  const list = useMemo(
    () =>
      (trains || []).filter(
        (t) =>
          (cat === "All" || t.category === cat) &&
          t.journeys >= minJ &&
          `${t.train_number} ${t.train_name}`
            .toLowerCase()
            .includes(text.toLowerCase()) &&
          (mode === "single" || !cohort.includes(t.train_number))
      ),
    [trains, cat, minJ, text, mode, cohort]
  );

  const current = selected ?? trains?.[0]?.train_number;

  const addTrain = (id) => {
    setCohort((previous) =>
      previous.length < MAX && !previous.includes(id)
        ? [...previous, id]
        : previous
    );
  };

  const removeTrain = (id) => {
    setCohort((previous) =>
      previous.filter((c) => c !== id)
    );
  };

  return (
    <div className="app">

      {/* SIDEBAR */}

      <aside className="side">

        <div className="brand">
          <b>
            <TrainFront
              size={19}
              color="#B3262E"
              style={{ verticalAlign: "middle", marginRight: 7 }}
            />
            RailPulse India
          </b>
          <span>Train Intelligence & Comparison Studio</span>
        </div>

        <div className="sidebar-label">
          STUDIO MODE
        </div>

        <div className="seg">

          <button
            className={mode === "single" ? "on" : ""}
            onClick={() => setMode("single")}
          >
            <ChartNoAxesCombined size={14} />
            Individual Train Analysis
          </button>

          <button
            className={mode === "compare" ? "on" : ""}
            onClick={() => setMode("compare")}
          >
            <GitCompareArrows size={14} />
            Multi-Train Comparison
          </button>

          <button
            className={mode === "prediction" ? "on" : ""}
            onClick={() => setMode("prediction")}
          >
            <BrainCircuit size={14} />
            Delay Prediction
          </button>

          <button
            className={mode === "history" ? "on" : ""}
            onClick={() => setMode("history")}
          >
            <HistoryIcon size={14} />
            Prediction History
          </button>

        </div>

        {/* Hide train filters while using prediction page */}

        {mode !== "prediction" && mode !== "history" && (
          <>
            <div className="sidebar-section-title">
              <span>Find a Train</span>
              <span className="muted">{list.length} trains</span>
            </div>

            <div className="search-box">
              <input
                className="input"
                placeholder="Number or name..."
                value={text}
                onChange={(e) => setText(e.target.value)}
              />
              <Search size={17} />
            </div>

            <label className="sidebar-label">
              TRAIN CATEGORY
            </label>

            <select
              className="input"
              value={cat}
              onChange={(e) => setCat(e.target.value)}
            >
              {cats.map((c) => (
                <option key={c}>{c}</option>
              ))}
            </select>

            {mode === "compare" && (
              <>
                <label className="sidebar-label">
                  MINIMUM SAMPLE SIZE
                </label>

                <select
                  className="input"
                  value={minJ}
                  onChange={(e) => setMinJ(Number(e.target.value))}
                >
                  <option value={0}>Any sample size</option>
                  <option value={30}>30+ journeys</option>
                  <option value={100}>100+ journeys</option>
                  <option value={200}>200+ journeys</option>
                </select>
              </>
            )}

            <div className="list">

              {list.slice(0, 60).map((t) =>
                mode === "single" ? (

                  <button
                    key={t.train_number}
                    className={
                      "item" +
                      (t.train_number === current ? " on" : "")
                    }
                    onClick={() => setSelected(t.train_number)}
                  >
                    <div>
                      <small>
                        {t.train_number} · {t.category}
                      </small>
                      <b>{t.train_name}</b>
                    </div>

                    <i>{t.journeys}j</i>
                  </button>

                ) : (

                  <div key={t.train_number} className="item">
                    <div>
                      <small>
                        {t.train_number} · {t.category} · {t.journeys}j
                      </small>
                      <b>{t.train_name}</b>
                    </div>

                    <button
                      className="btn add-btn"
                      disabled={cohort.length >= MAX}
                      onClick={() => addTrain(t.train_number)}
                      title="Add to comparison"
                    >
                      <Plus size={15} />
                      Add
                    </button>
                  </div>

                )
              )}

            </div>

            {mode === "compare" && (
              <div className="cohort">

                <h4>
                  Selected cohort ({cohort.length}/{MAX})
                </h4>

                {cohort.map((id, i) => (
                  <div className="chip" key={id}>

                    <span
                      className="sw"
                      style={{ background: COLORS[i] }}
                    />

                    <span>
                      <b>{id}</b> {byId[id]?.train_name}
                    </span>

                    <button
                      className="x"
                      onClick={() => removeTrain(id)}
                      title="Remove train"
                    >
                      <X size={14} />
                    </button>

                  </div>
                ))}

                {cohort.length === 0 && (
                  <p className="muted">
                    Add trains to start comparing.
                  </p>
                )}

              </div>
            )}
          </>
        )}

        <div className="sidebar-footer">
          <Database size={14} />
          <div>
            <b>POSTGRESQL DATA</b>
            <span>Historical records · No live tracking</span>
          </div>
        </div>

      </aside>

      {/* MAIN CONTENT */}

      <main className="main">

        {error && (
          <p className="note">{error}</p>
        )}

        {trains && (
          <>
            {mode === "single" && (
              <TrainAnalysis
                key={current}
                tn={current}
                onCompare={() => {
                  setCohort([current]);
                  setMode("compare");
                }}
              />
            )}

            {mode === "compare" && (
              <Comparison cohort={cohort} />
            )}

            {mode === "prediction" && (
              <Prediction trains={trains} />
            )}
            {mode === "history" && <PredictionHistory />}
          </>
        )}

      </main>

    </div>
  );
}
