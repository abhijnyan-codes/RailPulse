
import { useEffect, useMemo, useState } from "react";
import {
  RefreshCw,
  History,
  Search,
  X,
  Filter,
  Clock,
  TrainFront,
  CalendarDays,
  Gauge,
  Activity,
  BrainCircuit,
  ChevronRight,
} from "lucide-react";

import { api } from "./api";

export default function PredictionHistory() {
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [refreshKey, setRefreshKey] = useState(0);

  const [search, setSearch] = useState("");
  const [category, setCategory] = useState("All");
  const [selectedPrediction, setSelectedPrediction] = useState(null);

  // LOAD PREDICTION HISTORY
  useEffect(() => {
    let live = true;

    async function loadHistory() {
      setLoading(true);
      setError("");

      try {
        const data = await api.predictionHistory(50);

        if (live) {
          setHistory(data);
        }
      } catch (err) {
        if (live) {
          setError("Could not load prediction history.");
        }
      } finally {
        if (live) {
          setLoading(false);
        }
      }
    }

    loadHistory();

    return () => {
      live = false;
    };
  }, [refreshKey]);

  // AVAILABLE CATEGORIES
  const categories = useMemo(
    () => [
      "All",
      ...new Set(
        history.map((item) => item.category).filter(Boolean)
      ),
    ],
    [history]
  );

  // FILTER HISTORY
  const filteredHistory = useMemo(() => {
    const query = search.trim().toLowerCase();

    return history.filter((item) => {
      const matchesSearch =
        !query ||
        String(item.train_number).toLowerCase().includes(query) ||
        String(item.category).toLowerCase().includes(query);

      const matchesCategory =
        category === "All" || item.category === category;

      return matchesSearch && matchesCategory;
    });
  }, [history, search, category]);

  // FORMAT DATE
  const formatDate = (value) => {
    if (!value) return "—";

    return new Date(`${value}T00:00:00`).toLocaleDateString(
      "en-IN",
      {
        day: "2-digit",
        month: "short",
        year: "numeric",
      }
    );
  };

  // FORMAT TIMESTAMP
  const formatTimestamp = (value) => {
    if (!value) return "—";

    return new Date(value).toLocaleString("en-IN", {
      day: "2-digit",
      month: "short",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  };

  // SEVERITY COLOR
  const severityColor = (severity) => {
    if (severity?.includes("Severe")) return "#dc2626";
    if (severity?.includes("Major")) return "#ea580c";
    if (severity?.includes("Minor")) return "#d97706";
    return "#16a34a";
  };

  const clearFilters = () => {
    setSearch("");
    setCategory("All");
  };

  // DETAIL CARD
  const DetailItem = ({ icon: Icon, label, value }) => (
    <div
      style={{
        padding: 15,
        border: "1px solid #e5e7eb",
        borderRadius: 9,
        minWidth: 0,
        background: "#ffffff",
        color: "#1f2937",
      }}
    >
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: 7,
          fontSize: 12,
          color: "#6b7280",
          marginBottom: 9,
        }}
      >
        <Icon size={14} />
        {label}
      </div>

      <div
        style={{
          fontWeight: 650,
          fontSize: 15,
          color: "#1f2937",
          overflowWrap: "anywhere",
        }}
      >
        {value ?? "—"}
      </div>
    </div>
  );

  return (
    <div style={{ padding: 28, width: "100%" }}>

      {/* HEADER */}

      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          gap: 16,
          flexWrap: "wrap",
          marginBottom: 24,
        }}
      >
        <div>
          <h1 style={{ margin: 0, fontSize: 25 }}>
            <History
              size={23}
              style={{
                verticalAlign: "middle",
                marginRight: 9,
              }}
            />
            Prediction History
          </h1>

          <p className="muted" style={{ marginTop: 8 }}>
            Previously generated destination-delay predictions.
          </p>
        </div>

        <button
          className="btn"
          onClick={() => setRefreshKey((v) => v + 1)}
          disabled={loading}
          style={{
            display: "flex",
            alignItems: "center",
            gap: 8,
          }}
        >
          <RefreshCw size={15} />
          Refresh
        </button>
      </div>

      {/* STATISTICS */}

      <div
        style={{
          display: "flex",
          gap: 14,
          marginBottom: 22,
          flexWrap: "wrap",
        }}
      >
        <div className="card" style={{ padding: 18, minWidth: 170 }}>
          <div className="muted">Saved predictions</div>
          <h2 style={{ marginBottom: 0 }}>{history.length}</h2>
        </div>

        <div className="card" style={{ padding: 18, minWidth: 170 }}>
          <div className="muted">Matching records</div>
          <h2 style={{ marginBottom: 0 }}>
            {filteredHistory.length}
          </h2>
        </div>
      </div>

      {/* SEARCH AND FILTERS */}

      {!loading && !error && history.length > 0 && (
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 12,
            flexWrap: "wrap",
            marginBottom: 20,
          }}
        >
          <div
            className="search-box"
            style={{
              flex: "1 1 240px",
              maxWidth: 380,
              position: "relative",
            }}
          >
            <input
              className="input"
              placeholder="Search train number or category..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              style={{ paddingRight: 35 }}
            />

            <Search
              size={17}
              style={{
                position: "absolute",
                right: 12,
                top: "50%",
                transform: "translateY(-50%)",
                pointerEvents: "none",
              }}
            />
          </div>

          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: 8,
            }}
          >
            <Filter size={16} />

            <select
              className="input"
              value={category}
              onChange={(e) => setCategory(e.target.value)}
              style={{ minWidth: 140 }}
            >
              {categories.map((item) => (
                <option key={item} value={item}>
                  {item}
                </option>
              ))}
            </select>
          </div>

          {(search || category !== "All") && (
            <button
              className="btn"
              onClick={clearFilters}
              style={{
                display: "flex",
                alignItems: "center",
                gap: 6,
              }}
            >
              <X size={14} />
              Clear filters
            </button>
          )}
        </div>
      )}

      {/* LOADING */}

      {loading && (
        <p className="muted">Loading prediction history...</p>
      )}

      {/* ERROR */}

      {error && <p className="note">{error}</p>}

      {/* EMPTY HISTORY */}

      {!loading && !error && history.length === 0 && (
        <div
          className="card"
          style={{
            padding: 35,
            textAlign: "center",
          }}
        >
          <History size={30} />
          <h3>No predictions yet</h3>
          <p className="muted">
            Generate a prediction to see it recorded here.
          </p>
        </div>
      )}

      {/* NO FILTER RESULTS */}

      {!loading &&
        !error &&
        history.length > 0 &&
        filteredHistory.length === 0 && (
          <div
            className="card"
            style={{
              padding: 35,
              textAlign: "center",
            }}
          >
            <Search size={28} />
            <h3>No matching predictions</h3>
            <p className="muted">
              Try another train number or category.
            </p>

            <button className="btn" onClick={clearFilters}>
              Clear filters
            </button>
          </div>
        )}

      {/* HISTORY TABLE */}

      {!loading && !error && filteredHistory.length > 0 && (
        <div
          className="card"
          style={{
            overflowX: "auto",
            padding: 16,
          }}
        >
          <table
            style={{
              width: "100%",
              borderCollapse: "collapse",
              minWidth: 1050,
              textAlign: "left",
            }}
          >
            <thead>
              <tr>
                {[
                  "Train",
                  "Journey Date",
                  "Departure",
                  "Origin Delay",
                  "Predicted Delay",
                  "Severity",
                  "Prediction Interval",
                  "Generated At",
                  "Details",
                ].map((heading) => (
                  <th
                    key={heading}
                    style={{
                      padding: "13px 12px",
                      borderBottom: "1px solid var(--border)",
                      fontSize: 12,
                      color: "var(--muted)",
                      whiteSpace: "nowrap",
                    }}
                  >
                    {heading}
                  </th>
                ))}
              </tr>
            </thead>

            <tbody>
              {filteredHistory.map((item) => (
                <tr
                  key={item.id}
                  onClick={() => setSelectedPrediction(item)}
                  title="View prediction details"
                  style={{ cursor: "pointer" }}
                >
                  <td style={{ padding: 13 }}>
                    <b>{item.train_number}</b>
                    <div
                      className="muted"
                      style={{ fontSize: 12 }}
                    >
                      {item.category}
                    </div>
                  </td>

                  <td style={{ padding: 13, whiteSpace: "nowrap" }}>
                    {formatDate(item.journey_date)}
                  </td>

                  <td style={{ padding: 13 }}>
                    {item.scheduled_departure}
                  </td>

                  <td style={{ padding: 13 }}>
                    {Number(item.origin_delay).toFixed(1)} min
                  </td>

                  <td style={{ padding: 13 }}>
                    <b>
                      {Number(
                        item.predicted_destination_delay
                      ).toFixed(2)}{" "}
                      min
                    </b>
                  </td>

                  <td style={{ padding: 13 }}>
                    <span
                      style={{
                        color: severityColor(item.predicted_severity),
                        fontWeight: 600,
                        whiteSpace: "nowrap",
                      }}
                    >
                      {item.predicted_severity}
                    </span>
                  </td>

                  <td style={{ padding: 13, whiteSpace: "nowrap" }}>
                    {item.lower_minutes != null &&
                    item.upper_minutes != null
                      ? `${Number(item.lower_minutes).toFixed(1)} – ${Number(
                          item.upper_minutes
                        ).toFixed(1)} min`
                      : "—"}
                  </td>

                  <td style={{ padding: 13, whiteSpace: "nowrap" }}>
                    {formatTimestamp(item.created_at)}
                  </td>

                  <td style={{ padding: 13 }}>
                    <ChevronRight size={17} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* FOOTER */}

      <p
        className="muted"
        style={{
          marginTop: 14,
          fontSize: 12,
        }}
      >
        Showing up to 50 recent records. Prediction intervals are experimental
        estimates, not guaranteed ranges.
      </p>

      {/* PREDICTION DETAILS MODAL */}

      {selectedPrediction && (
        <div
          onClick={() => setSelectedPrediction(null)}
          style={{
            position: "fixed",
            inset: 0,
            background: "rgba(15, 23, 42, 0.65)",
            backdropFilter: "blur(3px)",
            zIndex: 1000,
            display: "flex",
            justifyContent: "center",
            alignItems: "center",
            padding: 20,
            overflowY: "auto",
          }}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            style={{
              width: "100%",
              maxWidth: 760,
              maxHeight: "90vh",
              overflowY: "auto",
              padding: 28,
              position: "relative",
              background: "#ffffff",
              color: "#1f2937",
              opacity: 1,
              border: "1px solid #e5e7eb",
              borderRadius: 14,
              boxShadow: "0 20px 60px rgba(0,0,0,0.2)",
            }}
          >

            {/* MODAL HEADER */}

            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "flex-start",
                gap: 15,
              }}
            >
              <div>
                <div
                  style={{
                    fontSize: 12,
                    color: "#6b7280",
                    fontWeight: 600,
                  }}
                >
                  PREDICTION RECORD #{selectedPrediction.id}
                </div>

                <h2
                  style={{
                    margin: "8px 0",
                    color: "#111827",
                    fontSize: 23,
                  }}
                >
                  Train {selectedPrediction.train_number}
                </h2>

                <p
                  style={{
                    margin: 0,
                    color: "#6b7280",
                    fontSize: 13,
                  }}
                >
                  {selectedPrediction.category} ·{" "}
                  {formatDate(selectedPrediction.journey_date)}
                </p>
              </div>

              <button
                onClick={() => setSelectedPrediction(null)}
                aria-label="Close prediction details"
                style={{
                  border: "1px solid #e5e7eb",
                  borderRadius: 8,
                  background: "#ffffff",
                  color: "#374151",
                  padding: 9,
                  cursor: "pointer",
                  display: "flex",
                  alignItems: "center",
                }}
              >
                <X size={18} />
              </button>
            </div>

            {/* MAIN PREDICTION */}

            <div
              style={{
                marginTop: 24,
                padding: 23,
                borderRadius: 12,
                background: "#f8fafc",
                border: "1px solid #e5e7eb",
              }}
            >
              <div
                style={{
                  fontSize: 12,
                  color: "#64748b",
                  fontWeight: 600,
                }}
              >
                PREDICTED DESTINATION DELAY
              </div>

              <div
                style={{
                  fontSize: 36,
                  fontWeight: 750,
                  marginTop: 8,
                  color: "#111827",
                }}
              >
                {Number(
                  selectedPrediction.predicted_destination_delay
                ).toFixed(2)}{" "}
                <span style={{ fontSize: 17, fontWeight: 500 }}>
                  minutes
                </span>
              </div>

              <div
                style={{
                  color: severityColor(
                    selectedPrediction.predicted_severity
                  ),
                  fontWeight: 700,
                  marginTop: 8,
                }}
              >
                {selectedPrediction.predicted_severity}
              </div>

              <div
                style={{
                  color: "#64748b",
                  fontSize: 12,
                  marginTop: 13,
                }}
              >
                Experimental prediction interval:{" "}
                {selectedPrediction.lower_minutes != null &&
                selectedPrediction.upper_minutes != null
                  ? `${Number(selectedPrediction.lower_minutes).toFixed(2)} – ${Number(
                      selectedPrediction.upper_minutes
                    ).toFixed(2)} min`
                  : "Unavailable"}
              </div>
            </div>

            {/* INPUT PARAMETERS */}

            <h3
              style={{
                marginTop: 26,
                marginBottom: 14,
                color: "#111827",
                fontSize: 16,
              }}
            >
              <TrainFront
                size={17}
                style={{
                  verticalAlign: "middle",
                  marginRight: 7,
                }}
              />
              Input parameters
            </h3>

            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))",
                gap: 12,
              }}
            >
              <DetailItem
                icon={TrainFront}
                label="Train number"
                value={selectedPrediction.train_number}
              />

              <DetailItem
                icon={Activity}
                label="Train category"
                value={selectedPrediction.category}
              />

              <DetailItem
                icon={CalendarDays}
                label="Journey date"
                value={formatDate(selectedPrediction.journey_date)}
              />

              <DetailItem
                icon={Clock}
                label="Scheduled departure"
                value={selectedPrediction.scheduled_departure}
              />

              <DetailItem
                icon={Gauge}
                label="Origin delay"
                value={`${Number(
                  selectedPrediction.origin_delay
                ).toFixed(1)} min`}
              />

              <DetailItem
                icon={Activity}
                label="Origin delay band"
                value={selectedPrediction.origin_delay_band}
              />
            </div>

            {/* MODEL INFORMATION */}

            <h3
              style={{
                marginTop: 26,
                marginBottom: 14,
                color: "#111827",
                fontSize: 16,
              }}
            >
              <BrainCircuit
                size={17}
                style={{
                  verticalAlign: "middle",
                  marginRight: 7,
                }}
              />
              Model information
            </h3>

            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))",
                gap: 12,
              }}
            >
              <DetailItem
                icon={Activity}
                label="Historical change used"
                value={`${Number(
                  selectedPrediction.historical_change_used
                ).toFixed(2)} min`}
              />

              <DetailItem
                icon={Gauge}
                label="Interval calibration"
                value={selectedPrediction.interval_calibration}
              />

              <DetailItem
                icon={Clock}
                label="Generated at"
                value={formatTimestamp(selectedPrediction.created_at)}
              />
            </div>

            {/* DISCLAIMER */}

            <p
              style={{
                fontSize: 12,
                lineHeight: 1.7,
                color: "#64748b",
                marginTop: 22,
              }}
            >
              This is a model-generated estimate based on historical railway
              data. The prediction interval is experimental and is not a
              guarantee of the actual arrival delay.
            </p>

            {/* FOOTER */}

            <div
              style={{
                display: "flex",
                justifyContent: "flex-end",
                marginTop: 20,
              }}
            >
              <button
                className="btn"
                onClick={() => setSelectedPrediction(null)}
              >
                Close details
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
