
import { useState } from "react";
import { api } from "./api";
import {
  BrainCircuit,
  Clock3,
  CalendarDays,
  TrainFront,
  ArrowRight,
  LoaderCircle,
  AlertCircle,
  CheckCircle2,
  Database,
} from "lucide-react";

// Model evaluation coverage
const MODEL_TRAINING_END = "2025-10-20";
const EVALUATED_THROUGH = "2026-02-07";

function today() {
  const d = new Date();
  const offset = d.getTimezoneOffset();

  return new Date(d.getTime() - offset * 60000)
    .toISOString()
    .slice(0, 10);
}

const panelStyle = {
  background: "var(--card, #ffffff)",
  border: "1px solid var(--border, #e5e7eb)",
  borderRadius: 14,
  padding: 22,
};

const labelStyle = {
  display: "block",
  fontSize: 13,
  fontWeight: 600,
  marginBottom: 8,
};

const inputStyle = {
  width: "100%",
  boxSizing: "border-box",
  padding: "11px 12px",
  border: "1px solid var(--border, #d1d5db)",
  borderRadius: 8,
  background: "var(--input-bg, #fff)",
  color: "inherit",
  fontSize: 14,
};

function severityColor(severity = "") {
  if (severity.toLowerCase().includes("severe")) return "#dc2626";
  if (severity.toLowerCase().includes("major")) return "#ea580c";
  if (severity.toLowerCase().includes("minor")) return "#ca8a04";
  return "#16a34a";
}

export default function Prediction({ trains = [] }) {
  const [trainNumber, setTrainNumber] = useState("");
  const [journeyDate, setJourneyDate] = useState(today());
  const [departureTime, setDepartureTime] = useState("06:00");
  const [originDelay, setOriginDelay] = useState("30");

  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const selectedTrain = trains.find(
    (t) => String(t.train_number) === String(trainNumber)
  );

  // Check whether the selected date is covered by model evaluation.
  const isOutsideEvaluation =
    journeyDate > EVALUATED_THROUGH;

  const isOutsideTraining =
    journeyDate > MODEL_TRAINING_END;

  async function handleSubmit(e) {
    e.preventDefault();

    setError("");
    setResult(null);

    if (!trainNumber) {
      setError("Please select a train.");
      return;
    }

    if (!journeyDate || !departureTime || originDelay === "") {
      setError("Please complete all journey details.");
      return;
    }

    const delay = Number(originDelay);

    if (!Number.isFinite(delay) || delay < 0) {
      setError("Origin delay must be a valid non-negative number.");
      return;
    }

    setLoading(true);

    try {
      const data = await api.predict({
        train_number: trainNumber,
        journey_date: journeyDate,
        scheduled_departure: departureTime + ":00",
        origin_delay: delay,
      });

      setResult(data);
    } catch (err) {
      setError(err.message || "Could not generate prediction.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={{ maxWidth: 1100, margin: "0 auto", padding: "28px 24px" }}>

      {/* PAGE HEADER */}

      <div style={{ marginBottom: 22 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <BrainCircuit size={25} color="#B3262E" />
          <h1 style={{ margin: 0, fontSize: 25 }}>
            Delay Prediction
          </h1>
        </div>

        <p style={{ color: "var(--muted, #6b7280)", marginTop: 9 }}>
          Estimate destination arrival delay using historical train
          performance and the trained XGBoost model.
        </p>
      </div>

      {/* MODEL DATA COVERAGE */}

      <div
        style={{
          padding: 15,
          marginBottom: 22,
          borderRadius: 10,
          border: `1px solid ${
            isOutsideEvaluation ? "#e5a23b" : "#cbd5e1"
          }`,
          background: isOutsideEvaluation ? "#fff8e9" : "#f8fafc",
          color: isOutsideEvaluation ? "#854d0e" : "#475569",
          fontSize: 13,
          lineHeight: 1.7,
        }}
      >
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 8,
            fontWeight: 700,
            marginBottom: 7,
          }}
        >
          <Database size={16} />
          Model data coverage
        </div>

        <div>
          Training data: 8 February 2025 – 20 October 2025
        </div>

        <div>
          Independent evaluation: 27 November 2025 – 7 February 2026
        </div>

        {journeyDate && isOutsideEvaluation && (
          <p style={{ marginBottom: 0, fontWeight: 600 }}>
            Warning: The selected journey date is outside the
            independently evaluated period. The model can generate
            a prediction, but its accuracy for this date is unknown.
          </p>
        )}

        {journeyDate &&
          isOutsideTraining &&
          !isOutsideEvaluation && (
            <p style={{ marginBottom: 0 }}>
              This date is beyond the training period but within
              the historical evaluation period.
            </p>
          )}

        {journeyDate &&
          journeyDate < MODEL_TRAINING_END && (
            <p style={{ marginBottom: 0 }}>
              This date is earlier than the model training cutoff.
              The prediction is not validated for this historical period.
            </p>
          )}
      </div>

      {/* MAIN GRID */}

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))",
          gap: 20,
          alignItems: "start",
        }}
      >

        {/* INPUT FORM */}

        <section style={panelStyle}>
          <h2 style={{ fontSize: 17, marginTop: 0, marginBottom: 20 }}>
            <TrainFront
              size={18}
              style={{ verticalAlign: "middle", marginRight: 8 }}
            />
            Journey details
          </h2>

          <form onSubmit={handleSubmit}>

            <div style={{ marginBottom: 17 }}>
              <label style={labelStyle}>
                Select train
              </label>

              <select
                style={inputStyle}
                value={trainNumber}
                onChange={(e) => {
                  setTrainNumber(e.target.value);
                  setResult(null);
                  setError("");
                }}
              >
                <option value="">Choose a train</option>

                {trains.map((t) => (
                  <option
                    key={t.train_number}
                    value={t.train_number}
                  >
                    {t.train_number} — {t.train_name}
                  </option>
                ))}
              </select>

              {selectedTrain && (
                <small style={{ color: "var(--muted, #6b7280)" }}>
                  Category: {selectedTrain.category} ·{" "}
                  {selectedTrain.journeys} historical journeys
                </small>
              )}
            </div>

            <div style={{ marginBottom: 17 }}>
              <label style={labelStyle}>
                <CalendarDays
                  size={14}
                  style={{ verticalAlign: "middle", marginRight: 6 }}
                />
                Journey date
              </label>

              <input
                type="date"
                style={inputStyle}
                value={journeyDate}
                onChange={(e) => {
                  setJourneyDate(e.target.value);
                  setResult(null);
                  setError("");
                }}
                required
              />
            </div>

            <div style={{ marginBottom: 17 }}>
              <label style={labelStyle}>
                <Clock3
                  size={14}
                  style={{ verticalAlign: "middle", marginRight: 6 }}
                />
                Scheduled departure
              </label>

              <input
                type="time"
                style={inputStyle}
                value={departureTime}
                onChange={(e) => setDepartureTime(e.target.value)}
                required
              />
            </div>

            <div style={{ marginBottom: 22 }}>
              <label style={labelStyle}>
                Actual origin departure delay (minutes)
              </label>

              <input
                type="number"
                min="0"
                step="1"
                style={inputStyle}
                value={originDelay}
                onChange={(e) => setOriginDelay(e.target.value)}
                placeholder="Example: 30"
                required
              />

              <small style={{ color: "var(--muted, #6b7280)" }}>
                Enter the actual delay after the train departs its origin.
              </small>
            </div>

            {error && (
              <div
                role="alert"
                style={{
                  display: "flex",
                  gap: 8,
                  color: "#dc2626",
                  background: "#fef2f2",
                  padding: 12,
                  borderRadius: 8,
                  fontSize: 13,
                  marginBottom: 16,
                }}
              >
                <AlertCircle size={17} />
                {error}
              </div>
            )}

            <button
              type="submit"
              className="btn"
              disabled={loading || trains.length === 0}
              style={{
                width: "100%",
                justifyContent: "center",
                display: "flex",
                alignItems: "center",
                gap: 9,
                padding: 12,
              }}
            >
              {loading ? (
                <>
                  <LoaderCircle size={17} />
                  Generating prediction...
                </>
              ) : (
                <>
                  Predict destination delay
                  <ArrowRight size={17} />
                </>
              )}
            </button>

          </form>
        </section>

        {/* RESULT PANEL */}

        <section style={panelStyle}>
          <h2 style={{ fontSize: 17, marginTop: 0 }}>
            Prediction result
          </h2>

          {!result && !loading && (
            <div
              style={{
                minHeight: 260,
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                justifyContent: "center",
                textAlign: "center",
                color: "var(--muted, #6b7280)",
                gap: 12,
              }}
            >
              <BrainCircuit size={42} strokeWidth={1.3} />

              <b>Waiting for journey details</b>

              <span style={{ fontSize: 13 }}>
                Complete the form and click Predict to see the
                estimated destination delay.
              </span>
            </div>
          )}

          {loading && (
            <div style={{ padding: 45, textAlign: "center" }}>
              <LoaderCircle size={32} />
              <p>Analysing historical train performance...</p>
            </div>
          )}

          {result && (
            <div>

              <div
                style={{
                  background: "var(--surface-secondary, #f8fafc)",
                  padding: 20,
                  borderRadius: 12,
                  marginBottom: 18,
                }}
              >
                <small style={{ color: "var(--muted, #6b7280)" }}>
                  ESTIMATED DESTINATION DELAY
                </small>

                <div
                  style={{
                    fontSize: 42,
                    fontWeight: 750,
                    marginTop: 8,
                  }}
                >
                  {result.predicted_destination_delay}{" "}
                  <span style={{ fontSize: 16, fontWeight: 500 }}>
                    minutes
                  </span>
                </div>

                <span
                  style={{
                    display: "inline-block",
                    marginTop: 10,
                    background: severityColor(result.predicted_severity),
                    color: "#fff",
                    padding: "6px 11px",
                    borderRadius: 20,
                    fontSize: 12,
                    fontWeight: 650,
                  }}
                >
                  {result.predicted_severity}
                </span>
              </div>

              <div style={{ marginBottom: 20 }}>
                <b style={{ fontSize: 14 }}>
                  Prediction interval
                </b>

                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    marginTop: 12,
                    padding: 15,
                    border: "1px solid var(--border, #e5e7eb)",
                    borderRadius: 9,
                    gap: 8,
                  }}
                >
                  <div>
                    <small style={{ color: "var(--muted, #6b7280)" }}>
                      Lower estimate
                    </small>

                    <div style={{ fontSize: 21, fontWeight: 650 }}>
                      {result.prediction_interval.lower_minutes} min
                    </div>
                  </div>

                  <ArrowRight size={18} color="#9ca3af" />

                  <div style={{ textAlign: "right" }}>
                    <small style={{ color: "var(--muted, #6b7280)" }}>
                      Upper estimate
                    </small>

                    <div style={{ fontSize: 21, fontWeight: 650 }}>
                      {result.prediction_interval.upper_minutes} min
                    </div>
                  </div>
                </div>

                <small style={{ color: "var(--muted, #6b7280)" }}>
                  Experimental interval calibrated by origin-delay band;
                  not a guaranteed coverage range.
                </small>
              </div>

              <div
                style={{
                  borderTop: "1px solid var(--border, #e5e7eb)",
                  paddingTop: 15,
                  display: "grid",
                  gridTemplateColumns: "1fr 1fr",
                  gap: 15,
                }}
              >
                <div>
                  <small style={{ color: "var(--muted, #6b7280)" }}>
                    Train
                  </small>

                  <b style={{ display: "block", marginTop: 4 }}>
                    {result.train_number}
                  </b>
                </div>

                <div>
                  <small style={{ color: "var(--muted, #6b7280)" }}>
                    Category
                  </small>

                  <b style={{ display: "block", marginTop: 4 }}>
                    {result.category}
                  </b>
                </div>

                <div>
                  <small style={{ color: "var(--muted, #6b7280)" }}>
                    Origin delay band
                  </small>

                  <b style={{ display: "block", marginTop: 4 }}>
                    {result.origin_delay_band}
                  </b>
                </div>

                <div>
                  <small style={{ color: "var(--muted, #6b7280)" }}>
                    Historical change
                  </small>

                  <b style={{ display: "block", marginTop: 4 }}>
                    {result.historical_change_used} min
                  </b>
                </div>
              </div>

              <div
                style={{
                  marginTop: 18,
                  color: "#15803d",
                  fontSize: 13,
                  display: "flex",
                  gap: 7,
                  alignItems: "center",
                }}
              >
                <CheckCircle2 size={16} />
                Prediction generated successfully.
              </div>

            </div>
          )}
        </section>

      </div>

      {/* FOOTER DISCLAIMER */}

      <p
        style={{
          fontSize: 12,
          color: "var(--muted, #6b7280)",
          marginTop: 18,
          lineHeight: 1.6,
        }}
      >
        Predictions are based on historical data. They are estimates,
        not live train tracking or guaranteed arrival times.
      </p>

    </div>
  );
}
