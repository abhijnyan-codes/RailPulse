
import { useEffect, useState } from "react";

// Uses Render API in production and Vite proxy locally.
const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || ""
).replace(/\/$/, "");

async function get(path, params = {}) {
  const clean = Object.fromEntries(
    Object.entries(params).filter(
      ([, v]) => v !== undefined && v !== ""
    )
  );

  const res = await fetch(
    `${API_BASE_URL}/api/${path}?${new URLSearchParams(clean)}`
  );

  if (!res.ok) throw new Error("Request failed");

  return res.json();
}

async function post(path, body) {
  const res = await fetch(`${API_BASE_URL}/api/${path}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
  });

  const data = await res.json().catch(() => ({}));

  if (!res.ok) {
    throw new Error(
      typeof data.detail === "string"
        ? data.detail
        : "Prediction request failed."
    );
  }

  return data;
}

const join = (p) => ({ ...p, trains: p.trains.join(",") });

export const api = {
  trains: () => get("trains"),
  stations: (train) => get("stations", { train }),
  kpis: (trains, period = "full") =>
    get("kpis", { trains: trains.join(","), period }),
  chart: (p) => get("chart", join(p)),
  histogram: (p) => get("histogram", join(p)),
  heatmap: (p) => get("heatmap", join(p)),

  predict: (payload) => post("predict", payload),

  predictionHistory: (limit = 50) =>
    get("prediction-history", { limit }),
};

// Runs an async function whenever deps change; ignores stale responses.
export function useApi(fn, deps) {
  const [state, setState] = useState({
    data: null,
    error: null,
    loading: true,
  });

  useEffect(() => {
    let live = true;

    setState((s) => ({ ...s, loading: true }));

    fn()
      .then((data) =>
        live && setState({ data, error: null, loading: false })
      )
      .catch(() =>
        live &&
        setState({
          data: null,
          error: "Could not load data.",
          loading: false,
        })
      );

    return () => {
      live = false;
    };
  }, deps);

  return state;
}
