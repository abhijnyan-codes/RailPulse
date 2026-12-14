"""
backend/main.py - read-only JSON API over the RailPulse PostgreSQL data.

Run from the PROJECT ROOT (so `src.database.connection` imports work):
    pip install fastapi uvicorn
    python -m uvicorn backend.main:app --reload --port 8000
"""
from decimal import Decimal
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.database.connection import get_connection

from backend.routes.prediction import router as prediction_router 


app = FastAPI(title="RailPulse API")
app.include_router(prediction_router)
import os

ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

frontend_url = os.getenv("FRONTEND_URL")

if frontend_url:
    ALLOWED_ORIGINS.append(frontend_url.rstrip("/"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

CATS = ["Early", "On time (0-15)", "Minor (16-60)", "Major (61-180)", "Severe (180+)"]
BANDS = ["On time or early", "1-15 min late", "16-60 min late", "Over 60 min late"]
DIMS = {"Month", "Weekday", "Hour", "Stop number", "Station", "Delay category",
        "Origin delay band", "Train"}
METRICS = {"punct", "dest", "avg", "med", "p90", "arrivals", "journeys", "share"}


def query(sql, params=None):
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            df = pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])
    finally:
        conn.close()
    for c in df.columns:
        if df[c].map(lambda v: isinstance(v, Decimal)).any():
            df[c] = pd.to_numeric(df[c])
    return df


def num(v):
    return None if pd.isna(v) else round(float(v), 2)


def clean(df):
    return df.astype(object).where(df.notna(), None).to_dict("records")


def ids(s):
    out = [t.strip() for t in s.split(",") if t.strip()]
    if not 1 <= len(out) <= 5:
        raise HTTPException(400, "Provide 1 to 5 train numbers")
    return out


@lru_cache(maxsize=64)
def arrivals_for(tn):
    d = query("""SELECT a.journey_id, a.start_date, a.seq, a.station_code, a.scheduled_arrival,
                        a.arrival_delay_min, a.is_final_stop, a.is_punctual,
                        s.departure_delay_min AS origin_delay
                 FROM arrivals a
                 JOIN stops s ON s.journey_id = a.journey_id AND s.seq = 1
                 WHERE a.train_number = %s""", (tn,))
    d["start_date"] = pd.to_datetime(d["start_date"])
    sched = pd.to_datetime(d["scheduled_arrival"], utc=True).dt.tz_convert("Asia/Kolkata")
    d["Month"] = d["start_date"].dt.strftime("%Y-%m")
    d["Weekday"] = sched.dt.day_name()
    d["Hour"] = sched.dt.hour
    d["Stop number"] = d["seq"]
    d["Station"] = d["station_code"]
    d["Delay category"] = pd.cut(d["arrival_delay_min"], [-float("inf"), -1, 15, 60, 180, float("inf")],
                                 labels=CATS).astype(str)
    d["Origin delay band"] = pd.cut(d["origin_delay"], [-float("inf"), 0, 15, 60, float("inf")],
                                    labels=BANDS).astype(str)
    return d


def view(tn, period="full", station=""):
    d = arrivals_for(tn)
    if period == "complete":
        d = d[(d.start_date >= pd.Timestamp("2025-03-01")) & (d.start_date <= pd.Timestamp("2026-01-31"))]
    elif period in ("last3", "last6") and not d.empty:
        d = d[d.start_date > d.start_date.max() - pd.DateOffset(months=int(period[4:]))]
    if station:
        d = d[d.station_code == station]
    return d


@lru_cache(maxsize=1)
def sample():
    r = query("""SELECT 100 * avg(is_punctual::int) AS punct,
                        100 * avg(is_punctual::int) FILTER (WHERE is_final_stop) AS dest,
                        avg(arrival_delay_min) AS avg_delay FROM arrivals""").iloc[0]
    return {"punct": num(r.punct), "dest": num(r.dest), "avg": num(r.avg_delay)}


@app.get("/api/trains")
def trains():
    df = query("""SELECT t.train_number, t.train_name, t.category, count(*) AS journeys
                  FROM trains t JOIN journeys j USING (train_number)
                  GROUP BY 1, 2, 3 ORDER BY journeys DESC""")
    return clean(df)


@app.get("/api/stations")
def stations(train: str):
    return arrivals_for(train).groupby("station_code")["seq"].median().sort_values().index.tolist()


@app.get("/api/kpis")
def kpis(trains: str, period: str = "full"):
    t = ids(trains)
    meta = query("""SELECT t.train_number, t.train_name, t.category, max(j.n_stops) AS stops,
                           mode() WITHIN GROUP (ORDER BY j.origin_station) AS origin,
                           mode() WITHIN GROUP (ORDER BY j.destination_station) AS destination,
                           min(j.start_date) AS first_date, max(j.start_date) AS last_date
                    FROM trains t JOIN journeys j USING (train_number)
                    WHERE t.train_number = ANY(%s) GROUP BY 1, 2, 3""", (t,)).set_index("train_number")
    rows = []
    for tn in t:
        d = view(tn, period)
        if d.empty or tn not in meta.index:
            continue
        m, delay = meta.loc[tn], d["arrival_delay_min"]
        rows.append({
            "train_number": tn, "train_name": m.train_name, "category": m.category,
            "stops": int(m.stops), "origin": m.origin, "destination": m.destination,
            "first_date": str(m.first_date), "last_date": str(m.last_date),
            "journeys": int(d.journey_id.nunique()), "arrivals": len(d),
            "punct": num(100 * d.is_punctual.mean()),
            "dest": num(100 * d[d.is_final_stop].is_punctual.mean()),
            "avg": num(delay.mean()), "med": num(delay.median()), "p90": num(delay.quantile(0.9)),
        })
    return {"trains": rows, "sample": sample()}


@app.get("/api/chart")
def chart(trains: str, x: str, metric: str, period: str = "full", station: str = ""):
    if x not in DIMS or metric not in METRICS:
        raise HTTPException(400, "Unsupported x or metric")
    frames = [view(tn, period, station).assign(Train=tn) for tn in ids(trains)]
    d = pd.concat([f for f in frames if not f.empty])  if any(not f.empty for f in frames) else None
    if d is None:
        return []
    if metric == "dest":
        d = d[d.is_final_stop]
    g = d.groupby(["Train"] if x == "Train" else ["Train", x], observed=True)
    delay = g["arrival_delay_min"]
    n = g.size()
    s = {"punct": lambda: 100 * g["is_punctual"].mean(), "dest": lambda: 100 * g["is_punctual"].mean(),
         "avg": delay.mean, "med": delay.median, "p90": lambda: delay.quantile(0.9),
         "arrivals": lambda: n, "journeys": lambda: g["journey_id"].nunique(),
         "share": lambda: 100 * n / n.groupby(level=0).transform("sum")}[metric]()
    out = pd.DataFrame({"value": s.round(2), "arrivals": n}).reset_index()
    out["train"] = out["Train"]
    out["x"] = out["Train"] if x == "Train" else out[x]
    return clean(out[["train", "x", "value", "arrivals"]])


@app.get("/api/histogram")
def histogram(trains: str, period: str = "full", station: str = ""):
    out = []
    for tn in ids(trains):
        d = view(tn, period, station)
        if d.empty:
            continue
        counts = pd.cut(d.arrival_delay_min, bins=list(range(-30, 301, 15)), right=False).value_counts(sort=False)
        out += [{"train": tn, "x": int(i.left), "value": round(100 * n / len(d), 2), "arrivals": int(n)}
                for i, n in counts.items()]
    return out


@app.get("/api/heatmap")
def heatmap(trains: str, period: str = "full", station: str = ""):
    selected_trains = ids(trains)

    frames = [
        view(tn, period, station).assign(Train=tn)
        for tn in selected_trains
    ]

    frames = [f for f in frames if not f.empty]

    if not frames:
        return []

    d = pd.concat(frames, ignore_index=True)

    weekday_order = [
        "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday"
    ]

    grouped = (
        d.groupby(["Weekday", "Hour"], observed=True)
        .agg(
            punctuality=("is_punctual", lambda x: 100 * x.mean()),
            arrivals=("is_punctual", "size")
        )
        .reset_index()
    )

    grouped["punctuality"] = grouped["punctuality"].round(2)

    grouped["weekday_order"] = grouped["Weekday"].map(
        {day: i for i, day in enumerate(weekday_order)}
    )

    grouped = grouped.sort_values(
        ["weekday_order", "Hour"]
    )

    return clean(
        grouped[
            ["Weekday", "Hour", "punctuality", "arrivals"]
        ]
    )
