"""
load_postgres.py

Loads the cleaned RailPulse data into PostgreSQL and checks the result
against quality_report.json.

Run from the project root:
    python src/database/load_postgres.py

Requires the environment variable DATABASE_URL, e.g.
    postgresql://postgres:YOUR_PASSWORD@localhost:5432/railpulse_db
(URL-encode special characters in the password, e.g. @ -> %40)

WARNING: sql/schema.sql DROPS and recreates the tables on every run.
"""

import io
import json
import os
import sys
from pathlib import Path

import pandas as pd
import psycopg2

DATA_DIR = Path("data/processed/railway_300_trains")
SCHEMA_FILE = Path("sql/schema.sql")
RUN_KEY = ["train_number", "start_date"]
CHUNK_ROWS = 200_000

DATABASE_URL = os.environ.get("DATABASE_URL")
if not DATABASE_URL:
    sys.exit(
        "DATABASE_URL is not set.\n"
        'PowerShell:  $env:DATABASE_URL="postgresql://postgres:PASSWORD@localhost:5432/railpulse_db"'
    )

# ==========================================
# 1. READ AND SHAPE THE DATA
# ==========================================

print("Reading cleaned master file...")
master = pd.read_parquet(DATA_DIR / "railway_master_clean.parquet")
print("Master rows:", f"{len(master):,}")

trains = (
    master.drop_duplicates("train_number")[["train_number", "train_name", "category"]]
    .sort_values("train_number")
)
for col in ["train_name", "category"]:
    trains[col] = (
        trains[col]
        .fillna("")
        .astype(str)
        .str.strip()
        .replace("", "Unknown")
    )
journeys = (
    master.sort_values(RUN_KEY + ["seq"])
    .groupby(RUN_KEY, sort=True)
    .agg(
        origin_station=("station_code", "first"),
        destination_station=("station_code", "last"),
        n_stops=("seq", "size"),
    )
    .reset_index()
)
journeys.insert(0, "journey_id", range(1, len(journeys) + 1))
journeys["start_date"] = pd.to_datetime(journeys["start_date"]).dt.strftime("%Y-%m-%d")

stops = master.merge(
    journeys[["journey_id"] + RUN_KEY].assign(
        start_date=lambda d: pd.to_datetime(d["start_date"])
    ),
    on=RUN_KEY,
    how="left",
)
assert stops["journey_id"].notna().all(), "Some stops did not match a journey"

for col in ["arrival_delay_min", "departure_delay_min"]:
    stops[col] = stops[col].round().astype("Int64")   # whole minutes, NULL-safe
stops["seq"] = stops["seq"].astype(int)
stops["is_final_stop"] = stops["is_final_stop"].astype(bool)

STOP_COLS = [
    "journey_id", "seq", "station_code",
    "scheduled_arrival", "actual_arrival",
    "scheduled_departure", "actual_departure",
    "arrival_delay_min", "departure_delay_min", "is_final_stop",
]
JOURNEY_COLS = [
    "journey_id", "train_number", "start_date",
    "origin_station", "destination_station", "n_stops",
]
TRAIN_COLS = ["train_number", "train_name", "category"]


# ==========================================
# 2. BULK LOAD WITH COPY
# ==========================================

def copy_frame(cur, table, frame, columns):
    """Stream a DataFrame into PostgreSQL with COPY, in chunks."""
    sql = f"COPY {table} ({', '.join(columns)}) FROM STDIN WITH (FORMAT csv)"
    for start in range(0, len(frame), CHUNK_ROWS):
        buf = io.StringIO()
        frame.iloc[start:start + CHUNK_ROWS][columns].to_csv(
            buf, index=False, header=False
        )
        buf.seek(0)
        cur.copy_expert(sql, buf)
    print(f"  loaded {table}: {len(frame):,} rows")


conn = psycopg2.connect(DATABASE_URL)
try:
    with conn:
        with conn.cursor() as cur:
            print("Creating tables...")
            cur.execute(SCHEMA_FILE.read_text(encoding="utf-8"))

            print("Loading data...")
            copy_frame(cur, "trains", trains, TRAIN_COLS)
            copy_frame(cur, "journeys", journeys, JOURNEY_COLS)
            copy_frame(cur, "stops", stops, STOP_COLS)

            cur.execute("ANALYZE")

    # ==========================================
    # 3. VERIFY AGAINST THE QUALITY REPORT
    # ==========================================

    report = json.loads((DATA_DIR / "quality_report.json").read_text())

    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM journeys")
        n_journeys = cur.fetchone()[0]
        cur.execute("SELECT count(*) FROM stops")
        n_stops = cur.fetchone()[0]
        cur.execute(
            "SELECT count(*), round(100.0 * avg(is_punctual::int), 2) FROM arrivals"
        )
        n_arrivals, punct_all = cur.fetchone()
        cur.execute(
            "SELECT round(100.0 * avg(is_punctual::int), 2) FROM arrivals WHERE is_final_stop"
        )
        punct_dest = cur.fetchone()[0]
        cur.execute(
            """SELECT count(*) FROM arrivals
               WHERE abs(arrival_delay_min
                         - EXTRACT(EPOCH FROM (actual_arrival - scheduled_arrival)) / 60) > 0.5"""
        )
        delay_disagree = cur.fetchone()[0]

    checks = [
        ("journeys", n_journeys, report["retained_journeys"]),
        ("stops", n_stops, report["retained_records"]),
        ("eligible arrivals", n_arrivals, report["eligible_arrival_records"]),
        ("punctuality, all stops (%)", float(punct_all), report["punctuality_all_stops_pct"]),
        ("punctuality, destination (%)", float(punct_dest), report["punctuality_destination_pct"]),
    ]

    print("\n========== VERIFICATION ==========")
    all_ok = True
    for name, in_db, expected in checks:
        ok = abs(in_db - expected) < 0.01
        all_ok &= ok
        print(f"{name:<30} database={in_db:<12,} report={expected:<12,} {'OK' if ok else 'MISMATCH'}")
    print(f"Arrivals where stored delay != timestamp delay (>0.5 min): {delay_disagree:,}")
    print("\nALL CHECKS PASSED" if all_ok else "\nCHECK FAILED - do not trust the database yet")
finally:
    conn.close()