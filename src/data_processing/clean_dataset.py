
import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading raw railway data...")

files = sorted(RAW_DIR.glob("railway_*.parquet"))

df = pd.concat(
    [pd.read_parquet(file) for file in files],
    ignore_index=True
)

print("Raw records:", len(df))

# 1. Normalize column types
df["train_number"] = df["train_number"].astype("string")
df["station_code"] = df["station_code"].astype("string")

df["arrival_delay_min"] = pd.to_numeric(
    df["arrival_delay_min"], errors="coerce"
)

# 2. Identify data quality issues
df["missing_actual_arrival"] = df["actual_arrival"].isna()

df["missing_scheduled_arrival"] = (
    df["scheduled_arrival"].isna()
)

df["reported_flag_mismatch"] = (
    df["arrival_reported"].fillna(False)
    != df["actual_arrival"].notna()
)

df["extreme_delay"] = (
    df["arrival_delay_min"].abs() > 360
)

df["invalid_run_quality"] = (
    (df["run_quality"] < 0) |
    (df["run_quality"] > 1)
)

# 3. Calculate delay independently
df["calculated_arrival_delay"] = (
    df["actual_arrival"] -
    df["scheduled_arrival"]
).dt.total_seconds() / 60

# 4. Check stored vs calculated delay
df["delay_mismatch"] = (
    (df["arrival_delay_min"] -
     df["calculated_arrival_delay"]).abs() > 2
).fillna(False)

# 5. Create a clean analytical arrival dataset
eligible = (
    (df["status"] == "completed") &
    (df["arrival_reported"] == True) &
    df["scheduled_arrival"].notna() &
    df["actual_arrival"].notna() &
    df["arrival_delay_min"].notna() &
    (~df["delay_mismatch"])
)

arrival_df = df.loc[eligible].copy()

# 6. Categorize delay severity
arrival_df["delay_category"] = pd.cut(
    arrival_df["arrival_delay_min"],
    bins=[-float("inf"), 0, 15, 60, 180, float("inf")],
    labels=[
        "Early",
        "On Time (0-15 min)",
        "Minor Delay (15-60 min)",
        "Major Delay (60-180 min)",
        "Severe Delay (>180 min)"
    ],
    right=True
)

# 7. Save outputs
df.to_parquet(
    OUTPUT_DIR / "railway_master.parquet",
    index=False
)

arrival_df.to_parquet(
    OUTPUT_DIR / "railway_arrivals_clean.parquet",
    index=False
)

# 8. Generate quality report
report = {
    "raw_records": len(df),
    "eligible_arrival_records": len(arrival_df),
    "missing_actual_arrivals": int(
        df["missing_actual_arrival"].sum()
    ),
    "reported_flag_mismatches": int(
        df["reported_flag_mismatch"].sum()
    ),
    "extreme_delays": int(
        df["extreme_delay"].sum()
    ),
    "invalid_run_quality": int(
        df["invalid_run_quality"].sum()
    ),
    "delay_mismatches": int(
        df["delay_mismatch"].sum()
    )
}

pd.Series(report).to_json(
    OUTPUT_DIR / "quality_report.json",
    indent=4
)

print("\n========== CLEANING COMPLETE ==========")
for key, value in report.items():
    print(f"{key}: {value}")

print("\nClean analytical dataset saved!")
