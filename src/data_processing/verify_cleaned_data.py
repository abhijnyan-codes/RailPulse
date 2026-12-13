
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/processed/railway_300_trains")

df = pd.read_parquet(
    DATA_DIR / "railway_master_clean.parquet"
)

arrivals = pd.read_parquet(
    DATA_DIR / "railway_arrivals_clean.parquet"
)

print("========== FINAL VALIDATION ==========")

print("Master records:", len(df))
print("Arrival records:", len(arrivals))

print("Unique trains:", df["train_number"].nunique())

print(
    "Unique journeys:",
    df.groupby(["train_number", "start_date"]).ngroups
)

print(
    "Duplicate keys:",
    df.duplicated(
        ["train_number", "start_date", "seq"]
    ).sum()
)

print(
    "Missing non-origin arrivals:",
    (
        (df["seq"] > 1) &
        (
            df["actual_arrival"].isna() |
            df["scheduled_arrival"].isna()
        )
    ).sum()
)

print(
    "Extreme delays over 720 minutes:",
    (
        arrivals["arrival_delay_min"].abs() > 720
    ).sum()
)

print(
    "Punctuality:",
    round(arrivals["is_punctual"].mean() * 100, 2),
    "%"
)

print("\nFinal validation completed.")
