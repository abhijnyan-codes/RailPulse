
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw/railway_300_trains")

print("Loading new railway dataset...")

files = sorted(DATA_DIR.glob("railway_300_*.parquet"))

df = pd.concat(
    [pd.read_parquet(file) for file in files],
    ignore_index=True
)

print("\n========== DATASET SIZE ==========")

print("Total rows:", len(df))
print("Unique trains:", df["train_number"].nunique())

journeys = df.groupby(
    ["train_number", "start_date"]
)

print("Unique journeys:", len(journeys))

print(
    "Date range:",
    df["start_date"].min(),
    "to",
    df["start_date"].max()
)

# ==========================================
# JOURNEY COMPLETENESS
# ==========================================

g = journeys["seq"]

complete = (
    (g.min() == 1) &
    (g.max() == g.nunique())
)

print("\n========== JOURNEY COMPLETENESS ==========")

print("Total journeys:", len(complete))
print("Apparently complete:", complete.sum())

print(
    "Completeness:",
    f"{complete.mean():.2%}"
)

# ==========================================
# DUPLICATE CHECK
# ==========================================

duplicate_count = df.duplicated(
    subset=["train_number", "start_date", "seq"]
).sum()

print("\n========== DUPLICATE CHECK ==========")
print("Duplicate records:", duplicate_count)


# ==========================================
# PUNCTUALITY
# ==========================================

# Calculate delay directly from timestamps
df["arrival_delay_min"] = (
    df["actual_arrival"] -
    df["scheduled_arrival"]
).dt.total_seconds() / 60

# Exclude origin and records with missing timestamps
valid = (
    (df["seq"] > 1) &
    df["actual_arrival"].notna() &
    df["scheduled_arrival"].notna() &
    df["arrival_delay_min"].notna()
)

valid_df = df.loc[valid].copy()

# On time = arrival delay <= 15 minutes
punctuality = (
    valid_df["arrival_delay_min"] <= 15
).mean() * 100

print("\n========== PUNCTUALITY ==========")

print("Eligible observations:", len(valid_df))

print(
    "Average delay:",
    round(valid_df["arrival_delay_min"].mean(), 2),
    "minutes"
)

print(
    "Median delay:",
    round(valid_df["arrival_delay_min"].median(), 2),
    "minutes"
)

print(
    "Punctuality:",
    round(punctuality, 2),
    "%"
)
