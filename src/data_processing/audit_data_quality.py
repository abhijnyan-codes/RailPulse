
from datasets import load_dataset
import pandas as pd

DATASET_ID = "pjay-in/indian-railways-delays"
CONFIG = "2026-10-10_"

print("Loading randomized sample...")

ds = load_dataset(
    DATASET_ID,
    CONFIG,
    split="train",
    streaming=True
)

ds = ds.shuffle(seed=42, buffer_size=100_000)

df = pd.DataFrame(list(ds.take(10_000)))

# Convert delay fields to numeric
df["arrival_delay_min"] = pd.to_numeric(
    df["arrival_delay_min"], errors="coerce"
)

# Calculate delay independently from timestamps
df["calculated_delay"] = (
    df["actual_arrival"] - df["scheduled_arrival"]
).dt.total_seconds() / 60

# Compare recorded and calculated delays
valid = df.dropna(
    subset=["arrival_delay_min", "calculated_delay"]
).copy()

valid["delay_difference"] = (
    valid["arrival_delay_min"] - valid["calculated_delay"]
).abs()

print("\n===== DELAY CONSISTENCY =====")
print("Comparable records:", len(valid))
print("Median difference:",
      valid["delay_difference"].median())
print("Differences above 2 minutes:",
      (valid["delay_difference"] > 2).sum())

# Investigate extreme delays
print("\n===== EXTREME ARRIVAL DELAYS =====")

extreme = df[
    df["arrival_delay_min"].abs() > 360
]

columns = [
    "train_number",
    "train_name",
    "start_date",
    "station_code",
    "seq",
    "scheduled_arrival",
    "actual_arrival",
    "arrival_delay_min",
    "calculated_delay",
    "arrival_reported",
    "status",
    "run_quality"
]

print(extreme[columns].head(20).to_string(index=False))

# Data quality by journey status
print("\n===== STATUS AND REPORTED DATA =====")

print(
    df.groupby("status").agg(
        records=("train_number", "size"),
        reported_arrivals=("arrival_reported", "mean"),
        avg_run_quality=("run_quality", "mean")
    ).round(3)
)

# Run quality distribution
print("\n===== RUN QUALITY DISTRIBUTION =====")
print(df["run_quality"].describe())

print("\nAudit completed!")
