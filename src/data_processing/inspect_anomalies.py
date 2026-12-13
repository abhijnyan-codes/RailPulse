
from datasets import load_dataset
import pandas as pd

ds = load_dataset(
    "pjay-in/indian-railways-delays",
    "2026-10-10_",
    split="train",
    streaming=True
)

ds = ds.shuffle(seed=42, buffer_size=100_000)
df = pd.DataFrame(list(ds.take(10_000)))

print("\n===== RUN QUALITY ANOMALIES =====")

print("Values above 1:")
print((df["run_quality"] > 1).sum())

print("\nRecords with quality above 1:")
print(
    df.loc[df["run_quality"] > 1, [
        "train_number",
        "train_name",
        "station_code",
        "run_quality",
        "status"
    ]].head(20).to_string(index=False)
)

print("\n===== QUALITY BY STATUS =====")
print(
    df.groupby("status")["run_quality"]
    .agg(["min", "median", "mean", "max"])
    .round(3)
)

print("\n===== DUPLICATE CHECK =====")

key = ["train_number", "start_date", "seq"]

print("Duplicate journey-station keys:",
      df.duplicated(subset=key).sum())

print("\n===== REPORTED ARRIVAL CHECK =====")

print(pd.crosstab(
    df["arrival_reported"],
    df["actual_arrival"].isna(),
    margins=True
))

print("\nAnomaly inspection completed!")
