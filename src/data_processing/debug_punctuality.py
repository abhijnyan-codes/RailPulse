
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw/railway_300_trains")

files = sorted(DATA_DIR.glob("railway_300_*.parquet"))

df = pd.concat(
    [pd.read_parquet(file) for file in files],
    ignore_index=True
)

print("========== COLUMN TYPES ==========")
print(df.dtypes)

print("\n========== SEQUENCE ==========")
print("Minimum:", df["seq"].min())
print("Maximum:", df["seq"].max())
print("Unique sequence values:", df["seq"].nunique())
print("Sequence counts:")
print(df["seq"].value_counts().head(10))

print("\n========== ARRIVAL REPORTING ==========")
print(df["arrival_reported"].value_counts(dropna=False))

print("\n========== STATUS ==========")
print(df["status"].value_counts(dropna=False))

print("\n========== MISSING VALUES ==========")

for col in [
    "actual_arrival",
    "scheduled_arrival",
    "arrival_reported",
    "arrival_delay_min"
]:
    print(
        col,
        "missing:",
        df[col].isna().sum(),
        "non-missing:",
        df[col].notna().sum()
    )

print("\n========== FILTER BREAKDOWN ==========")

conditions = {
    "seq > 1": df["seq"] > 1,
    "arrival_reported == True": df["arrival_reported"].eq(True),
    "actual_arrival present": df["actual_arrival"].notna(),
    "scheduled_arrival present": df["scheduled_arrival"].notna()
}

for name, condition in conditions.items():
    print(name, ":", condition.sum())

print("\n========== TIMESTAMP EXAMPLES ==========")
print(
    df[
        ["seq", "arrival_reported",
         "scheduled_arrival", "actual_arrival"]
    ].head(10).to_string(index=False)
)
