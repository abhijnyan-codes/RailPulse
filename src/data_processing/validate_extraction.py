
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")
files = sorted(DATA_DIR.glob("railway_*.parquet"))

print("Found files:", len(files))

# Load all extracted records
df = pd.concat(
    [pd.read_parquet(file) for file in files],
    ignore_index=True
)

print("\n========== EXTRACTION VALIDATION ==========")

print("Total records:", len(df))
print("Unique trains:", df["train_number"].nunique())
print("Unique stations:", df["station_code"].nunique())
print("Unique journey dates:", df["start_date"].nunique())

print("\n========== DATE COVERAGE ==========")
print("Earliest:", df["start_date"].min())
print("Latest:", df["start_date"].max())

print("\nRecords per date:")
print(df["start_date"].value_counts().sort_index())

print("\n========== JOURNEY STATUS ==========")
print(df["status"].value_counts(dropna=False))

print("\n========== REPORTED ARRIVALS ==========")
print(df["arrival_reported"].value_counts(dropna=False))

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATES ==========")
key = ["train_number", "start_date", "seq"]

print("Duplicate keys:", df.duplicated(subset=key).sum())

print("\n========== DATA QUALITY ==========")
print(df["run_quality"].describe())

print("Quality above 1:", (df["run_quality"] > 1).sum())

print("\n========== DELAY STATISTICS ==========")
print(df["arrival_delay_min"].describe())

print("\n========== VALIDATION ==========")
print("Expected records: 1,000,000")
print("Actual records:", len(df))
print("Record count correct:", len(df) == 1_000_000)

print("\nValidation completed!")
