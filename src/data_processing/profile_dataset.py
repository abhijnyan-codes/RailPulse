
from datasets import load_dataset
import pandas as pd

DATASET_ID = "pjay-in/indian-railways-delays"
CONFIG = "2026-10-10_"

print("Loading dataset stream...")

ds = load_dataset(
    DATASET_ID,
    CONFIG,
    split="train",
    streaming=True
)

# Exploratory sample only — not our final dataset
records = list(ds.take(10000))
df = pd.DataFrame(records)

print("\n========== DATASET PROFILE ==========")

print("Total sampled rows:", len(df))
print("Unique trains:", df["train_number"].nunique())
print("Unique stations:", df["station_code"].nunique())
print("Unique train categories:", df["category"].nunique())

print("\n========== DATE COVERAGE ==========")
print("Start date:", df["start_date"].min())
print("End date:", df["start_date"].max())
print("Unique journey dates:", df["start_date"].nunique())

print("\n========== TRAIN STATUS ==========")
print(df["status"].value_counts(dropna=False))

print("\n========== REPORTED DATA ==========")
print("Arrival reported:")
print(df["arrival_reported"].value_counts(dropna=False))

print("\nDeparture reported:")
print(df["departure_reported"].value_counts(dropna=False))

print("\n========== DATA QUALITY ==========")
print("Missing arrival timestamps:",
      df["actual_arrival"].isna().sum())

print("Missing departure timestamps:",
      df["actual_departure"].isna().sum())

print("Missing arrival delays:",
      df["arrival_delay_min"].isna().sum())

print("\nAverage run quality:",
      df["run_quality"].mean())

print("\n========== DELAY STATISTICS ==========")
print(df["arrival_delay_min"].describe())

print("\n========== TOP TRAIN CATEGORIES ==========")
print(df["category"].value_counts().head(10))

print("\nProfile completed!")
