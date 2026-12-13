
from datasets import load_dataset
import pandas as pd

DATASET_ID = "pjay-in/indian-railways-delays"
CONFIG = "2026-10-10_"

print("Loading dataset...")

ds = load_dataset(
    DATASET_ID,
    CONFIG,
    split="train",
    streaming=True
)

# Shuffle the stream using a buffer
ds = ds.shuffle(seed=42, buffer_size=100_000)

# Take a randomized exploratory sample
records = list(ds.take(10_000))
df = pd.DataFrame(records)

print("\n========== RANDOM SAMPLE PROFILE ==========")

print("Total records:", len(df))
print("Unique trains:", df["train_number"].nunique())
print("Unique stations:", df["station_code"].nunique())
print("Unique dates:", df["start_date"].nunique())

print("\n========== DATE DISTRIBUTION ==========")
print(df["start_date"].value_counts().sort_index().to_string())

print("\nEarliest date:", df["start_date"].min())
print("Latest date:", df["start_date"].max())

print("\n========== TRAIN CATEGORIES ==========")
print(df["category"].value_counts())

print("\n========== JOURNEY STATUS ==========")
print(df["status"].value_counts())

print("\n========== DATA QUALITY ==========")
print("Average run quality:", df["run_quality"].mean())

print("\nArrival reported percentage:",
      df["arrival_reported"].mean() * 100)

print("\nDeparture reported percentage:",
      df["departure_reported"].mean() * 100)

print("\n========== DELAY ANALYSIS ==========")
print(df["arrival_delay_min"].describe())

print("\nRandom profiling completed!")
