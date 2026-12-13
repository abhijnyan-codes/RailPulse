
from datasets import load_dataset
import pandas as pd

DATASET_ID = "pjay-in/indian-railways-delays"
CONFIG = "2026-10-10_"

print("Connecting to Hugging Face...")

ds = load_dataset(
    DATASET_ID,
    CONFIG,
    split="train",
    streaming=True
)

# 1. Inspect schema without downloading the dataset
print("\n========== DATASET SCHEMA ==========")
print(ds.features)

# 2. Inspect first 5 records
print("\n========== SAMPLE RECORDS ==========")

sample = list(ds.take(5))
df = pd.DataFrame(sample)

print(df.to_string())

# 3. Check available columns
print("\n========== COLUMNS ==========")
for col in df.columns:
    print(col)

print("\nSchema inspection completed!")
