import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/processed/railway_master.parquet")

print("Loading extracted railway data...")

df = pd.read_parquet(DATA_PATH)

# Group station observations by train and journey date
g = df.groupby(["train_number", "start_date"])["seq"]

# Check whether sequence numbers are continuous from 1
complete = (g.min() == 1) & (g.max() == g.nunique())

print("\n========== JOURNEY COMPLETENESS ==========")

print("Total train journeys:", len(complete))
print("Apparently complete journeys:", complete.sum())

print(
    "Journey completeness:",
    f"{complete.mean():.2%}"
)

print(
    "Potentially incomplete journeys:",
    (~complete).sum()
)