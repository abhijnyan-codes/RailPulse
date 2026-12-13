
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "ml"
    / "journey_training_data.parquet"
)

OUTPUT_DIR = BASE_DIR / "ml" / "eda_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(DATA_PATH)

print("\n========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)
print("\nData types:")
print(df.dtypes)
print("\nDescriptive statistics:")
print(df.describe(include="all").to_string())

print("\n========== CATEGORICAL FEATURES ==========")
for col in ["train_number", "category"]:
    print(f"\n{col}:")
    print("Unique values:", df[col].nunique())
    print(df[col].value_counts().head(10))

print("\n========== TARGET ANALYSIS ==========")
print(df["destination_delay"].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
))

print("\n========== CORRELATION ==========")
numeric = [
    "month",
    "weekday",
    "departure_hour",
    "origin_delay",
    "destination_delay"
]
print(df[numeric].corr().round(3))

# 1. Destination delay distribution
plt.figure(figsize=(10, 5))
plt.hist(df["destination_delay"], bins=100)
plt.title("Distribution of Destination Arrival Delay")
plt.xlabel("Destination delay (minutes)")
plt.ylabel("Number of journeys")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "destination_delay_distribution.png")
plt.close()

# 2. Origin delay vs destination delay
plt.figure(figsize=(9, 5))
plt.scatter(
    df["origin_delay"],
    df["destination_delay"],
    alpha=0.15
)
plt.title("Origin Delay vs Destination Delay")
plt.xlabel("Origin departure delay (minutes)")
plt.ylabel("Destination arrival delay (minutes)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "origin_vs_destination.png")
plt.close()

# 3. Average destination delay by weekday
weekday_avg = (
    df.groupby("weekday")["destination_delay"]
    .mean()
)

plt.figure(figsize=(9, 5))
weekday_avg.plot(kind="bar")
plt.title("Average Destination Delay by Weekday")
plt.xlabel("Weekday (0 = Monday)")
plt.ylabel("Average delay (minutes)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "weekday_delay.png")
plt.close()

# 4. Average destination delay by departure hour
hour_avg = (
    df.groupby("departure_hour")["destination_delay"]
    .mean()
)

plt.figure(figsize=(9, 5))
hour_avg.plot(kind="bar")
plt.title("Average Destination Delay by Departure Hour")
plt.xlabel("Scheduled departure hour")
plt.ylabel("Average delay (minutes)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "hourly_delay.png")
plt.close()

print("\nEDA completed.")
print("Charts saved to:", OUTPUT_DIR)
