
import pandas as pd
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_PATH = Path("data/processed/railway_arrivals_clean.parquet")
OUTPUT_DIR = Path("data/processed/analytics")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading cleaned railway data...")

df = pd.read_parquet(DATA_PATH)

print("Raw records loaded:", len(df))


# ==========================================
# 2. DATA FILTERING
# ==========================================

# Keep records with reliable arrival information
df = df[
    (df["arrival_reported"] == True) &
    (df["actual_arrival"].notna()) &
    (df["scheduled_arrival"].notna())
].copy()

# Recalculate arrival delay using timestamps
df["arrival_delay_min"] = (
    df["actual_arrival"] - df["scheduled_arrival"]
).dt.total_seconds() / 60

# Remove records where delay could not be calculated
df = df.dropna(subset=["arrival_delay_min"])

print("Eligible arrival observations:", len(df))


# ==========================================
# 3. PUNCTUALITY CALCULATION
# ==========================================

# On time = arrival delay >= 0 and < 15 minutes
df["is_punctual"] = (
    (df["arrival_delay_min"] >= 0) &
    (df["arrival_delay_min"] < 15)
)


# ==========================================
# 4. OVERALL PERFORMANCE
# ==========================================

print("\n========== OVERALL PERFORMANCE ==========")

print("Total observations:", len(df))
print("Unique trains:", df["train_number"].nunique())
print("Unique stations:", df["station_code"].nunique())

print(
    "Average delay:",
    round(df["arrival_delay_min"].mean(), 2), "minutes"
)

print(
    "Median delay:",
    round(df["arrival_delay_min"].median(), 2), "minutes"
)

print(
    "Punctuality percentage:",
    round(df["is_punctual"].mean() * 100, 2), "%"
)


# ==========================================
# 5. TRAIN PERFORMANCE
# ==========================================

train_stats = df.groupby(
    ["train_number", "train_name"]
).agg(
    observations=("arrival_delay_min", "size"),
    avg_delay=("arrival_delay_min", "mean"),
    median_delay=("arrival_delay_min", "median"),
    punctuality=("is_punctual", "mean")
).reset_index()

# Convert punctuality to percentage
train_stats["punctuality"] *= 100

# Only include trains with at least 20 observations
train_stats = train_stats[
    train_stats["observations"] >= 20
]

# Sort by average delay (worst performing first)
train_stats = train_stats.sort_values(
    "avg_delay",
    ascending=False
)

train_stats.to_csv(
    OUTPUT_DIR / "train_performance.csv",
    index=False
)


# ==========================================
# 6. STATION PERFORMANCE
# ==========================================

station_stats = df.groupby("station_code").agg(
    observations=("arrival_delay_min", "size"),
    avg_delay=("arrival_delay_min", "mean"),
    median_delay=("arrival_delay_min", "median"),
    punctuality=("is_punctual", "mean")
).reset_index()

station_stats["punctuality"] *= 100

# Only include stations with at least 30 observations
station_stats = station_stats[
    station_stats["observations"] >= 30
]

# Sort by average delay (worst performing first)
station_stats = station_stats.sort_values(
    "avg_delay",
    ascending=False
)

station_stats.to_csv(
    OUTPUT_DIR / "station_performance.csv",
    index=False
)


# ==========================================
# 7. DATE-WISE PERFORMANCE
# ==========================================

date_stats = df.groupby("start_date").agg(
    observations=("arrival_delay_min", "size"),
    avg_delay=("arrival_delay_min", "mean"),
    median_delay=("arrival_delay_min", "median"),
    punctuality=("is_punctual", "mean")
).reset_index()

date_stats["punctuality"] *= 100

date_stats.to_csv(
    OUTPUT_DIR / "date_performance.csv",
    index=False
)


# ==========================================
# 8. DELAY CATEGORIES
# ==========================================

df["delay_category"] = pd.cut(
    df["arrival_delay_min"],
    bins=[
        -float("inf"),
        0,
        15,
        60,
        180,
        float("inf")
    ],
    labels=[
        "Early",
        "On Time (0-15 min)",
        "Minor Delay (15-60 min)",
        "Major Delay (60-180 min)",
        "Severe Delay (180+ min)"
    ],
    right=False
)

delay_distribution = (
    df["delay_category"]
    .value_counts()
    .rename_axis("category")
    .reset_index(name="records")
)

# Include percentage of total observations
delay_distribution["percentage"] = (
    delay_distribution["records"] / len(df) * 100
).round(2)

delay_distribution.to_csv(
    OUTPUT_DIR / "delay_distribution.csv",
    index=False
)


# ==========================================
# 9. DISPLAY RESULTS
# ==========================================

print("\n========== TOP 10 MOST DELAYED TRAINS ==========")

print(
    train_stats.head(10).to_string(index=False)
)

print("\n========== TOP 10 MOST DELAYED STATIONS ==========")

print(
    station_stats.head(10).to_string(index=False)
)

print("\n========== DATE-WISE PERFORMANCE ==========")

print(
    date_stats.to_string(index=False)
)

print("\n========== DELAY DISTRIBUTION ==========")

print(
    delay_distribution.to_string(index=False)
)


# ==========================================
# 10. SAVE FINAL ANALYSIS
# ==========================================

print("\n========== EXPORTED FILES ==========")

print("train_performance.csv")
print("station_performance.csv")
print("date_performance.csv")
print("delay_distribution.csv")

print("\nEDA completed successfully!")
print("Results saved in:", OUTPUT_DIR)
