
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_DIR = Path("data/processed/analytics")
OUTPUT_DIR = DATA_DIR / "charts"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading analytics data...")

train_df = pd.read_csv(DATA_DIR / "train_performance.csv")
station_df = pd.read_csv(DATA_DIR / "station_performance.csv")
date_df = pd.read_csv(DATA_DIR / "date_performance.csv")
delay_df = pd.read_csv(DATA_DIR / "delay_distribution.csv")

# Sort dates chronologically
date_df["start_date"] = pd.to_datetime(date_df["start_date"])
date_df = date_df.sort_values("start_date")

plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["axes.titlesize"] = 15
plt.rcParams["axes.labelsize"] = 11


# ==========================================
# 2. ARRIVAL DELAY DISTRIBUTION
# ==========================================

print("Creating delay distribution chart...")

delay_df = delay_df.sort_values("records", ascending=False)

plt.figure()

plt.bar(
    delay_df["category"],
    delay_df["records"]
)

plt.title("Indian Railway Arrival Delay Distribution")
plt.xlabel("Delay Category")
plt.ylabel("Number of Observations")
plt.xticks(rotation=20, ha="right")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "delay_distribution.png",
    dpi=300
)

plt.close()


# ==========================================
# 3. TOP 10 MOST DELAYED STATIONS
# ==========================================

print("Creating station performance chart...")

top_stations = station_df.sort_values(
    "avg_delay",
    ascending=False
).head(10)

top_stations = top_stations.sort_values(
    "avg_delay",
    ascending=True
)

plt.figure()

plt.barh(
    top_stations["station_code"],
    top_stations["avg_delay"]
)

plt.title("Top 10 Most Delayed Stations")
plt.xlabel("Average Arrival Delay (Minutes)")
plt.ylabel("Station Code")
plt.grid(axis="x", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "top_delayed_stations.png",
    dpi=300
)

plt.close()


# ==========================================
# 4. DAILY ARRIVAL PERFORMANCE
# ==========================================

print("Creating daily performance chart...")

fig, ax1 = plt.subplots(figsize=(13, 6))

ax1.plot(
    date_df["start_date"],
    date_df["avg_delay"],
    marker="o",
    label="Average Delay"
)

ax1.set_xlabel("Journey Start Date")
ax1.set_ylabel("Average Delay (Minutes)")
ax1.set_title("Daily Railway Arrival Performance")
ax1.tick_params(axis="x", rotation=45)
ax1.grid(alpha=0.3)

ax2 = ax1.twinx()

ax2.plot(
    date_df["start_date"],
    date_df["punctuality"],
    marker="s",
    linestyle="--",
    label="Punctuality"
)

ax2.set_ylabel("Punctuality (%)")

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()

ax1.legend(
    lines1 + lines2,
    labels1 + labels2,
    loc="upper right"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "daily_performance.png",
    dpi=300
)

plt.close(fig)


# ==========================================
# 5. TOP 10 MOST DELAYED TRAINS
# ==========================================

print("Creating train reliability chart...")

top_trains = train_df.sort_values(
    "avg_delay",
    ascending=False
).head(10)

top_trains["train_label"] = (
    top_trains["train_number"].astype(str)
    + " - "
    + top_trains["train_name"].astype(str)
)

top_trains = top_trains.sort_values(
    "avg_delay",
    ascending=True
)

plt.figure(figsize=(12, 7))

plt.barh(
    top_trains["train_label"],
    top_trains["avg_delay"]
)

plt.title("Top 10 Most Delayed Trains")
plt.xlabel("Average Arrival Delay (Minutes)")
plt.ylabel("Train")
plt.grid(axis="x", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "top_delayed_trains.png",
    dpi=300
)

plt.close()


# ==========================================
# 6. COMPLETION
# ==========================================

print("\nAll visualizations generated successfully!")

print("\nCharts saved in:", OUTPUT_DIR)

for file in OUTPUT_DIR.glob("*.png"):
    print("-", file.name)
