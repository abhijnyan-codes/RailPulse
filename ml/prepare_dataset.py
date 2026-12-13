
import pandas as pd
from pathlib import Path

# ---------------------------------------
# 1. Paths
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "railway_300_trains"
    / "railway_master_clean.parquet"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed" / "ml"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "journey_training_data_v2.parquet"


# ---------------------------------------
# 2. Load cleaned station-level data
# ---------------------------------------

df = pd.read_parquet(INPUT_PATH)

journey_keys = ["train_number", "start_date"]

df = df.sort_values(journey_keys + ["seq"])


# ---------------------------------------
# 3. Extract origin records
# ---------------------------------------

origin = (
    df.drop_duplicates(
        subset=journey_keys,
        keep="first"
    )
    .copy()
)


# ---------------------------------------
# 4. Extract destination records
# ---------------------------------------

destination = (
    df[df["is_final_stop"]][
        journey_keys + ["arrival_delay_min"]
    ]
    .copy()
)

destination = destination.rename(
    columns={
        "arrival_delay_min": "destination_delay"
    }
)


# ---------------------------------------
# 5. Merge origin and destination
# ---------------------------------------

origin = origin.rename(
    columns={
        "departure_delay_min": "origin_delay"
    }
)

data = origin.merge(
    destination,
    on=journey_keys,
    how="inner",
    validate="one_to_one"
)


# ---------------------------------------
# 6. Existing features
# ---------------------------------------

data["month"] = data["start_date"].dt.month

data["weekday"] = data["start_date"].dt.day_of_week

data["departure_hour"] = (
    data["scheduled_departure"].dt.hour
)


# ---------------------------------------
# 7. New feature engineering
# ---------------------------------------

# Categorize origin departure delay
data["origin_delay_band"] = pd.cut(
    data["origin_delay"],
    bins=[-float("inf"), 0, 15, 60, float("inf")],
    labels=[
        "On Time",
        "Minor Delay",
        "Moderate Delay",
        "Major Delay"
    ],
    include_lowest=True
)

# Nonlinear representation of origin delay
data["origin_delay_squared"] = (
    data["origin_delay"] ** 2
)

# Interaction between origin delay and train category
data["origin_delay_category"] = (
    data["category"].astype(str)
    + "_"
    + data["origin_delay_band"].astype(str)
)


# ---------------------------------------
# 8. Select training columns
# ---------------------------------------

required_columns = [
    "train_number",
    "category",
    "start_date",
    "month",
    "weekday",
    "departure_hour",
    "origin_delay",
    "origin_delay_band",
    "origin_delay_squared",
    "origin_delay_category",
    "destination_delay"
]

data = data[required_columns].copy()

data = data.dropna(
    subset=required_columns
)


# ---------------------------------------
# 9. Save dataset
# ---------------------------------------

data.to_parquet(
    OUTPUT_PATH,
    index=False
)


# ---------------------------------------
# 10. Dataset report
# ---------------------------------------

print("\nUPDATED ML DATASET CREATED")
print("=" * 50)

print("Rows:", len(data))
print("Columns:", len(data.columns))

print("\nColumns:")
print(data.columns.tolist())

print("\nMissing values:")
print(data.isna().sum())

print("\nOrigin delay bands:")
print(data["origin_delay_band"].value_counts())

print("\nTarget statistics:")
print(data["destination_delay"].describe())

print("\nSaved to:", OUTPUT_PATH)
