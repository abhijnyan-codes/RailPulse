
import pandas as pd
from pathlib import Path

# =========================================
# 1. PATHS
# =========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR / "data" / "processed" / "ml"
    / "journey_training_data_v2.parquet"
)

OUTPUT_PATH = (
    BASE_DIR / "data" / "processed" / "ml"
    / "journey_training_data_historical.parquet"
)

# =========================================
# 2. LOAD DATA
# =========================================

print("Loading original dataset...")

df = pd.read_parquet(INPUT_PATH)

df["train_number"] = df["train_number"].astype(str)

df["start_date"] = pd.to_datetime(
    df["start_date"]
).dt.normalize()

df = df.sort_values(
    ["train_number", "start_date"]
).reset_index(drop=True)

print("Original shape:", df.shape)

# =========================================
# 3. HISTORICAL FEATURE FUNCTION
# =========================================

def add_historical_features(group):

    # Preserve train identity explicitly
    train_number = group["train_number"].iloc[0]

    group = group.sort_values(
        "start_date"
    ).copy()

    group["train_number"] = train_number

    # Previous journey delay
    group["previous_destination_delay"] = (
        group["destination_delay"].shift(1)
    )

    # Number of previous journeys
    group["historical_journey_count"] = (
        group["destination_delay"]
        .shift(1)
        .expanding()
        .count()
    )

    # Previous destination delays only
    historical = group.set_index(
        "start_date"
    )["destination_delay"].shift(1)

    # Previous 7 calendar days
    group["rolling_7d_avg_delay"] = (
        historical
        .rolling("7D", min_periods=1)
        .mean()
        .to_numpy()
    )

    # Previous 30 calendar days
    group["rolling_30d_avg_delay"] = (
        historical
        .rolling("30D", min_periods=1)
        .mean()
        .to_numpy()
    )

    # Historical punctuality
    punctual = (
        group["destination_delay"] <= 15
    ).astype(float)

    punctual_history = pd.Series(
        punctual.to_numpy(),
        index=group["start_date"]
    ).shift(1)

    group["rolling_30d_punctuality"] = (
        punctual_history
        .rolling("30D", min_periods=1)
        .mean()
        .to_numpy() * 100
    )

    return group


# =========================================
# 4. PROCESS EACH TRAIN
# =========================================

print("\nGenerating historical features...")

processed_groups = []

for train_number, group in df.groupby(
    "train_number",
    sort=False
):

    processed = add_historical_features(group)

    processed_groups.append(processed)

df = pd.concat(
    processed_groups,
    ignore_index=True
)

df = df.sort_values(
    ["train_number", "start_date"]
).reset_index(drop=True)

# =========================================
# 5. VALIDATION
# =========================================

historical_columns = [
    "previous_destination_delay",
    "historical_journey_count",
    "rolling_7d_avg_delay",
    "rolling_30d_avg_delay",
    "rolling_30d_punctuality"
]

print("\nFINAL DATASET")
print("=" * 55)

print("Shape:", df.shape)
print("Unique trains:", df["train_number"].nunique())

print("\nColumns:")
print(df.columns.tolist())

print("\nHistorical feature summary:")
print(df[historical_columns].describe().round(2))

print("\nMissing values:")
print(df[historical_columns].isnull().sum())

# Verify first journey of every train has no previous delay
first_journeys = df.groupby(
    "train_number"
).head(1)

assert first_journeys[
    "previous_destination_delay"
].isna().all()

# Verify train_number was preserved
assert "train_number" in df.columns
assert df["train_number"].nunique() == 296

# =========================================
# 6. SAVE
# =========================================

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_parquet(
    OUTPUT_PATH,
    index=False
)

print("\nSaved:", OUTPUT_PATH)
print("\nHistorical feature generation completed.")
