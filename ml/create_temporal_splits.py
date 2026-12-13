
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
    / "ml"
    / "journey_training_data_v2.parquet"
)

OUTPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "ml"
    / "journey_training_data_temporal_split.parquet"
)

REPORT_PATH = (
    BASE_DIR
    / "ml"
    / "evaluation"
    / "temporal_split_report.csv"
)

# ---------------------------------------
# 2. Load and sort data
# ---------------------------------------

df = pd.read_parquet(INPUT_PATH)

df["start_date"] = pd.to_datetime(df["start_date"]).dt.normalize()
df = df.sort_values(
    ["start_date", "train_number"]
).reset_index(drop=True)

# ---------------------------------------
# 3. Split by unique calendar dates
# ---------------------------------------

unique_dates = sorted(df["start_date"].unique())

total_dates = len(unique_dates)

train_end = int(total_dates * 0.70)
validation_end = int(total_dates * 0.80)

train_dates = set(unique_dates[:train_end])
validation_dates = set(
    unique_dates[train_end:validation_end]
)
test_dates = set(unique_dates[validation_end:])

# ---------------------------------------
# 4. Assign partitions
# ---------------------------------------

df["split"] = "test"

df.loc[df["start_date"].isin(train_dates), "split"] = "train"

df.loc[
    df["start_date"].isin(validation_dates),
    "split"
] = "validation"

# ---------------------------------------
# 5. Print partition details
# ---------------------------------------

print("\nTEMPORAL DATASET SPLIT")
print("=" * 65)

for split_name in ["train", "validation", "test"]:

    subset = df[df["split"] == split_name]

    print(f"\n{split_name.upper()} SET")
    print("-" * 40)
    print("Journeys:", len(subset))
    print("Unique trains:", subset["train_number"].nunique())
    print("Start date:", subset["start_date"].min().date())
    print("End date:", subset["start_date"].max().date())

# ---------------------------------------
# 6. Verify no date overlap
# ---------------------------------------

train_set = set(df[df["split"] == "train"]["start_date"])
val_set = set(df[df["split"] == "validation"]["start_date"])
test_set = set(df[df["split"] == "test"]["start_date"])

assert train_set.isdisjoint(val_set)
assert train_set.isdisjoint(test_set)
assert val_set.isdisjoint(test_set)

print("\nDATE OVERLAP CHECK")
print("=" * 65)
print("Train vs validation:", len(train_set & val_set))
print("Train vs test:", len(train_set & test_set))
print("Validation vs test:", len(val_set & test_set))

# ---------------------------------------
# 7. Save split dataset and report
# ---------------------------------------

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

df.to_parquet(OUTPUT_PATH, index=False)

report = []

for split_name in ["train", "validation", "test"]:

    subset = df[df["split"] == split_name]

    report.append({
        "split": split_name,
        "journeys": len(subset),
        "unique_trains": subset["train_number"].nunique(),
        "start_date": subset["start_date"].min(),
        "end_date": subset["start_date"].max(),
    })

pd.DataFrame(report).to_csv(REPORT_PATH, index=False)

print("\nSaved dataset:")
print(OUTPUT_PATH)

print("\nSaved report:")
print(REPORT_PATH)

print("\nTemporal split completed successfully.")
