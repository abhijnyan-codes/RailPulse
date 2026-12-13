
from datasets import load_dataset
import pandas as pd
import random
import json

from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

DATASET_ID = "pjay-in/indian-railways-delays"
CONFIG = "2025-02-08_2026-02-07"

TARGET_TRAINS = 300
CHUNK_SIZE = 100_000
SEED = 42

OUTPUT_DIR = Path("data/raw/railway_300_trains")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

rng = random.Random(SEED)

# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_stream():
    return load_dataset(
        DATASET_ID,
        CONFIG,
        split="train",
        streaming=True
    )


# ==========================================
# 3. SELECT 300 DISTINCT TRAINS
# ==========================================

print("Pass 1: Identifying distinct train numbers...")

ds = load_stream()

seen_trains = set()
selected_trains = []

for row in ds:

    train_number = row.get("train_number")

    if train_number is None:
        continue

    train_number = str(train_number)

    if train_number in seen_trains:
        continue

    seen_trains.add(train_number)

    # Reservoir sampling ensures selection across
    # the entire stream rather than its first records.
    if len(selected_trains) < TARGET_TRAINS:
        selected_trains.append(train_number)

    else:
        index = rng.randrange(len(seen_trains))

        if index < TARGET_TRAINS:
            selected_trains[index] = train_number

print("Distinct trains found:", len(seen_trains))
print("Selected trains:", len(selected_trains))

if len(selected_trains) < TARGET_TRAINS:
    raise RuntimeError(
        f"Only {len(selected_trains)} distinct trains found."
    )

selected_set = set(selected_trains)


# ==========================================
# 4. EXTRACT ALL RECORDS FOR SELECTED TRAINS
# ==========================================

print("\nPass 2: Extracting all station records...")

ds = load_stream()

records = []
total_saved = 0
chunk_number = 0

min_date = None
max_date = None

for row in ds:

    train_number = row.get("train_number")

    if train_number is None:
        continue

    if str(train_number) not in selected_set:
        continue

    records.append(row)

    journey_date = row.get("start_date")

    if journey_date is not None:
        if min_date is None or journey_date < min_date:
            min_date = journey_date

        if max_date is None or journey_date > max_date:
            max_date = journey_date

    if len(records) >= CHUNK_SIZE:

        df = pd.DataFrame(records)

        chunk_number += 1

        filename = OUTPUT_DIR / (
            f"railway_300_{chunk_number:03d}.parquet"
        )

        df.to_parquet(
            filename,
            index=False,
            engine="pyarrow"
        )

        total_saved += len(df)

        print(
            f"Saved {filename.name} | "
            f"{total_saved:,} records"
        )

        records = []


# ==========================================
# 5. SAVE REMAINING RECORDS
# ==========================================

if records:

    df = pd.DataFrame(records)

    chunk_number += 1

    filename = OUTPUT_DIR / (
        f"railway_300_{chunk_number:03d}.parquet"
    )

    df.to_parquet(
        filename,
        index=False,
        engine="pyarrow"
    )

    total_saved += len(df)

    print(
        f"Saved {filename.name} | "
        f"{total_saved:,} records"
    )


# ==========================================
# 6. SAVE MANIFEST
# ==========================================

manifest = {
    "source": DATASET_ID,
    "configuration": CONFIG,
    "target_trains": TARGET_TRAINS,
    "selected_trains": len(selected_set),
    "actual_records": total_saved,
    "chunk_size": CHUNK_SIZE,
    "random_seed": SEED,
    "date_range": {
        "start": str(min_date),
        "end": str(max_date)
    },
    "format": "parquet"
}

with open(
    OUTPUT_DIR / "manifest.json",
    "w"
) as f:
    json.dump(manifest, f, indent=4)


# ==========================================
# 7. COMPLETION
# ==========================================

print("\n========== EXTRACTION COMPLETE ==========")

print("Selected trains:", len(selected_set))
print("Total records:", total_saved)
print("Total files:", chunk_number)
print("Date range:", min_date, "to", max_date)

print("Manifest saved at:", OUTPUT_DIR / "manifest.json")
