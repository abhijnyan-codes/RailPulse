import json
from pathlib import Path

import numpy as np
import pandas as pd

# ==========================================
# 1. CONFIGURATION
# ==========================================

RAW_DIR = Path("data/raw/railway_300_trains")
OUTPUT_DIR = Path("data/processed/railway_300_trains")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RUN_KEY = ["train_number", "start_date"]

PUNCTUAL_MAX_DELAY_MIN = 15      # punctual = delay <= 15 min (early included)
EXTREME_DELAY_MIN = 720          # 12 hours
MISMATCH_TOLERANCE_MIN = 2
FLAG = "flag_"                   # prefix for temporary rule columns

DELAY_LABELS = [
    "Early",
    "On Time (0-15 min)",
    "Minor Delay (15-60 min)",
    "Major Delay (60-180 min)",
    "Severe Delay (180+ min)",
]

print("Loading 300-train railway dataset...")

files = sorted(RAW_DIR.glob("railway_300_*.parquet"))
if not files:
    raise FileNotFoundError("No extraction Parquet files found.")

df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
raw_records = len(df)
print("Raw records:", raw_records)


# ==========================================
# 2. NORMALIZE DATA TYPES
# ==========================================

df["train_number"] = df["train_number"].astype("string")
df["station_code"] = df["station_code"].astype("string")
df["seq"] = pd.to_numeric(df["seq"], errors="coerce")

# Raw start_date can arrive as Python date objects, not datetimes
df["start_date"] = pd.to_datetime(df["start_date"])

df["arrival_delay_min"] = pd.to_numeric(df["arrival_delay_min"], errors="coerce")

# Blank category -> "Unknown" (the source leaves it empty for premium trains
# and for trains with conflicting types)
_cat = df["category"].astype("string").str.strip().fillna("")
df["category"] = _cat.where(_cat != "", "Unknown")

df["calculated_arrival_delay"] = (
    df["actual_arrival"] - df["scheduled_arrival"]
).dt.total_seconds() / 60

total_journeys = df.groupby(RUN_KEY, dropna=False).ngroups
print("Total journeys:", total_journeys)

train_info = df.drop_duplicates("train_number")[
    ["train_number", "train_name", "category"]
]


# ==========================================
# 3. VALIDATION RULES (row level)
# ==========================================

is_origin = df["seq"].eq(1)
seq_group = df.groupby(RUN_KEY, dropna=False)["seq"]

rules = {
    # non-origin stop without actual/scheduled arrival
    "missing_arrival": ~is_origin
    & (df["actual_arrival"].isna() | df["scheduled_arrival"].isna()),

    # |delay| > 12 hours
    "extreme_delay": ~is_origin
    & df["calculated_arrival_delay"].abs().gt(EXTREME_DELAY_MIN),

    # stored delay disagrees with timestamp-derived delay
    # (consistency check only: in this source the two are linked by design)
    "delay_mismatch": ~is_origin
    & df["arrival_delay_min"].notna()
    & df["calculated_arrival_delay"].notna()
    & (
        (df["arrival_delay_min"] - df["calculated_arrival_delay"]).abs()
        > MISMATCH_TOLERANCE_MIN
    ),

    "invalid_status": df["status"].ne("completed"),
    "invalid_sequence": df["seq"].isna() | df["seq"].le(0),

    # journey must start at 1 and have no internal gaps
    "invalid_sequence_continuity": (seq_group.transform("min") != 1)
    | (seq_group.transform("max") != seq_group.transform("nunique")),

    "duplicate_key": df.duplicated(subset=RUN_KEY + ["seq"], keep=False),
}

flag_cols = []
for name, mask in rules.items():
    df[FLAG + name] = mask.astype(bool)
    flag_cols.append(FLAG + name)

df["row_failed_validation"] = df[flag_cols].any(axis=1)
df["journey_failed_validation"] = df.groupby(RUN_KEY, dropna=False)[
    "row_failed_validation"
].transform("any")


# ==========================================
# 4. WHY WAS EACH JOURNEY EXCLUDED?
# ==========================================

journey_flags = df.groupby(RUN_KEY, dropna=False)[flag_cols].any()
journey_flags.columns = list(rules)

excluded = journey_flags[journey_flags.any(axis=1)].copy()
reason_cols = list(rules)
excluded["reasons"] = [
    ",".join(c for c, hit in zip(reason_cols, row) if hit)
    for row in excluded[reason_cols].to_numpy()
]
excluded["stops_in_journey"] = (
    df.groupby(RUN_KEY, dropna=False).size().reindex(excluded.index)
)
excluded["stops_missing_arrival"] = (
    df[rules["missing_arrival"]]
    .groupby(RUN_KEY, dropna=False)
    .size()
    .reindex(excluded.index)
    .fillna(0)
    .astype(int)
)
excluded = excluded.reset_index().merge(train_info, on="train_number", how="left")
excluded[reason_cols] = excluded[reason_cols].astype(int)

invalid_journey_count = len(excluded)
journeys_failed_by_rule = {k: int(v) for k, v in journey_flags.sum().items()}
rows_failed_by_rule = {k: int(m.sum()) for k, m in rules.items()}

# Where are the missing arrivals?
missing_by_station = (
    df[rules["missing_arrival"]]
    .groupby("station_code")
    .size()
    .sort_values(ascending=False)
    .rename("missing_arrival_rows")
    .reset_index()
)


# ==========================================
# 5. BUILD CLEAN DATASETS
# ==========================================

clean_df = df.loc[~df["journey_failed_validation"]].copy()
retained_journeys = clean_df.groupby(RUN_KEY, dropna=False).ngroups

clean_df["is_final_stop"] = clean_df["seq"].eq(
    clean_df.groupby(RUN_KEY, dropna=False)["seq"].transform("max")
)

arrival_df = clean_df[
    (clean_df["seq"] > 1)
    & clean_df["actual_arrival"].notna()
    & clean_df["scheduled_arrival"].notna()
].copy()

arrival_df["arrival_delay_min"] = arrival_df["calculated_arrival_delay"]
arrival_df["is_punctual"] = arrival_df["arrival_delay_min"] <= PUNCTUAL_MAX_DELAY_MIN

# Category boundaries now match the punctuality rule exactly:
#   delay < 0 -> Early | 0..15 -> On Time | >15..60 -> Minor
#   >60..180 -> Major  | >180 -> Severe
d = arrival_df["arrival_delay_min"]
arrival_df["delay_category"] = pd.Categorical(
    np.select(
        [d < 0, d <= 15, d <= 60, d <= 180],
        DELAY_LABELS[:4],
        default=DELAY_LABELS[4],
    ),
    categories=DELAY_LABELS,
    ordered=True,
)

remaining_duplicates = int(clean_df.duplicated(subset=RUN_KEY + ["seq"]).sum())


# ==========================================
# 6. TRAIN-LEVEL RETENTION
# ==========================================

raw_j = df.drop_duplicates(RUN_KEY).groupby("train_number").size().rename("raw_journeys")
kept_j = (
    clean_df.drop_duplicates(RUN_KEY)
    .groupby("train_number")
    .size()
    .rename("retained_journeys")
)
train_retention = train_info.set_index("train_number").join(raw_j).join(kept_j)
train_retention["retained_journeys"] = (
    train_retention["retained_journeys"].fillna(0).astype(int)
)
train_retention["excluded_journeys"] = (
    train_retention["raw_journeys"] - train_retention["retained_journeys"]
)
train_retention["retention_pct"] = (
    100 * train_retention["retained_journeys"] / train_retention["raw_journeys"]
).round(1)
train_retention = train_retention.sort_values("retention_pct")

lost_trains = {}
for t in train_retention.index[train_retention["retained_journeys"] == 0]:
    top = (
        df[rules["missing_arrival"] & df["train_number"].eq(t)]
        .groupby("station_code")
        .size()
        .sort_values(ascending=False)
        .head(3)
    )
    lost_trains[str(t)] = {
        "train_name": str(train_retention.loc[t, "train_name"]),
        "category": str(train_retention.loc[t, "category"]),
        "raw_journeys": int(train_retention.loc[t, "raw_journeys"]),
        "top_missing_stations": {str(k): int(v) for k, v in top.items()},
    }


# ==========================================
# 7. METRICS
# ==========================================

def pct(series):
    return round(float(series.mean() * 100), 2) if len(series) else None


final_df = arrival_df[arrival_df["is_final_stop"]]

# Bias check: punctuality of the stops we DO have in the excluded journeys
excl_rows = df[df["journey_failed_validation"]]
excl_arr = excl_rows[
    (excl_rows["seq"] > 1) & excl_rows["calculated_arrival_delay"].notna()
]
excluded_punctuality = (
    pct(excl_arr["calculated_arrival_delay"] <= PUNCTUAL_MAX_DELAY_MIN)
    if len(excl_arr)
    else None
)


def punctuality_by_category(frame):
    out = frame.groupby("category")["is_punctual"].agg(["mean", "size"])
    return {
        str(k): {"punctuality_pct": round(float(v["mean"] * 100), 2), "n": int(v["size"])}
        for k, v in out.iterrows()
    }


quantiles = [0, 0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
percentiles = {
    f"p{round(q * 100)}": float(v)
    for q, v in arrival_df["arrival_delay_min"].quantile(quantiles).items()
}

clean_journeys = clean_df.drop_duplicates(RUN_KEY)
journeys_per_month = (
    clean_journeys["start_date"].dt.to_period("M").astype(str).value_counts().sort_index()
)
journeys_per_train = clean_journeys.groupby("train_number").size()
trains_per_category = (
    clean_df.drop_duplicates("train_number")["category"].value_counts()
)

origin_in_clean = int(clean_df["seq"].eq(1).sum())
reconciliation_ok = bool(
    (total_journeys - invalid_journey_count == retained_journeys)
    and (len(clean_df) - origin_in_clean == len(arrival_df))
)


# ==========================================
# 8. SAVE OUTPUTS
# ==========================================

drop_cols = (
    flag_cols
    + ["row_failed_validation", "journey_failed_validation"]
    + ["arrival_reported", "departure_reported", "run_quality"]  # empty in this subset
)

clean_df.drop(columns=drop_cols, errors="ignore").to_parquet(
    OUTPUT_DIR / "railway_master_clean.parquet", index=False
)
arrival_df.drop(columns=drop_cols, errors="ignore").to_parquet(
    OUTPUT_DIR / "railway_arrivals_clean.parquet", index=False
)
excluded.to_csv(OUTPUT_DIR / "excluded_journeys.csv", index=False)
train_retention.to_csv(OUTPUT_DIR / "train_retention.csv")
missing_by_station.to_csv(OUTPUT_DIR / "missing_arrival_by_station.csv", index=False)


# ==========================================
# 9. QUALITY REPORT
# ==========================================

report = {
    "source_records": int(raw_records),
    "source_trains": int(df["train_number"].nunique()),
    "source_journeys": int(total_journeys),
    "date_range_start": str(df["start_date"].min()),
    "date_range_end": str(df["start_date"].max()),

    "invalid_journeys": int(invalid_journey_count),
    "invalid_journey_pct": round(100 * invalid_journey_count / total_journeys, 2),
    "retained_journeys": int(retained_journeys),
    "retained_records": int(len(clean_df)),
    "removed_records": int(raw_records - len(clean_df)),
    "origin_records_in_clean": origin_in_clean,
    "eligible_arrival_records": int(len(arrival_df)),
    "reconciliation_ok": reconciliation_ok,

    "journeys_failed_by_rule": journeys_failed_by_rule,
    "rows_failed_by_rule": rows_failed_by_rule,
    "remaining_duplicates": remaining_duplicates,
    "retained_trains": int((train_retention["retained_journeys"] > 0).sum()),
    "trains_with_no_retained_journeys": lost_trains,

    "average_arrival_delay": round(float(arrival_df["arrival_delay_min"].mean()), 2),
    "median_arrival_delay": round(float(arrival_df["arrival_delay_min"].median()), 2),
    "delay_percentiles": percentiles,

    "punctuality_all_stops_pct": pct(arrival_df["is_punctual"]),
    "punctuality_destination_pct": pct(final_df["is_punctual"]),
    "destination_arrivals": int(len(final_df)),
    "punctuality_available_stops_of_excluded_journeys_pct": excluded_punctuality,
    "punctuality_all_stops_by_category": punctuality_by_category(arrival_df),
    "punctuality_destination_by_category": punctuality_by_category(final_df),
    "punctuality_definition": (
        "Arrival delay <= 15 minutes, including early arrivals; "
        "origin stops and missing arrivals excluded"
    ),

    "trains_per_category": {str(k): int(v) for k, v in trains_per_category.items()},
    "journeys_per_month": {str(k): int(v) for k, v in journeys_per_month.items()},
    "journeys_per_train": {
        k: round(float(v), 1) for k, v in journeys_per_train.describe().items()
    },
}

with open(OUTPUT_DIR / "quality_report.json", "w") as f:
    json.dump(report, f, indent=4, default=lambda o: o.item() if hasattr(o, "item") else str(o))


# ==========================================
# 10. DISPLAY
# ==========================================

print("\n========== RECORD RECONCILIATION ==========")
print(f"Raw station records            {raw_records:>10,}")
print(f"  - records of excluded journeys {raw_records - len(clean_df):>8,}  ({invalid_journey_count:,} journeys)")
print(f"Master records retained        {len(clean_df):>10,}  ({retained_journeys:,} journeys)")
print(f"  - origin records             {origin_in_clean:>10,}")
print(f"Eligible arrival records       {len(arrival_df):>10,}")
print("Reconciles:", reconciliation_ok)

print("\n========== WHY JOURNEYS WERE EXCLUDED ==========")
for k, v in journeys_failed_by_rule.items():
    print(f"{k:<30}{v:>8,} journeys")

print("\n========== PUNCTUALITY (delay <= 15 min) ==========")
print("All stops            :", report["punctuality_all_stops_pct"], "%")
print("Destination only     :", report["punctuality_destination_pct"], "%")
print("Excluded journeys*   :", excluded_punctuality, "%  (*their available stops)")

print("\n========== TRAINS WITH NO RETAINED JOURNEYS ==========")
for t, info in lost_trains.items():
    print(t, info)

print("\nTop stations with missing arrivals:")
print(missing_by_station.head(10).to_string(index=False))

print("\nSaved to", OUTPUT_DIR)
for name in [
    "railway_master_clean.parquet",
    "railway_arrivals_clean.parquet",
    "excluded_journeys.csv",
    "train_retention.csv",
    "missing_arrival_by_station.csv",
    "quality_report.json",
]:
    print("  ", name)