
import numpy as np
import pandas as pd
import joblib

from pathlib import Path


# ==================================================
# CONFIGURATION
# ==================================================

DATA_PATH = Path(
    "data/processed/ml/journey_training_data_v2.parquet"
)

MODEL_DIR = Path("ml/models")
OUTPUT_DIR = Path("ml/evaluation")

# EXACT features used when training quantile models
FEATURES = [
    "train_number",
    "category",
    "month",
    "weekday",
    "departure_hour",
    "origin_delay",
    "origin_delay_band",
]


# ==================================================
# 1. LOAD DATASET
# ==================================================

print("Loading dataset...")

df = pd.read_parquet(DATA_PATH)

df["start_date"] = pd.to_datetime(df["start_date"])

# Recreate chronological split
dates = np.sort(df["start_date"].unique())

train_end = int(len(dates) * 0.70)
val_end = int(len(dates) * 0.80)

train_dates = dates[:train_end]
val_dates = dates[train_end:val_end]
test_dates = dates[val_end:]

train = df[df["start_date"].isin(train_dates)].copy()
val = df[df["start_date"].isin(val_dates)].copy()
test = df[df["start_date"].isin(test_dates)].copy()

print("\nPARTITIONS")
print("-" * 50)
print(f"Training:   {len(train)}")
print(f"Validation: {len(val)}")
print(f"Test:       {len(test)}")


# ==================================================
# 2. PREPARE FEATURES
# ==================================================

missing_columns = set(FEATURES) - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Dataset is missing required features: {missing_columns}"
    )

X_val = val[FEATURES]
y_val = val["destination_delay"].to_numpy()

X_test = test[FEATURES]
y_test = test["destination_delay"].to_numpy()


# ==================================================
# 3. LOAD QUANTILE MODELS
# ==================================================

print("\nLoading quantile models...")

q10 = joblib.load(
    MODEL_DIR / "xgboost_quantile_10.joblib"
)

q50 = joblib.load(
    MODEL_DIR / "xgboost_quantile_50.joblib"
)

q90 = joblib.load(
    MODEL_DIR / "xgboost_quantile_90.joblib"
)

print("All models loaded successfully.")

# Verify model feature expectations
for name, model in [
    ("Q10", q10),
    ("Q50", q50),
    ("Q90", q90)
]:
    expected = list(model.feature_names_in_)

    if expected != FEATURES:
        raise ValueError(
            f"{name} feature mismatch.\n"
            f"Expected: {expected}\n"
            f"Provided: {FEATURES}"
        )


# ==================================================
# 4. VALIDATION PREDICTIONS
# ==================================================

print("\nGenerating validation predictions...")

val_lower = q10.predict(X_val)
val_median = q50.predict(X_val)
val_upper = q90.predict(X_val)

# Correct any quantile crossing by sorting
val_quantiles = np.sort(
    np.column_stack([
        val_lower,
        val_median,
        val_upper
    ]),
    axis=1
)

val_lower = val_quantiles[:, 0]
val_median = val_quantiles[:, 1]
val_upper = val_quantiles[:, 2]


# ==================================================
# 5. CONFORMAL CALIBRATION
# ==================================================

print("\nCalculating calibration correction...")

scores = np.maximum.reduce([
    val_lower - y_val,
    y_val - val_upper,
    np.zeros(len(y_val))
])

alpha = 0.20
n = len(scores)

quantile_level = min(
    np.ceil((n + 1) * (1 - alpha)) / n,
    1.0
)

correction = np.quantile(
    scores,
    quantile_level,
    method="higher"
)

print(f"Calibration correction: {correction:.2f} minutes")


# ==================================================
# 6. TEST PREDICTIONS
# ==================================================

print("\nGenerating test predictions...")

test_lower = q10.predict(X_test)
test_median = q50.predict(X_test)
test_upper = q90.predict(X_test)

test_quantiles = np.sort(
    np.column_stack([
        test_lower,
        test_median,
        test_upper
    ]),
    axis=1
)

test_lower = test_quantiles[:, 0]
test_median = test_quantiles[:, 1]
test_upper = test_quantiles[:, 2]

actual = y_test


# ==================================================
# 7. CALIBRATED INTERVALS
# ==================================================

raw_lower = test_lower
raw_upper = test_upper

calibrated_lower = raw_lower - correction
calibrated_upper = raw_upper + correction

raw_coverage = np.mean(
    (actual >= raw_lower) &
    (actual <= raw_upper)
)

calibrated_coverage = np.mean(
    (actual >= calibrated_lower) &
    (actual <= calibrated_upper)
)

raw_width = np.mean(raw_upper - raw_lower)

calibrated_width = np.mean(
    calibrated_upper - calibrated_lower
)


# ==================================================
# 8. DISPLAY OVERALL RESULTS
# ==================================================

print("\nUNCALIBRATED TEST INTERVAL")
print("=" * 55)

print(f"Coverage: {raw_coverage * 100:.2f}%")
print(f"Average width: {raw_width:.2f} minutes")

print("\nCALIBRATED TEST INTERVAL")
print("=" * 55)

print("Target coverage: 80.00%")
print(f"Actual coverage: {calibrated_coverage * 100:.2f}%")
print(f"Average width: {calibrated_width:.2f} minutes")
print(f"Correction: {correction:.2f} minutes")


# ==================================================
# 9. COVERAGE BY DESTINATION SEVERITY
# ==================================================

print("\nCOVERAGE BY DESTINATION SEVERITY")
print("=" * 65)

severity = np.select(
    [
        actual <= 15,
        (actual > 15) & (actual <= 60),
        (actual > 60) & (actual <= 180),
        actual > 180
    ],
    [
        "Early/On-time",
        "Minor",
        "Major",
        "Severe"
    ],
    default="Unknown"
)

severity_order = [
    "Early/On-time",
    "Minor",
    "Major",
    "Severe"
]

severity_results = []

for group in severity_order:

    mask = severity == group

    if mask.sum() == 0:
        continue

    group_coverage = np.mean(
        (actual[mask] >= calibrated_lower[mask]) &
        (actual[mask] <= calibrated_upper[mask])
    )

    group_width = np.mean(
        calibrated_upper[mask] - calibrated_lower[mask]
    )

    severity_results.append({
        "severity": group,
        "journeys": int(mask.sum()),
        "coverage_percent": round(
            group_coverage * 100, 2
        ),
        "average_interval_width": round(
            group_width, 2
        )
    })

    print(
        f"{group:15s} | "
        f"Journeys: {mask.sum():5d} | "
        f"Coverage: {group_coverage * 100:6.2f}% | "
        f"Width: {group_width:7.2f} min"
    )


# ==================================================
# 10. SAVE RESULTS
# ==================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

results = pd.DataFrame({
    "actual_delay": actual,
    "predicted_median": test_median,
    "lower_uncalibrated": raw_lower,
    "upper_uncalibrated": raw_upper,
    "lower_calibrated": calibrated_lower,
    "upper_calibrated": calibrated_upper,
    "interval_width": calibrated_upper - calibrated_lower,
    "covered": (
        (actual >= calibrated_lower) &
        (actual <= calibrated_upper)
    )
})

results.to_csv(
    OUTPUT_DIR / "calibrated_quantile_intervals.csv",
    index=False
)

pd.DataFrame(severity_results).to_csv(
    OUTPUT_DIR / "calibrated_interval_severity_report.csv",
    index=False
)

pd.DataFrame([
    {
        "interval": "Uncalibrated",
        "coverage_percent": round(raw_coverage * 100, 2),
        "average_width_minutes": round(raw_width, 2)
    },
    {
        "interval": "Calibrated",
        "coverage_percent": round(
            calibrated_coverage * 100, 2
        ),
        "average_width_minutes": round(
            calibrated_width, 2
        )
    }
]).to_csv(
    OUTPUT_DIR / "calibration_comparison.csv",
    index=False
)


# ==================================================
# 11. COMPLETION
# ==================================================

print("\nSAVED REPORTS")
print("=" * 55)

print("1. calibrated_quantile_intervals.csv")
print("2. calibrated_interval_severity_report.csv")
print("3. calibration_comparison.csv")

print("\nCalibration experiment completed successfully.")
