
import pandas as pd
import numpy as np

from pathlib import Path

# ---------------------------------------
# 1. Paths
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR
    / "ml"
    / "evaluation"
    / "tuned_xgboost_predictions.csv"
)

OUTPUT_DIR = BASE_DIR / "ml" / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------
# 2. Load predictions
# ---------------------------------------

df = pd.read_csv(INPUT_PATH)

TARGET = "destination_delay"
PREDICTION = "predicted_delay"

df["residual"] = df[TARGET] - df[PREDICTION]
df["absolute_error"] = df["residual"].abs()


# ---------------------------------------
# 3. Overall residual statistics
# ---------------------------------------

print("\nRESIDUAL DISTRIBUTION")
print("=" * 60)

print(df["residual"].describe().round(2))

print("\nABSOLUTE ERROR PERCENTILES")
print("=" * 60)

percentiles = [50, 75, 90, 95, 99]

for p in percentiles:
    value = np.percentile(df["absolute_error"], p)
    print(f"{p}th percentile: {value:.2f} minutes")


# ---------------------------------------
# 4. Prediction error direction
# ---------------------------------------

under = (df["residual"] > 0).sum()
over = (df["residual"] < 0).sum()
exact = (df["residual"] == 0).sum()

print("\nPREDICTION DIRECTION")
print("=" * 60)

print("Underpredictions:", under)
print("Overpredictions:", over)
print("Exact predictions:", exact)

print(f"Underprediction %: {under / len(df) * 100:.2f}%")
print(f"Overprediction %: {over / len(df) * 100:.2f}%")


# ---------------------------------------
# 5. Error by actual delay percentile
# ---------------------------------------

df["actual_delay_quantile"] = pd.qcut(
    df[TARGET],
    q=10,
    duplicates="drop"
)

quantile_analysis = df.groupby(
    "actual_delay_quantile",
    observed=False
).agg(
    journeys=(TARGET, "size"),
    actual_mean=(TARGET, "mean"),
    predicted_mean=(PREDICTION, "mean"),
    mean_residual=("residual", "mean"),
    MAE=("absolute_error", "mean"),
    max_absolute_error=("absolute_error", "max"),
).round(2)

print("\nERROR BY ACTUAL DELAY DECILE")
print("=" * 85)
print(quantile_analysis.to_string())


# ---------------------------------------
# 6. Largest prediction errors
# ---------------------------------------

worst_errors = df.nlargest(
    20,
    "absolute_error"
)[
    [
        "train_number",
        "start_date",
        TARGET,
        PREDICTION,
        "residual",
        "absolute_error",
    ]
]

print("\nTOP 20 LARGEST PREDICTION ERRORS")
print("=" * 85)
print(worst_errors.to_string(index=False))


# ---------------------------------------
# 7. Severe delay error analysis
# ---------------------------------------

severe = df[df[TARGET] > 180].copy()

print("\nSEVERE DELAY ANALYSIS (>180 MIN)")
print("=" * 60)

if len(severe) > 0:

    print("Journeys:", len(severe))
    print(f"Actual mean: {severe[TARGET].mean():.2f}")
    print(f"Predicted mean: {severe[PREDICTION].mean():.2f}")
    print(f"Mean underprediction: {severe['residual'].mean():.2f}")
    print(f"Median absolute error: {severe['absolute_error'].median():.2f}")
    print(f"90th percentile absolute error: {severe['absolute_error'].quantile(0.90):.2f}")

else:
    print("No severe-delay journeys found.")


# ---------------------------------------
# 8. Save reports
# ---------------------------------------

quantile_analysis.to_csv(
    OUTPUT_DIR / "tuned_residual_by_decile.csv"
)

worst_errors.to_csv(
    OUTPUT_DIR / "tuned_largest_errors.csv",
    index=False
)

df.to_csv(
    OUTPUT_DIR / "tuned_full_residual_analysis.csv",
    index=False
)

print("\nReports saved successfully:")
print(OUTPUT_DIR.resolve())
