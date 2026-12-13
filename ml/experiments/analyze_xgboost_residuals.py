
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Project paths
DATA_PATH = Path("data/processed/ml/journey_training_data.parquet")
MODEL_PATH = Path("ml/models/xgboost.joblib")
OUTPUT_DIR = Path("ml/evaluation")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_parquet(DATA_PATH)

features = [
    "train_number",
    "category",
    "month",
    "weekday",
    "departure_hour",
    "origin_delay",
]

target = "destination_delay"

# Same chronological split used during training
df = df.sort_values("start_date").reset_index(drop=True)

cutoff = df["start_date"].quantile(0.80)

train_df = df[df["start_date"] < cutoff]
test_df = df[df["start_date"] >= cutoff].copy()

X_test = test_df[features]
y_test = test_df[target]

# Load model and predict
model = joblib.load(MODEL_PATH)
predictions = model.predict(X_test)

# Calculate residuals
results = test_df[
    ["train_number", "start_date", "origin_delay", target]
].copy()

results["predicted_delay"] = predictions
results["residual"] = results[target] - results["predicted_delay"]
results["absolute_error"] = results["residual"].abs()

# Positive residual = underprediction
# Negative residual = overprediction

print("\nOVERALL RESIDUAL ANALYSIS")
print("=" * 45)

print(f"Mean residual: {results['residual'].mean():.2f} min")
print(f"Median residual: {results['residual'].median():.2f} min")
print(f"Underpredictions: {(results['residual'] > 0).mean() * 100:.2f}%")
print(f"Overpredictions: {(results['residual'] < 0).mean() * 100:.2f}%")

# Error grouped by actual delay
results["actual_delay_group"] = pd.cut(
    results[target],
    bins=[-np.inf, 0, 15, 60, 180, np.inf],
    labels=["Early", "0-15", "16-60", "61-180", "Over 180"],
    right=True,
)

group_analysis = results.groupby(
    "actual_delay_group", observed=False
).agg(
    journeys=("residual", "size"),
    mean_actual=(target, "mean"),
    mean_predicted=("predicted_delay", "mean"),
    mean_residual=("residual", "mean"),
    MAE=("absolute_error", "mean"),
).round(2)

print("\nRESIDUALS BY DELAY GROUP")
print("=" * 45)
print(group_analysis)

# Train-level systematic errors
train_analysis = results.groupby("train_number").agg(
    journeys=("residual", "size"),
    mean_actual=(target, "mean"),
    mean_predicted=("predicted_delay", "mean"),
    mean_residual=("residual", "mean"),
    MAE=("absolute_error", "mean"),
).round(2)

train_analysis = train_analysis[
    train_analysis["journeys"] >= 30
].sort_values("mean_residual", ascending=False)

print("\nTRAINS WITH HIGHEST UNDERPREDICTION")
print("=" * 45)
print(train_analysis.head(10))

print("\nTRAINS WITH HIGHEST OVERPREDICTION")
print("=" * 45)
print(train_analysis.tail(10))

# Save reports
results.to_csv(
    OUTPUT_DIR / "xgboost_residuals.csv", index=False
)

group_analysis.to_csv(
    OUTPUT_DIR / "xgboost_residuals_by_delay_group.csv"
)

train_analysis.to_csv(
    OUTPUT_DIR / "xgboost_residuals_by_train.csv"
)

print(f"\nReports saved in: {OUTPUT_DIR.resolve()}")
