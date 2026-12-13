
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data/processed/ml/journey_training_data_v2.parquet"
MODEL_PATH = BASE_DIR / "ml/models/xgboost_tuned.joblib"
OUTPUT_DIR = BASE_DIR / "ml/evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(DATA_PATH)
df = df.sort_values("start_date").reset_index(drop=True)

target = "destination_delay"

features = [
    "train_number",
    "category",
    "month",
    "weekday",
    "departure_hour",
    "origin_delay",
    "origin_delay_band",
]

# Recreate the exact 70/10/20 split
n = len(df)

train_end = int(n * 0.70)
validation_end = int(n * 0.80)

test = df.iloc[validation_end:].copy()

X_test = test[features]
y_test = test[target]

# Load model
model = joblib.load(MODEL_PATH)

predictions = model.predict(X_test)

# Calculate residuals
results = test[
    ["train_number", "start_date", target]
].copy()

results["predicted_delay"] = predictions
results["residual"] = (
    results[target] - results["predicted_delay"]
)
results["absolute_error"] = results["residual"].abs()

# Overall evaluation
print("\nTUNED XGBOOST TEST RESULTS")
print("=" * 55)

print(f"MAE:  {mean_absolute_error(y_test, predictions):.2f}")
print(
    f"RMSE: {np.sqrt(mean_squared_error(y_test, predictions)):.2f}"
)
print(f"R2:   {r2_score(y_test, predictions):.4f}")

print(f"Mean residual: {results['residual'].mean():.2f}")
print(
    f"Underprediction: "
    f"{(results['residual'] > 0).mean() * 100:.2f}%"
)

# Error by delay category
results["delay_group"] = pd.cut(
    results[target],
    bins=[-np.inf, 0, 15, 60, 180, np.inf],
    labels=["Early", "0-15", "16-60", "61-180", "Over 180"]
)

group_analysis = results.groupby(
    "delay_group", observed=False
).agg(
    journeys=("residual", "size"),
    actual_average=(target, "mean"),
    predicted_average=("predicted_delay", "mean"),
    mean_residual=("residual", "mean"),
    MAE=("absolute_error", "mean"),
).round(2)

print("\nERROR BY DELAY GROUP")
print("=" * 65)
print(group_analysis.to_string())

# Error by train
train_analysis = results.groupby("train_number").agg(
    journeys=("residual", "size"),
    actual_average=(target, "mean"),
    predicted_average=("predicted_delay", "mean"),
    MAE=("absolute_error", "mean"),
    mean_residual=("residual", "mean"),
)

train_analysis = train_analysis[
    train_analysis["journeys"] >= 30
].sort_values("MAE", ascending=False).round(2)

print("\nWORST-PERFORMING TRAINS")
print("=" * 65)
print(train_analysis.head(15).to_string())

# Save reports
results.to_csv(
    OUTPUT_DIR / "tuned_xgboost_predictions.csv",
    index=False
)

group_analysis.to_csv(
    OUTPUT_DIR / "tuned_xgboost_error_by_group.csv"
)

train_analysis.to_csv(
    OUTPUT_DIR / "tuned_xgboost_error_by_train.csv"
)

print("\nReports saved:", OUTPUT_DIR.resolve())
