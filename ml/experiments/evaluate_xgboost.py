
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data/processed/ml/journey_training_data.parquet"
MODEL_PATH = BASE_DIR / "ml/models/xgboost.joblib"
OUTPUT_DIR = BASE_DIR / "ml/evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(DATA_PATH)
df = df.sort_values("start_date").reset_index(drop=True)

# Same chronological split
cutoff = df["start_date"].quantile(0.80)

train = df[df["start_date"] < cutoff].copy()
test = df[df["start_date"] >= cutoff].copy()

features = [
    "train_number",
    "category",
    "month",
    "weekday",
    "departure_hour",
    "origin_delay"
]

X_test = test[features]
y_test = test["destination_delay"]

# Load model
model = joblib.load(MODEL_PATH)

# Predictions
predictions = model.predict(X_test)

results = test[
    ["train_number", "start_date", "origin_delay", "destination_delay"]
].copy()

results["predicted_delay"] = predictions
results["absolute_error"] = abs(
    results["destination_delay"] - results["predicted_delay"]
)

results["residual"] = (
    results["destination_delay"] - results["predicted_delay"]
)

results["delay_group"] = pd.cut(
    results["destination_delay"],
    bins=[-np.inf, 0, 15, 60, 180, np.inf],
    labels=["Early", "0-15 min", "16-60 min", "61-180 min", "Over 180 min"]
)

print("\nXGBOOST OVERALL ERROR")
print("=" * 40)
print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, predictions)), 2))
print("R2:", round(r2_score(y_test, predictions), 4))

print("\nERROR BY DELAY GROUP")
print("=" * 40)

group_report = results.groupby(
    "delay_group",
    observed=False
).agg(
    journeys=("absolute_error", "size"),
    MAE=("absolute_error", "mean"),
    average_actual_delay=("destination_delay", "mean"),
    average_predicted_delay=("predicted_delay", "mean")
).round(2)

print(group_report)

print("\nERROR BY TRAIN")
print("=" * 40)

train_report = results.groupby("train_number").agg(
    journeys=("absolute_error", "size"),
    MAE=("absolute_error", "mean")
)

train_report = train_report[
    train_report["journeys"] >= 30
].sort_values("MAE", ascending=False)

print("\nWorst-performing trains (minimum 30 test journeys):")
print(train_report.head(10).round(2))

# Save reports
results.to_csv(OUTPUT_DIR / "xgboost_test_predictions.csv", index=False)
group_report.to_csv(OUTPUT_DIR / "xgboost_error_by_delay_group.csv")
train_report.to_csv(OUTPUT_DIR / "xgboost_error_by_train.csv")

print("\nEvaluation reports saved:", OUTPUT_DIR)
