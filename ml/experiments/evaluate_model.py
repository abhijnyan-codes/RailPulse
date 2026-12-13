
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data/processed/ml/journey_training_data.parquet"
MODEL_PATH = BASE_DIR / "ml/models/random_forest.joblib"
OUTPUT_DIR = BASE_DIR / "ml/evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(DATA_PATH)
df = df.sort_values("start_date").reset_index(drop=True)

# Recreate the same chronological split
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

# Load trained model
model = joblib.load(MODEL_PATH)

# Predict
predictions = model.predict(X_test)

# Create evaluation dataframe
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

# Delay categories based on actual destination delay
results["delay_group"] = pd.cut(
    results["destination_delay"],
    bins=[-np.inf, 0, 15, 60, 180, np.inf],
    labels=["Early", "0-15 min", "16-60 min", "61-180 min", "Over 180 min"]
)

print("\nOVERALL ERROR")
print("==============================")
print("MAE:", round(results["absolute_error"].mean(), 2))
print("RMSE:", round(
    np.sqrt((results["residual"] ** 2).mean()), 2
))

print("\nERROR BY ACTUAL DELAY GROUP")
print("==============================")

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
print("==============================")

train_report = results.groupby("train_number").agg(
    journeys=("absolute_error", "size"),
    MAE=("absolute_error", "mean")
).sort_values("MAE", ascending=False)

print("\n10 trains with highest MAE:")
print(train_report.head(10).round(2))

# Save detailed predictions
results.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False
)

group_report.to_csv(
    OUTPUT_DIR / "error_by_delay_group.csv"
)

train_report.to_csv(
    OUTPUT_DIR / "error_by_train.csv"
)

# Feature importance
preprocessor = model.named_steps["preprocessor"]
regressor = model.named_steps["regressor"]

importance = pd.DataFrame({
    "feature": preprocessor.get_feature_names_out(),
    "importance": regressor.feature_importances_
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

print("\nTOP 15 FEATURE IMPORTANCES")
print("==============================")
print(importance.head(15).round(4).to_string(index=False))

importance.to_csv(
    OUTPUT_DIR / "feature_importance.csv",
    index=False
)

print("\nEvaluation files saved to:", OUTPUT_DIR)
