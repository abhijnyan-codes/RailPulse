
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------------------------------------
# 1. Paths
# ---------------------------------------

DATA_PATH = Path("data/processed/ml/journey_training_data.parquet")
MODEL_WITH_ID = Path("ml/models/xgboost_unseen_with_id.joblib")
MODEL_WITHOUT_ID = Path("ml/models/xgboost_unseen_without_id.joblib")

OUTPUT_DIR = Path("ml/evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "destination_delay"


# ---------------------------------------
# 2. Recreate exact unseen-train split
# ---------------------------------------

from sklearn.model_selection import GroupShuffleSplit

df = pd.read_parquet(DATA_PATH)
df["train_number"] = df["train_number"].astype(str)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42,
)

train_idx, test_idx = next(
    splitter.split(df, groups=df["train_number"])
)

test_df = df.iloc[test_idx].copy()

y_test = test_df[TARGET]


# ---------------------------------------
# 3. Load both models
# ---------------------------------------

model_with_id = joblib.load(MODEL_WITH_ID)
model_without_id = joblib.load(MODEL_WITHOUT_ID)

pred_with_id = model_with_id.predict(
    test_df[
        [
            "train_number",
            "category",
            "month",
            "weekday",
            "departure_hour",
            "origin_delay",
        ]
    ]
)

pred_without_id = model_without_id.predict(
    test_df[
        [
            "category",
            "month",
            "weekday",
            "departure_hour",
            "origin_delay",
        ]
    ]
)


# ---------------------------------------
# 4. Evaluation function
# ---------------------------------------

def evaluate(name, predictions):

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    residuals = y_test.to_numpy() - predictions

    print(f"\n{name}")
    print("=" * 55)
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2: {r2:.4f}")
    print(f"Mean residual: {residuals.mean():.2f}")
    print(f"Underprediction: {(residuals > 0).mean() * 100:.2f}%")
    print(f"Overprediction: {(residuals < 0).mean() * 100:.2f}%")

    return residuals


residual_with_id = evaluate(
    "UNSEEN TRAINS - WITH TRAIN ID",
    pred_with_id,
)

residual_without_id = evaluate(
    "UNSEEN TRAINS - WITHOUT TRAIN ID",
    pred_without_id,
)


# ---------------------------------------
# 5. Error by actual delay group
# ---------------------------------------

results = test_df[
    ["train_number", "start_date", TARGET]
].copy()

results["prediction_with_id"] = pred_with_id
results["prediction_without_id"] = pred_without_id

results["error_with_id"] = (
    results[TARGET] - results["prediction_with_id"]
)

results["error_without_id"] = (
    results[TARGET] - results["prediction_without_id"]
)

results["absolute_error_with_id"] = results["error_with_id"].abs()
results["absolute_error_without_id"] = results["error_without_id"].abs()

results["delay_group"] = pd.cut(
    results[TARGET],
    bins=[-np.inf, 0, 15, 60, 180, np.inf],
    labels=["Early", "0-15", "16-60", "61-180", "Over 180"],
)

group_analysis = results.groupby(
    "delay_group", observed=False
).agg(
    journeys=(TARGET, "size"),
    actual_average=(TARGET, "mean"),
    predicted_with_id=("prediction_with_id", "mean"),
    MAE_with_id=("absolute_error_with_id", "mean"),
    predicted_without_id=("prediction_without_id", "mean"),
    MAE_without_id=("absolute_error_without_id", "mean"),
).round(2)

print("\nERROR BY DELAY GROUP")
print("=" * 75)
print(group_analysis.to_string())


# ---------------------------------------
# 6. Train-level performance
# ---------------------------------------

train_analysis = results.groupby("train_number").agg(
    journeys=(TARGET, "size"),
    actual_average=(TARGET, "mean"),
    predicted_average=("prediction_with_id", "mean"),
    MAE_with_id=("absolute_error_with_id", "mean"),
    MAE_without_id=("absolute_error_without_id", "mean"),
).round(2)

train_analysis = train_analysis[
    train_analysis["journeys"] >= 30
].sort_values("MAE_with_id", ascending=False)

print("\nWORST-PERFORMING UNSEEN TRAINS")
print("=" * 75)
print(train_analysis.head(15).to_string())


# ---------------------------------------
# 7. Save reports
# ---------------------------------------

results.to_csv(
    OUTPUT_DIR / "xgboost_unseen_predictions.csv",
    index=False,
)

group_analysis.to_csv(
    OUTPUT_DIR / "xgboost_unseen_error_by_delay_group.csv",
)

train_analysis.to_csv(
    OUTPUT_DIR / "xgboost_unseen_error_by_train.csv",
)

print("\nEvaluation reports saved:")
print(OUTPUT_DIR.resolve())
