
import pandas as pd
import joblib

from pathlib import Path
from xgboost import XGBRegressor

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------------------------------------
# 1. Paths and configuration
# ---------------------------------------

DATA_PATH = Path("data/processed/ml/journey_training_data.parquet")
OUTPUT_DIR = Path("ml/evaluation")
MODEL_DIR = Path("ml/models")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "destination_delay"

# Model A: with train number
features_with_id = [
    "train_number",
    "category",
    "month",
    "weekday",
    "departure_hour",
    "origin_delay",
]

# Model B: without train number
features_without_id = [
    "category",
    "month",
    "weekday",
    "departure_hour",
    "origin_delay",
]


# ---------------------------------------
# 2. Load dataset
# ---------------------------------------

df = pd.read_parquet(DATA_PATH)

df["train_number"] = df["train_number"].astype(str)

print("Dataset shape:", df.shape)
print("Unique trains:", df["train_number"].nunique())


# ---------------------------------------
# 3. Split by train identity
# ---------------------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42,
)

train_idx, test_idx = next(
    splitter.split(df, groups=df["train_number"])
)

train_df = df.iloc[train_idx].copy()
test_df = df.iloc[test_idx].copy()

train_trains = set(train_df["train_number"])
test_trains = set(test_df["train_number"])

overlap = train_trains.intersection(test_trains)

print("\nUNSEEN TRAIN SPLIT")
print("=" * 50)

print("Training journeys:", len(train_df))
print("Testing journeys:", len(test_df))
print("Training trains:", len(train_trains))
print("Testing trains:", len(test_trains))
print("Train overlap:", len(overlap))

if overlap:
    raise ValueError("Train leakage detected!")

print("Training date range:",
      train_df["start_date"].min(), "to",
      train_df["start_date"].max())

print("Testing date range:",
      test_df["start_date"].min(), "to",
      test_df["start_date"].max())


# ---------------------------------------
# 4. Define model training function
# ---------------------------------------

def train_and_evaluate(features, categorical_features, model_name):

    numeric_features = [
        col for col in features
        if col not in categorical_features
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
            (
                "numeric",
                "passthrough",
                numeric_features,
            ),
        ]
    )

    regressor = XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )

    X_train = train_df[features]
    X_test = test_df[features]

    y_train = train_df[TARGET]
    y_test = test_df[TARGET]

    print(f"\nTraining {model_name}...")

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    print(f"\n{model_name} RESULTS")
    print("-" * 45)
    print(f"MAE:  {mae:.2f} minutes")
    print(f"RMSE: {rmse:.2f} minutes")
    print(f"R2:   {r2:.4f}")

    # Save model
    model_path = MODEL_DIR / f"{model_name}.joblib"
    joblib.dump(pipeline, model_path)

    return {
        "model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "predictions": predictions,
        "pipeline": pipeline,
    }


# ---------------------------------------
# 5. Train both models on same split
# ---------------------------------------

result_with_id = train_and_evaluate(
    features=features_with_id,
    categorical_features=["train_number", "category"],
    model_name="xgboost_unseen_with_id",
)

result_without_id = train_and_evaluate(
    features=features_without_id,
    categorical_features=["category"],
    model_name="xgboost_unseen_without_id",
)


# ---------------------------------------
# 6. Compare results
# ---------------------------------------

comparison = pd.DataFrame([
    {
        "model": result_with_id["model"],
        "MAE": result_with_id["MAE"],
        "RMSE": result_with_id["RMSE"],
        "R2": result_with_id["R2"],
    },
    {
        "model": result_without_id["model"],
        "MAE": result_without_id["MAE"],
        "RMSE": result_without_id["RMSE"],
        "R2": result_without_id["R2"],
    },
])

print("\nFINAL UNSEEN TRAIN COMPARISON")
print("=" * 55)
print(comparison.round(4).to_string(index=False))


# ---------------------------------------
# 7. Save predictions and comparison
# ---------------------------------------

predictions_df = test_df[
    ["train_number", "start_date", TARGET]
].copy()

predictions_df["prediction_with_id"] = (
    result_with_id["predictions"]
)

predictions_df["prediction_without_id"] = (
    result_without_id["predictions"]
)

predictions_df.to_csv(
    OUTPUT_DIR / "xgboost_unseen_train_predictions.csv",
    index=False,
)

comparison.to_csv(
    OUTPUT_DIR / "xgboost_unseen_train_comparison.csv",
    index=False,
)

print("\nModels and reports saved successfully.")
print("Evaluation folder:", OUTPUT_DIR.resolve())
