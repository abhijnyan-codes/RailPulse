
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from xgboost import XGBRegressor

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------
# 1. Paths
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "processed" / "ml"
    / "journey_training_data_temporal_split.parquet"
)

MODEL_DIR = BASE_DIR / "ml" / "models"
OUTPUT_DIR = BASE_DIR / "ml" / "evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------
# 2. Load partitions
# ---------------------------------------

df = pd.read_parquet(DATA_PATH)

features = [
    "train_number",
    "category",
    "month",
    "weekday",
    "departure_hour",
    "origin_delay",
    "origin_delay_band"
]

target = "destination_delay"

train = df[df["split"] == "train"].copy()
validation = df[df["split"] == "validation"].copy()

X_train = train[features]
y_train = train[target]

X_val = validation[features]
y_val = validation[target]

# ---------------------------------------
# 3. Preprocessing
# ---------------------------------------

categorical_features = [
    "train_number",
    "category",
    "origin_delay_band"
]

numeric_features = [
    "month",
    "weekday",
    "departure_hour",
    "origin_delay"
]

def create_model():

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            ),
            (
                "numeric",
                "passthrough",
                numeric_features
            )
        ]
    )

    regressor = XGBRegressor(
        n_estimators=700,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor)
        ]
    )

# ---------------------------------------
# 4. Define sample weights
# ---------------------------------------

def assign_weights(y, strategy):

    weights = np.ones(len(y))

    if strategy == "moderate":

        weights[y > 60] = 2
        weights[y > 180] = 4

    elif strategy == "strong":

        weights[y > 60] = 3
        weights[y > 180] = 8

    elif strategy == "balanced":

        weights[y > 15] = 1.5
        weights[y > 60] = 3
        weights[y > 180] = 6

    return weights

# ---------------------------------------
# 5. Evaluation helper
# ---------------------------------------

def evaluate(name, predictions):

    mae = mean_absolute_error(y_val, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_val, predictions)
    )

    r2 = r2_score(y_val, predictions)

    print(f"\n{name}")
    print("-" * 50)
    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2:   {r2:.4f}")

    return {
        "model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

# ---------------------------------------
# 6. Train models
# ---------------------------------------

strategies = [
    "normal",
    "moderate",
    "strong",
    "balanced"
]

results = []
prediction_results = validation[
    ["train_number", "start_date", target]
].copy()

for strategy in strategies:

    print(f"\nTraining {strategy.upper()} model...")

    model = create_model()

    if strategy == "normal":
        model.fit(X_train, y_train)
    else:
        sample_weights = assign_weights(y_train, strategy)

        print("Average sample weight:", round(sample_weights.mean(), 3))

        model.fit(
            X_train,
            y_train,
            regressor__sample_weight=sample_weights
        )

    predictions = model.predict(X_val)

    results.append(
        evaluate(strategy, predictions)
    )

    prediction_results[f"{strategy}_prediction"] = predictions

    joblib.dump(
        model,
        MODEL_DIR / f"xgboost_weighted_{strategy}.joblib"
    )

# ---------------------------------------
# 7. Error by actual delay severity
# ---------------------------------------

print("\nERROR BY ACTUAL DELAY SEVERITY")
print("=" * 75)

def get_severity(delay):

    if delay <= 15:
        return "Early/On-time"
    elif delay <= 60:
        return "Minor"
    elif delay <= 180:
        return "Major"
    return "Severe"

prediction_results["severity"] = (
    prediction_results[target].apply(get_severity)
)

prediction_columns = [
    f"{strategy}_prediction"
    for strategy in strategies
]

for severity, subset in prediction_results.groupby("severity"):

    print(f"\n{severity} | Journeys: {len(subset)}")

    for column in prediction_columns:

        mae = (
            subset[target] - subset[column]
        ).abs().mean()

        print(f"{column}: {mae:.2f}")

# ---------------------------------------
# 8. Save results
# ---------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "weighted_xgboost_comparison.csv",
    index=False
)

prediction_results.to_csv(
    OUTPUT_DIR / "weighted_xgboost_validation_predictions.csv",
    index=False
)

print("\nMODEL COMPARISON")
print("=" * 75)
print(results_df.to_string(index=False))

print("\nAll models and reports saved successfully.")
