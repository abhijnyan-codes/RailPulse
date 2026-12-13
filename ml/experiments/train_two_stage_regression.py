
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
# 2. Load data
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

def classify_delay(delay):
    if delay <= 15:
        return 0
    elif delay <= 60:
        return 1
    elif delay <= 180:
        return 2
    else:
        return 3

df["severity"] = df[target].apply(classify_delay)

train = df[df["split"] == "train"].copy()
validation = df[df["split"] == "validation"].copy()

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

def create_regression_pipeline():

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
# 4. Single regression baseline
# ---------------------------------------

print("\nTraining single regression baseline...")

baseline_model = create_regression_pipeline()

baseline_model.fit(
    train[features],
    train[target]
)

baseline_predictions = baseline_model.predict(
    validation[features]
)

# ---------------------------------------
# 5. Train one regressor per severity
# ---------------------------------------

print("\nTraining severity-specific regressors...")

regressors = {}

for severity in range(4):

    subset = train[train["severity"] == severity]

    print(
        f"\nSeverity {severity}: "
        f"{len(subset)} training journeys"
    )

    model = create_regression_pipeline()

    model.fit(
        subset[features],
        subset[target]
    )

    regressors[severity] = model

    joblib.dump(
        model,
        MODEL_DIR / f"severity_regressor_{severity}.joblib"
    )

# ---------------------------------------
# 6. Load classifier
# ---------------------------------------

classifier_path = MODEL_DIR / "delay_classifier.joblib"

classifier = joblib.load(classifier_path)

predicted_severity = classifier.predict(
    validation[features]
)

# ---------------------------------------
# 7. Route predictions to regressors
# ---------------------------------------

two_stage_predictions = np.zeros(len(validation))

X_val = validation[features]

for severity in range(4):

    mask = predicted_severity == severity

    if mask.sum() == 0:
        continue

    two_stage_predictions[mask] = regressors[severity].predict(
        X_val.loc[mask]
    )

# ---------------------------------------
# 8. Evaluation
# ---------------------------------------

y_true = validation[target].to_numpy()

def evaluate(name, predictions):

    mae = mean_absolute_error(y_true, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_true, predictions)
    )

    r2 = r2_score(y_true, predictions)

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

print("\nVALIDATION PERFORMANCE")
print("=" * 60)

results = []

results.append(
    evaluate("Single XGBoost Regression", baseline_predictions)
)

results.append(
    evaluate("Two-Stage Regression", two_stage_predictions)
)

# ---------------------------------------
# 9. Error by actual severity
# ---------------------------------------

print("\nERROR BY ACTUAL SEVERITY")
print("=" * 80)

comparison = validation[
    ["train_number", "start_date", target, "severity"]
].copy()

comparison["predicted_severity"] = predicted_severity
comparison["single_prediction"] = baseline_predictions
comparison["two_stage_prediction"] = two_stage_predictions

comparison["single_error"] = (
    comparison[target] - comparison["single_prediction"]
)

comparison["two_stage_error"] = (
    comparison[target] - comparison["two_stage_prediction"]
)

for severity in range(4):

    subset = comparison[
        comparison["severity"] == severity
    ]

    print(f"\nSeverity {severity} | Journeys: {len(subset)}")

    print(
        "Single model MAE:",
        round(subset["single_error"].abs().mean(), 2)
    )

    print(
        "Two-stage MAE:",
        round(subset["two_stage_error"].abs().mean(), 2)
    )

# ---------------------------------------
# 10. Save results
# ---------------------------------------

joblib.dump(
    baseline_model,
    MODEL_DIR / "single_regression_corrected_split.joblib"
)

joblib.dump(
    regressors,
    MODEL_DIR / "two_stage_regressors.joblib"
)

comparison.to_csv(
    OUTPUT_DIR / "two_stage_validation_predictions.csv",
    index=False
)

pd.DataFrame(results).to_csv(
    OUTPUT_DIR / "two_stage_model_comparison.csv",
    index=False
)

print("\nModels and evaluation reports saved successfully.")
