
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from xgboost import XGBRegressor

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =========================================
# 1. PATHS
# =========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "processed" / "ml"
    / "journey_training_data_v2.parquet"
)

MODEL_DIR = BASE_DIR / "ml" / "models"
OUTPUT_DIR = BASE_DIR / "ml" / "evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================
# 2. LOAD DATA
# =========================================

print("Loading dataset...")

df = pd.read_parquet(DATA_PATH)

df["start_date"] = pd.to_datetime(
    df["start_date"]
).dt.normalize()

df = df.sort_values(
    ["start_date", "train_number"]
).reset_index(drop=True)


# =========================================
# 3. DATE-BASED PARTITION
# =========================================

unique_dates = sorted(df["start_date"].unique())

train_end = int(len(unique_dates) * 0.70)
validation_end = int(len(unique_dates) * 0.80)

train_dates = set(unique_dates[:train_end])
validation_dates = set(
    unique_dates[train_end:validation_end]
)

test_dates = set(unique_dates[validation_end:])

df["split"] = "test"

df.loc[
    df["start_date"].isin(train_dates),
    "split"
] = "train"

df.loc[
    df["start_date"].isin(validation_dates),
    "split"
] = "validation"

train = df[df["split"] == "train"].copy()
validation = df[df["split"] == "validation"].copy()

assert train_dates.isdisjoint(validation_dates)
assert train_dates.isdisjoint(test_dates)
assert validation_dates.isdisjoint(test_dates)

print("\nPARTITIONS")
print("Training:", len(train))
print("Validation:", len(validation))
print("Test:", len(df[df["split"] == "test"]))


# =========================================
# 4. FEATURES
# =========================================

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


# =========================================
# 5. MODEL PIPELINE
# =========================================

def create_model(objective, quantile_alpha=None):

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

    params = {
        "n_estimators": 700,
        "max_depth": 6,
        "learning_rate": 0.08,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": objective,
        "tree_method": "hist",
        "random_state": 42,
        "n_jobs": -1
    }

    if quantile_alpha is not None:
        params["quantile_alpha"] = quantile_alpha

    regressor = XGBRegressor(**params)

    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", regressor)
    ])


X_train = train[features]
y_train = train[target]

X_val = validation[features]
y_val = validation[target].to_numpy()


# =========================================
# 6. EVALUATION FUNCTION
# =========================================

def evaluate_model(name, predictions):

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


# =========================================
# 7. STANDARD XGBOOST BASELINE
# =========================================

results = []
predictions_df = validation[
    [
        "train_number",
        "start_date",
        "origin_delay_band",
        target
    ]
].copy()

print("\nTraining standard XGBoost...")

standard_model = create_model(
    "reg:squarederror"
)

standard_model.fit(X_train, y_train)

standard_predictions = standard_model.predict(X_val)

predictions_df["standard_prediction"] = standard_predictions

results.append(
    evaluate_model(
        "Standard XGBoost",
        standard_predictions
    )
)

joblib.dump(
    standard_model,
    MODEL_DIR / "xgboost_standard_robust_experiment.joblib"
)


# =========================================
# 8. ABSOLUTE ERROR XGBOOST
# =========================================

print("\nTraining absolute-error XGBoost...")

absolute_model = create_model(
    "reg:absoluteerror"
)

absolute_model.fit(X_train, y_train)

absolute_predictions = absolute_model.predict(X_val)

predictions_df["absolute_prediction"] = absolute_predictions

results.append(
    evaluate_model(
        "Absolute Error XGBoost",
        absolute_predictions
    )
)

joblib.dump(
    absolute_model,
    MODEL_DIR / "xgboost_absoluteerror.joblib"
)


# =========================================
# 9. QUANTILE REGRESSION
# =========================================

quantile_models = {}
quantile_predictions = {}

for alpha in [0.10, 0.50, 0.90]:

    print(f"\nTraining quantile model: {alpha:.0%}")

    model = create_model(
        "reg:quantileerror",
        quantile_alpha=alpha
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    quantile_models[alpha] = model
    quantile_predictions[alpha] = predictions

    predictions_df[
        f"quantile_{int(alpha * 100)}"
    ] = predictions

    joblib.dump(
        model,
        MODEL_DIR / f"xgboost_quantile_{int(alpha * 100)}.joblib"
    )

    if alpha == 0.50:
        results.append(
            evaluate_model(
                "Quantile Median (50%)",
                predictions
            )
        )


# =========================================
# 10. QUANTILE INTERVAL EVALUATION
# =========================================

lower = quantile_predictions[0.10]
median = quantile_predictions[0.50]
upper = quantile_predictions[0.90]

coverage = np.mean(
    (y_val >= lower) & (y_val <= upper)
) * 100

average_width = np.mean(upper - lower)

crossing_rate = np.mean(
    (lower > median) | (median > upper)
) * 100

print("\nQUANTILE INTERVAL RESULTS")
print("=" * 60)

print(f"Actual interval coverage: {coverage:.2f}%")
print(f"Average interval width: {average_width:.2f} minutes")
print(f"Quantile crossing rate: {crossing_rate:.2f}%")


# =========================================
# 11. PINBALL LOSS
# =========================================

def pinball_loss(actual, predicted, alpha):

    error = actual - predicted

    return np.mean(
        np.maximum(
            alpha * error,
            (alpha - 1) * error
        )
    )


print("\nPINBALL LOSS")
print("=" * 60)

for alpha in [0.10, 0.50, 0.90]:

    loss = pinball_loss(
        y_val,
        quantile_predictions[alpha],
        alpha
    )

    print(f"Quantile {alpha:.0%}: {loss:.3f}")


# =========================================
# 12. SEVERITY CLASSIFICATION
# =========================================

def get_severity(delay):

    if delay <= 15:
        return "Early/On-time"
    elif delay <= 60:
        return "Minor"
    elif delay <= 180:
        return "Major"
    return "Severe"


predictions_df["severity"] = (
    predictions_df[target].apply(get_severity)
)


# =========================================
# 13. ERROR BY ORIGIN-DELAY BAND
# =========================================

model_predictions = {
    "Standard": standard_predictions,
    "Absolute": absolute_predictions,
    "Quantile Median": median
}

print("\nERROR BY ORIGIN-DELAY BAND")
print("=" * 85)

origin_band_rows = []

for band, subset in predictions_df.groupby(
    "origin_delay_band",
    observed=True
):

    indices = subset.index
    positions = predictions_df.index.get_indexer(indices)

    print(f"\n{band} | Journeys: {len(subset)}")

    for model_name, prediction in model_predictions.items():

        mae = np.mean(
            np.abs(y_val[positions] - prediction[positions])
        )

        print(f"{model_name} MAE: {mae:.2f}")

        origin_band_rows.append({
            "origin_delay_band": str(band),
            "journeys": len(subset),
            "model": model_name,
            "MAE": mae
        })


# =========================================
# 14. ERROR BY DESTINATION SEVERITY
# =========================================

print("\nERROR BY DESTINATION SEVERITY")
print("=" * 85)

severity_rows = []

for severity, subset in predictions_df.groupby("severity"):

    indices = subset.index
    positions = predictions_df.index.get_indexer(indices)

    print(f"\n{severity} | Journeys: {len(subset)}")

    for model_name, prediction in model_predictions.items():

        mae = np.mean(
            np.abs(y_val[positions] - prediction[positions])
        )

        print(f"{model_name} MAE: {mae:.2f}")

        severity_rows.append({
            "severity": severity,
            "journeys": len(subset),
            "model": model_name,
            "MAE": mae
        })


# =========================================
# 15. SAVE OUTPUTS
# =========================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "robust_xgboost_comparison.csv",
    index=False
)

pd.DataFrame(origin_band_rows).to_csv(
    OUTPUT_DIR / "error_by_origin_delay_band.csv",
    index=False
)

pd.DataFrame(severity_rows).to_csv(
    OUTPUT_DIR / "error_by_destination_severity.csv",
    index=False
)

predictions_df.to_csv(
    OUTPUT_DIR / "robust_xgboost_validation_predictions.csv",
    index=False
)

print("\nFINAL MODEL COMPARISON")
print("=" * 70)
print(results_df.to_string(index=False))

print("\nSaved all models and evaluation reports.")
