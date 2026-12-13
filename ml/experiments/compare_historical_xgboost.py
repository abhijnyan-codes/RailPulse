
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
    BASE_DIR
    / "data"
    / "processed"
    / "ml"
    / "journey_training_data_historical.parquet"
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

# Ensure train_number is a normal column
if "train_number" not in df.columns:
    if df.index.name == "train_number":
        df = df.reset_index()
    else:
        raise ValueError(
            "train_number is missing from the dataset."
        )

df = df.reset_index(drop=True)

df["start_date"] = pd.to_datetime(
    df["start_date"]
).dt.normalize()

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())


# =========================================
# 3. CREATE DATE-BASED SPLIT
# =========================================

print("\nCreating temporal partitions...")

unique_dates = sorted(df["start_date"].unique())

total_dates = len(unique_dates)

train_end = int(total_dates * 0.70)
validation_end = int(total_dates * 0.80)

train_dates = set(unique_dates[:train_end])

validation_dates = set(
    unique_dates[train_end:validation_end]
)

test_dates = set(
    unique_dates[validation_end:]
)

df["split"] = "test"

df.loc[
    df["start_date"].isin(train_dates),
    "split"
] = "train"

df.loc[
    df["start_date"].isin(validation_dates),
    "split"
] = "validation"

# Verify date separation
assert train_dates.isdisjoint(validation_dates)
assert train_dates.isdisjoint(test_dates)
assert validation_dates.isdisjoint(test_dates)

train = df[df["split"] == "train"].copy()
validation = df[df["split"] == "validation"].copy()

print("\nPARTITION SUMMARY")
print("-" * 55)

for name, subset in [
    ("Training", train),
    ("Validation", validation),
    ("Test", df[df["split"] == "test"])
]:
    print(
        f"{name}: {len(subset)} journeys | "
        f"{subset['start_date'].min().date()} to "
        f"{subset['start_date'].max().date()}"
    )


# =========================================
# 4. DEFINE FEATURES
# =========================================

original_features = [
    "train_number",
    "category",
    "month",
    "weekday",
    "departure_hour",
    "origin_delay",
    "origin_delay_band"
]

historical_features = [
    "previous_destination_delay",
    "rolling_7d_avg_delay",
    "rolling_30d_avg_delay",
    "rolling_30d_punctuality",
    "historical_journey_count"
]

target = "destination_delay"

experiments = {
    "original": original_features,
    "historical": original_features + historical_features
}

# Check required columns
required_columns = (
    original_features
    + historical_features
    + [target, "start_date", "train_number"]
)

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# =========================================
# 5. CREATE MODEL PIPELINE
# =========================================

def create_model(features):

    categorical_features = [
        col for col in features
        if col in [
            "train_number",
            "category",
            "origin_delay_band"
        ]
    ]

    numeric_features = [
        col for col in features
        if col not in categorical_features
    ]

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

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor)
        ]
    )

    return pipeline


# =========================================
# 6. TRAIN AND EVALUATE
# =========================================

results = []

predictions_df = validation[
    ["train_number", "start_date", target]
].copy()

for name, features in experiments.items():

    print("\n" + "=" * 60)
    print(f"TRAINING {name.upper()} MODEL")
    print("=" * 60)

    model = create_model(features)

    X_train = train[features]
    y_train = train[target]

    X_val = validation[features]
    y_val = validation[target]

    print("Training rows:", len(X_train))
    print("Validation rows:", len(X_val))
    print("Number of features:", len(features))

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    mae = mean_absolute_error(
        y_val,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_val,
            predictions
        )
    )

    r2 = r2_score(
        y_val,
        predictions
    )

    print("\nRESULTS")
    print("-" * 40)
    print(f"MAE:  {mae:.2f} minutes")
    print(f"RMSE: {rmse:.2f} minutes")
    print(f"R2:   {r2:.4f}")

    results.append({
        "model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    predictions_df[
        f"{name}_prediction"
    ] = predictions

    # Save model
    model_path = (
        MODEL_DIR
        / f"xgboost_{name}_historical_experiment.joblib"
    )

    joblib.dump(model, model_path)

    print("\nModel saved:", model_path)


# =========================================
# 7. COMPARE MODELS
# =========================================

results_df = pd.DataFrame(results)

print("\n\nFINAL MODEL COMPARISON")
print("=" * 70)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# =========================================
# 8. ERROR BY DELAY SEVERITY
# =========================================

print("\nERROR BY ACTUAL DELAY SEVERITY")
print("=" * 70)

def get_severity(delay):

    if delay <= 15:
        return "Early/On-time"

    elif delay <= 60:
        return "Minor"

    elif delay <= 180:
        return "Major"

    else:
        return "Severe"


predictions_df["severity"] = (
    predictions_df[target].apply(get_severity)
)

for severity, subset in predictions_df.groupby("severity"):

    print(
        f"\n{severity} | Journeys: {len(subset)}"
    )

    for model_name in experiments:

        prediction_column = f"{model_name}_prediction"

        mae = (
            subset[target] - subset[prediction_column]
        ).abs().mean()

        print(
            f"{model_name} MAE: {mae:.2f} minutes"
        )


# =========================================
# 9. SAVE REPORTS
# =========================================

results_df.to_csv(
    OUTPUT_DIR / "historical_feature_comparison.csv",
    index=False
)

predictions_df.to_csv(
    OUTPUT_DIR / "historical_feature_predictions.csv",
    index=False
)

print("\n" + "=" * 60)
print("EXPERIMENT COMPLETED SUCCESSFULLY")
print("=" * 60)

print("Comparison saved:")
print(OUTPUT_DIR / "historical_feature_comparison.csv")

print("Predictions saved:")
print(OUTPUT_DIR / "historical_feature_predictions.csv")
