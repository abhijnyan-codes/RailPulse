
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

df["start_date"] = pd.to_datetime(
    df["start_date"]
).dt.normalize()

df = df.sort_values(
    ["start_date", "train_number"]
).reset_index(drop=True)


# =========================================
# 3. DATE-BASED SPLIT
# =========================================

unique_dates = sorted(df["start_date"].unique())

train_end = int(len(unique_dates) * 0.70)
validation_end = int(len(unique_dates) * 0.80)

train_dates = set(unique_dates[:train_end])
validation_dates = set(
    unique_dates[train_end:validation_end]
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

train = df[df["split"] == "train"].copy()
validation = df[df["split"] == "validation"].copy()

print("Training journeys:", len(train))
print("Validation journeys:", len(validation))


# =========================================
# 4. FEATURE DEFINITIONS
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

# Test each historical feature independently
experiments = {
    "original": [],

    "previous_delay": [
        "previous_destination_delay"
    ],

    "rolling_7d": [
        "rolling_7d_avg_delay"
    ],

    "rolling_30d": [
        "rolling_30d_avg_delay"
    ],

    "historical_punctuality": [
        "rolling_30d_punctuality"
    ],

    "historical_count": [
        "historical_journey_count"
    ],

    "all_historical": historical_features
}


# =========================================
# 5. MODEL PIPELINE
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

    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", regressor)
    ])


# =========================================
# 6. TRAIN AND EVALUATE
# =========================================

results = []

predictions_df = validation[
    ["train_number", "start_date", target]
].copy()

for experiment_name, extra_features in experiments.items():

    features = original_features + extra_features

    print("\n" + "=" * 65)
    print("EXPERIMENT:", experiment_name.upper())
    print("Features:", len(features))
    print("=" * 65)

    model = create_model(features)

    model.fit(
        train[features],
        train[target]
    )

    predictions = model.predict(
        validation[features]
    )

    mae = mean_absolute_error(
        validation[target],
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            validation[target],
            predictions
        )
    )

    r2 = r2_score(
        validation[target],
        predictions
    )

    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2:   {r2:.4f}")

    results.append({
        "experiment": experiment_name,
        "features": len(features),
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    predictions_df[
        f"{experiment_name}_prediction"
    ] = predictions

    joblib.dump(
        model,
        MODEL_DIR / f"ablation_{experiment_name}.joblib"
    )


# =========================================
# 7. SEVERITY-WISE ERROR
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

print("\nSEVERITY-WISE MAE")
print("=" * 75)

for severity, subset in predictions_df.groupby("severity"):

    print(f"\n{severity} | Journeys: {len(subset)}")

    for experiment_name in experiments:

        column = f"{experiment_name}_prediction"

        mae = (
            subset[target] - subset[column]
        ).abs().mean()

        print(f"{experiment_name}: {mae:.2f}")


# =========================================
# 8. SAVE RESULTS
# =========================================

results_df = pd.DataFrame(results).sort_values(
    "MAE"
)

results_df.to_csv(
    OUTPUT_DIR / "historical_ablation_results.csv",
    index=False
)

predictions_df.to_csv(
    OUTPUT_DIR / "historical_ablation_predictions.csv",
    index=False
)

print("\nFINAL RANKING")
print("=" * 75)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nExperiment completed successfully.")
