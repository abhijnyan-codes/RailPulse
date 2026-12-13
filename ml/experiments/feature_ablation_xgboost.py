
import pandas as pd
import numpy as np

from pathlib import Path
from xgboost import XGBRegressor

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------------------------------------
# 1. Paths and configuration
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data/processed/ml/journey_training_data_v2.parquet"
OUTPUT_DIR = BASE_DIR / "ml/evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "destination_delay"


# ---------------------------------------
# 2. Load data
# ---------------------------------------

df = pd.read_parquet(DATA_PATH)
df = df.sort_values("start_date").reset_index(drop=True)

print("Dataset:", df.shape)


# ---------------------------------------
# 3. Chronological split
# ---------------------------------------

cutoff = df["start_date"].quantile(0.80)

train = df[df["start_date"] < cutoff]
test = df[df["start_date"] >= cutoff]

y_train = train[TARGET]
y_test = test[TARGET]

print("Training journeys:", len(train))
print("Testing journeys:", len(test))


# ---------------------------------------
# 4. Define feature configurations
# ---------------------------------------

base_features = [
    "train_number",
    "category",
    "month",
    "weekday",
    "departure_hour",
    "origin_delay",
]

configurations = {
    "A_original": base_features,

    "B_delay_band": base_features + [
        "origin_delay_band"
    ],

    "C_squared_delay": base_features + [
        "origin_delay_squared"
    ],

    "D_delay_category": base_features + [
        "origin_delay_category"
    ],

    "E_all_engineered": base_features + [
        "origin_delay_band",
        "origin_delay_squared",
        "origin_delay_category",
    ],
}


# ---------------------------------------
# 5. Train and evaluate each configuration
# ---------------------------------------

results = []

for experiment_name, features in configurations.items():

    print("\n" + "=" * 55)
    print("Experiment:", experiment_name)
    print("=" * 55)

    categorical_features = [
        col for col in features
        if col in [
            "train_number",
            "category",
            "origin_delay_band",
            "origin_delay_category",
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

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )

    model.fit(train[features], y_train)

    predictions = model.predict(test[features])

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2:   {r2:.4f}")

    results.append({
        "experiment": experiment_name,
        "features": len(features),
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
    })


# ---------------------------------------
# 6. Compare experiments
# ---------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "MAE"
).reset_index(drop=True)

print("\nFINAL FEATURE ABLATION RESULTS")
print("=" * 75)

print(results_df.round(4).to_string(index=False))


# ---------------------------------------
# 7. Save results
# ---------------------------------------

results_df.to_csv(
    OUTPUT_DIR / "xgboost_feature_ablation.csv",
    index=False,
)

print("\nResults saved successfully:")
print(OUTPUT_DIR.resolve())
