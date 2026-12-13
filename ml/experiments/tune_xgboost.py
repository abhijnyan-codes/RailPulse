
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from itertools import product
from xgboost import XGBRegressor

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------------------------------------
# 1. Paths
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data/processed/ml/journey_training_data_v2.parquet"
OUTPUT_DIR = BASE_DIR / "ml/evaluation"
MODEL_DIR = BASE_DIR / "ml/models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------
# 2. Load dataset
# ---------------------------------------

df = pd.read_parquet(DATA_PATH)

df = df.sort_values("start_date").reset_index(drop=True)

TARGET = "destination_delay"

features = [
    "train_number",
    "category",
    "month",
    "weekday",
    "departure_hour",
    "origin_delay",
    "origin_delay_band",
]

categorical_features = [
    "train_number",
    "category",
    "origin_delay_band",
]

numeric_features = [
    "month",
    "weekday",
    "departure_hour",
    "origin_delay",
]


# ---------------------------------------
# 3. Chronological 70/10/20 split
# ---------------------------------------

n = len(df)

train_end = int(n * 0.70)
validation_end = int(n * 0.80)

train = df.iloc[:train_end].copy()
validation = df.iloc[train_end:validation_end].copy()
test = df.iloc[validation_end:].copy()

print("TEMPORAL DATA SPLIT")
print("=" * 55)

for name, part in [
    ("Training", train),
    ("Validation", validation),
    ("Final test", test),
]:
    print(
        f"{name}: {len(part)} journeys | "
        f"{part['start_date'].min()} to {part['start_date'].max()}"
    )


# ---------------------------------------
# 4. Preprocessor
# ---------------------------------------

def create_preprocessor():

    return ColumnTransformer(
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


# ---------------------------------------
# 5. Hyperparameter search space
# ---------------------------------------

parameter_grid = {
    "n_estimators": [300, 500, 700],
    "max_depth": [3, 5, 6],
    "learning_rate": [0.03, 0.05, 0.08],
}

combinations = list(
    product(
        parameter_grid["n_estimators"],
        parameter_grid["max_depth"],
        parameter_grid["learning_rate"],
    )
)

print("\nTotal configurations:", len(combinations))


# ---------------------------------------
# 6. Tune on validation set
# ---------------------------------------

results = []

for index, (n_estimators, max_depth, learning_rate) in enumerate(
    combinations, start=1
):

    print(f"\nConfiguration {index}/{len(combinations)}")

    regressor = XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )

    model = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            ("regressor", regressor),
        ]
    )

    model.fit(
        train[features],
        train[TARGET],
    )

    predictions = model.predict(validation[features])

    mae = mean_absolute_error(
        validation[TARGET],
        predictions,
    )

    rmse = np.sqrt(
        mean_squared_error(
            validation[TARGET],
            predictions,
        )
    )

    r2 = r2_score(
        validation[TARGET],
        predictions,
    )

    print(
        f"MAE={mae:.2f} | RMSE={rmse:.2f} | R2={r2:.4f}"
    )

    results.append({
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
    })


# ---------------------------------------
# 7. Select best configuration
# ---------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "MAE"
).reset_index(drop=True)

print("\nVALIDATION RESULTS")
print("=" * 75)
print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    OUTPUT_DIR / "xgboost_tuning_results.csv",
    index=False,
)

best = results_df.iloc[0]

best_params = {
    "n_estimators": int(best["n_estimators"]),
    "max_depth": int(best["max_depth"]),
    "learning_rate": float(best["learning_rate"]),
}

print("\nBEST PARAMETERS")
print(best_params)


# ---------------------------------------
# 8. Refit using training + validation
# ---------------------------------------

development_data = pd.concat(
    [train, validation]
).sort_values("start_date")

final_model = Pipeline(
    steps=[
        ("preprocessor", create_preprocessor()),
        (
            "regressor",
            XGBRegressor(
                **best_params,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="reg:squarederror",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)

print("\nTraining selected model on training + validation...")

final_model.fit(
    development_data[features],
    development_data[TARGET],
)


# ---------------------------------------
# 9. Final evaluation — one time
# ---------------------------------------

final_predictions = final_model.predict(
    test[features]
)

final_mae = mean_absolute_error(
    test[TARGET],
    final_predictions,
)

final_rmse = np.sqrt(
    mean_squared_error(
        test[TARGET],
        final_predictions,
    )
)

final_r2 = r2_score(
    test[TARGET],
    final_predictions,
)

print("\nFINAL TEST RESULTS")
print("=" * 55)
print(f"MAE:  {final_mae:.2f} minutes")
print(f"RMSE: {final_rmse:.2f} minutes")
print(f"R2:   {final_r2:.4f}")


# ---------------------------------------
# 10. Save model and predictions
# ---------------------------------------

model_path = MODEL_DIR / "xgboost_tuned.joblib"

joblib.dump(final_model, model_path)

prediction_df = test[
    ["train_number", "start_date", TARGET]
].copy()

prediction_df["predicted_delay"] = final_predictions

prediction_df.to_csv(
    OUTPUT_DIR / "xgboost_tuned_predictions.csv",
    index=False,
)

print("\nTuned model saved:", model_path)
print("Evaluation reports saved:", OUTPUT_DIR)
