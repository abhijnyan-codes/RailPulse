
import pandas as pd
import numpy as np

from pathlib import Path
from xgboost import XGBRegressor

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------------------------------------
# 1. Configuration
# ---------------------------------------

DATA_PATH = Path("data/processed/ml/journey_training_data.parquet")
OUTPUT_DIR = Path("ml/evaluation")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "destination_delay"
N_SPLITS = 5

features_with_id = [
    "train_number",
    "category",
    "month",
    "weekday",
    "departure_hour",
    "origin_delay",
]

features_without_id = [
    "category",
    "month",
    "weekday",
    "departure_hour",
    "origin_delay",
]


# ---------------------------------------
# 2. Load data
# ---------------------------------------

df = pd.read_parquet(DATA_PATH)

df["train_number"] = df["train_number"].astype(str)

print("Dataset shape:", df.shape)
print("Unique trains:", df["train_number"].nunique())


# ---------------------------------------
# 3. Define model
# ---------------------------------------

def create_model(features, categorical_features):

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

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )


# ---------------------------------------
# 4. GroupKFold validation
# ---------------------------------------

group_kfold = GroupKFold(n_splits=N_SPLITS)

all_results = []

model_configs = [
    {
        "name": "XGBoost With Train ID",
        "features": features_with_id,
        "categorical": ["train_number", "category"],
    },
    {
        "name": "XGBoost Without Train ID",
        "features": features_without_id,
        "categorical": ["category"],
    },
]


for config in model_configs:

    print("\n" + "=" * 65)
    print(config["name"])
    print("=" * 65)

    fold_number = 1

    for train_idx, test_idx in group_kfold.split(
        df,
        groups=df["train_number"],
    ):

        train_df = df.iloc[train_idx]
        test_df = df.iloc[test_idx]

        train_groups = set(train_df["train_number"])
        test_groups = set(test_df["train_number"])

        overlap = train_groups.intersection(test_groups)

        if overlap:
            raise ValueError("Train leakage detected!")

        X_train = train_df[config["features"]]
        X_test = test_df[config["features"]]

        y_train = train_df[TARGET]
        y_test = test_df[TARGET]

        model = create_model(
            config["features"],
            config["categorical"],
        )

        print(f"\nTraining fold {fold_number}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        r2 = r2_score(y_test, predictions)

        print(
            f"Fold {fold_number}: "
            f"MAE={mae:.2f}, "
            f"RMSE={rmse:.2f}, "
            f"R2={r2:.4f}, "
            f"Test trains={test_df['train_number'].nunique()}"
        )

        all_results.append({
            "model": config["name"],
            "fold": fold_number,
            "test_journeys": len(test_df),
            "test_trains": test_df["train_number"].nunique(),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        })

        fold_number += 1


# ---------------------------------------
# 5. Results
# ---------------------------------------

results_df = pd.DataFrame(all_results)

print("\nALL FOLD RESULTS")
print("=" * 75)
print(results_df.round(4).to_string(index=False))


# ---------------------------------------
# 6. Mean and standard deviation
# ---------------------------------------

summary = results_df.groupby("model").agg(
    MAE_mean=("MAE", "mean"),
    MAE_std=("MAE", "std"),
    RMSE_mean=("RMSE", "mean"),
    RMSE_std=("RMSE", "std"),
    R2_mean=("R2", "mean"),
    R2_std=("R2", "std"),
).round(4)

print("\nCROSS-VALIDATION SUMMARY")
print("=" * 75)
print(summary.to_string())


# ---------------------------------------
# 7. Save results
# ---------------------------------------

results_df.to_csv(
    OUTPUT_DIR / "xgboost_groupkfold_results.csv",
    index=False,
)

summary.to_csv(
    OUTPUT_DIR / "xgboost_groupkfold_summary.csv"
)

print("\nReports saved successfully:")
print(OUTPUT_DIR.resolve())
