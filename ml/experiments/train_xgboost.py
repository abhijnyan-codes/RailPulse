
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

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "ml"
    / "journey_training_data.parquet"
)

df = pd.read_parquet(DATA_PATH)
df = df.sort_values("start_date").reset_index(drop=True)

# Same chronological split
cutoff = df["start_date"].quantile(0.80)

train = df[df["start_date"] < cutoff].copy()
test = df[df["start_date"] >= cutoff].copy()

features = [
    "train_number",
    "category",
    "month",
    "weekday",
    "departure_hour",
    "origin_delay"
]

target = "destination_delay"

X_train = train[features]
X_test = test[features]

y_train = train[target]
y_test = test[target]

categorical_features = [
    "train_number",
    "category"
]

numeric_features = [
    "month",
    "weekday",
    "departure_hour",
    "origin_delay"
]

# Preprocessing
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

# XGBoost pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            XGBRegressor(
                n_estimators=500,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="reg:squarederror",
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)

print("Training XGBoost...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nXGBOOST RESULTS")
print("=" * 40)

print("Training journeys:", len(train))
print("Testing journeys:", len(test))

print(f"MAE:  {mae:.2f} minutes")
print(f"RMSE: {rmse:.2f} minutes")
print(f"R2:   {r2:.4f}")

# Random Forest comparison
rf_path = BASE_DIR / "ml" / "models" / "random_forest.joblib"
rf_model = joblib.load(rf_path)

rf_predictions = rf_model.predict(X_test)

rf_mae = mean_absolute_error(y_test, rf_predictions)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_predictions))
rf_r2 = r2_score(y_test, rf_predictions)

print("\nMODEL COMPARISON")
print("=" * 40)

print(f"{'Metric':<12}{'Random Forest':>18}{'XGBoost':>15}")
print("-" * 45)

print(f"{'MAE':<12}{rf_mae:>18.2f}{mae:>15.2f}")
print(f"{'RMSE':<12}{rf_rmse:>18.2f}{rmse:>15.2f}")
print(f"{'R2':<12}{rf_r2:>18.4f}{r2:>15.4f}")

# Save model
MODEL_DIR = BASE_DIR / "ml" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(
    model,
    MODEL_DIR / "xgboost.joblib"
)

print("\nXGBoost model saved successfully.")
