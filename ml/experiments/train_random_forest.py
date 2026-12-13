
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "ml"
    / "journey_training_data.parquet"
)

# Load dataset
df = pd.read_parquet(DATA_PATH)
df = df.sort_values("start_date").reset_index(drop=True)

# Chronological split: same approach as baseline
cutoff = df["start_date"].quantile(0.80)

train = df[df["start_date"] < cutoff].copy()
test = df[df["start_date"] >= cutoff].copy()

# Features and target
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

# Feature groups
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

# Random Forest model
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=300,
                max_depth=18,
                min_samples_leaf=5,
                max_features=0.8,
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)

# Train
print("Training Random Forest...")
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluate
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nRANDOM FOREST RESULTS")
print("=" * 40)
print("Training journeys:", len(train))
print("Testing journeys:", len(test))
print(f"MAE:  {mae:.2f} minutes")
print(f"RMSE: {rmse:.2f} minutes")
print(f"R2:   {r2:.4f}")

# Compare with origin-delay baseline
baseline_predictions = X_test["origin_delay"].to_numpy()

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_predictions)
)

print("\nBASELINE COMPARISON")
print("=" * 40)
print(f"Origin-delay MAE:  {baseline_mae:.2f}")
print(f"Random Forest MAE: {mae:.2f}")
print(f"Origin-delay RMSE: {baseline_rmse:.2f}")
print(f"Random Forest RMSE: {rmse:.2f}")

# Save model
import joblib

MODEL_DIR = BASE_DIR / "ml" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(
    model,
    MODEL_DIR / "random_forest.joblib"
)

print("\nModel saved successfully.")
