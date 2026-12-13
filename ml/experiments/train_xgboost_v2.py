
import pandas as pd
import joblib
import numpy as np

from pathlib import Path
from xgboost import XGBRegressor

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data/processed/ml/journey_training_data_v2.parquet"
MODEL_DIR = BASE_DIR / "ml/models"
OUTPUT_DIR = BASE_DIR / "ml/evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Load data
df = pd.read_parquet(DATA_PATH)
df = df.sort_values("start_date").reset_index(drop=True)

target = "destination_delay"

features = [
    "train_number",
    "category",
    "month",
    "weekday",
    "departure_hour",
    "origin_delay",
    "origin_delay_band",
    "origin_delay_squared",
    "origin_delay_category",
]

categorical_features = [
    "train_number",
    "category",
    "origin_delay_band",
    "origin_delay_category",
]

numeric_features = [
    "month",
    "weekday",
    "departure_hour",
    "origin_delay",
    "origin_delay_squared",
]


# Same chronological split
cutoff = df["start_date"].quantile(0.80)

train = df[df["start_date"] < cutoff]
test = df[df["start_date"] >= cutoff]

X_train = train[features]
X_test = test[features]

y_train = train[target]
y_test = test[target]

print("Training journeys:", len(train))
print("Testing journeys:", len(test))


# Preprocessing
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


# XGBoost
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


# Train
print("\nTraining improved XGBoost...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)


# Evaluate
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nIMPROVED XGBOOST RESULTS")
print("=" * 45)
print(f"MAE:  {mae:.2f} minutes")
print(f"RMSE: {rmse:.2f} minutes")
print(f"R2:   {r2:.4f}")


# Save model
model_path = MODEL_DIR / "xgboost_v2.joblib"

joblib.dump(model, model_path)


# Save predictions for later analysis
prediction_df = test[
    ["train_number", "start_date", target]
].copy()

prediction_df["predicted_delay"] = predictions

prediction_df.to_csv(
    OUTPUT_DIR / "xgboost_v2_predictions.csv",
    index=False,
)

print("\nModel saved:", model_path)
print("Predictions saved successfully.")
