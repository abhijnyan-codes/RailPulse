
import pandas as pd
import joblib

from pathlib import Path
from xgboost import XGBRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# -----------------------------------
# 1. Paths and configuration
# -----------------------------------

DATA_PATH = Path("data/processed/ml/journey_training_data.parquet")
MODEL_PATH = Path("ml/models/xgboost_no_train_id.joblib")

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)


# -----------------------------------
# 2. Load dataset
# -----------------------------------

df = pd.read_parquet(DATA_PATH)

target = "destination_delay"

categorical_features = ["category"]

numeric_features = [
    "month",
    "weekday",
    "departure_hour",
    "origin_delay",
]

features = categorical_features + numeric_features

print("Dataset shape:", df.shape)


# -----------------------------------
# 3. Chronological train-test split
# -----------------------------------

df = df.sort_values("start_date").reset_index(drop=True)

cutoff = df["start_date"].quantile(0.80)

train_df = df[df["start_date"] < cutoff]
test_df = df[df["start_date"] >= cutoff]

X_train = train_df[features]
X_test = test_df[features]

y_train = train_df[target]
y_test = test_df[target]

print("\nDATA SPLIT")
print("=" * 45)
print("Training journeys:", len(train_df))
print("Testing journeys:", len(test_df))
print("Training period:", train_df["start_date"].min(), "to", train_df["start_date"].max())
print("Testing period:", test_df["start_date"].min(), "to", test_df["start_date"].max())


# -----------------------------------
# 4. Preprocessing
# -----------------------------------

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


# -----------------------------------
# 5. XGBoost model
# -----------------------------------

xgb = XGBRegressor(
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
        ("regressor", xgb),
    ]
)


# -----------------------------------
# 6. Train
# -----------------------------------

print("\nTraining XGBoost without train number...")

model.fit(X_train, y_train)

print("Training completed.")


# -----------------------------------
# 7. Evaluate
# -----------------------------------

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

print("\nXGBOOST WITHOUT TRAIN NUMBER")
print("=" * 45)
print(f"MAE:  {mae:.2f} minutes")
print(f"RMSE: {rmse:.2f} minutes")
print(f"R2:   {r2:.4f}")


# -----------------------------------
# 8. Save model
# -----------------------------------

joblib.dump(model, MODEL_PATH)

print("\nModel saved at:", MODEL_PATH.resolve())
