
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from xgboost import XGBClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ---------------------------------------
# 1. Paths
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "processed" / "ml"
    / "journey_training_data_temporal_split.parquet"
)

MODEL_DIR = BASE_DIR / "ml" / "models"
OUTPUT_DIR = BASE_DIR / "ml" / "evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------
# 2. Load data
# ---------------------------------------

df = pd.read_parquet(DATA_PATH)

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

# ---------------------------------------
# 3. Create severity classes
# ---------------------------------------

def classify_delay(delay):

    if delay <= 15:
        return 0
    elif delay <= 60:
        return 1
    elif delay <= 180:
        return 2
    else:
        return 3


df["severity"] = df[target].apply(classify_delay)

class_names = [
    "Early/On-time",
    "Minor",
    "Major",
    "Severe"
]

# ---------------------------------------
# 4. Separate partitions
# ---------------------------------------

train = df[df["split"] == "train"]
validation = df[df["split"] == "validation"]

X_train = train[features]
y_train = train["severity"]

X_val = validation[features]
y_val = validation["severity"]

print("\nCLASS DISTRIBUTION")
print("=" * 55)

print("\nTraining:")
print(y_train.value_counts().sort_index())

print("\nValidation:")
print(y_val.value_counts().sort_index())

# ---------------------------------------
# 5. Preprocessing
# ---------------------------------------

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

# ---------------------------------------
# 6. Classifier
# ---------------------------------------

classifier = XGBClassifier(
    n_estimators=500,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="multi:softprob",
    num_class=4,
    eval_metric="mlogloss",
    random_state=42,
    n_jobs=-1
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ]
)

# ---------------------------------------
# 7. Train
# ---------------------------------------

print("\nTraining severity classifier...")

pipeline.fit(X_train, y_train)

# ---------------------------------------
# 8. Validation predictions
# ---------------------------------------

predictions = pipeline.predict(X_val)

print("\nVALIDATION RESULTS")
print("=" * 55)

print(
    "Accuracy:",
    round(accuracy_score(y_val, predictions), 4)
)

print(
    "Macro F1:",
    round(f1_score(y_val, predictions, average="macro"), 4)
)

print(
    "Weighted F1:",
    round(f1_score(y_val, predictions, average="weighted"), 4)
)

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_val,
        predictions,
        labels=[0, 1, 2, 3],
        target_names=class_names,
        zero_division=0
    )
)

print("\nCONFUSION MATRIX")

print(
    confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1, 2, 3]
    )
)

# ---------------------------------------
# 9. Save model and validation predictions
# ---------------------------------------

model_path = MODEL_DIR / "delay_classifier.joblib"

joblib.dump(pipeline, model_path)

validation_results = validation[
    ["train_number", "start_date", target]
].copy()

validation_results["actual_severity"] = y_val.to_numpy()
validation_results["predicted_severity"] = predictions

validation_results.to_csv(
    OUTPUT_DIR / "delay_classifier_validation.csv",
    index=False
)

print("\nModel saved:", model_path)
print("Validation predictions saved.")
