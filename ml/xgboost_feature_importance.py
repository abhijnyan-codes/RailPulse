
import joblib
import pandas as pd
from pathlib import Path

# ----------------------------------
# 1. Load trained XGBoost pipeline
# ----------------------------------

MODEL_PATH = Path("ml/models/xgboost.joblib")
OUTPUT_DIR = Path("ml/evaluation")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

pipeline = joblib.load(MODEL_PATH)

print("\nPIPELINE STEPS")
print("=" * 55)

for name, step in pipeline.named_steps.items():
    print(f"{name}: {type(step).__name__}")


# ----------------------------------
# 2. Identify model and preprocessor
# ----------------------------------

xgb_model = None
preprocessor = None

for name, step in pipeline.named_steps.items():

    if hasattr(step, "feature_importances_"):
        xgb_model = step

    if hasattr(step, "get_feature_names_out"):
        preprocessor = step

if xgb_model is None:
    raise ValueError("Could not find the XGBoost model in the pipeline.")

if preprocessor is None:
    raise ValueError("Could not find the fitted preprocessor in the pipeline.")


# ----------------------------------
# 3. Extract feature names
# ----------------------------------

feature_names = preprocessor.get_feature_names_out()

importance_scores = xgb_model.feature_importances_

if len(feature_names) != len(importance_scores):
    raise ValueError(
        f"Feature count mismatch: {len(feature_names)} names "
        f"but {len(importance_scores)} importance scores."
    )


# ----------------------------------
# 4. Create importance dataframe
# ----------------------------------

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importance_scores
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
).reset_index(drop=True)

print("\nTOP 20 XGBOOST FEATURES")
print("=" * 65)

print(
    importance_df.head(20).to_string(
        index=False,
        formatters={"importance": "{:.5f}".format}
    )
)


# ----------------------------------
# 5. Aggregate feature importance
# ----------------------------------

def get_feature_group(feature):

    feature = feature.split("__")[-1]

    if feature.startswith("train_number"):
        return "train_number"

    if feature.startswith("category"):
        return "category"

    if feature.startswith("origin_delay"):
        return "origin_delay"

    if feature.startswith("departure_hour"):
        return "departure_hour"

    if feature.startswith("weekday"):
        return "weekday"

    if feature.startswith("month"):
        return "month"

    return feature


importance_df["feature_group"] = importance_df["feature"].apply(
    get_feature_group
)

grouped_importance = (
    importance_df.groupby("feature_group")["importance"]
    .sum()
    .sort_values(ascending=False)
)

print("\nAGGREGATED FEATURE IMPORTANCE")
print("=" * 65)

print(grouped_importance.round(5).to_string())


# ----------------------------------
# 6. Save reports
# ----------------------------------

importance_df.to_csv(
    OUTPUT_DIR / "xgboost_feature_importance.csv",
    index=False
)

grouped_importance.to_csv(
    OUTPUT_DIR / "xgboost_feature_importance_grouped.csv"
)

print("\nReports saved successfully:")
print(OUTPUT_DIR.resolve())
