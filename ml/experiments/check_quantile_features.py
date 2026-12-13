
import joblib
from pathlib import Path

MODEL_DIR = Path("ml/models")

for name in [
    "xgboost_quantile_10.joblib",
    "xgboost_quantile_50.joblib",
    "xgboost_quantile_90.joblib"
]:
    print(f"\n{name}")
    model = joblib.load(MODEL_DIR / name)

    print("Model type:", type(model))

    if hasattr(model, "feature_names_in_"):
        print("Expected columns:")
        print(list(model.feature_names_in_))

    elif hasattr(model, "named_steps"):
        print("Pipeline steps:", list(model.named_steps.keys()))

        for step_name, step in model.named_steps.items():
            if hasattr(step, "feature_names_in_"):
                print(f"{step_name} expected columns:")
                print(list(step.feature_names_in_))
