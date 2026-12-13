
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "ml"
    / "journey_training_data.parquet"
)

df = pd.read_parquet(DATA_PATH)

# Sort chronologically
df = df.sort_values("start_date").reset_index(drop=True)

# Chronological 80:20 split
cutoff = df["start_date"].quantile(0.80)

train = df[df["start_date"] < cutoff].copy()
test = df[df["start_date"] >= cutoff].copy()

X_train = train["origin_delay"]
y_train = train["destination_delay"]

X_test = test["origin_delay"]
y_test = test["destination_delay"]

# Baseline 1: Training median
median_prediction = np.full(
    len(test),
    y_train.median()
)

# Baseline 2: Destination delay = Origin delay
origin_prediction = X_test.to_numpy()

def evaluate(name, actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    print(f"\n{name}")
    print("-" * 35)
    print(f"MAE:  {mae:.2f} minutes")
    print(f"RMSE: {rmse:.2f} minutes")
    print(f"R2:   {r2:.4f}")

print("CHRONOLOGICAL DATA SPLIT")
print("=" * 35)
print("Training journeys:", len(train))
print("Testing journeys:", len(test))
print("Training period:", train["start_date"].min(), "to", train["start_date"].max())
print("Testing period:", test["start_date"].min(), "to", test["start_date"].max())

evaluate("BASELINE 1: TRAINING MEDIAN", y_test, median_prediction)

evaluate("BASELINE 2: ORIGIN DELAY", y_test, origin_prediction)
