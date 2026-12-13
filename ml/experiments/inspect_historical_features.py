
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "processed" / "ml"
    / "journey_training_data_v2.parquet"
)

df = pd.read_parquet(DATA_PATH)

print("\nDATASET SHAPE")
print(df.shape)

print("\nCOLUMNS")
print(df.columns.tolist())

print("\nDATA TYPES")
print(df.dtypes)

print("\nDATE RANGE")
print(df["start_date"].min())
print(df["start_date"].max())

print("\nDUPLICATE TRAIN-DATE COMBINATIONS")
print(
    df.duplicated(
        subset=["train_number", "start_date"]
    ).sum()
)

print("\nSAMPLE ROWS")
print(df.head(10).to_string(index=False))
