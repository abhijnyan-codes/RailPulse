
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

paths = {
    "Original": BASE_DIR / "data" / "processed" / "ml"
    / "journey_training_data_v2.parquet",

    "Historical": BASE_DIR / "data" / "processed" / "ml"
    / "journey_training_data_historical.parquet"
}

for name, path in paths.items():

    print("\n", "=" * 60)
    print(name.upper())
    print("=" * 60)

    df = pd.read_parquet(path)

    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("Index names:", df.index.names)
    print("\nFirst 3 rows:")
    print(df.head(3).to_string())

    print("\nTrain number available:", "train_number" in df.columns)
