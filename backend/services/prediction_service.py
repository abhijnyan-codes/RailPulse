
from datetime import date, time
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from src.database.connection import get_connection


# ==================================================
# PATHS AND CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BASE_DIR / "ml" / "models" / "residual_xgb_final.joblib"
)

FEATURES = [
    "train_number",
    "category",
    "month",
    "weekday",
    "departure_hour",
    "origin_delay",
    "origin_delay_band",
    "baseline",
]


# ==================================================
# LOAD FINAL MODEL
# ==================================================

@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Final ML model not found: {MODEL_PATH}"
        )

    artifact = joblib.load(MODEL_PATH)

    required_keys = {
        "pipeline",
        "change_table",
        "fallback",
        "features",
        "global_offsets",
        "band_offsets",
    }

    missing = required_keys - set(artifact.keys())

    if missing:
        raise ValueError(
            f"Model artifact is missing keys: {missing}"
        )

    if artifact["features"] != FEATURES:
        raise ValueError(
            "Model feature configuration does not match inference code."
        )

    return artifact


# ==================================================
# FETCH TRAIN CATEGORY
# ==================================================

def get_train_category(train_number: str):

    conn = get_connection()

    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT category
                FROM trains
                WHERE train_number = %s
                """,
                (train_number,)
            )

            result = cur.fetchone()

    finally:
        conn.close()

    if result is None:
        raise ValueError(
            f"Train {train_number} was not found."
        )

    return str(result[0])


# ==================================================
# ORIGIN DELAY BAND
# ==================================================

def get_origin_band(delay: float) -> str:

    if delay <= 0:
        return "On Time"

    elif delay <= 15:
        return "Minor Delay"

    elif delay <= 60:
        return "Moderate Delay"

    return "Major Delay"


# ==================================================
# SEVERITY CLASSIFICATION
# ==================================================

def get_severity(delay: float) -> str:

    if delay <= 15:
        return "Early / On Time"

    elif delay <= 60:
        return "Minor Delay"

    elif delay <= 180:
        return "Major Delay"

    return "Severe Delay"


# ==================================================
# PREDICTION SERVICE
# ==================================================

def predict_destination_delay(
    train_number: str,
    journey_date: date,
    scheduled_departure: time,
    origin_delay: float,
):

    artifact = load_model()

    # --------------------------------------------------
    # 1. GET TRAIN CATEGORY
    # --------------------------------------------------

    category = get_train_category(train_number)

    # --------------------------------------------------
    # 2. PREPARE INPUT FEATURES
    # --------------------------------------------------

    band = get_origin_band(origin_delay)

    features = pd.DataFrame([{
        "train_number": str(train_number),
        "category": category,
        "month": journey_date.month,
        "weekday": journey_date.weekday(),
        "departure_hour": scheduled_departure.hour,
        "origin_delay": float(origin_delay),
        "origin_delay_band": band,
    }])

    # --------------------------------------------------
    # 3. HISTORICAL TRAIN BASELINE
    # --------------------------------------------------

    change_table = artifact["change_table"]

    fallback = float(artifact["fallback"])

    historical_change = float(
        change_table.get(train_number, fallback)
    )

    baseline = float(origin_delay) + historical_change

    features["baseline"] = baseline

    # --------------------------------------------------
    # 4. XGBOOST RESIDUAL PREDICTION
    # --------------------------------------------------

    pipeline = artifact["pipeline"]

    residual = float(
        pipeline.predict(features[FEATURES])[0]
    )

    predicted_delay = baseline + residual

    # --------------------------------------------------
    # 5. PREDICTION INTERVAL
    # --------------------------------------------------

    offsets = artifact["band_offsets"].get(
        band,
        artifact["global_offsets"]
    )

    lower_offset, upper_offset = offsets

    lower_bound = predicted_delay + float(lower_offset)

    upper_bound = predicted_delay + float(upper_offset)

    # --------------------------------------------------
    # 6. RETURN RESULT
    # --------------------------------------------------

    return {
        "train_number": train_number,
        "category": category,
        "journey_date": journey_date.isoformat(),
        "origin_delay": round(float(origin_delay), 2),
        "origin_delay_band": band,
        "predicted_destination_delay": round(
            predicted_delay, 2
        ),
        "predicted_severity": get_severity(predicted_delay),
        "prediction_interval": {
            "lower_minutes": round(lower_bound, 2),
            "upper_minutes": round(upper_bound, 2),
        },
        "interval_calibration": "Per-origin-delay-band",
        "historical_change_used": round(
            historical_change, 2
        ),
    }
