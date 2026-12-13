
from datetime import date, time

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    train_number: str = Field(
        min_length=1,
        description="Indian Railways train number"
    )

    journey_date: date

    scheduled_departure: time

    origin_delay: float = Field(
        ge=0,
        description="Actual departure delay in minutes"
    )


class PredictionInterval(BaseModel):
    lower_minutes: float
    upper_minutes: float


class PredictionResponse(BaseModel):
    train_number: str
    category: str
    journey_date: str
    origin_delay: float
    origin_delay_band: str
    predicted_destination_delay: float
    predicted_severity: str
    prediction_interval: PredictionInterval
    interval_calibration: str
    historical_change_used: float
