
from fastapi import APIRouter, HTTPException, Query
from psycopg2.extras import RealDictCursor

from backend.schemas.prediction import PredictionRequest, PredictionResponse
from backend.services.prediction_service import predict_destination_delay
from src.database.connection import get_connection

router = APIRouter(prefix="/api", tags=["ML Predictions"])


@router.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    try:
        # Generate prediction using the existing ML service
        result = predict_destination_delay(
            train_number=request.train_number,
            journey_date=request.journey_date,
            scheduled_departure=request.scheduled_departure,
            origin_delay=request.origin_delay
        )

        # Save the prediction in PostgreSQL
        conn = get_connection()

        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO prediction_history (
                        train_number,
                        category,
                        journey_date,
                        scheduled_departure,
                        origin_delay,
                        origin_delay_band,
                        predicted_destination_delay,
                        predicted_severity,
                        lower_minutes,
                        upper_minutes,
                        interval_calibration,
                        historical_change_used
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        result["train_number"],
                        result["category"],
                        request.journey_date,
                        request.scheduled_departure,
                        result["origin_delay"],
                        result["origin_delay_band"],
                        result["predicted_destination_delay"],
                        result["predicted_severity"],
                        result["prediction_interval"]["lower_minutes"],
                        result["prediction_interval"]["upper_minutes"],
                        result["interval_calibration"],
                        result["historical_change_used"]
                    )
                )

            conn.commit()

        finally:
            conn.close()

        return result

    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@router.get("/prediction-history")
def get_prediction_history(
    limit: int = Query(default=50, ge=1, le=100)
):
    conn = None

    try:
        conn = get_connection()

        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                """
                SELECT *
                FROM prediction_history
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (limit,)
            )

            history = cursor.fetchall()

        return [dict(row) for row in history]

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Could not fetch prediction history: {str(e)}"
        )

    finally:
        if conn:
            conn.close()
