from __future__ import annotations

from fastapi import FastAPI, HTTPException

from src.api.schemas import (
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)
from src.interfaces.inference import InferenceService


app = FastAPI(
    title="Customer Churn Predictor API",
    description=(
        "Production inference API for customer churn "
        "prediction across supported datasets."
    ),
    version="1.0.0",
)

inference_service = InferenceService()


@app.get(
    "/health",
    response_model=HealthResponse,
)
def health() -> HealthResponse:
    return HealthResponse(
        status="healthy"
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(
    request: PredictionRequest,
) -> PredictionResponse:

    try:
        result = inference_service.predict(
            dataset=request.dataset,
            customer=request.customer,
        )

    except (
        ValueError,
        TypeError,
        FileNotFoundError,
    ) as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    return PredictionResponse(
        **result
    )