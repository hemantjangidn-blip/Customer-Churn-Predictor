from __future__ import annotations

import time

from src.monitoring.logger import log_prediction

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

    start_time = time.perf_counter()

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

    latency_ms = (
        time.perf_counter() - start_time
    ) * 1000

    log_prediction(
        dataset=result["dataset"],
        prediction=result["prediction"],
        churn_probability=result["churn_probability"],
        threshold=result["threshold"],
        model_path=result["model_path"],
        latency_ms=latency_ms,
    )

    return PredictionResponse(
        **result
    )