from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    dataset: str = Field(
        ...,
        min_length=1,
        description="Dataset identifier."
    )

    customer: dict[str, Any] = Field(
        ...,
        description="Customer feature values."
    )


class PredictionResponse(BaseModel):
    dataset: str
    prediction: int
    churn: bool
    churn_probability: float
    threshold: float
    model_path: str


class HealthResponse(BaseModel):
    status: str