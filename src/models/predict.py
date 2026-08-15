from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.models.artifact import load_model_artifact


def load_model(
    model_path: str | Path,
) -> Any:

    artifact = load_model_artifact(
        model_path
    )

    return artifact["model"]


def predict_customer(
    model: Any,
    customer: pd.DataFrame,
    threshold: float = 0.50,
) -> dict[str, Any]:

    if not isinstance(customer, pd.DataFrame):
        raise TypeError(
            "customer must be a pandas DataFrame."
        )

    if len(customer) != 1:
        raise ValueError(
            "predict_customer expects exactly "
            "one customer."
        )

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "Loaded model does not support "
            "predict_proba()."
        )

    probabilities = model.predict_proba(
        customer
    )

    probability = float(
        probabilities[0][1]
    )

    prediction = int(
        probability >= threshold
    )

    return {
        "churn_probability": probability,
        "prediction": prediction,
        "churn": bool(prediction),
        "threshold": threshold,
    }


def predict_from_artifact(
    model_path: str | Path,
    customer: pd.DataFrame,
) -> dict[str, Any]:

    artifact = load_model_artifact(
        model_path
    )

    return predict_customer(
        model=artifact["model"],
        customer=customer,
        threshold=artifact["threshold"],
    )