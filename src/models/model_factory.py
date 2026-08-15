from __future__ import annotations

from typing import Any

from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression


def create_model(
    model_name: str,
    random_state: int = 42,
    params: dict[str, Any] | None = None,
) -> BaseEstimator:
    """
    Create a classification model by name.

    Parameters
    ----------
    model_name:
        Name of the model to create.

    random_state:
        Random seed for reproducibility.

    params:
        Optional model-specific hyperparameters.
    """

    params = params or {}

    if model_name == "logistic_regression":

        return LogisticRegression(
            max_iter=1000,
            random_state=random_state,
            **params,
        )

    if model_name == "random_forest":

        return RandomForestClassifier(
            n_estimators=300,
            random_state=random_state,
            n_jobs=-1,
            **params,
        )

    if model_name == "gradient_boosting":

        return GradientBoostingClassifier(
            random_state=random_state,
            **params,
        )

    available_models = (
        "logistic_regression, "
        "random_forest, "
        "gradient_boosting"
    )

    raise ValueError(
        f"Unknown model '{model_name}'. "
        f"Available models: {available_models}"
    ) 