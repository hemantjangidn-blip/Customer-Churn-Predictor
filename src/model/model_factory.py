from __future__ import annotations

from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.base import BaseEstimator


def create_model(
    model_name: str,
    random_state: int = 42,
) -> BaseEstimator:
    """
    Create a classification model by name.
    """

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=300,
            random_state=random_state,
            n_jobs=-1,
        ),

        "gradient_boosting": GradientBoostingClassifier(
            random_state=random_state,
        ),
    }

    if model_name not in models:
        available_models = ", ".join(models.keys())

        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Available models: {available_models}"
        )

    return models[model_name]