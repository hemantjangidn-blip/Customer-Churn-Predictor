from __future__ import annotations

from typing import Any

from sklearn.base import BaseEstimator


def train_model(
    model: BaseEstimator,
    X_train: Any,
    y_train: Any,
) -> BaseEstimator:
    """
    Fit a model on the training data.

    Parameters
    ----------
    model:
        An unfitted sklearn-compatible estimator.

    X_train:
        Training features. These should already be transformed
        by the preprocessing pipeline.

    y_train:
        Training target.

    Returns
    -------
    BaseEstimator
        Fitted model.
    """

    if model is None:
        raise ValueError("model cannot be None.")

    if X_train is None or y_train is None:
        raise ValueError(
            "X_train and y_train must not be None."
        )

    model.fit(X_train, y_train)

    return model


def predict_model(
    model: BaseEstimator,
    X: Any,
) -> tuple[Any, Any | None]:
    """
    Generate predictions and, when supported, positive-class
    probabilities.
    """

    if model is None:
        raise ValueError("model cannot be None.")

    predictions = model.predict(X)

    probabilities = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)[:, 1]

    return predictions, probabilities