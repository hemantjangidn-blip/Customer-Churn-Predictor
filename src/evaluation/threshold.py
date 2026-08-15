from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_thresholds(
    y_true: Any,
    y_probability: Any,
    thresholds: np.ndarray | None = None,
) -> list[dict[str, float]]:

    if thresholds is None:
        thresholds = np.arange(
            0.10,
            0.91,
            0.01,
        )

    results = []

    for threshold in thresholds:

        y_pred = (
            y_probability >= threshold
        ).astype(int)

        results.append(
            {
                "threshold": float(threshold),
                "precision": precision_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                ),
                "recall": recall_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                ),
                "f1": f1_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                ),
            }
        )

    return results


def find_best_threshold(
    y_true: Any,
    y_probability: Any,
    metric: str = "f1",
) -> dict[str, float]:

    results = evaluate_thresholds(
        y_true,
        y_probability,
    )

    if metric not in {
        "precision",
        "recall",
        "f1",
    }:
        raise ValueError(
            f"Unsupported threshold metric: {metric}"
        )

    return max(
        results,
        key=lambda result: result[metric],
    )


def find_cv_threshold(
    pipeline: Pipeline,
    X_train: Any,
    y_train: Any,
    metric: str = "f1",
    n_splits: int = 5,
) -> dict[str, float]:

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42,
    )

    pipeline_copy = clone(pipeline)

    y_probability = cross_val_predict(
        pipeline_copy,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    return find_best_threshold(
        y_train,
        y_probability,
        metric=metric,
    )