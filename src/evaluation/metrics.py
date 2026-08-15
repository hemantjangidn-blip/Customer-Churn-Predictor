from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def calculate_classification_metrics(
    y_true: Any,
    y_pred: Any,
    y_probability: Any | None = None,
) -> dict[str, float]:
    """
    Calculate binary classification metrics.

    Parameters
    ----------
    y_true:
        True binary labels.

    y_pred:
        Predicted binary labels.

    y_probability:
        Predicted probability for the positive class.
        Required for ROC-AUC and PR-AUC.

    Returns
    -------
    dict[str, float]
        Classification metrics.
    """

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
    }

    if y_probability is not None:
        y_probability = np.asarray(y_probability)

        metrics["roc_auc"] = float(
            roc_auc_score(y_true, y_probability)
        )

        metrics["pr_auc"] = float(
            average_precision_score(
                y_true,
                y_probability,
            )
        )

    return metrics


def calculate_confusion_matrix(
    y_true: Any,
    y_pred: Any,
) -> np.ndarray:
    """
    Calculate the binary classification confusion matrix.
    """

    return confusion_matrix(y_true, y_pred)