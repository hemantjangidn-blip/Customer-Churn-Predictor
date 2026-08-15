import numpy as np

from src.evaluation.metrics import (
    calculate_classification_metrics,
    calculate_confusion_matrix,
)


def test_classification_metrics():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    y_probability = np.array([0.10, 0.60, 0.80, 0.90])

    metrics = calculate_classification_metrics(
        y_true,
        y_pred,
        y_probability,
    )

    assert metrics["accuracy"] == 0.75
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1" in metrics
    assert "roc_auc" in metrics
    assert "pr_auc" in metrics


def test_confusion_matrix():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]

    matrix = calculate_confusion_matrix(
        y_true,
        y_pred,
    )

    assert matrix.shape == (2, 2)
    assert matrix.tolist() == [
        [1, 1],
        [0, 2],
    ]