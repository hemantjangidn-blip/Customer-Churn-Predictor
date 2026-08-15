import numpy as np

from src.evaluation.threshold import (
    evaluate_thresholds,
    find_best_threshold,
    find_cv_threshold,
)


def test_evaluate_thresholds():

    y_true = np.array(
        [0, 0, 0, 1, 1, 1]
    )

    y_probability = np.array(
        [0.10, 0.20, 0.40, 0.60, 0.80, 0.90]
    )

    results = evaluate_thresholds(
        y_true,
        y_probability,
        thresholds=np.array(
            [0.3, 0.5, 0.7]
        ),
    )

    assert len(results) == 3

    assert "threshold" in results[0]
    assert "precision" in results[0]
    assert "recall" in results[0]
    assert "f1" in results[0]


def test_find_best_threshold():

    y_true = np.array(
        [0, 0, 0, 1, 1, 1]
    )

    y_probability = np.array(
        [0.10, 0.20, 0.40, 0.60, 0.80, 0.90]
    )

    result = find_best_threshold(
        y_true,
        y_probability,
        metric="f1",
    )

    assert "threshold" in result
    assert "f1" in result
    assert result["f1"] >= 0
    
def test_find_cv_threshold():

    import pandas as pd

    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression

    X = pd.DataFrame(
        {
            "x1": [
                1, 2, 3, 4, 5,
                6, 7, 8, 9, 10,
                11, 12, 13, 14, 15,
                16, 17, 18, 19, 20,
            ]
        }
    )

    y = [
        0, 0, 0, 0, 0,
        0, 0, 0, 0, 0,
        1, 1, 1, 1, 1,
        1, 1, 1, 1, 1,
    ]

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    random_state=42
                ),
            ),
        ]
    )

    result = find_cv_threshold(
        pipeline=pipeline,
        X_train=X,
        y_train=y,
        metric="f1",
    )

    assert "threshold" in result
    assert "precision" in result
    assert "recall" in result
    assert "f1" in result