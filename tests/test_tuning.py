import pandas as pd

from src.models.tuning import tune_gradient_boosting


def test_tune_gradient_boosting():

    X = pd.DataFrame(
        {
            "age": [
                20, 25, 30, 35, 40,
                45, 50, 55, 28, 33,
                38, 43, 48, 53, 58,
                23, 27, 32, 37, 42,
            ],
            "balance": [
                1000, 1200, 1500, 1800, 3000,
                3500, 4000, 4500, 1300, 1700,
                2200, 2800, 3300, 3900, 5000,
                1100, 1400, 1900, 2500, 3100,
            ],
        }
    )

    y = [
        0, 0, 0, 0, 0,
        0, 0, 0, 0, 0,
        1, 1, 1, 1, 1,
        1, 1, 1, 1, 1,
    ]

    result = tune_gradient_boosting(
        X_train=X,
        y_train=y,
        n_trials=2,
    )

    assert "best_params" in result
    assert "best_score" in result
    assert isinstance(result["best_params"], dict)