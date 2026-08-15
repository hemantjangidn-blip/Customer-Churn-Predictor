import pandas as pd

from src.models.compare import compare_models


def test_compare_models():

    X_train = pd.DataFrame(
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
            "gender": [
                "Male", "Female", "Male", "Female", "Male",
                "Female", "Male", "Female", "Male", "Female",
                "Male", "Female", "Male", "Female", "Male",
                "Female", "Male", "Female", "Male", "Female",
            ],
        }
    )

    y_train = [
        0, 0, 0, 0, 0,
        0, 0, 0, 0, 0,
        1, 1, 1, 1, 1,
        1, 1, 1, 1, 1,
    ]

    results = compare_models(
        X_train=X_train,
        y_train=y_train,
        model_names=[
            "logistic_regression",
            "random_forest",
            "gradient_boosting",
        ],
    )

    assert len(results) == 3
    assert "model" in results.columns
    assert "pr_auc_mean" in results.columns
    assert "pr_auc_std" in results.columns
    assert "f1_mean" in results.columns
    assert "recall_mean" in results.columns
    assert "roc_auc_mean" in results.columns