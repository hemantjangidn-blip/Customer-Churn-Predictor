import pandas as pd

from src.models.compare import compare_models


def test_compare_models():

    X_train = pd.DataFrame(
        {
            "age": [20, 25, 30, 35, 40, 45, 50, 55],
            "balance": [
                1000,
                1200,
                1500,
                1800,
                3000,
                3500,
                4000,
                4500,
            ],
            "gender": [
                "Male",
                "Female",
                "Male",
                "Female",
                "Male",
                "Female",
                "Male",
                "Female",
            ],
        }
    )

    y_train = [0, 0, 0, 1, 1, 1, 1, 1]

    X_test = pd.DataFrame(
        {
            "age": [22, 38, 48, 52],
            "balance": [1100, 2000, 3200, 4200],
            "gender": [
                "Male",
                "Female",
                "Male",
                "Female",
            ],
        }
    )

    y_test = [0, 1, 1, 1]

    results = compare_models(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        model_names=[
            "logistic_regression",
            "random_forest",
            "gradient_boosting",
        ],
    )

    assert len(results) == 3
    assert "model" in results.columns
    assert "pr_auc" in results.columns
    assert "f1" in results.columns