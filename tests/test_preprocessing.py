import pandas as pd

from src.features.preprocessing import build_preprocessor


def test_preprocessor_handles_numeric_and_categorical_data():
    X = pd.DataFrame(
        {
            "age": [20, 30, 40, 50],
            "balance": [1000, 2000, 3000, 4000],
            "gender": ["Male", "Female", "Male", "Female"],
        }
    )

    preprocessor = build_preprocessor(X)

    X_transformed = preprocessor.fit_transform(X)

    assert X_transformed.shape[0] == 4
    assert X_transformed.shape[1] > 0


def test_preprocessor_handles_unknown_category():
    X_train = pd.DataFrame(
        {
            "age": [20, 30, 40],
            "gender": ["Male", "Female", "Male"],
        }
    )

    X_test = pd.DataFrame(
        {
            "age": [50],
            "gender": ["Unknown"],
        }
    )

    preprocessor = build_preprocessor(X_train)

    preprocessor.fit(X_train)

    transformed = preprocessor.transform(X_test)

    assert transformed.shape[0] == 1