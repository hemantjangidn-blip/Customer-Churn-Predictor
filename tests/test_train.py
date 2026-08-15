import numpy as np

from sklearn.linear_model import LogisticRegression

from src.models.train import predict_model, train_model


def test_train_model():
    X_train = np.array(
        [
            [0.0],
            [1.0],
            [2.0],
            [3.0],
        ]
    )

    y_train = np.array([0, 0, 1, 1])

    model = LogisticRegression(random_state=42)

    fitted_model = train_model(
        model,
        X_train,
        y_train,
    )

    assert hasattr(fitted_model, "coef_")


def test_predict_model():
    X_train = np.array(
        [
            [0.0],
            [1.0],
            [2.0],
            [3.0],
        ]
    )

    y_train = np.array([0, 0, 1, 1])

    X_test = np.array(
        [
            [0.5],
            [2.5],
        ]
    )

    model = LogisticRegression(random_state=42)

    model = train_model(
        model,
        X_train,
        y_train,
    )

    predictions, probabilities = predict_model(
        model,
        X_test,
    )

    assert len(predictions) == 2
    assert probabilities is not None
    assert len(probabilities) == 2