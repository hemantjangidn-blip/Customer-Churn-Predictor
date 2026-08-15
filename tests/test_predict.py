import pandas as pd
import pytest

from src.models.predict import (
    predict_customer,
    predict_from_artifact,
)


class DummyModel:

    def predict_proba(self, X):
        return [[0.25, 0.75]]


def test_predict_customer():

    model = DummyModel()

    customer = pd.DataFrame(
        {
            "feature_1": [10],
            "feature_2": ["yes"],
        }
    )

    result = predict_customer(
        model,
        customer,
        threshold=0.50,
    )

    assert result["churn_probability"] == 0.75
    assert result["prediction"] == 1
    assert result["churn"] is True


def test_predict_customer_threshold():

    model = DummyModel()

    customer = pd.DataFrame(
        {
            "feature_1": [10],
            "feature_2": ["yes"],
        }
    )

    result = predict_customer(
        model,
        customer,
        threshold=0.80,
    )

    assert result["prediction"] == 0
    assert result["churn"] is False


def test_predict_customer_requires_one_row():

    model = DummyModel()

    customer = pd.DataFrame(
        {
            "feature_1": [10, 20],
            "feature_2": ["yes", "no"],
        }
    )

    with pytest.raises(ValueError):

        predict_customer(
            model,
            customer,
        )