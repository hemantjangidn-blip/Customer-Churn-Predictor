import pandas as pd
import pytest

from src.pipelines.predict_pipeline import (
    prepare_customer,
)


def test_prepare_customer():

    config = {
        "preprocessing": {
            "drop_columns": [],
            "categorical_columns": [
                "category"
            ],
            "numerical_columns": [
                "age"
            ],
        }
    }

    customer = pd.DataFrame(
        {
            "age": [30],
            "category": ["A"],
        }
    )

    result = prepare_customer(
        customer,
        config,
    )

    assert list(result.columns) == [
        "category",
        "age",
    ]


def test_prepare_customer_missing_column():

    config = {
        "preprocessing": {
            "drop_columns": [],
            "categorical_columns": [
                "category"
            ],
            "numerical_columns": [
                "age"
            ],
        }
    }

    customer = pd.DataFrame(
        {
            "age": [30],
        }
    )

    with pytest.raises(ValueError):

        prepare_customer(
            customer,
            config,
        )


def test_prepare_customer_multiple_rows():

    config = {
        "preprocessing": {
            "drop_columns": [],
            "categorical_columns": [],
            "numerical_columns": [
                "age"
            ],
        }
    }

    customer = pd.DataFrame(
        {
            "age": [30, 40],
        }
    )

    with pytest.raises(ValueError):

        prepare_customer(
            customer,
            config,
        )