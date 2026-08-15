from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.models.predict import predict_from_artifact
from src.utils.config import load_config


def prepare_customer(
    customer: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """
    Validate and prepare a single customer for prediction.
    """

    if not isinstance(customer, pd.DataFrame):
        raise TypeError(
            "customer must be a pandas DataFrame."
        )

    if len(customer) != 1:
        raise ValueError(
            "Prediction requires exactly one customer."
        )

    preprocessing_config = config["preprocessing"]

    drop_columns = preprocessing_config.get(
        "drop_columns",
        [],
    )

    existing_drop_columns = [
        column
        for column in drop_columns
        if column in customer.columns
    ]

    if existing_drop_columns:
        customer = customer.drop(
            columns=existing_drop_columns
        )

    categorical_columns = preprocessing_config.get(
        "categorical_columns",
        [],
    )

    numerical_columns = preprocessing_config.get(
        "numerical_columns",
        [],
    )

    expected_columns = (
        list(categorical_columns)
        + list(numerical_columns)
    )

    missing_columns = [
        column
        for column in expected_columns
        if column not in customer.columns
    ]

    if missing_columns:
        raise ValueError(
            "Customer data is missing required "
            f"columns: {missing_columns}"
        )

    customer = customer[
        expected_columns
    ]

    return customer


def predict(
    config_path: str | Path,
    customer: pd.DataFrame,
) -> dict[str, Any]:

    config = load_config(
        config_path
    )

    customer = prepare_customer(
        customer,
        config,
    )

    model_path = config["model"].get(
        "artifact_path"
    )

    if not model_path:
        dataset_name = config["dataset_name"]

        model_name = config["model"].get(
            "production_model",
            "gradient_boosting",
        )

        model_path = (
            Path("models")
            / f"{dataset_name}_{model_name}.joblib"
        )

    result = predict_from_artifact(
        model_path=model_path,
        customer=customer,
    )

    result["dataset"] = config[
        "dataset_name"
    ]

    result["model_path"] = str(
        model_path
    )

    return result