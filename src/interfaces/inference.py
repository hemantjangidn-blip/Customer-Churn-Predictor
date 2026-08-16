from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.pipelines.predict_pipeline import predict
from src.utils.config import load_config


class InferenceService:
    """
    Unified customer churn inference interface.

    Supports all configured datasets through their YAML
    configuration files without dataset-specific prediction
    scripts.
    """

    def __init__(
        self,
        config_dir: str | Path = "configs",
    ) -> None:
        self.config_dir = Path(config_dir)

    def _get_config_path(
        self,
        dataset: str,
    ) -> Path:
        config_path = (
            self.config_dir
            / f"{dataset}.yaml"
        )

        if not config_path.exists():
            raise ValueError(
                f"Unknown dataset '{dataset}'. "
                f"Expected configuration at "
                f"'{config_path}'."
            )

        return config_path

    def _validate_customer(
        self,
        customer: dict[str, Any],
    ) -> None:
        if not isinstance(customer, dict):
            raise TypeError(
                "customer must be a dictionary."
            )

        if not customer:
            raise ValueError(
                "customer cannot be empty."
            )

    def predict(
        self,
        dataset: str,
        customer: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Predict churn for one customer.

        Parameters
        ----------
        dataset:
            Dataset identifier matching a configuration
            filename, e.g. 'churn_modelling' or 'ibm_telco'.

        customer:
            Customer feature dictionary.

        Returns
        -------
        dict
            Standardized prediction result.
        """

        if not isinstance(dataset, str):
            raise TypeError(
                "dataset must be a string."
            )

        dataset = dataset.strip()

        if not dataset:
            raise ValueError(
                "dataset cannot be empty."
            )

        self._validate_customer(customer)

        config_path = self._get_config_path(
            dataset
        )

        customer_df = pd.DataFrame(
            [customer]
        )

        result = predict(
            config_path=config_path,
            customer=customer_df,
        )

        return {
            "dataset": result["dataset"],
            "prediction": int(
                result["prediction"]
            ),
            "churn": bool(
                result["churn"]
            ),
            "churn_probability": float(
                result["churn_probability"]
            ),
            "threshold": float(
                result["threshold"]
            ),
            "model_path": result["model_path"],
        }


def predict_customer(
    dataset: str,
    customer: dict[str, Any],
    config_dir: str | Path = "configs",
) -> dict[str, Any]:
    """
    Convenience function for unified customer prediction.
    """

    service = InferenceService(
        config_dir=config_dir
    )

    return service.predict(
        dataset=dataset,
        customer=customer,
    )