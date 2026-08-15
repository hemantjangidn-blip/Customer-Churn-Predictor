from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from src.evaluation.metrics import calculate_classification_metrics
from src.features.preprocessing import build_preprocessor
from src.models.model_factory import create_model
from src.models.train import train_model


def compare_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: Any,
    y_test: Any,
    model_names: list[str],
    categorical_columns: list[str] | None = None,
    numerical_columns: list[str] | None = None,
) -> pd.DataFrame:
    """
    Train and evaluate multiple models using the same
    train/test split and preprocessing configuration.
    """

    results = []

    for model_name in model_names:

        preprocessor = build_preprocessor(
            X_train,
            categorical_columns=categorical_columns,
            numerical_columns=numerical_columns,
        )

        model = create_model(model_name)

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        pipeline = train_model(
            pipeline,
            X_train,
            y_train,
        )

        y_pred = pipeline.predict(X_test)

        if hasattr(pipeline, "predict_proba"):
            y_probability = pipeline.predict_proba(X_test)[:, 1]
        else:
            y_probability = None

        metrics = calculate_classification_metrics(
            y_test,
            y_pred,
            y_probability,
        )

        results.append(
            {
                "model": model_name,
                **metrics,
            }
        )

    results_df = pd.DataFrame(results)

    return pd.DataFrame(results)