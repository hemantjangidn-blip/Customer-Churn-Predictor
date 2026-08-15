from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data.ingestion import load_data
from src.data.validation import validate_dataframe
from src.evaluation.metrics import calculate_classification_metrics
from src.features.preprocessing import build_preprocessor
from src.model.model_factory import create_model
from src.model.train import train
from src.utils.config import load_config


def prepare_dataset(
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Load, clean and validate a dataset using its configuration.
    """

    file_path = config["data"]["file_path"]
    target_column = config["data"]["target_column"]

    df = load_data(file_path)

    validate_dataframe(
        df,
        target_column=target_column,
    )

    drop_columns = config["preprocessing"].get(
        "drop_columns",
        [],
    )

    existing_drop_columns = [
        column
        for column in drop_columns
        if column in df.columns
    ]

    if existing_drop_columns:
        df = df.drop(
            columns=existing_drop_columns
        )

    X = df.drop(columns=[target_column])
    y = df[target_column]

    return X, y


def build_training_pipeline(
    X_train: pd.DataFrame,
    config: dict[str, Any],
) -> Pipeline:
    """
    Build preprocessing + model as one sklearn Pipeline.
    """

    preprocessing_config = config["preprocessing"]

    preprocessor = build_preprocessor(
        X_train,
        categorical_columns=preprocessing_config.get(
            "categorical_columns"
        ),
        numerical_columns=preprocessing_config.get(
            "numerical_columns"
        ),
    )

    model_name = config["model"]["default"]

    model = create_model(model_name)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    return pipeline


def run_training(
    config_path: str | Path,
) -> dict[str, Any]:
    """
    Execute the complete training workflow.
    """

    config = load_config(config_path)

    X, y = prepare_dataset(config)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    pipeline = build_training_pipeline(
        X_train,
        config,
    )

    pipeline = train(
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

    dataset_name = config["dataset_name"]

    model_directory = Path("model")
    model_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = (
        model_directory
        / f"{dataset_name}_{config['model']['default']}.joblib"
    )

    joblib.dump(
        pipeline,
        model_path,
    )

    return {
        "dataset": dataset_name,
        "model": config["model"]["default"],
        "metrics": metrics,
        "model_path": str(model_path),
    }