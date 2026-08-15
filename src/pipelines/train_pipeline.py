from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data.cleaning import clean_dataset
from src.data.ingestion import load_data
from src.data.validation import validate_dataframe
from src.evaluation.metrics import calculate_classification_metrics
from src.evaluation.threshold import find_cv_threshold
from src.features.preprocessing import build_preprocessor
from src.models.artifact import save_model_artifact
from src.models.compare import compare_models
from src.models.model_factory import create_model
from src.models.train import train_model
from src.models.tuning import tune_gradient_boosting
from src.utils.config import load_config


def prepare_dataset(
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.Series]:

    file_path = config["data"]["file_path"]
    target_column = config["data"]["target_column"]

    df = load_data(file_path)

    df = clean_dataset(
        df,
        dataset_name=config["dataset_name"],
    )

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
    model_name: str,
    model_params: dict[str, Any] | None = None,
) -> Pipeline:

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

    model = create_model(
        model_name,
        params=model_params,
    )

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

    config = load_config(config_path)

    X, y = prepare_dataset(config)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    preprocessing_config = config["preprocessing"]

    categorical_columns = preprocessing_config.get(
        "categorical_columns"
    )

    numerical_columns = preprocessing_config.get(
        "numerical_columns"
    )

    # --------------------------------------------------
    # MODEL COMPARISON
    # --------------------------------------------------

    model_candidates = config["model"]["candidates"]

    comparison_results = compare_models(
        X_train=X_train,
        y_train=y_train,
        model_names=model_candidates,
        categorical_columns=categorical_columns,
        numerical_columns=numerical_columns,
    )

    # --------------------------------------------------
    # MODEL SELECTION
    # --------------------------------------------------

    selection_metric = config["model"].get(
        "selection_metric",
        "pr_auc",
    )

    selection_column = f"{selection_metric}_mean"

    if selection_column not in comparison_results.columns:
        raise ValueError(
            f"Invalid selection metric: {selection_metric}. "
            f"Available metrics: "
            f"{list(comparison_results.columns)}"
        )

    comparison_results = comparison_results.sort_values(
        by=selection_column,
        ascending=False,
    ).reset_index(drop=True)

    print("\nModel comparison:")
    print(
        comparison_results.to_string(
            index=False
        )
    )

    best_model_name = comparison_results.iloc[0]["model"]

    print(
        f"\nSelected model: {best_model_name}"
    )

    print(
        f"Selection metric: mean {selection_metric}"
    )

    # --------------------------------------------------
    # HYPERPARAMETER TUNING
    # --------------------------------------------------

    tuning_config = config["model"].get(
        "tuning",
        {}
    )

    tuning_enabled = tuning_config.get(
        "enabled",
        False,
    )

    best_params = None

    if tuning_enabled:

        if best_model_name != "gradient_boosting":

            print(
                "\nTuning skipped: "
                f"{best_model_name} has no tuning implementation."
            )

        else:

            print(
                "\nStarting Gradient Boosting tuning..."
            )

            tuning_result = tune_gradient_boosting(
                X_train=X_train,
                y_train=y_train,
                categorical_columns=categorical_columns,
                numerical_columns=numerical_columns,
                n_trials=tuning_config.get(
                    "n_trials",
                    30,
                ),
            )

            best_params = tuning_result["best_params"]

            print(
                "\nBest tuning parameters:"
            )

            for parameter, value in best_params.items():
                print(
                    f"{parameter}: {value}"
                )

            print(
                f"\nBest tuning CV PR-AUC: "
                f"{tuning_result['best_score']:.4f}"
            )

    # --------------------------------------------------
    # BUILD FINAL MODEL PIPELINE
    # --------------------------------------------------

    best_pipeline = build_training_pipeline(
        X_train=X_train,
        config=config,
        model_name=best_model_name,
        model_params=best_params,
    )

    # --------------------------------------------------
    # THRESHOLD SELECTION
    # --------------------------------------------------

    threshold_config = config.get(
        "threshold",
        {}
    )

    threshold_enabled = threshold_config.get(
        "enabled",
        False,
    )

    threshold_metric = threshold_config.get(
        "metric",
        "f1",
    )

    best_threshold = 0.50

    if threshold_enabled:

        if not hasattr(
            best_pipeline,
            "predict_proba",
        ):
            raise ValueError(
                "Threshold optimization requires "
                "predict_proba()."
            )

        print(
            "\nSelecting decision threshold "
            "using out-of-fold predictions..."
        )

        threshold_result = find_cv_threshold(
            pipeline=best_pipeline,
            X_train=X_train,
            y_train=y_train,
            metric=threshold_metric,
        )

        best_threshold = threshold_result[
            "threshold"
        ]

        print(
            f"Threshold metric: {threshold_metric}"
        )

        print(
            f"Selected threshold: "
            f"{best_threshold:.4f}"
        )

        print(
            f"CV precision: "
            f"{threshold_result['precision']:.4f}"
        )

        print(
            f"CV recall: "
            f"{threshold_result['recall']:.4f}"
        )

        print(
            f"CV F1: "
            f"{threshold_result['f1']:.4f}"
        )

    # --------------------------------------------------
    # FINAL MODEL TRAINING
    # --------------------------------------------------

    best_pipeline = train_model(
        best_pipeline,
        X_train,
        y_train,
    )

    # --------------------------------------------------
    # FINAL TEST EVALUATION
    # --------------------------------------------------

    y_probability = None

    if hasattr(
        best_pipeline,
        "predict_proba",
    ):

        y_probability = best_pipeline.predict_proba(
            X_test
        )[:, 1]

        y_pred = (
            y_probability >= best_threshold
        ).astype(int)

    else:

        y_pred = best_pipeline.predict(
            X_test
        )

    metrics = calculate_classification_metrics(
        y_test,
        y_pred,
        y_probability,
    )

    # --------------------------------------------------
    # SAVE MODEL ARTIFACT
    # --------------------------------------------------

    dataset_name = config["dataset_name"]

    model_directory = Path("models")

    model_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = (
        model_directory
        / f"{dataset_name}_{best_model_name}.joblib"
    )

    save_model_artifact(
        model=best_pipeline,
        model_path=model_path,
        threshold=best_threshold,
    )

    # --------------------------------------------------
    # RETURN RESULTS
    # --------------------------------------------------

    return {
        "dataset": dataset_name,
        "model": best_model_name,
        "comparison": comparison_results,
        "metrics": metrics,
        "best_params": best_params,
        "threshold": best_threshold,
        "model_path": str(model_path),
    }