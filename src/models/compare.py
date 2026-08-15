from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.features.preprocessing import build_preprocessor
from src.models.model_factory import create_model


def compare_models(
    X_train: pd.DataFrame,
    y_train: Any,
    model_names: list[str],
    categorical_columns: list[str] | None = None,
    numerical_columns: list[str] | None = None,
) -> pd.DataFrame:
    """
    Compare classification models using stratified K-fold
    cross-validation.

    The test set is deliberately not used here.
    """

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }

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

        cv_results = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )

        results.append(
            {
                "model": model_name,
                "accuracy_mean": cv_results[
                    "test_accuracy"
                ].mean(),
                "precision_mean": cv_results[
                    "test_precision"
                ].mean(),
                "recall_mean": cv_results[
                    "test_recall"
                ].mean(),
                "f1_mean": cv_results[
                    "test_f1"
                ].mean(),
                "roc_auc_mean": cv_results[
                    "test_roc_auc"
                ].mean(),
                "pr_auc_mean": cv_results[
                    "test_pr_auc"
                ].mean(),
                "accuracy_std": cv_results[
                    "test_accuracy"
                ].std(),
                "f1_std": cv_results[
                    "test_f1"
                ].std(),
                "pr_auc_std": cv_results[
                    "test_pr_auc"
                ].std(),
            }
        )

    return pd.DataFrame(results)