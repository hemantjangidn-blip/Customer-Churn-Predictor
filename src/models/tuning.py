from __future__ import annotations

from typing import Any

import optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from src.features.preprocessing import build_preprocessor
from src.models.model_factory import create_model


def tune_gradient_boosting(
    X_train: pd.DataFrame,
    y_train: Any,
    categorical_columns: list[str] | None = None,
    numerical_columns: list[str] | None = None,
    n_trials: int = 30,
) -> dict[str, Any]:

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    def objective(trial: optuna.Trial) -> float:

        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators",
                50,
                300,
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate",
                0.01,
                0.2,
                log=True,
            ),
            "max_depth": trial.suggest_int(
                "max_depth",
                2,
                6,
            ),
            "min_samples_split": trial.suggest_int(
                "min_samples_split",
                2,
                20,
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf",
                1,
                10,
            ),
            "subsample": trial.suggest_float(
                "subsample",
                0.6,
                1.0,
            ),
        }

        preprocessor = build_preprocessor(
            X_train,
            categorical_columns=categorical_columns,
            numerical_columns=numerical_columns,
        )

        model = create_model(
            "gradient_boosting",
            params=params,
        )

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="average_precision",
            n_jobs=-1,
        )

        return scores.mean()

    study = optuna.create_study(
        direction="maximize",
        study_name="gradient_boosting_tuning",
    )

    study.optimize(
        objective,
        n_trials=n_trials,
    )

    return {
        "best_params": study.best_params,
        "best_score": study.best_value,
    }