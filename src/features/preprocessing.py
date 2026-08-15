from __future__ import annotations

from typing import Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(
    X: pd.DataFrame,
    categorical_columns: Sequence[str] | None = None,
    numerical_columns: Sequence[str] | None = None,
) -> ColumnTransformer:
    """
    Build a reusable preprocessing pipeline.

    Numerical features:
        - median imputation
        - standard scaling

    Categorical features:
        - most-frequent imputation
        - one-hot encoding

    Parameters
    ----------
    X : pd.DataFrame
        Training feature dataframe.

    categorical_columns : Sequence[str] | None
        Columns to treat as categorical.
        If None, object/category columns are detected automatically.

    numerical_columns : Sequence[str] | None
        Columns to treat as numerical.
        If None, numeric columns are detected automatically.

    Returns
    -------
    ColumnTransformer
        Unfitted preprocessing transformer.
    """

    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")

    if X.empty:
        raise ValueError("X is empty.")

    if categorical_columns is None:
        categorical_columns = X.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()
    else:
        categorical_columns = list(categorical_columns)

    if numerical_columns is None:
        numerical_columns = X.select_dtypes(
            include=["number"]
        ).columns.tolist()
    else:
        numerical_columns = list(numerical_columns)

    all_selected = set(categorical_columns) | set(numerical_columns)

    unknown_columns = all_selected - set(X.columns)

    if unknown_columns:
        raise ValueError(
            f"Columns not found in X: {sorted(unknown_columns)}"
        )

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    transformers = []

    if numerical_columns:
        transformers.append(
            (
                "numerical",
                numerical_pipeline,
                numerical_columns,
            )
        )

    if categorical_columns:
        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            )
        )

    if not transformers:
        raise ValueError(
            "No numerical or categorical columns were identified."
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )