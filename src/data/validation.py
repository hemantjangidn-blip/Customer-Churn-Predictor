from __future__ import annotations

from typing import Iterable

import pandas as pd


def validate_dataframe(
    df: pd.DataFrame,
    target_column: str,
    required_columns: Iterable[str] | None = None,
) -> dict:
    """
    Validate a churn dataset before preprocessing.

    Returns a dictionary containing validation results.
    Raises ValueError for critical failures.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found in dataset."
        )

    if required_columns:
        missing_columns = [
            column for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

    duplicate_rows = int(df.duplicated().sum())

    missing_values = df.isna().sum()
    missing_columns = (
        missing_values[missing_values > 0]
        .sort_values(ascending=False)
        .to_dict()
    )

    target_missing = int(df[target_column].isna().sum())

    if target_missing > 0:
        raise ValueError(
            f"Target column '{target_column}' contains "
            f"{target_missing} missing values."
        )

    target_distribution = (
        df[target_column]
        .value_counts(dropna=False)
        .to_dict()
    )

    if df[target_column].nunique() < 2:
        raise ValueError(
            f"Target column '{target_column}' must contain "
            "at least two classes."
        )

    constant_columns = [
        column
        for column in df.columns
        if df[column].nunique(dropna=False) <= 1
    ]

    return {
        "valid": True,
        "rows": len(df),
        "columns": len(df.columns),
        "duplicate_rows": duplicate_rows,
        "missing_columns": missing_columns,
        "target_column": target_column,
        "target_distribution": target_distribution,
        "constant_columns": constant_columns,
    }