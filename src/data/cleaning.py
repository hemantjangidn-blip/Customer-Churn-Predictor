from __future__ import annotations

import pandas as pd


def clean_dataset(
    df: pd.DataFrame,
    dataset_name: str,
) -> pd.DataFrame:
    """
    Apply dataset-specific cleaning before generic preprocessing.
    """

    df = df.copy()

    if dataset_name == "churn_modelling":
        return _clean_churn_modelling(df)

    if dataset_name == "ibm_telco":
        return _clean_ibm_telco(df)

    raise ValueError(
        f"Unknown dataset: {dataset_name}"
    )


def _clean_churn_modelling(
    df: pd.DataFrame,
) -> pd.DataFrame:

    return df


def _clean_ibm_telco(
    df: pd.DataFrame,
) -> pd.DataFrame:

    if "Total Charges" in df.columns:
        df["Total Charges"] = pd.to_numeric(
            df["Total Charges"],
            errors="coerce",
        )

    return df