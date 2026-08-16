from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


LOG_FILE = Path("logs/predictions.jsonl")


def load_prediction_logs(
    log_file: str | Path = LOG_FILE,
) -> pd.DataFrame:

    log_file = Path(log_file)

    if not log_file.exists():
        return pd.DataFrame()

    records = []

    with log_file.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line in file:
            line = line.strip()

            if line:
                records.append(
                    json.loads(line)
                )

    return pd.DataFrame(records)


def prediction_summary(
    df: pd.DataFrame,
) -> dict[str, float]:

    if df.empty:
        return {
            "prediction_count": 0,
            "churn_rate": 0.0,
            "mean_probability": 0.0,
        }

    return {
        "prediction_count": float(len(df)),
        "churn_rate": float(
            df["prediction"].mean()
        ),
        "mean_probability": float(
            df["churn_probability"].mean()
        ),
    }


def probability_drift(
    df: pd.DataFrame,
    reference_mean: float,
    tolerance: float = 0.10,
) -> dict[str, float | bool]:

    if df.empty:
        return {
            "drift_detected": False,
            "reference_mean": reference_mean,
            "current_mean": 0.0,
            "relative_change": 0.0,
        }

    current_mean = float(
        df["churn_probability"].mean()
    )

    if reference_mean == 0:
        relative_change = 0.0
    else:
        relative_change = (
            current_mean - reference_mean
        ) / reference_mean

    return {
        "drift_detected": bool(
            abs(relative_change) >= tolerance
        ),
        "reference_mean": reference_mean,
        "current_mean": current_mean,
        "relative_change": relative_change,
    }