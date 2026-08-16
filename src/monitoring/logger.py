from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


LOG_DIR = Path("logs")
LOG_FILE = LOG_DIR / "predictions.jsonl"


def _ensure_log_directory() -> None:
    LOG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


def log_prediction(
    *,
    dataset: str,
    prediction: int,
    churn_probability: float,
    threshold: float,
    model_path: str,
    latency_ms: float | None = None,
) -> None:

    _ensure_log_directory()

    record: dict[str, Any] = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "dataset": dataset,

        "prediction": prediction,

        "churn": bool(prediction),

        "churn_probability": churn_probability,

        "threshold": threshold,

        "model_path": model_path,

        "latency_ms": latency_ms,
    }

    with LOG_FILE.open(
        "a",
        encoding="utf-8",
    ) as file:

        file.write(
            json.dumps(record)
            + "\n"
        )