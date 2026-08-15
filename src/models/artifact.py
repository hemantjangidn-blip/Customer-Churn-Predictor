from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib


def save_model_artifact(
    model: Any,
    model_path: str | Path,
    threshold: float,
) -> None:

    model_path = Path(model_path)

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifact = {
        "model": model,
        "threshold": float(threshold),
    }

    joblib.dump(
        artifact,
        model_path,
    )


def load_model_artifact(
    model_path: str | Path,
) -> dict[str, Any]:

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {model_path}"
        )

    artifact = joblib.load(
        model_path
    )

    if not isinstance(artifact, dict):
        raise ValueError(
            "Invalid model artifact."
        )

    if "model" not in artifact:
        raise ValueError(
            "Model artifact is missing 'model'."
        )

    if "threshold" not in artifact:
        raise ValueError(
            "Model artifact is missing 'threshold'."
        )

    return artifact