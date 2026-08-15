from pathlib import Path

from src.models.artifact import (
    load_model_artifact,
    save_model_artifact,
)


class DummyModel:

    def predict_proba(self, X):
        return [[0.25, 0.75]]


def test_save_and_load_model_artifact(
    tmp_path: Path,
):

    model = DummyModel()

    model_path = (
        tmp_path / "model.joblib"
    )

    save_model_artifact(
        model=model,
        model_path=model_path,
        threshold=0.29,
    )

    artifact = load_model_artifact(
        model_path
    )

    assert "model" in artifact
    assert "threshold" in artifact

    assert artifact["threshold"] == 0.29