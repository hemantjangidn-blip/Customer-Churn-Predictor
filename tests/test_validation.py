import pandas as pd
import pytest

from src.data.validation import validate_dataframe


def test_valid_dataframe():
    df = pd.DataFrame(
        {
            "feature_1": [1, 2, 3, 4],
            "Exited": [0, 1, 0, 1],
        }
    )

    result = validate_dataframe(
        df,
        target_column="Exited",
    )

    assert result["valid"] is True
    assert result["rows"] == 4
    assert result["target_column"] == "Exited"


def test_missing_target():
    df = pd.DataFrame(
        {
            "feature_1": [1, 2, 3],
        }
    )

    with pytest.raises(ValueError):
        validate_dataframe(
            df,
            target_column="Exited",
        )


def test_missing_target_values():
    df = pd.DataFrame(
        {
            "feature_1": [1, 2, 3],
            "Exited": [0, None, 1],
        }
    )

    with pytest.raises(ValueError):
        validate_dataframe(
            df,
            target_column="Exited",
        )