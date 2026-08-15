from pathlib import Path

import pandas as pd


def load_data(file_path: str | Path) -> pd.DataFrame:
    """
    Load a CSV or Excel dataset based on its file extension.

    Parameters
    ----------
    file_path : str | Path
        Path to the raw dataset.

    Returns
    -------
    pd.DataFrame
        Loaded dataset.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        df = pd.read_csv(file_path)

    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(file_path)

    else:
        raise ValueError(
            f"Unsupported file format: {suffix}. "
            "Supported formats are .csv, .xlsx and .xls."
        )

    if df.empty:
        raise ValueError(f"Dataset is empty: {file_path}")

    return df