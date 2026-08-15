import pandas as pd

from src.data.cleaning import clean_dataset


def test_ibm_telco_total_charges_conversion():

    df = pd.DataFrame(
        {
            "Total Charges": [
                "29.85",
                "56.95",
                " ",
                "100.50",
            ]
        }
    )

    cleaned = clean_dataset(
        df,
        "ibm_telco",
    )

    assert cleaned["Total Charges"].dtype.kind in "fc"
    assert pd.isna(cleaned.loc[2, "Total Charges"])


def test_churn_modelling_cleaning():

    df = pd.DataFrame(
        {
            "Age": [20, 30, 40],
            "Balance": [1000, 2000, 3000],
        }
    )

    cleaned = clean_dataset(
        df,
        "churn_modelling",
    )

    assert cleaned.equals(df)