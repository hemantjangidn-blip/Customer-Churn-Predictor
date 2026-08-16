from pathlib import Path

import pytest

from src.interfaces.inference import (
    InferenceService,
    predict_customer,
)


def test_unknown_dataset_raises_error():

    service = InferenceService()

    with pytest.raises(ValueError, match="Unknown dataset"):
        service.predict(
            dataset="unknown_dataset",
            customer={
                "feature": 1
            },
        )


def test_empty_dataset_raises_error():

    service = InferenceService()

    with pytest.raises(ValueError):
        service.predict(
            dataset="",
            customer={
                "feature": 1
            },
        )


def test_customer_must_be_dict():

    service = InferenceService()

    with pytest.raises(TypeError):
        service.predict(
            dataset="churn_modelling",
            customer="invalid",
        )


def test_empty_customer_raises_error():

    service = InferenceService()

    with pytest.raises(ValueError):
        service.predict(
            dataset="churn_modelling",
            customer={},
        )


def test_config_path_is_dataset_specific():

    service = InferenceService(
        config_dir="configs"
    )

    assert (
        service._get_config_path(
            "churn_modelling"
        )
        == Path(
            "configs/churn_modelling.yaml"
        )
    )

    assert (
        service._get_config_path(
            "ibm_telco"
        )
        == Path(
            "configs/ibm_telco.yaml"
        )
    )


def test_churn_modelling_prediction():

    customer = {
        "CreditScore": 650,
        "Geography": "France",
        "Gender": "Male",
        "Age": 42,
        "Tenure": 5,
        "Balance": 75000.0,
        "NumOfProducts": 2,
        "HasCrCard": 1,
        "IsActiveMember": 1,
        "EstimatedSalary": 80000.0,
    }

    result = predict_customer(
        dataset="churn_modelling",
        customer=customer,
    )

    assert result["dataset"] == "churn_modelling"
    assert result["prediction"] in (0, 1)
    assert isinstance(
        result["churn"],
        bool,
    )
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert 0.0 <= result["threshold"] <= 1.0


def test_ibm_telco_prediction():

    customer = {
        "Gender": "Male",
        "Senior Citizen": "No",
        "Partner": "Yes",
        "Dependents": "No",
        "Phone Service": "Yes",
        "Multiple Lines": "No",
        "Internet Service": "DSL",
        "Online Security": "No",
        "Online Backup": "Yes",
        "Device Protection": "No",
        "Tech Support": "No",
        "Streaming TV": "No",
        "Streaming Movies": "No",
        "Contract": "Month-to-month",
        "Paperless Billing": "Yes",
        "Payment Method": "Electronic check",
        "Tenure Months": 12,
        "Monthly Charges": 60.0,
        "Total Charges": 720.0,
        "CLTV": 4500,
    }

    result = predict_customer(
        dataset="ibm_telco",
        customer=customer,
    )

    assert result["dataset"] == "ibm_telco"
    assert result["prediction"] in (0, 1)
    assert isinstance(
        result["churn"],
        bool,
    )
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert 0.0 <= result["threshold"] <= 1.0