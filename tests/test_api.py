from fastapi.testclient import TestClient

from src.api.app import app


client = TestClient(app)


def test_health():

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy"
    }


def test_churn_modelling_prediction():

    response = client.post(
        "/predict",
        json={
            "dataset": "churn_modelling",
            "customer": {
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
            },
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["dataset"] == "churn_modelling"
    assert result["prediction"] in (0, 1)
    assert isinstance(result["churn"], bool)
    assert 0 <= result["churn_probability"] <= 1
    assert 0 <= result["threshold"] <= 1


def test_ibm_telco_prediction():

    response = client.post(
        "/predict",
        json={
            "dataset": "ibm_telco",
            "customer": {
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
            },
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["dataset"] == "ibm_telco"
    assert result["prediction"] in (0, 1)
    assert isinstance(result["churn"], bool)
    assert 0 <= result["churn_probability"] <= 1
    assert 0 <= result["threshold"] <= 1


def test_unknown_dataset():

    response = client.post(
        "/predict",
        json={
            "dataset": "unknown_dataset",
            "customer": {
                "feature": 1
            },
        },
    )

    assert response.status_code == 400