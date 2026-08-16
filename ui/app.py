from __future__ import annotations

import os

import requests
import streamlit as st


API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000",
)


st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="centered",
)


st.title("Customer Churn Predictor")
st.caption("Predict customer churn using the production ML models.")


dataset = st.selectbox(
    "Select dataset",
    options=[
        "churn_modelling",
        "ibm_telco",
    ],
)


if dataset == "churn_modelling":

    st.subheader("Customer Information")

    col1, col2 = st.columns(2)

    with col1:
        credit_score = st.number_input(
            "Credit Score",
            min_value=300,
            max_value=900,
            value=650,
            step=1,
        )

        geography = st.selectbox(
            "Geography",
            ["France", "Germany", "Spain"],
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"],
        )

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=42,
            step=1,
        )

        tenure = st.number_input(
            "Tenure",
            min_value=0,
            max_value=20,
            value=5,
            step=1,
        )

    with col2:
        balance = st.number_input(
            "Balance",
            min_value=0.0,
            value=75000.0,
            step=1000.0,
        )

        num_of_products = st.number_input(
            "Number of Products",
            min_value=1,
            max_value=4,
            value=2,
            step=1,
        )

        has_cr_card = st.selectbox(
            "Has Credit Card",
            [1, 0],
            format_func=lambda x: "Yes" if x else "No",
        )

        is_active_member = st.selectbox(
            "Is Active Member",
            [1, 0],
            format_func=lambda x: "Yes" if x else "No",
        )

        estimated_salary = st.number_input(
            "Estimated Salary",
            min_value=0.0,
            value=80000.0,
            step=1000.0,
        )

    customer = {
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_of_products,
        "HasCrCard": has_cr_card,
        "IsActiveMember": is_active_member,
        "EstimatedSalary": estimated_salary,
    }


else:

    st.subheader("Customer Information")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox(
            "Gender",
            ["Male", "Female"],
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            ["No", "Yes"],
        )

        partner = st.selectbox(
            "Partner",
            ["Yes", "No"],
        )

        dependents = st.selectbox(
            "Dependents",
            ["Yes", "No"],
        )

        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"],
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"],
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"],
        )

        online_security = st.selectbox(
            "Online Security",
            ["No", "Yes", "No internet service"],
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["No", "Yes", "No internet service"],
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["No", "Yes", "No internet service"],
        )

    with col2:
        tech_support = st.selectbox(
            "Tech Support",
            ["No", "Yes", "No internet service"],
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["No", "Yes", "No internet service"],
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["No", "Yes", "No internet service"],
        )

        contract = st.selectbox(
            "Contract",
            [
                "Month-to-month",
                "One year",
                "Two year",
            ],
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"],
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )

        tenure_months = st.number_input(
            "Tenure Months",
            min_value=0,
            max_value=100,
            value=12,
            step=1,
        )

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=60.0,
            step=1.0,
        )

        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=720.0,
            step=10.0,
        )

        cltv = st.number_input(
            "CLTV",
            min_value=0.0,
            value=4500.0,
            step=100.0,
        )

    customer = {
        "Gender": gender,
        "Senior Citizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "Phone Service": phone_service,
        "Multiple Lines": multiple_lines,
        "Internet Service": internet_service,
        "Online Security": online_security,
        "Online Backup": online_backup,
        "Device Protection": device_protection,
        "Tech Support": tech_support,
        "Streaming TV": streaming_tv,
        "Streaming Movies": streaming_movies,
        "Contract": contract,
        "Paperless Billing": paperless_billing,
        "Payment Method": payment_method,
        "Tenure Months": tenure_months,
        "Monthly Charges": monthly_charges,
        "Total Charges": total_charges,
        "CLTV": cltv,
    }


st.divider()


if st.button(
    "Predict Churn",
    type="primary",
    use_container_width=True,
):

    payload = {
        "dataset": dataset,
        "customer": customer,
    }

    try:

        response = requests.post(
            f"{API_URL}/predict",
            json=payload,
            timeout=30,
        )

        if response.status_code != 200:
            try:
                detail = response.json().get(
                    "detail",
                    response.text,
                )
            except ValueError:
                detail = response.text

            st.error(
                f"Prediction failed: {detail}"
            )

        else:

            result = response.json()

            st.subheader("Prediction Result")

            probability = (
                result["churn_probability"] * 100
            )

            threshold = (
                result["threshold"] * 100
            )

            if result["churn"]:
                st.error("CHURN")
            else:
                st.success("NO CHURN")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Churn Probability",
                    f"{probability:.2f}%",
                )

            with col2:
                st.metric(
                    "Decision Threshold",
                    f"{threshold:.2f}%",
                )

            st.progress(
                min(
                    result["churn_probability"],
                    1.0,
                )
            )

            st.caption(
                f"Model: {result['model_path']}"
            )

    except requests.exceptions.ConnectionError:

        st.error(
            "Could not connect to the FastAPI backend. "
            "Make sure the API is running on "
            f"{API_URL}."
        )

    except requests.exceptions.Timeout:

        st.error(
            "The prediction request timed out."
        )

    except requests.RequestException as exc:

        st.error(
            f"API request failed: {exc}"
        )