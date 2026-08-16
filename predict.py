from __future__ import annotations

import sys

import pandas as pd

from src.pipelines.predict_pipeline import predict


def main() -> None:

    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python predict.py "
            "<config_path>"
        )

    config_path = sys.argv[1]

    # Temporary test customer.
    # We will replace this with a proper input
    # interface later.
    customer = pd.DataFrame(
        {
            "CreditScore": [650],
            "Geography": ["France"],
            "Gender": ["Male"],
            "Age": [42],
            "Tenure": [5],
            "Balance": [75000.0],
            "NumOfProducts": [2],
            "HasCrCard": [1],
            "IsActiveMember": [1],
            "EstimatedSalary": [80000.0],
        }
    )

    result = predict(
        config_path=config_path,
        customer=customer,
    )

    print("\nCustomer prediction:")
    print(
        f"Dataset: {result['dataset']}"
    )
    print(
        f"Churn probability: "
        f"{result['churn_probability']:.4f}"
    )
    print(
        f"Decision threshold: "
        f"{result['threshold']:.4f}"
    )
    print(
        f"Prediction: "
        f"{'CHURN' if result['churn'] else 'NO CHURN'}"
    )


if __name__ == "__main__":
    main()