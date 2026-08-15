from __future__ import annotations

import pandas as pd

from src.pipelines.predict_pipeline import predict


CONFIG_PATH = "configs/churn_modelling.yaml"


def main() -> None:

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
        config_path=CONFIG_PATH,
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