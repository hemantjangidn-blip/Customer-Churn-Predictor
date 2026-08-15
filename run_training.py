from src.pipelines.train_pipeline import run_training


if __name__ == "__main__":

    result = run_training(
        "configs/churn_modelling.yaml"
    )

    print("\nFinal model metrics:")

    for metric, value in result["metrics"].items():
        print(f"{metric}: {value:.4f}")

    if result["best_params"] is not None:

        print("\nFinal model parameters:")

        for parameter, value in result["best_params"].items():
            print(f"{parameter}: {value}")

    print(
        f"\nModel saved to: {result['model_path']}"
    )