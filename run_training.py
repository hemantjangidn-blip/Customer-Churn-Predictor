from src.pipelines.train_pipeline import run_training


if __name__ == "__main__":
    result = run_training(
        "configs/churn_modelling.yaml"
    )

    print("\nTraining completed.")
    print(f"Dataset: {result['dataset']}")
    print(f"Model: {result['model']}")
    print("\nMetrics:")

    for metric, value in result["metrics"].items():
        print(f"{metric}: {value:.4f}")

    print(f"\nModel saved to: {result['model_path']}")