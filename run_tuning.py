from src.data.cleaning import clean_dataset
from src.data.ingestion import load_data
from src.features.preprocessing import build_preprocessor
from src.models.tuning import tune_gradient_boosting
from src.utils.config import load_config
from sklearn.model_selection import train_test_split


config = load_config(
    "configs/churn_modelling.yaml"
)

df = load_data(
    config["data"]["file_path"]
)

df = clean_dataset(
    df,
    dataset_name=config["dataset_name"],
)

target_column = config["data"]["target_column"]

drop_columns = config["preprocessing"].get(
    "drop_columns",
    [],
)

existing_drop_columns = [
    column
    for column in drop_columns
    if column in df.columns
]

if existing_drop_columns:
    df = df.drop(
        columns=existing_drop_columns
    )

X = df.drop(
    columns=[target_column]
)

y = df[target_column]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

preprocessing_config = config["preprocessing"]

result = tune_gradient_boosting(
    X_train=X_train,
    y_train=y_train,
    categorical_columns=preprocessing_config.get(
        "categorical_columns"
    ),
    numerical_columns=preprocessing_config.get(
        "numerical_columns"
    ),
    n_trials=30,
)

print("\nBest parameters:")
print(result["best_params"])

print(
    f"\nBest CV PR-AUC: "
    f"{result['best_score']:.4f}"
)