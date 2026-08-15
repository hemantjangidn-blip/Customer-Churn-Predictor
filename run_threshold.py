from src.data.cleaning import clean_dataset
from src.data.ingestion import load_data
from src.evaluation.threshold import find_best_threshold
from src.models.train import predict_model
from src.utils.config import load_config

import joblib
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

_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

model_path = (
    "models/churn_modelling_gradient_boosting.joblib"
)

model = joblib.load(model_path)

y_probability = model.predict_proba(
    X_test
)[:, 1]

result = find_best_threshold(
    y_test,
    y_probability,
    metric="f1",
)

print("\nBest threshold:")

for key, value in result.items():
    print(f"{key}: {value:.4f}")