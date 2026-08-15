from src.utils.config import load_config


def test_load_churn_config():
    config = load_config("configs/churn_modelling.yaml")

    assert config["dataset_name"] == "churn_modelling"
    assert config["data"]["target_column"] == "Exited"


def test_load_telco_config():
    config = load_config("configs/ibm_telco.yaml")

    assert config["dataset_name"] == "ibm_telco"
    assert config["data"]["target_column"] == "Churn Value"
    
def test_model_selection_metric():
    config = load_config(
        "configs/churn_modelling.yaml"
    )

    assert config["model"]["selection_metric"] == "pr_auc"