from src.models.model_factory import create_model


def test_create_logistic_regression():
    model = create_model("logistic_regression")

    assert model.__class__.__name__ == "LogisticRegression"


def test_create_random_forest():
    model = create_model("random_forest")

    assert model.__class__.__name__ == "RandomForestClassifier"


def test_create_gradient_boosting():
    model = create_model("gradient_boosting")

    assert model.__class__.__name__ == "GradientBoostingClassifier"


def test_invalid_model_name():
    import pytest

    with pytest.raises(ValueError):
        create_model("invalid_model")