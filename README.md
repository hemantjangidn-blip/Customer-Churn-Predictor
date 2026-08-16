Customer Churn Predictor

A production-oriented machine learning system for predicting customer churn across multiple datasets, with configuration-driven training, model comparison, hyperparameter tuning, threshold optimization, unified inference, FastAPI, Streamlit, Docker, and prediction monitoring.

1. Project Overview

Customer churn prediction identifies customers who are likely to stop using a company's service. This project goes beyond training a single classification model by building a complete ML workflow that can move from raw datasets to a deployable prediction service.

The system currently supports:

Churn Modelling dataset

IBM Telco Customer Churn dataset

Configuration-driven training

Multiple model comparison

Optuna hyperparameter tuning

Cross-validation-based threshold optimization

Saved production model artifacts

Unified inference for both datasets

FastAPI prediction API

Streamlit user interface

Docker and Docker Compose deployment

Prediction logging and monitoring

2. Main Objectives

The project is designed to demonstrate an end-to-end machine learning workflow:

Prepare and validate multiple customer churn datasets.

Build reusable preprocessing and modelling components.

Compare candidate classification models.

Tune the selected models with Optuna.

Optimize the classification threshold instead of relying blindly on 0.50.

Save reproducible model artifacts.

Expose the models through a unified inference interface.

Serve predictions through FastAPI.

Provide a customer-facing Streamlit interface.

Containerize the system with Docker.

Record production prediction information for monitoring.

3. Datasets

Churn Modelling

The Churn Modelling dataset uses:

Target: Exited

Categorical features:

Geography

Gender

Numerical features:

CreditScore

Age

Tenure

Balance

NumOfProducts

HasCrCard

IsActiveMember

EstimatedSalary

The identifier/non-predictive columns removed during preprocessing include:

RowNumber

CustomerId

Surname

IBM Telco

The IBM Telco dataset uses:

Target: Churn Value

20 production features

16 categorical features

4 numerical features

Numerical features:

Tenure Months

Monthly Charges

Total Charges

CLTV

The configuration removes identifier, geographic, and target-related columns that are not used for production prediction.

4. Machine Learning Workflow

The production workflow is:

Raw Data
   ↓
Cleaning
   ↓
Validation
   ↓
Preprocessing
   ↓
Train/Test Split
   ↓
Model Comparison
   ↓
Optuna Hyperparameter Tuning
   ↓
Final Model Training
   ↓
CV-Based Threshold Optimization
   ↓
Model Artifact
   ↓
Unified Inference

The model-selection metric is PR-AUC.

Candidate models currently include:

Logistic Regression

Random Forest

Gradient Boosting

Gradient Boosting was selected as the production model for both supported datasets.

5. Threshold Optimization

The system does not assume that a probability threshold of 0.50 is always optimal.

A threshold is selected using cross-validation and the configured optimization metric.

Current production thresholds are approximately:

Dataset

Production Model

Threshold

Churn Modelling

Gradient Boosting

0.32

IBM Telco

Gradient Boosting

0.35

The threshold is stored together with the trained model artifact and automatically used during inference.

6. Hyperparameter Tuning

Optuna is used for hyperparameter optimization.

Current configuration:

tuning:
  enabled: true
  n_trials: 30

This allows the training pipeline to search for better model configurations rather than relying only on manually selected defaults.

7. Model Artifacts

Production artifacts are stored under:

models/
├── churn_modelling_gradient_boosting.joblib
└── ibm_telco_gradient_boosting.joblib

Each production artifact contains the trained model and its optimized decision threshold.

The model itself is a complete preprocessing/model pipeline, allowing the inference layer to pass customer data through the same transformations used during training.

8. Configuration-Driven Design

Dataset-specific behavior is controlled through YAML configuration files:

configs/
├── churn_modelling.yaml
└── ibm_telco.yaml

The configuration defines:

Dataset name

Data path

Target column

Columns to drop

Categorical features

Numerical features

Candidate models

Selection metric

Production model

Tuning settings

Artifact path

Threshold settings

This avoids creating separate training and prediction implementations for every dataset.

9. Unified Inference

A single inference interface supports both datasets.

Conceptually:

Customer Input
      ↓
InferenceService
      ↓
Dataset Configuration
      ↓
Prediction Pipeline
      ↓
Correct Model Artifact
      ↓
Probability + Threshold
      ↓
Churn / No Churn

Example:

from src.interfaces.inference import predict_customer

result = predict_customer(
    "churn_modelling",
    {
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
)

The returned result contains the dataset, prediction, churn decision, probability, threshold, and model artifact path.

10. FastAPI

The backend exposes the inference layer through FastAPI.

Main endpoints:

GET  /health
POST /predict

Swagger documentation is automatically available at:

http://localhost:8000/docs

Example prediction request:

{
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
    "EstimatedSalary": 80000.0
  }
}

Example response structure:

{
  "dataset": "churn_modelling",
  "prediction": 0,
  "churn": false,
  "churn_probability": 0.0542,
  "threshold": 0.32,
  "model_path": "models/churn_modelling_gradient_boosting.joblib"
}

11. Streamlit UI

The Streamlit application provides a graphical interface for both datasets.

The UI:

Allows dataset selection.

Displays the appropriate customer form.

Sends the input to FastAPI.

Displays churn probability.

Displays the optimized decision threshold.

Displays the final churn decision.

Handles API errors.

The frontend is intentionally separated from the ML code and communicates with the backend through HTTP.

12. Docker

The FastAPI backend is containerized using the root Dockerfile.

The Streamlit frontend has its own Dockerfile:

ui/
├── app.py
└── Dockerfile

The backend container contains:

src/
configs/
models/

so it can perform inference without requiring the raw training datasets.

13. Docker Compose

Docker Compose runs the complete application as two services:

                 Browser
                    ↓
              Streamlit :8501
                    ↓
              FastAPI :8000
                    ↓
             InferenceService
                    ↓
               ML Models

Start the complete application with:

docker compose up --build

Streamlit:

http://localhost:8501

FastAPI:

http://localhost:8000

FastAPI documentation:

http://localhost:8000/docs

Stop the application with:

docker compose down

14. Monitoring

Successful predictions are logged for operational monitoring.

The prediction log contains information such as:

Timestamp

Dataset

Prediction

Churn decision

Churn probability

Decision threshold

Model artifact

Inference latency

The log is stored as:

logs/
└── predictions.jsonl

The monitoring dashboard can be used to inspect:

Total prediction count

Predicted churn rate

Average churn probability

Average inference latency

Dataset-wise activity

Recent predictions

Prediction probability distribution

Monitoring is currently focused on operational and prediction-level behavior.

True production model-performance monitoring requires later collection of actual customer outcomes (y_true), which are not available at prediction time.

15. Testing

The project includes automated tests covering major components such as:

Configuration loading

Data cleaning

Validation

Preprocessing

Metrics

Model factory

Model comparison

Hyperparameter tuning

Threshold optimization

Model artifacts

Training

Prediction

Prediction pipeline

Unified inference

FastAPI API

The inference/API integration stage reached:

37 passed

The final test count may increase as additional monitoring tests are added.

Run the test suite with:

pytest -q

The required condition for the final project is zero test failures.

16. Project Structure

Customer-Churn-Predictor/
│
├── configs/
│   ├── churn_modelling.yaml
│   └── ibm_telco.yaml
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── churn_modelling_gradient_boosting.joblib
│   └── ibm_telco_gradient_boosting.joblib
│
├── notebooks/
│
├── src/
│   ├── api/
│   │   ├── app.py
│   │   └── schemas.py
│   │
│   ├── interfaces/
│   │   └── inference.py
│   │
│   ├── models/
│   │   ├── artifact.py
│   │   ├── predict.py
│   │   └── train.py
│   │
│   ├── monitoring/
│   │   ├── logger.py
│   │   └── dashboard.py
│   │
│   ├── pipelines/
│   │   ├── predict_pipeline.py
│   │   └── train_pipeline.py
│   │
│   └── utils/
│
├── tests/
│
├── ui/
│   ├── app.py
│   └── Dockerfile
│
├── Dockerfile
├── docker-compose.yaml
├── .dockerignore
├── .gitignore
├── requirements.txt
├── predict.py
└── README.md

17. Local Setup

Create/activate the project environment and install dependencies:

pip install -r requirements.txt

Run the test suite:

pytest -q

Run FastAPI:

uvicorn src.api.app:app --reload

Run Streamlit separately:

streamlit run ui/app.py

The Streamlit application normally runs at:

http://localhost:8501

18. Docker Setup

Build and run everything:

docker compose up --build

The application consists of:

FastAPI       → port 8000
Streamlit     → port 8501

19. Production Design Principles

The project follows several important design principles:

Separation of concerns

Training, inference, API, UI, and monitoring are separated.

Configuration over duplication

Dataset-specific settings live in YAML files instead of separate implementations.

Reproducible inference

The saved artifact contains the preprocessing/model pipeline and decision threshold used for production inference.

Unified interface

Both datasets are accessed through the same inference abstraction.

API/UI separation

The UI does not load models directly. It communicates with FastAPI.

Containerized deployment

The backend and frontend can be started consistently through Docker Compose.

20. Limitations

Current limitations include:

Production labels are not available immediately after prediction, so real-world model performance cannot yet be calculated from prediction logs alone.

Feature-level production drift monitoring is not implemented because raw production feature values are not currently persisted in monitoring logs.

The monitoring system currently focuses on operational and prediction-level signals.

The current application is intended as an end-to-end ML engineering/portfolio system rather than a production customer-retention platform with CRM integration.

21. Future Improvements

Potential extensions include:

Feature-level drift detection

Actual-outcome collection and delayed performance monitoring

Automated model retraining

Model registry/versioning

Prometheus/Grafana metrics

Authentication and authorization

Cloud deployment

CI/CD

Automated model validation before deployment

A/B testing of model versions

Customer-retention recommendation layer

22. Project Status

Current core system:

Dataset Integration             ✅
Data Cleaning & Validation      ✅
Preprocessing                   ✅
Model Comparison                ✅
Optuna Tuning                   ✅
Threshold Optimization          ✅
Final Model Training            ✅
Model Artifacts                 ✅
Unified Inference               ✅
FastAPI                         ✅
Streamlit UI                    ✅
Docker                          ✅
Docker Compose                  ✅
Prediction Logging              ✅
Monitoring Dashboard            ✅
Final End-to-End Validation     Pending

The project is designed to demonstrate the complete path from machine-learning experimentation to a deployable inference service.