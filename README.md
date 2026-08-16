# 🚀 Customer Churn Predictor

> **An end-to-end, production-oriented machine learning system for predicting customer churn across multiple datasets.**

The project goes beyond model training: it integrates data validation, reusable preprocessing, model comparison, Optuna tuning, decision-threshold optimization, unified inference, REST API serving, a customer-facing UI, Docker deployment, and prediction monitoring.

---

## 📌 Project Overview

Customer churn prediction identifies customers who are likely to leave a service.

This project implements a complete ML workflow:

```text
Raw Dataset
     ↓
Cleaning & Validation
     ↓
Preprocessing
     ↓
Model Comparison
     ↓
Optuna Hyperparameter Tuning
     ↓
Final Model Training
     ↓
CV-Based Threshold Optimization
     ↓
Production Model Artifact
     ↓
Unified Inference
     ↓
FastAPI
     ↓
Streamlit UI
     ↓
Docker Compose
     ↓
Prediction Monitoring
```

### ✨ Key Features

| | Capability |
|---|---|
| 🗂️ | Multi-dataset churn prediction |
| ⚙️ | Configuration-driven ML pipeline |
| 🧹 | Data cleaning and validation |
| 🔍 | Model comparison using PR-AUC |
| 🎯 | Optuna hyperparameter optimization |
| 📐 | Cross-validation-based threshold optimization |
| 🧠 | Gradient Boosting production models |
| 🔌 | Unified inference interface |
| 🌐 | FastAPI REST API |
| 🖥️ | Streamlit customer interface |
| 🐳 | Docker + Docker Compose |
| 📈 | Prediction-level monitoring |
| 🧪 | Automated test suite |

---

# 🏗️ System Architecture

```text
                         ┌─────────────────┐
                         │      USER       │
                         └────────┬────────┘
                                  │
                                  ▼
                         ┌─────────────────┐
                         │   Streamlit UI  │
                         │     :8501       │
                         └────────┬────────┘
                                  │ HTTP
                                  ▼
                         ┌─────────────────┐
                         │     FastAPI     │
                         │     :8000       │
                         └────────┬────────┘
                                  │
                                  ▼
                         ┌─────────────────┐
                         │ InferenceService│
                         └────────┬────────┘
                                  │
                     ┌────────────┴────────────┐
                     │                         │
                     ▼                         ▼
              ┌───────────────┐        ┌───────────────┐
              │ Churn Modelling│        │   IBM Telco   │
              │    Artifact    │        │    Artifact   │
              └───────┬───────┘        └───────┬───────┘
                      │                         │
                      └────────────┬────────────┘
                                   ▼
                         ┌─────────────────┐
                         │    Prediction   │
                         │ Probability     │
                         │ Threshold       │
                         │ Churn Decision  │
                         └────────┬────────┘
                                  │
                    ┌─────────────┴─────────────┐
                    ▼                           ▼
             User Response               Monitoring Log
                                                │
                                                ▼
                                      ┌─────────────────┐
                                      │    Dashboard    │
                                      └─────────────────┘
```

---

# 🧠 Machine Learning Pipeline

The training system is configuration-driven. Dataset-specific behavior is defined in YAML files instead of duplicated training scripts.

```text
                  Dataset Configuration
                           │
                           ▼
                    Load Dataset
                           │
                           ▼
                  Clean & Validate
                           │
                           ▼
                    Preprocessing
                           │
                           ▼
                Candidate Model Training
                           │
          ┌────────────────┼────────────────┐
          ▼                ▼                ▼
      Logistic         Random Forest    Gradient
      Regression                       Boosting
          │                │                │
          └────────────────┼────────────────┘
                           ▼
                   Model Comparison
                           │
                        PR-AUC
                           │
                           ▼
                  Production Model
                           │
                           ▼
                    Optuna Tuning
                    30 configured trials
                           │
                           ▼
                  Final Model Training
                           │
                           ▼
              CV Threshold Optimization
                         F1
                           │
                           ▼
                 Model + Threshold
                           │
                           ▼
                    .joblib Artifact
```

---

# 📊 Supported Datasets

## 1. Churn Modelling

**Target:** `Exited`

### Production features

| Type | Features |
|---|---|
| Categorical | `Geography`, `Gender` |
| Numerical | `CreditScore`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary` |

**Total:** 10 features

Removed identifier columns:

```text
RowNumber
CustomerId
Surname
```

---

## 2. IBM Telco

**Target:** `Churn Value`

### Production schema

| Type | Count |
|---|---:|
| Categorical | 16 |
| Numerical | 4 |
| **Total** | **20** |

Numerical features:

```text
Tenure Months
Monthly Charges
Total Charges
CLTV
```

The configuration removes identifier, geographic, and target-related columns that are not part of production inference.

---

# 🎯 Production Models

Gradient Boosting is the selected production model for both supported datasets.

| Dataset | Features | Production Model | Threshold |
|---|---:|---|---:|
| Churn Modelling | 10 | Gradient Boosting | ~0.32 |
| IBM Telco | 20 | Gradient Boosting | ~0.35 |

## Why threshold optimization?

The system does **not** blindly classify customers using a probability threshold of `0.50`.

Instead:

```text
Cross-Validation
       ↓
Threshold Search
       ↓
F1 Optimization
       ↓
Selected Threshold
       ↓
Saved with Model Artifact
       ↓
Used during Inference
```

This is important for churn prediction because the cost of missing a potential churner can differ from the cost of incorrectly flagging a customer.

---

# 🔬 Hyperparameter Optimization

Optuna is used to tune the production model.

Current configuration:

```yaml
tuning:
  enabled: true
  n_trials: 30
```

Model selection uses:

```yaml
selection_metric: pr_auc
```

Threshold optimization uses:

```yaml
metric: f1
```

---

# 📦 Model Artifacts

Production artifacts are stored in:

```text
models/
├── churn_modelling_gradient_boosting.joblib
└── ibm_telco_gradient_boosting.joblib
```

Each artifact contains the trained model pipeline and its optimized decision threshold.

Conceptually:

```text
Preprocessing
      +
Gradient Boosting Model
      +
Optimized Threshold
      ↓
Production .joblib
```

This allows inference to reproduce the preprocessing and decision logic established during training.

---

# 🔌 Unified Inference

A single inference interface supports both datasets.

```text
                 Customer Input
                       │
                       ▼
                InferenceService
                       │
                       ▼
                 Dataset Name
                       │
             ┌─────────┴─────────┐
             ▼                   ▼
      churn_modelling        ibm_telco
             │                   │
             ▼                   ▼
        YAML Config          YAML Config
             │                   │
             ▼                   ▼
        .joblib Artifact     .joblib Artifact
             │                   │
             └─────────┬─────────┘
                       ▼
                Churn Probability
                       │
                       ▼
              Optimized Threshold
                       │
                       ▼
                Churn / No Churn
```

Example:

```python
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
```

Example result:

```python
{
    "dataset": "churn_modelling",
    "prediction": 0,
    "churn": False,
    "churn_probability": 0.0542,
    "threshold": 0.32,
    "model_path": "models/churn_modelling_gradient_boosting.joblib"
}
```

---

# 🌐 FastAPI

FastAPI exposes the unified inference layer as a REST API.

### Endpoints

```text
GET  /health
POST /predict
```

Interactive API documentation:

```text
http://localhost:8000/docs
```

### Example request

```json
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
```

### Example response

```json
{
  "dataset": "churn_modelling",
  "prediction": 0,
  "churn": false,
  "churn_probability": 0.0542,
  "threshold": 0.32,
  "model_path": "models/churn_modelling_gradient_boosting.joblib"
}
```

FastAPI is responsible for HTTP handling and request/response validation. The actual ML logic remains in the inference and pipeline layers.

---

# 🖥️ Streamlit UI

The Streamlit frontend provides a customer-facing interface.

```text
User
 │
 ▼
Dataset Selection
 │
 ▼
Dataset-Specific Customer Form
 │
 ▼
Predict Churn
 │
 ▼
HTTP Request
 │
 ▼
FastAPI
 │
 ▼
Prediction
 │
 ▼
Probability + Threshold + Decision
 │
 ▼
Result Display
```

The UI supports both:

- Churn Modelling
- IBM Telco

The frontend does not load the models directly. It communicates with FastAPI.

Run locally:

```bash
streamlit run ui/app.py
```

Default address:

```text
http://localhost:8501
```

---

# 🐳 Docker Deployment

The application is containerized into separate backend and frontend services.

```text
                 Docker Compose
                       │
             ┌─────────┴─────────┐
             │                   │
             ▼                   ▼
       API Container        UI Container
             │                   │
             ▼                   ▼
        FastAPI :8000       Streamlit :8501
             │                   │
             └─────────┬─────────┘
                       │
                  Docker Network
```

### Build and run

```bash
docker compose up --build
```

### Stop

```bash
docker compose down
```

Services:

| Service | Address |
|---|---|
| FastAPI | `http://localhost:8000` |
| Swagger | `http://localhost:8000/docs` |
| Streamlit | `http://localhost:8501` |

---

# 📈 Monitoring

The system records successful predictions for operational monitoring.

```text
Prediction
    │
    ▼
Monitoring Logger
    │
    ▼
logs/predictions.jsonl
    │
    ▼
Monitoring Dashboard
```

Logged information includes:

```text
timestamp
dataset
prediction
churn
churn_probability
threshold
model_path
latency_ms
```

### Current monitoring capabilities

- 📊 Total prediction count
- 📈 Predicted churn rate
- 🎯 Average churn probability
- ⚡ Average inference latency
- 🗂️ Dataset-wise activity
- 🧾 Recent prediction history
- 📉 Prediction probability distribution

### Important limitation

This is currently **prediction/operational monitoring**, not full production model-performance monitoring.

Actual production accuracy, precision, recall, and F1 require ground-truth outcomes after predictions are made.

Feature-level drift monitoring also requires retaining suitable production input data.

---

# 🧪 Testing

The project contains automated tests for:

```text
Configuration
Cleaning
Validation
Preprocessing
Metrics
Model Factory
Model Comparison
Training
Hyperparameter Tuning
Threshold Optimization
Model Artifacts
Prediction
Prediction Pipeline
Unified Inference
FastAPI
```

Current verified inference/API stage:

```text
37 passed
```

Run the complete suite:

```bash
pytest -q
```

The acceptance condition is:

```text
0 failures
```

---

# 🗂️ Project Structure

```text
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
│   ├── features/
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
│   │   ├── dashboard.py
│   │   └── drift.py
│   │
│   ├── pipelines/
│   │   ├── predict_pipeline.py
│   │   └── train_pipeline.py
│   │
│   └── utils/
│
├── tests/
│   ├── test_artifact.py
│   ├── test_cleaning.py
│   ├── test_compare.py
│   ├── test_config.py
│   ├── test_inference.py
│   ├── test_metrics.py
│   ├── test_model_factory.py
│   ├── test_predict.py
│   ├── test_predict_pipeline.py
│   ├── test_preprocessing.py
│   ├── test_threshold.py
│   ├── test_train.py
│   ├── test_tuning.py
│   ├── test_validation.py
│   └── test_api.py
│
├── ui/
│   ├── app.py
│   └── Dockerfile
│
├── logs/
│   └── predictions.jsonl
│
├── Dockerfile
├── docker-compose.yaml
├── .dockerignore
├── .gitignore
├── requirements.txt
├── predict.py
└── README.md
```

---

# ⚙️ Configuration-Driven Design

Dataset-specific settings are defined in:

```text
configs/
├── churn_modelling.yaml
└── ibm_telco.yaml
```

A configuration controls:

```text
Dataset
Target
Dropped Columns
Categorical Features
Numerical Features
Candidate Models
Selection Metric
Production Model
Optuna Settings
Artifact Path
Threshold Settings
```

This design allows the same training and inference architecture to support multiple datasets without creating separate dataset-specific pipelines.

---

# 🧱 Separation of Responsibilities

```text
┌─────────────────────────────────────────────────────┐
│                    PRESENTATION                      │
│                  Streamlit / UI                     │
├─────────────────────────────────────────────────────┤
│                       API                           │
│                    FastAPI                          │
├─────────────────────────────────────────────────────┤
│                    INTERFACE                        │
│                Unified Inference                    │
├─────────────────────────────────────────────────────┤
│                    PIPELINES                        │
│            Training / Prediction Pipelines          │
├─────────────────────────────────────────────────────┤
│                     MODELS                          │
│       Training / Prediction / Artifact Handling     │
├─────────────────────────────────────────────────────┤
│                   CONFIGURATION                     │
│                     YAML                            │
├─────────────────────────────────────────────────────┤
│                   MONITORING                        │
│             Logs / Metrics / Dashboard              │
└─────────────────────────────────────────────────────┘
```

This separation keeps:

- Training independent from serving
- UI independent from ML implementation
- API independent from model-specific code
- Dataset-specific behavior in configuration
- Monitoring independent from prediction logic

---

# 🔄 End-to-End User Flow

```text
1. User opens Streamlit
          │
          ▼
2. Selects dataset
          │
          ▼
3. Enters customer information
          │
          ▼
4. Clicks "Predict Churn"
          │
          ▼
5. Streamlit sends JSON to FastAPI
          │
          ▼
6. FastAPI validates the request
          │
          ▼
7. InferenceService selects dataset configuration
          │
          ▼
8. Prediction pipeline loads the correct artifact
          │
          ▼
9. Model generates churn probability
          │
          ▼
10. Optimized threshold is applied
          │
          ▼
11. Churn / No Churn is returned
          │
          ▼
12. Streamlit displays the result
          │
          ▼
13. Prediction is logged for monitoring
```

---

# 🧪 Final Validation Workflow

Before considering the project complete, the complete system should be tested from a clean start:

```bash
docker compose down
docker compose build --no-cache
docker compose up
```

Then verify:

```text
✓ FastAPI starts
✓ /health returns healthy
✓ /predict works for Churn Modelling
✓ /predict works for IBM Telco
✓ Streamlit starts
✓ Churn Modelling UI prediction works
✓ IBM Telco UI prediction works
✓ Prediction logs are created
✓ Monitoring dashboard reads the logs
✓ pytest completes with zero failures
✓ Git working tree is clean
```

---

# 📋 Project Status

| Component | Status |
|---|:---:|
| 🗂️ Dataset integration | ✅ |
| 🧹 Cleaning & validation | ✅ |
| ⚙️ Preprocessing | ✅ |
| 🔍 Model comparison | ✅ |
| 🎯 Optuna tuning | ✅ |
| 📐 Threshold optimization | ✅ |
| 🧠 Final model training | ✅ |
| 📦 Production artifacts | ✅ |
| 🔌 Unified inference | ✅ |
| 🌐 FastAPI | ✅ |
| 🖥️ Streamlit UI | ✅ |
| 🐳 Docker | ✅ |
| 🔗 Docker Compose | ✅ |
| 📈 Prediction logging | ✅ |
| 📊 Monitoring dashboard | ✅ |
| 🧪 Automated tests | ✅ |
| 🔄 Final clean end-to-end validation | ⏳ |

---

# 🔮 Future Improvements

The current system is complete as a production-oriented portfolio project. Possible next-level extensions include:

- 📊 Feature-level drift detection
- 🎯 Delayed ground-truth performance monitoring
- 🔄 Automated model retraining
- 🗃️ Model registry and version management
- 📡 Prometheus/Grafana metrics
- 🔐 Authentication and authorization
- ☁️ Cloud deployment
- 🔁 CI/CD pipeline
- 🧪 Automated deployment validation
- 🧠 Model explainability
- 📋 Customer retention recommendations
- 🧩 CRM integration

---

# 🎓 What This Project Demonstrates

This project demonstrates more than classification.

It brings together:

```text
Machine Learning
        +
Software Engineering
        +
Configuration Management
        +
Testing
        +
API Development
        +
UI Development
        +
Containerization
        +
Monitoring
        =
End-to-End ML System
```

The central design goal is to move from:

> **"I trained a churn model."**

to:

> **"I built a reusable, tested, deployable customer churn prediction system."**

---

# 📄 Documentation

Additional architectural documentation:

```text
CUSTOMER_CHURN_PROJECT_ARCHITECTURE.md
```

This document contains the detailed repository structure, component responsibilities, data flows, and system architecture.

---

## 🚀 Quick Start

### Local API

```bash
uvicorn src.api.app:app --reload
```

### Local UI

```bash
streamlit run ui/app.py
```

### Tests

```bash
pytest -q
```

### Full Docker Application

```bash
docker compose up --build
```

---

# 📌 Summary

**Customer Churn Predictor** is a configuration-driven, multi-dataset ML system that takes trained Gradient Boosting pipelines from experimentation through optimized production inference and exposes them through a complete application stack:

```text
                DATA
                 │
                 ▼
        ┌─────────────────┐
        │   ML Pipeline   │
        └────────┬────────┘
                 │
                 ▼
        ┌─────────────────┐
        │ Model Artifacts │
        └────────┬────────┘
                 │
                 ▼
        ┌─────────────────┐
        │ Unified Inference│
        └────────┬────────┘
                 │
                 ▼
        ┌─────────────────┐
        │     FastAPI     │
        └────────┬────────┘
                 │
                 ▼
        ┌─────────────────┐
        │    Streamlit    │
        └────────┬────────┘
                 │
                 ▼
        ┌─────────────────┐
        │ Docker Compose  │
        └────────┬────────┘
                 │
                 ▼
        ┌─────────────────┐
        │   Monitoring    │
        └─────────────────┘
```

**From raw customer data to a deployable churn prediction service.**
