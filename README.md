# Customer Churn Prediction

[![Customer Churn CI/CD](https://github.com/Tafara06/customer-churn-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/Tafara06/customer-churn-prediction/actions/workflows/ci.yml)

An end-to-end machine learning project that predicts customer churn and explains the factors influencing individual predictions. The project combines machine learning, model explainability, API development, containerisation and Kubernetes deployment.

## Project Overview

Customer churn occurs when customers stop using a company's products or services. Identifying customers who are likely to leave allows businesses to investigate potential problems and develop customer retention strategies.

This project uses the IBM Telco Customer Churn dataset to develop a machine learning model that predicts whether a customer is likely to churn.

The model is exposed through a REST API built with FastAPI. SHAP is used to explain predictions by identifying the features that contribute most to the model's output.

## Project Objectives

- Explore and analyse customer data to identify patterns associated with churn.
- Develop and evaluate machine learning models for churn prediction.
- Address class imbalance and optimise the classification threshold.
- Explain model predictions using SHAP.
- Build a REST API for making predictions.
- Containerise the application using Docker.
- Deploy the application to Kubernetes.
- Automate testing and Docker image publishing using GitHub Actions.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Model Explainability | SHAP |
| API Development | FastAPI, Pydantic |
| Model Persistence | Joblib |
| Containerisation | Docker |
| Orchestration | Kubernetes |
| CI/CD | GitHub Actions |
| Version Control | Git, GitHub |

## Machine Learning Approach

The project follows a structured machine learning workflow:

1. **Exploratory Data Analysis:** Investigated customer characteristics and relationships between features and churn.
2. **Data Preprocessing:** Handled missing values, encoded categorical variables and scaled numerical features.
3. **Model Development:** Trained and compared Logistic Regression and Random Forest models.
4. **Hyperparameter Tuning:** Used Stratified K-Fold cross-validation and GridSearchCV to optimise model performance.
5. **Threshold Optimisation:** Evaluated different classification thresholds to balance precision and recall.
6. **Model Explainability:** Used SHAP to understand global feature importance and individual predictions.
7. **Model Persistence:** Saved the trained model and classification threshold using Joblib.

### Model Performance

The selected model is a balanced Logistic Regression classifier with a classification threshold of 0.4.

| Metric | Score |
|---|---:|
| Accuracy | 70% |
| Precision (Churn) | 47% |
| Recall (Churn) | 87% |
| F1-score (Churn) | 61% |
| ROC-AUC | 0.84 |

The model prioritises recall for the churn class, aiming to identify as many potentially churning customers as possible.

*Note: These are the current evaluation results from the project's test split.*

## Model Explainability

SHAP (SHapley Additive exPlanations) is used to interpret the model's predictions.

The explanations help identify which customer characteristics contribute positively or negatively to the predicted churn risk.

The project includes:

- Global feature importance analysis.
- SHAP summary visualisation.
- Individual prediction explanations.

## REST API

The trained model is served through a FastAPI application.

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | Checks application health |
| GET | `/ready` | Checks whether the application is ready |
| POST | `/predict` | Predicts customer churn and returns explanations |

The `/predict` endpoint accepts customer information and returns:

- Predicted churn class (`Yes` or `No`).
- Churn probability.
- The five most influential feature contributions.

Interactive API documentation is available through Swagger UI at `/docs`.

## Docker

The application is containerised using Docker.

Build the image:

```bash
docker build -t churn-prediction-api .
```

Run the container:

```bash
docker run -d -p 8000:8000 --name churn-api churn-prediction-api
```

Access the API:

```text
http://localhost:8000/docs
```

## Kubernetes Deployment

The application is deployed locally using Kubernetes through Docker Desktop.

The Kubernetes configuration includes:

- Deployment with two application replicas.
- Service for exposing the application.
- Liveness probe for monitoring application health.
- Readiness probe for checking application availability.
- Self-healing through Kubernetes replica management.

## CI/CD Pipeline

GitHub Actions automates the project's testing and container publishing workflow.

The pipeline currently:

1. Checks out the repository.
2. Sets up Python.
3. Installs dependencies.
4. Runs automated tests using Pytest.
5. Builds the Docker image.
6. Publishes the image to GitHub Container Registry (GHCR).

The Docker image is published only after the automated tests succeed.

## Project Structure

```text
customer-churn-prediction/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── app/
│   └── main.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── churn_model.joblib
│
├── notebooks/
│   └── 01_data_exploration.ipynb
│
├── src/
│   ├── predict.py
│   └── explain.py
│
├── tests/
│   └── test_api.py
│
├── scripts/
│
├── k8s/
│   ├── deployment.yaml
│   └── service.yaml
│
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
└── README.md
```

## Planned Improvements

The project is still under development. Planned additions include:

- Ansible automation for Kubernetes deployment.
- Prometheus and Grafana for application monitoring.
- Improved deployment documentation.
- Additional integration and reliability tests.

## Dataset

The project uses the IBM Telco Customer Churn dataset.

Source: [IBM Telco Customer Churn – Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## Author

Tafara

Bachelor's student in Artificial Intelligence, interested in Machine Learning, AI Engineering and MLOps.