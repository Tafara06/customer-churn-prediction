import pytest
from fastapi.testclient import TestClient

from app.main import app


customer = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "No",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 45.0,
    "TotalCharges": 90.0
}


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_home(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Customer Churn Prediction API is running"
    }


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_readiness(client):
    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


def test_prediction(client):
    response = client.post("/predict", json=customer)

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in ["Yes", "No"]
    assert 0 <= result["churn_probability"] <= 1

    assert len(result["explanations"]) == 5


def test_invalid_tenure(client):
    invalid_customer = customer.copy()
    invalid_customer["tenure"] = -5

    response = client.post("/predict", json=invalid_customer)

    assert response.status_code == 422


def test_invalid_gender(client):
    invalid_customer = customer.copy()
    invalid_customer["gender"] = "Unknown"

    response = client.post("/predict", json=invalid_customer)

    assert response.status_code == 422


def test_prediction_error(client, monkeypatch):

    def simulate_prediction_error(*args, **kwargs):
        raise RuntimeError("Simulated prediction failure")

    monkeypatch.setattr(
        "app.main.predict_churn",
        simulate_prediction_error
    )

    response = client.post("/predict", json=customer)

    assert response.status_code == 500
    assert response.json() == {
        "detail": "An error occurred while processing the prediction"
    }