from fastapi import FastAPI
from pydantic import BaseModel

from src.predict import predict_churn
from src.explain import explain_churn

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict customer churn and explain the prediction.",
    version="1.0.0"
)


class Customer(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


@app.get("/")
def home():
    return {"message": "Customer Churn Prediction API is running"}


@app.post("/predict")
def predict(customer: Customer):

    customer_data = customer.model_dump()

    prediction = predict_churn(customer_data)
    explanation = explain_churn(customer_data)

    return {
        "prediction": prediction["prediction"],
        "churn_probability": prediction["churn_probability"],
        "explanations": explanation
    }