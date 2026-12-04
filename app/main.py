import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src.predict import load_model, predict_churn
from src.explain import load_explainer, explain_churn

# --------------------------------------------------
# Logging configuration
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)

logger = logging.getLogger(__name__)

# --------------------------------------------------
# Application startup and shutdown
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting Customer Churn Prediction API")

    try:
        # Load the trained model
        model, threshold = load_model()

        # Initialize SHAP explainer
        explainer, preprocessor, feature_names = load_explainer(model)

        # Store resources in application state
        app.state.model = model
        app.state.threshold = threshold
        app.state.explainer = explainer
        app.state.preprocessor = preprocessor
        app.state.feature_names = feature_names

        app.state.ready = True

        logger.info("Model and SHAP explainer loaded successfully")
        logger.info("Application is ready")

    except Exception:
        logger.exception("Application startup failed")
        raise

    yield

    app.state.ready = False
    logger.info("Shutting down Customer Churn Prediction API")

# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict customer churn and explain the prediction.",
    version="1.0.0",
    lifespan=lifespan
)

# --------------------------------------------------
# Customer input validation
# --------------------------------------------------

class Customer(BaseModel):

    gender: Literal["Female", "Male"]

    SeniorCitizen: Literal[0, 1]

    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]

    tenure: int = Field(ge=0, le=72)

    PhoneService: Literal["Yes", "No"]

    MultipleLines: Literal["Yes", "No", "No phone service"]

    InternetService: Literal["DSL", "Fiber optic", "No"]

    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]

    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]

    Contract: Literal["Month-to-month", "One year", "Two year"]

    PaperlessBilling: Literal["Yes", "No"]

    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]

    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

# --------------------------------------------------
# API response schemas
# --------------------------------------------------

class PredictionResponse(BaseModel):

    prediction: Literal["Yes", "No"]

    churn_probability: float

    explanations: list[dict]

# --------------------------------------------------
# Health endpoints
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Customer Churn Prediction API is running"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


@app.get("/ready")
def readiness(request: Request):

    if not getattr(request.app.state, "ready", False):

        raise HTTPException(
            status_code=503,
            detail="Application is not ready"
        )

    return {
        "status": "ready"
    }

# --------------------------------------------------
# Prediction endpoint
# --------------------------------------------------

@app.post("/predict", response_model=PredictionResponse)
def predict(customer: Customer, request: Request):

    try:

        customer_data = customer.model_dump()

        logger.info("Received churn prediction request")

        # Make prediction using loaded model
        prediction = predict_churn(
            customer_data,
            request.app.state.model,
            request.app.state.threshold
        )

        # Generate SHAP explanation
        explanation = explain_churn(
            customer_data,
            request.app.state.explainer,
            request.app.state.preprocessor,
            request.app.state.feature_names
        )

        logger.info(
            "Prediction completed: %s",
            prediction["prediction"]
        )

        return {
            "prediction": prediction["prediction"],
            "churn_probability": prediction["churn_probability"],
            "explanations": explanation
        }

    except Exception:

        logger.exception("Prediction request failed")

        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing the prediction"
        )