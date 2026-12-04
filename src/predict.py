import joblib
import pandas as pd
from pathlib import Path


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "churn_model.joblib"


def load_model():
    """Load the trained model and prediction threshold."""
    artifact = joblib.load(MODEL_PATH)

    return artifact["model"], artifact["threshold"]


def predict_churn(customer_data, model, threshold):
    """Predict churn using an already loaded model."""

    customer_df = pd.DataFrame([customer_data])
    probability = model.predict_proba(customer_df)[0, 1]
    prediction = "Yes" if probability >= threshold else "No"

    return {
        "churn_probability": float(probability),
        "prediction": prediction
    }