import joblib
import pandas as pd
import shap
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "churn_model.joblib"
BACKGROUND_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "X_background.csv"


def explain_churn(customer_data):

    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    # Load representative background data
    X_background = pd.read_csv(BACKGROUND_PATH)

    # Transform customer and background data
    customer_df = pd.DataFrame([customer_data])

    customer_transformed = preprocessor.transform(customer_df)
    background_transformed = preprocessor.transform(X_background)

    # Convert sparse matrices to dense
    if hasattr(customer_transformed, "toarray"):
        customer_transformed = customer_transformed.toarray()

    if hasattr(background_transformed, "toarray"):
        background_transformed = background_transformed.toarray()

    # Get transformed feature names
    feature_names = preprocessor.get_feature_names_out()

    customer_transformed_df = pd.DataFrame(
        customer_transformed,
        columns=feature_names
    )

    background_transformed_df = pd.DataFrame(
        background_transformed,
        columns=feature_names
    )

    # Create SHAP explainer using representative background data
    explainer = shap.LinearExplainer(
        classifier,
        background_transformed_df
    )

    shap_values = explainer(customer_transformed_df)

    # Extract contributions
    values = shap_values.values[0]

    explanations = pd.DataFrame({
        "feature": feature_names,
        "shap_value": values
    })

    explanations["importance"] = explanations["shap_value"].abs()

    explanations = explanations.sort_values(
        by="importance",
        ascending=False
    ).head(5)

    results = []

    for _, row in explanations.iterrows():

        direction = (
            "increases churn risk"
            if row["shap_value"] > 0
            else "decreases churn risk"
        )

        results.append({
            "feature": row["feature"],
            "contribution": round(float(row["shap_value"]), 4),
            "impact": direction
        })

    return results