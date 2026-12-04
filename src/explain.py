import pandas as pd
import shap
from pathlib import Path


BACKGROUND_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
    / "X_background.csv"
)


def load_explainer(model):
    """Initialize the SHAP explainer using representative background data."""

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    X_background = pd.read_csv(BACKGROUND_PATH)
    background_transformed = preprocessor.transform(X_background)

    if hasattr(background_transformed, "toarray"):
        background_transformed = background_transformed.toarray()

    feature_names = preprocessor.get_feature_names_out()
    background_transformed_df = pd.DataFrame(
        background_transformed,
        columns=feature_names
    )

    explainer = shap.LinearExplainer(
        classifier,
        background_transformed_df
    )

    return explainer, preprocessor, feature_names


def explain_churn(customer_data, explainer, preprocessor, feature_names):
    """Explain a prediction using an already initialized SHAP explainer."""

    customer_df = pd.DataFrame([customer_data])
    customer_transformed = preprocessor.transform(customer_df)
    if hasattr(customer_transformed, "toarray"):
        customer_transformed = customer_transformed.toarray()

    customer_transformed_df = pd.DataFrame(
        customer_transformed,
        columns=feature_names
    )

    shap_values = explainer(customer_transformed_df)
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