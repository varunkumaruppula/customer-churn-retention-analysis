from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np

# -----------------------------------------------------------------------
# Load the bundled artifact ONCE at startup -- same production pattern
# as the taxi project's FastAPI service. The expensive work (loading the
# model, preprocessor, and SHAP explainer) happens once, not per-request.
# -----------------------------------------------------------------------
artifact = joblib.load("churn_api_artifact.joblib")
preprocessor = artifact["preprocessor"]
model = artifact["model"]
explainer = artifact["explainer"]
feature_names = artifact["feature_names"]
OPTIMAL_THRESHOLD = artifact["optimal_threshold"]

app = FastAPI(title="Customer Retention Risk API")


class CustomerFeatures(BaseModel):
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
def read_root():
    return {"status": "Customer Retention Risk API is running"}


@app.post("/predict_retention")
def predict_retention(customer: CustomerFeatures):
    # Build a single-row DataFrame matching the exact structure the
    # preprocessor was fit on.
    input_df = pd.DataFrame([customer.dict()])

    # Transform through the SAME fitted preprocessor used in training --
    # guarantees identical encoding, not a risk of train/inference mismatch.
    input_encoded = preprocessor.transform(input_df)

    risk_score = float(model.predict_proba(input_encoded)[:, 1][0])
    is_high_risk = risk_score >= OPTIMAL_THRESHOLD

    # -------------------------------------------------------------------
    # Local SHAP explanation for THIS specific customer -- same logic
    # as Phase 4, applied to a single new incoming customer rather than
    # a batch from the validation set.
    # -------------------------------------------------------------------
    shap_values = explainer.shap_values(input_encoded)
    customer_shap = pd.DataFrame({
        "feature": feature_names,
        "shap_value": shap_values[0]
    }).sort_values("shap_value", key=abs, ascending=False)

    top_factors = [
        {"feature": row["feature"], "shap_value": round(float(row["shap_value"]), 4)}
        for _, row in customer_shap.head(3).iterrows()
    ]

    # -------------------------------------------------------------------
    # Recommended action -- directly wired to Phase 3's verified
    # expected-value threshold, not a separately re-guessed cutoff.
    # A simple, explainable rule based on the primary driver, in the
    # same spirit as the plan's example response format.
    # -------------------------------------------------------------------
    if is_high_risk:
        primary_driver = top_factors[0]["feature"]
        if "Contract" in primary_driver:
            recommended_action = "offer_contract_upgrade_incentive"
        elif "TechSupport" in primary_driver or "OnlineSecurity" in primary_driver:
            recommended_action = "offer_service_bundle_discount"
        else:
            recommended_action = "route_to_retention_specialist"
    else:
        recommended_action = "no_action_needed"

    return {
        "risk_score": round(risk_score, 4),
        "high_risk_flag": is_high_risk,
        "top_3_drivers": top_factors,
        "recommended_action": recommended_action,
    }