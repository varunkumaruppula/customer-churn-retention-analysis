import joblib
import shap

pipeline = joblib.load("tuned_xgb_model.joblib")

preprocessor = pipeline.named_steps["preprocess"]
model = pipeline.named_steps["model"]
feature_names = preprocessor.get_feature_names_out()

explainer = shap.TreeExplainer(model)

# -----------------------------------------------------------------------
# Bundle everything the API needs into one artifact -- the preprocessor
# (to transform incoming raw customer data the same way training data
# was transformed), the model itself, the SHAP explainer, the feature
# names (for labeling SHAP output legibly), and our Phase 3 business
# constants (so the recommended action logic matches what we actually
# validated, not a re-guessed threshold).
# -----------------------------------------------------------------------
api_artifact = {
    "preprocessor": preprocessor,
    "model": model,
    "explainer": explainer,
    "feature_names": feature_names,
    "optimal_threshold": 0.05,  # from Phase 3's verified expected-value analysis
}

joblib.dump(api_artifact, "churn_api_artifact.joblib")
print("Saved bundled API artifact to churn_api_artifact.joblib")
print(f"Bundle contains: preprocessor, model, SHAP explainer, "
      f"{len(feature_names)} feature names, optimal_threshold={api_artifact['optimal_threshold']}")