import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib
matplotlib.use("Agg")  # non-interactive backend -- saves to file, no GUI needed
import matplotlib.pyplot as plt

pipeline = joblib.load("tuned_xgb_model.joblib")
val_df = pd.read_parquet("val.parquet")

target_col = "Churn"
id_col = "customerID"

X_val = val_df.drop(columns=[target_col, id_col])
y_val = (val_df[target_col] == "Yes").astype(int)

# -----------------------------------------------------------------------
# Pull the fitted preprocessor and fitted model OUT of the pipeline
# separately. SHAP's TreeExplainer needs to work directly on the model
# and its already-encoded numeric input -- not through the pipeline's
# combined interface, which SHAP doesn't know how to interpret.
# -----------------------------------------------------------------------
preprocessor = pipeline.named_steps["preprocess"]
model = pipeline.named_steps["model"]

X_val_encoded = preprocessor.transform(X_val)

# Get the REAL post-encoding feature names -- OneHotEncoder turns one
# categorical column into several (e.g. "Contract" becomes
# "Contract_Month-to-month", "Contract_One year", "Contract_Two year").
# Using the correct expanded names is what makes SHAP output legible
# instead of a wall of unlabeled numbers.
feature_names = preprocessor.get_feature_names_out()

print(f"Encoded feature matrix shape: {X_val_encoded.shape}")
print(f"Number of feature names: {len(feature_names)}")

# Sanity check: these two numbers MUST match, or SHAP values will be
# silently mislabeled against the wrong feature names.
assert X_val_encoded.shape[1] == len(feature_names), \
    "Mismatch between encoded columns and feature names -- do not proceed."
print("Verified: encoded columns and feature names align correctly.\n")

# -----------------------------------------------------------------------
# TreeExplainer -- the correct, efficient SHAP method for tree-based
# models specifically (XGBoost, LightGBM, Random Forest), as opposed to
# the slower, model-agnostic KernelExplainer used for non-tree models.
# -----------------------------------------------------------------------
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_val_encoded)

print(f"SHAP values shape: {shap_values.shape}")

# -----------------------------------------------------------------------
# GLOBAL EXPLAINABILITY: which features matter most, on average, across
# the entire validation set. Saved as an image since we're in a
# non-interactive terminal environment.
# -----------------------------------------------------------------------
plt.figure()
shap.summary_plot(shap_values, X_val_encoded, feature_names=feature_names, show=False)
plt.tight_layout()
plt.savefig("shap_global_summary.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved global SHAP summary plot to shap_global_summary.png")

# Also print the top 10 features by mean absolute SHAP value -- a
# plain-text version of the same information, useful for the writeup.
mean_abs_shap = np.abs(shap_values).mean(axis=0)
importance_df = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": mean_abs_shap
}).sort_values("mean_abs_shap", ascending=False)

print("\n--- Top 10 Global Feature Importances (mean |SHAP value|) ---")
print(importance_df.head(10).to_string(index=False))

importance_df.to_csv("shap_global_importance.csv", index=False)
# -----------------------------------------------------------------------
# LOCAL EXPLAINABILITY: explain individual customers, tied directly back
# to Phase 3's optimal threshold (0.05). We pick a few real customers
# our model actually flags at that threshold, and show WHY each one was
# flagged -- not a generic example, but a direct continuation of the
# actual decision this project's business layer makes.
# -----------------------------------------------------------------------
val_proba = model.predict_proba(X_val_encoded)[:, 1]
OPTIMAL_THRESHOLD = 0.05
flagged_mask = val_proba >= OPTIMAL_THRESHOLD

print(f"\n--- Local Explanations: 3 Customers Flagged at Threshold {OPTIMAL_THRESHOLD} ---")

flagged_indices = np.where(flagged_mask)[0][:3]  # first 3 flagged customers, for a reproducible example

for idx in flagged_indices:
    customer_id = val_df.iloc[idx]["customerID"]
    actual_churn = val_df.iloc[idx]["Churn"]
    risk_score = val_proba[idx]

    print(f"\nCustomer {customer_id} | Predicted risk: {risk_score:.3f} | Actual outcome: {actual_churn}")

    customer_shap = pd.DataFrame({
        "feature": feature_names,
        "shap_value": shap_values[idx]
    }).sort_values("shap_value", key=abs, ascending=False)

    print("Top 3 factors driving this specific prediction:")
    for _, row in customer_shap.head(3).iterrows():
        direction = "increases" if row["shap_value"] > 0 else "decreases"
        print(f"  - {row['feature']}: {direction} churn risk (SHAP value: {row['shap_value']:.3f})")