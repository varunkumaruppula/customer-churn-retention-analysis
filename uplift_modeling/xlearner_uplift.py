import pandas as pd
import numpy as np
from causalml.inference.meta import BaseXRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split

df = pd.read_csv("two_arm_data.csv")

# -----------------------------------------------------------------------
# Feature set: pre-treatment customer characteristics only. Critically,
# these must be things we knew about the customer BEFORE the campaign
# was sent -- using post-treatment information (like visit or spend)
# as a "feature" would be a severe leakage error, since those are
# OUTCOMES of the treatment, not predictors available at decision time.
# -----------------------------------------------------------------------
feature_cols = ["recency", "history", "mens", "womens", "newbie"]

# One-hot encode the two remaining categorical columns
df_encoded = pd.get_dummies(df, columns=["zip_code", "channel"], drop_first=True)
encoded_feature_cols = feature_cols + [c for c in df_encoded.columns if c.startswith("zip_code_") or c.startswith("channel_")]

X = df_encoded[encoded_feature_cols].values
treatment = df_encoded["treatment"].values
y = df_encoded["conversion"].values  # using conversion as our outcome of interest

print(f"Feature matrix shape: {X.shape}")
print(f"Treatment array shape: {treatment.shape}, unique values: {np.unique(treatment)}")
print(f"Outcome (conversion) rate overall: {y.mean():.4f}")

# -----------------------------------------------------------------------
# Train/test split -- held out test set to evaluate uplift estimates
# honestly, same discipline as the churn model's train/val/test split.
# -----------------------------------------------------------------------
X_train, X_test, treatment_train, treatment_test, y_train, y_test = train_test_split(
    X, treatment, y, test_size=0.3, random_state=42, stratify=treatment
)

print(f"\nTrain size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# -----------------------------------------------------------------------
# X-learner: a meta-learning approach for heterogeneous treatment effect
# (uplift) estimation. In plain terms, it works in stages:
#   1. Train a model on the TREATED group to predict their outcome.
#   2. Train a separate model on the CONTROL group to predict theirs.
#   3. Use each model to estimate what the OPPOSITE group's outcome
#      would have been (the counterfactual) -- e.g., using the
#      control-trained model to guess what treated customers' outcomes
#      would have been WITHOUT treatment.
#   4. The difference between actual and counterfactual gives an
#      estimated individual treatment effect for each customer.
#   5. A final model learns to predict that estimated effect from
#      customer features -- this is what lets us score NEW customers
#      by predicted uplift, not just describe the historical data.
#
# We use XGBoost as the base learner for each stage, consistent with
# the rest of this project.
# -----------------------------------------------------------------------
learner = BaseXRegressor(learner=XGBRegressor(random_state=42, n_estimators=100, max_depth=4))

learner.fit(X=X_train, treatment=treatment_train, y=y_train)

# Predict individual treatment effect (uplift) for every customer in test set
uplift_predictions = learner.predict(X=X_test)

print(f"\nUplift predictions shape: {uplift_predictions.shape}")
print(f"Uplift prediction summary statistics:")
print(pd.Series(uplift_predictions.flatten()).describe())

# Save results for the quadrant analysis next step
results_df = pd.DataFrame({
    "predicted_uplift": uplift_predictions.flatten(),
    "actual_treatment": treatment_test,
    "actual_outcome": y_test,
})
results_df.to_csv("uplift_predictions.csv", index=False)
print("\nSaved uplift_predictions.csv")