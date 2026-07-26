import pandas as pd
import numpy as np
from causalml.inference.meta import BaseXRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("two_arm_data.csv")

feature_cols = ["recency", "history", "mens", "womens", "newbie"]
df_encoded = pd.get_dummies(df, columns=["zip_code", "channel"], drop_first=True)
encoded_feature_cols = feature_cols + [c for c in df_encoded.columns if c.startswith("zip_code_") or c.startswith("channel_")]

X = df_encoded[encoded_feature_cols].values
treatment = df_encoded["treatment"].values
y = df_encoded["visit"].values

# Same fix as Phase 2's logistic regression convergence warning: scale
# features before they reach any gradient-based solver internally.
scaler = StandardScaler()
X = scaler.fit_transform(X)

print(f"Feature matrix shape: {X.shape}")
print(f"Outcome (visit) rate overall: {y.mean():.4f}  (vs conversion's 0.0073 in the prior run)")

X_train, X_test, treatment_train, treatment_test, y_train, y_test = train_test_split(
    X, treatment, y, test_size=0.3, random_state=42, stratify=treatment
)

learner = BaseXRegressor(learner=XGBRegressor(random_state=42, n_estimators=100, max_depth=4))
learner.fit(X=X_train, treatment=treatment_train, y=y_train)

uplift_predictions = learner.predict(X=X_test)

print(f"\nUplift prediction summary statistics (visit outcome):")
print(pd.Series(uplift_predictions.flatten()).describe())

results_df = pd.DataFrame({
    "predicted_uplift": uplift_predictions.flatten(),
    "actual_treatment": treatment_test,
    "actual_outcome": y_test,
})
results_df.to_csv("uplift_predictions_visit.csv", index=False)
print("\nSaved uplift_predictions_visit.csv")

# -----------------------------------------------------------------------
# Run the same validation check inline this time, rather than a
# separate script -- same logic as before: does the actual held-out
# data confirm the direction the model predicts for the most negative
# segment?
# -----------------------------------------------------------------------
negative_count = (results_df["predicted_uplift"] < 0).sum()
print(f"\nCustomers with NEGATIVE predicted uplift: {negative_count} ({negative_count/len(results_df)*100:.1f}%)")

negative_group = results_df[results_df["predicted_uplift"] < -0.02]
print(f"Customers predicted MEANINGFULLY negative (uplift < -0.02): {len(negative_group)}")

if len(negative_group) > 20:
    neg_treated = negative_group[negative_group["actual_treatment"] == 1]["actual_outcome"].mean()
    neg_control = negative_group[negative_group["actual_treatment"] == 0]["actual_outcome"].mean()
    print(f"Actual visit rate, TREATED customers in this group: {neg_treated:.4f}")
    print(f"Actual visit rate, CONTROL customers in this group: {neg_control:.4f}")
    print(f"(If Sleeping Dogs is real, treated should be LOWER than control here)")
else:
    print("Group too small to draw a reliable conclusion.")