import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, classification_report
)

train_df = pd.read_parquet("train.parquet")
val_df = pd.read_parquet("val.parquet")

# -----------------------------------------------------------------------
# Separate features (X) from the target (y). customerID is dropped --
# it's an identifier, not a predictive feature (same reasoning as
# excluding PULocationID/DOLocationID as raw IDs in the taxi project).
# Churn is converted from Yes/No strings to 1/0 for the model.
# -----------------------------------------------------------------------
target_col = "Churn"
id_col = "customerID"

X_train = train_df.drop(columns=[target_col, id_col])
y_train = (train_df[target_col] == "Yes").astype(int)

X_val = val_df.drop(columns=[target_col, id_col])
y_val = (val_df[target_col] == "Yes").astype(int)

# Identify categorical columns (everything that's text/object type) --
# these need one-hot encoding before logistic regression can use them.
categorical_cols = X_train.select_dtypes(include="object").columns.tolist()
numeric_cols = [c for c in X_train.columns if c not in categorical_cols]

print(f"Categorical columns ({len(categorical_cols)}): {categorical_cols}")
print(f"Numeric columns ({len(numeric_cols)}): {numeric_cols}")

# -----------------------------------------------------------------------
# Build a pipeline: one-hot encode categoricals, pass numerics through
# unchanged, then fit logistic regression. Using a Pipeline (not manual
# encoding) means the exact same transformation is guaranteed to apply
# identically at prediction time later -- no risk of train/inference
# mismatch.
# -----------------------------------------------------------------------
from sklearn.preprocessing import StandardScaler

preprocessor = ColumnTransformer(transformers=[
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ("num", StandardScaler(), numeric_cols),
])

baseline_pipeline = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", LogisticRegression(max_iter=1000, random_state=42))
])

baseline_pipeline.fit(X_train, y_train)

# -----------------------------------------------------------------------
# Evaluate on the VALIDATION set -- not test. Test stays untouched until
# the very end, after all model selection and tuning decisions are made,
# so it remains an honest, unbiased final check.
# -----------------------------------------------------------------------
val_pred = baseline_pipeline.predict(X_val)
val_proba = baseline_pipeline.predict_proba(X_val)[:, 1]

print("\n--- Baseline (Logistic Regression) Validation Performance ---")
print(f"Precision: {precision_score(y_val, val_pred):.3f}")
print(f"Recall: {recall_score(y_val, val_pred):.3f}")
print(f"F1: {f1_score(y_val, val_pred):.3f}")
print(f"ROC-AUC: {roc_auc_score(y_val, val_proba):.3f}")
print(f"PR-AUC: {average_precision_score(y_val, val_proba):.3f}")
print("\nFull classification report:")
print(classification_report(y_val, val_pred, target_names=["No Churn", "Churn"]))