import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, classification_report
)
from xgboost import XGBClassifier

train_df = pd.read_parquet("train.parquet")
val_df = pd.read_parquet("val.parquet")

target_col = "Churn"
id_col = "customerID"

X_train = train_df.drop(columns=[target_col, id_col])
y_train = (train_df[target_col] == "Yes").astype(int)

X_val = val_df.drop(columns=[target_col, id_col])
y_val = (val_df[target_col] == "Yes").astype(int)

categorical_cols = X_train.select_dtypes(include="object").columns.tolist()
numeric_cols = [c for c in X_train.columns if c not in categorical_cols]

# -----------------------------------------------------------------------
# NOTE: unlike the logistic regression baseline, we do NOT use
# StandardScaler here. Tree-based models split on thresholds (e.g.
# "is MonthlyCharges > 70?"), not on gradient-based distance calculations,
# so feature scale has no effect on how the model splits or performs.
# Scaling here would be unnecessary complexity, not a bug -- but it's
# worth being able to explain *why* it's correctly omitted, not just
# that it is.
# -----------------------------------------------------------------------
preprocessor = ColumnTransformer(transformers=[
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
], remainder="passthrough")

# -----------------------------------------------------------------------
# scale_pos_weight addresses the class imbalance (26.6% churn) directly
# inside the model, rather than ignoring it. It's set to the ratio of
# negative to positive class counts in training data, which tells
# XGBoost to weight mistakes on the minority (Churn=Yes) class more
# heavily during training -- a real, first-pass imbalance handling
# technique, distinct from more advanced options (SMOTE, undersampling)
# we could explore later if this isn't sufficient.
# -----------------------------------------------------------------------
neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()
scale_pos_weight = neg_count / pos_count
print(f"Class balance -- Negative: {neg_count}, Positive: {pos_count}, scale_pos_weight: {scale_pos_weight:.3f}")

xgb_pipeline = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
    ))
])

xgb_pipeline.fit(X_train, y_train)

val_pred = xgb_pipeline.predict(X_val)
val_proba = xgb_pipeline.predict_proba(X_val)[:, 1]

print("\n--- XGBoost (Untuned, First Pass) Validation Performance ---")
print(f"Precision: {precision_score(y_val, val_pred):.3f}")
print(f"Recall: {recall_score(y_val, val_pred):.3f}")
print(f"F1: {f1_score(y_val, val_pred):.3f}")
print(f"ROC-AUC: {roc_auc_score(y_val, val_proba):.3f}")
print(f"PR-AUC: {average_precision_score(y_val, val_proba):.3f}")
print("\nFull classification report:")
print(classification_report(y_val, val_pred, target_names=["No Churn", "Churn"]))

print("\n--- Comparison to Logistic Regression Baseline ---")
print("Baseline: Precision 0.638, Recall 0.543, F1 0.587, ROC-AUC 0.834, PR-AUC 0.624")