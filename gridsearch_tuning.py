import pandas as pd
import time
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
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

preprocessor = ColumnTransformer(transformers=[
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
], remainder="passthrough")

neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()
full_weight = neg_count / pos_count

# -----------------------------------------------------------------------
# WHAT CROSS-VALIDATION ADDS, BEYOND OUR SIMPLE TRAIN/VAL SPLIT:
#
# Our single train/val split gives us ONE estimate of how a model
# performs. That estimate has noise in it -- if we'd split the data
# slightly differently, we might get a slightly different number, just
# by chance of which customers landed in which set.
#
# K-fold cross-validation (we use 5-fold below) instead splits the
# TRAINING data into 5 chunks. It trains 5 times, each time holding out
# a different 1/5 as a validation fold and training on the other 4/5,
# then averages the 5 resulting scores. This gives a more STABLE,
# reliable estimate of how a given hyperparameter combination performs
# -- less likely to be misled by one lucky or unlucky split.
#
# GridSearchCV automates this across every combination of hyperparameters
# we specify: it trains and 5-fold-cross-validates EVERY combination in
# the grid below, then reports which combination scored best on average.
# This is the systematic tuning process this project's skill gap list
# specifically named -- not manually guessing a few settings by hand.
# -----------------------------------------------------------------------

param_grid = {
    "model__max_depth": [3, 4, 6],
    "model__learning_rate": [0.01, 0.1, 0.2],
    "model__n_estimators": [100, 200, 300],
    "model__scale_pos_weight": [1, full_weight / 2, full_weight],
}

# -----------------------------------------------------------------------
# GPU NOTE (documented honestly, not silently dropped): a GPU-accelerated
# run was attempted first via device="cuda". nvidia-smi confirmed a
# working GTX 1650 with driver 462.62 (CUDA 11.2), but XGBoost 3.3.0
# requires a newer CUDA runtime than this driver supports, so XGBoost
# silently fell back to CPU -- combined with an n_jobs=1 setting that
# was correct for genuine GPU use but wrong for the CPU fallback that
# actually occurred, this produced single-threaded execution too slow
# to complete, and the run was aborted. Updating the NVIDIA driver was
# out of scope for this project. Proceeding CPU-only, properly
# parallelized with n_jobs=-1 (uses all available CPU cores).
# -----------------------------------------------------------------------

print(f"Grid size: {3*3*3*3} combinations x 5-fold CV = {3*3*3*3*5} total model fits")
print("Running CPU-only with full parallelism (n_jobs=-1). This will take a few minutes.\n")

xgb_pipeline = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", XGBClassifier(
        eval_metric="logloss",
        random_state=42,
        device="cpu",
        tree_method="hist",
    ))
])

grid_search = GridSearchCV(
    xgb_pipeline,
    param_grid=param_grid,
    scoring="average_precision",  # PR-AUC -- our deliberate choice, not default accuracy
    cv=5,
    n_jobs=-1,  # use all available CPU cores
    verbose=1,
)

start_time = time.time()
grid_search.fit(X_train, y_train)
elapsed = time.time() - start_time

print(f"\nCompleted in {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)")
print(f"Best params: {grid_search.best_params_}")
print(f"Best CV PR-AUC: {grid_search.best_score_:.3f}\n")

best_model = grid_search.best_estimator_
val_pred = best_model.predict(X_val)
val_proba = best_model.predict_proba(X_val)[:, 1]

print("--- Tuned XGBoost Validation Performance ---")
print(f"Precision: {precision_score(y_val, val_pred):.3f}")
print(f"Recall: {recall_score(y_val, val_pred):.3f}")
print(f"F1: {f1_score(y_val, val_pred):.3f}")
print(f"ROC-AUC: {roc_auc_score(y_val, val_proba):.3f}")
print(f"PR-AUC: {average_precision_score(y_val, val_proba):.3f}")

print("\n--- Comparison Across All Three Models ---")
print("Baseline (Logistic Regression): Precision 0.638, Recall 0.543, F1 0.587, ROC-AUC 0.834, PR-AUC 0.624")
print("XGBoost (untuned):              Precision 0.517, Recall 0.743, F1 0.610, ROC-AUC 0.822, PR-AUC 0.614")

import joblib
joblib.dump(best_model, "tuned_xgb_model.joblib")
print("\nSaved tuned model to tuned_xgb_model.joblib")