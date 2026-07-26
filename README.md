# Customer Churn Prediction & Retention Intervention Analysis

An end-to-end data science project covering data engineering, machine learning,
business-impact optimization, causal inference, model explainability, drift
monitoring, and production deployment — built on the real IBM Telco Customer
Churn dataset and the real Hillstrom MineThatData email marketing dataset.

Full project write-up, including every design decision, bug found and fixed,
and honestly-stated limitation, is in
[`CHURN_PROJECT_FULL_DOCUMENTATION.md`](CHURN_PROJECT_FULL_DOCUMENTATION.md).

## What This Project Covers

- **Data engineering:** star schema data model built in DuckDB, with a real,
  investigated data quality issue and a documented resolution decision
- **Machine learning:** logistic regression baseline vs. XGBoost, tuned via
  GridSearchCV (405 model fits), compared honestly across multiple metrics
- **Business impact:** an expected-value framework converting model output
  into a profit-optimized decision threshold, using real per-customer economics
- **Explainability:** SHAP global and local feature importance
- **Causal inference:** X-learner uplift modeling on a real randomized
  controlled trial dataset (64,000 customers), including a documented
  hypothesis that was tested, found unsupported, and honestly revised
- **Monitoring:** Population Stability Index (PSI) drift detection, verified
  against both a null case and a synthetic injected shift
- **Deployment:** a FastAPI service returning real-time risk scores, SHAP
  explanations, and recommended retention actions

## Reproducing This Project

This repository does not include the raw data files, model artifacts, or
derived data splits (see `.gitignore`) — they are either large, potentially
subject to redistribution restrictions, or fully rebuildable from the scripts
here. To reproduce:

1. **Download the Telco Customer Churn dataset** from Kaggle (search "Telco
   Customer Churn," commonly published under the filename
   `WA_Fn-UseC_-Telco-Customer-Churn.csv`) and place it in the project root.

2. **Download the Hillstrom MineThatData email marketing dataset** from
   Kaggle (search "Hillstrom MineThatData") and place it in the
   `uplift_modeling/` folder.

3. **Set up the environment:**
   ```
   python -m venv churn_env
   .\churn_env\Scripts\Activate.ps1
   pip install duckdb pandas jupyter pyarrow scikit-learn xgboost shap
   pip install fastapi uvicorn causalml
   ```

4. **Run the scripts in order:**
   ```
   python build_star_schema.py
   python build_dimensions.py
   python check_service_values.py
   python build_feature_table.py
   python train_test_split.py
   python baseline_model.py
   python xgboost_model.py
   python gridsearch_tuning.py
   python expected_value_threshold.py
   python shap_explainability.py
   python drift_monitoring.py
   python save_api_artifact.py
   ```

5. **Run the uplift modeling analysis** (from the `uplift_modeling/` folder):
   ```
   python load_uplift_data.py
   python xlearner_uplift.py
   python verify_uplift_distribution.py
   python xlearner_visit.py
   ```

6. **Run the API:**
   ```
   uvicorn api:app --reload
   ```
   Then visit `http://127.0.0.1:8000/docs`.

## Key, Honestly-Reported Results

- XGBoost improved PR-AUC from 0.624 (logistic regression baseline) to 0.642,
  after correctly identifying that naive class-imbalance correction reduced
  model quality on this dataset
- The profit-optimized decision threshold, verified against a search-boundary
  artifact before being trusted, produced a materially different (and more
  profitable) targeting strategy than the default 0.50 cutoff
- Uplift modeling validation was tested against two different outcome
  variables; the initial hypothesis about outcome rarity was found
  unsupported, and the explanation was revised based on the evidence

## Known Limitations

See the full documentation for a complete list. Most notably: business-impact
assumptions (customer lifetime value, intervention cost, treatment success
rate) are documented assumptions, not measured business data.