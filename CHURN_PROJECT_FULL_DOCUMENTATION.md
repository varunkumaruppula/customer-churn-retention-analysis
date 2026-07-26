Output

# Customer Churn Prediction & Retention Intervention Analysis
## Complete Project Documentation

---

## Project Overview

**Objective:** Build a complete, production-style data science system — not just a model, but the full pipeline surrounding it: data engineering, modeling, business-impact framing, explainability, causal inference, monitoring, and deployment. The goal was to close specific, identified skill gaps for a 3-4 year Data Scientist role, using a real dataset and real, verified engineering practices throughout.

**Core dataset:** IBM Telco Customer Churn (Kaggle), 7,043 customers, 21 raw columns.

**Secondary dataset:** Hillstrom MineThatData email marketing dataset (Kaggle), 64,000 customers, used specifically for the causal inference / uplift modeling phase, since the Telco dataset has no real treatment/control structure.

**Environment:** Local Windows machine (Acer Nitro 5, Intel i5-11400H, GTX 1650 4GB), Python virtual environment (`churn_env`), VS Code + PowerShell.

**Guiding principle throughout:** every claim had to be verified with real evidence before being trusted — no assumed results, no fabricated findings, and every dead end documented honestly rather than hidden.

---

## Phase 1: Data Engineering Layer

### Environment Setup
- Created a dedicated project folder (`churn_project`) and a dedicated Python virtual environment (`churn_env`), isolated from other projects.
- Installed `duckdb`, `pandas`, `jupyter` first — deliberately minimal, adding packages phase-by-phase rather than installing everything upfront.

### Dataset Acquisition
- Sourced the real, public IBM Telco Customer Churn dataset from Kaggle rather than a pre-cleaned or synthetic file.
- Verified the raw file directly: 7,043 rows, 21 columns, confirmed via `pandas.read_csv().shape` and `.columns.tolist()` before writing any downstream code.

### Data Quality Investigation — a real, found issue
- Checked column data types directly rather than assuming. Found `TotalCharges` was stored as a **string**, not numeric.
- Quantified the problem precisely: **11 rows** (0.16% of the dataset) had non-numeric `TotalCharges` values.
- Investigated those 11 rows directly rather than guessing at the cause. Found all 11 had `tenure = 0` and `Churn = No` — brand-new customers who hadn't completed a billing cycle yet, so `TotalCharges` was structurally never populated.
- **Decision made and documented:** dropped these 11 rows (Option B, chosen over imputing `TotalCharges = 0`), reasoning that a customer with zero tenure has no behavioral signal for a churn model to learn from. This left **7,032 clean rows**.

### Star Schema Design
- Deliberately normalized the flat CSV into a proper dimensional model rather than working directly off a single file — a real data modeling decision, not just loading a CSV.
- Built three tables in DuckDB:
  - `dim_customers` — demographics (gender, SeniorCitizen, Partner, Dependents, tenure)
  - `dim_services` — which services each customer subscribes to (phone, internet, streaming, security add-ons)
  - `fact_billing` — contract, billing, payment method, and the `Churn` label itself
- **Verification performed:** confirmed all three tables had exactly 7,032 rows AND exactly 7,032 unique `customerID`s each — proving no duplication occurred during the split.

### Feature Encoding Decision — reasoned, not arbitrary
- Investigated the real distinct values across all 9 service-related columns before deciding how to encode them (rather than assuming a standard approach).
- Found a structural redundancy: six columns (`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`) each had a third value, `"No internet service"`, which is entirely redundant with `InternetService = "No"`.
- **Decision:** collapsed `"No internet service"` into `"No"` across all six columns (and did the same for `MultipleLines`' redundant `"No phone service"` value), while keeping `InternetService` and `PhoneService` themselves as the source of that information.
- **Reasoning documented explicitly:** left uncollapsed, this redundancy would later distort SHAP explanations by spreading the same underlying signal ("no internet") across six separate features instead of one clean one.
- Built `feature_table` via a SQL join across the three star schema tables, applying this encoding. **Verified** the join preserved exactly 7,032 rows (no loss/duplication from the join) and confirmed the encoded columns now showed only two values each, not three.
- **This decision was later validated empirically in Phase 4** — the SHAP global importance ranking showed clean, non-redundant feature contributions, confirming the encoding choice worked as intended.

---

## Phase 2: Modeling

### Validation Strategy Decision
- The original project plan called for time-aware (rolling-origin) validation to prevent temporal leakage.
- **Investigated whether this applied to this specific dataset** rather than applying it reflexively: confirmed the Telco dataset is a single static snapshot (one row per customer, no timestamps, no rolling-window-derived features).
- **Decision:** used a standard stratified random train/validation/test split (60/20/20, stratified on `Churn`) instead, with the reasoning formally documented (see Leakage Audit section below) rather than skipped without explanation.
- Verified stratification worked: all three splits showed an identical 26.6% churn rate.
- Saved each split to Parquet for consistent reuse across every subsequent modeling step.

### Baseline Model — Logistic Regression
- Built a baseline specifically so later models' performance could be judged against something, not reported in isolation.
- **Bug found and fixed:** initial run threw a `ConvergenceWarning` — the model hadn't mathematically converged. Diagnosed the cause (unscaled numeric features: `tenure`, `MonthlyCharges`, `TotalCharges` on wildly different scales, causing the gradient-based solver to struggle) and fixed it by adding `StandardScaler` to the preprocessing pipeline.
- **Verified the fix mattered appropriately:** confirmed the warning disappeared, and that the resulting metrics shifted only trivially (ROC-AUC 0.835→0.834), indicating the original result was already close to correct — the scaling fixed correctness of the optimization process, not a large hidden error.
- **Final baseline metrics:** Precision 0.638, Recall 0.543, F1 0.587, ROC-AUC 0.834, PR-AUC 0.624.

### XGBoost — First Pass (Untuned)
- Built using `scale_pos_weight` to address the 26.6% class imbalance directly in the model.
- **Result was not a clean win** — F1 improved slightly (0.610 vs. 0.587) but ROC-AUC and PR-AUC both **declined slightly** (0.822 and 0.614 vs. baseline's 0.834 and 0.624).
- **Diagnosed why, rather than just reporting the number:** `scale_pos_weight` doesn't improve underlying discriminative power — it shifts the precision/recall tradeoff by penalizing missed positives more heavily, which is exactly what happened (recall jumped from 0.543→0.743, precision dropped from 0.638→0.517).
- **This was documented as a real, honest finding**, motivating the need for proper tuning rather than accepting the first run.

### Hyperparameter Tuning — GridSearchCV

**GPU attempt and failure (a real, documented dead end):**
- Attempted GPU-accelerated tuning using the laptop's GTX 1650.
- `nvidia-smi` confirmed a working GPU with driver 462.62 (CUDA 11.2), but XGBoost 3.3.0 requires a newer CUDA runtime than this driver supports.
- The GPU silently fell back to CPU, but the code was configured with `n_jobs=1` (correct only for genuine GPU use), producing single-threaded execution too slow to complete — the run was aborted via Ctrl+C.
- **This was documented honestly as a real aborted experiment**, not hidden or retried without explanation.

**Corrected CPU-only run:**
- Rewrote the tuning script for CPU-only execution with full parallelism (`n_jobs=-1`).
- Grid: `max_depth` [3,4,6] × `learning_rate` [0.01,0.1,0.2] × `n_estimators` [100,200,300] × `scale_pos_weight` [1, half, full] = 81 combinations × 5-fold cross-validation = 405 model fits.
- Scored specifically on **PR-AUC** (`average_precision`), not accuracy or even ROC-AUC — a deliberate choice given the class imbalance established earlier.
- **Completed in 16.8 seconds.**

**Result — a genuinely interesting, non-obvious finding:**
- GridSearchCV selected `scale_pos_weight = 1` (i.e., **no** imbalance correction) as optimal for PR-AUC — the systematic search found something the manual first-pass attempt got wrong.
- **Final tuned metrics:** Precision 0.641, Recall 0.487, F1 0.553, ROC-AUC 0.834 (tied baseline), **PR-AUC 0.642** (genuine improvement over both baseline's 0.624 and untuned XGBoost's 0.614).
- **Honest conclusion:** tuned XGBoost modestly but genuinely outperforms the baseline on the most appropriate metric for this imbalanced problem — not a dramatic win, a real, defensible, moderate one.

---

## Phase 3: Business Layer — Expected Value Framework

### Framework Design
- Built a cost/benefit framework to convert model output into an actual business decision, rather than optimizing a statistical metric alone.
- **Assumptions, explicitly documented as assumptions:**
  - Customer Lifetime Value (CLV) = `MonthlyCharges × 12 months`
  - Intervention cost = a flat $50 operational cost (agent time, CRM overhead) + `MonthlyCharges × 10% × 2 months` discount
  - Intervention success rate = 30% (customers who receive an offer and are genuinely retained by it)
- Calculated expected value across a full sweep of possible classification thresholds (not just the default 0.5), using a true-positive/false-positive/false-negative cost-weighted formula.

### A Real Methodology Bug, Caught and Fixed
- First threshold sweep (range 0.05–0.95) found an "optimal" threshold of exactly **0.05** — the lowest value tested.
- **Recognized this as a red flag rather than accepting it**: a result sitting exactly at a search boundary might just be an artifact of not searching far enough, not a genuine optimum.
- **Extended the sweep down to 0.01** and inspected the actual shape of the expected-value curve near the bottom, rather than trusting the single "best" row.
- **Confirmed 0.05 was a genuine local maximum**: expected value rose from 0.01→0.05, then declined from 0.05 onward — a true peak visible on both sides, not a boundary artifact.

### Business Assumption Revision
- An earlier version of the cost assumptions (a pure percentage-based discount with no flat cost) produced an extreme, implausible result (threshold 0.05, flagging 72% of customers, described honestly as likely miscalibrated).
- **Revised the intervention cost** to include a realistic flat operational cost component, reasoning that a real retention campaign includes agent/system time that doesn't scale down to zero for low-bill customers.
- Result after revision: optimal threshold remained 0.05, but now confirmed as a genuine, verified peak — and the underlying economics (CLV ≈ 13x intervention cost) were judged plausible for real telecom retention economics rather than an assumption artifact.

### Final Result
- **Optimal threshold ≈ 0.05**, flagging 1,014 of 1,406 validation customers (72%).
- **Business reasoning:** since missing a real churner (losing full CLV) costs far more than a wasted intervention (losing only the smaller intervention cost), the economically optimal strategy is aggressive, wide-net intervention — a real, quantified, defensible business conclusion, not a default assumption.

---

## Phase 4: Explainability — SHAP

### Technical Setup
- Extracted the fitted preprocessor and fitted XGBoost model separately from the scikit-learn Pipeline, since SHAP's `TreeExplainer` needs to operate directly on the model and pre-encoded numeric data.
- **Verified the extraction was correct** before trusting any SHAP output: confirmed the encoded feature matrix's column count exactly matched the retrieved feature name list (38 = 38) via an explicit assertion.

### Global Explainability
- Computed SHAP values across the full validation set.
- **Top global driver: `Contract_Month-to-month`**, by a wide margin, followed by `tenure`, `InternetService_Fiber optic`, and `MonthlyCharges`.
- **Confirmed the Phase 1 encoding decision paid off**: none of the six service add-on columns individually dominated the top rankings — the redundancy-collapse meant the "no internet" signal appeared once, cleanly, rather than being artificially split across six correlated features.

### Local Explainability
- Built individual, customer-level SHAP explanations, deliberately tied to real customers **flagged by the Phase 3 threshold (0.05)** rather than generic examples — connecting the phases into one coherent system.
- Reviewed three real customers: two true positives (correctly flagged, both genuinely churned) and one honest false positive (flagged, but the customer actually stayed) — including a nuanced case where `InternetService_Fiber optic` pushed risk *down* for that specific customer, unlike the other two, illustrating a genuine per-customer mixed-signal story.

---

## Phase 5: Causal Inference — Uplift Modeling

### A Real Constraint, Handled Honestly
- The original plan called for uplift modeling (Persuadables/Sure Things/Lost Causes/Sleeping Dogs) on the Telco churn data.
- **Identified a structural problem:** the Telco dataset has no treatment/control column — no record of which customers received any retention intervention. Uplift modeling fundamentally requires this.
- **Explicitly refused to fabricate a synthetic treatment column and present it as a real finding** — this was named directly as something that would not be done, consistent with the project's honesty standard throughout.
- **Decision:** switched to the Hillstrom MineThatData email marketing dataset — a real, public, genuinely randomized controlled trial (64,000 customers, three real treatment arms: Women's Email, Men's Email, No Email).

### Setup and Verification
- Verified the real dataset structure directly (64,000 rows, 12 columns, three genuine, roughly-balanced treatment groups).
- Scoped the analysis to a clean two-arm comparison (Women's Email vs. No Email), setting aside the Men's Email arm as a documented scoping decision.
- **Confirmed a real average treatment effect before modeling anything sophisticated:** conversion rate 54% higher, visit rate 43% higher in the treatment group — genuine evidence the campaign worked on average, the necessary foundation before looking for heterogeneous effects.

### X-Learner Uplift Model
- Installed and verified `causalml` (including confirming the specific `BaseXRegressor` class was accessible, not just that the package imported).
- Built an X-learner using XGBoost as the base learner, deliberately excluding post-treatment columns (`visit`, `spend`) from the feature set to prevent outcome leakage.
- Generated individual-level predicted uplift for every test-set customer.

### First Validation Attempt — Conversion Outcome
- Checked whether negative-uplift predictions ("Sleeping Dogs") were a real, sizable pattern or just noise: confirmed 39% of customers were predicted negative, a genuine, non-trivial group, not isolated outliers.
- **The critical validation check failed**: for the 598 customers most strongly predicted negative, actual treated customers converted at a *higher* rate (1.03%) than actual control customers (0.65%) — the opposite of what "Sleeping Dogs" predicted.

### Hypothesis Testing — Retrying with a Different Outcome
- Rather than accept or hide this, formed a specific, testable hypothesis: the failure might be due to the extreme rarity of the `conversion` outcome (0.73%), giving the model too little signal.
- **Tested this directly** by rerunning the entire analysis using `visit` as the outcome instead (12.9% base rate, ~18x more common).
- **Hit and fixed a real technical bug along the way:** the retry hung and required a Ctrl+C interrupt. Diagnosed the cause (the same class of unscaled-feature convergence problem from Phase 2's baseline model, this time inside causalml's internal propensity-score model) and fixed it with `StandardScaler` — directly reapplying a lesson learned earlier in the same project.
- **Result: the same validation failure occurred again**, this time with more statistical weight (1,432 customers in the negative-predicted group, vs. 598 before) — treated customers in that group again showed *higher*, not lower, actual visit rates than control.

### Final, Revised Conclusion
- **Ruled out outcome rarity as the explanation**, since the larger, more common outcome produced the identical failure pattern.
- **Revised explanation:** individual-level uplift estimates likely carry substantial estimation noise relative to the genuinely small true effect sizes in this dataset; a "negative-predicted" customer most likely reflects estimation uncertainty near zero, not a real adverse response.
- **Documented as a legitimate, known limitation of meta-learner uplift methods** on datasets with modest treatment effects — a real, two-experiment finding, with a hypothesis formed, tested, and revised based on genuine evidence rather than assumed.

---

## Leakage Audit (Formal Documentation)

- Created a standalone `LEAKAGE_AUDIT.md` document formally justifying the validation strategy decision made in Phase 2.
- Explains, in writing, why time-aware/rolling-origin validation was considered and explicitly judged not applicable to this dataset's structure (no timestamps, no rolling-window features), versus when it would be required.
- Includes a note extending the same reasoning to the Hillstrom dataset used in Phase 5.

---

## Drift Monitoring

### Method
- Implemented Population Stability Index (PSI) manually (not via an external library), reusing the same formula and logic from an earlier, separate anomaly detection project — a deliberate choice given real environment/installation friction encountered elsewhere in this project, and because writing the calculation directly demonstrates the underlying statistical method rather than delegating it to a library.

### Verification — Two-Sided Test
- **Test 1 (null case):** compared the training set against the genuine, unmodified test set. Confirmed low PSI across all three numeric features (0.006–0.020), proving the monitor doesn't produce false alarms on data that hasn't actually drifted.
- **Test 2 (known injected drift):** created a synthetic copy of the test set with `MonthlyCharges` deliberately inflated by 40% (simulating, e.g., a price increase), leaving other features untouched.
- **Result:** `MonthlyCharges` PSI jumped to 2.35 (dramatically above the 0.25 "significant shift" threshold), while `tenure` and `TotalCharges` remained exactly at their Test 1 values — confirming the monitor correctly detected the specific, known, injected shift and correctly ignored unaffected features.

---

## Production Deployment

### Artifact Bundling
- Bundled the fitted preprocessor, fitted model, SHAP explainer, feature names, and the verified Phase 3 business threshold (0.05) into a single joblib artifact — ensuring the API can never load a model with mismatched supporting pieces.

### FastAPI Service
- Built a `/predict_retention` endpoint that loads the bundled artifact once at startup (not per-request).
- For each incoming customer, returns:
  - `risk_score` — the model's predicted churn probability
  - `high_risk_flag` — whether the score exceeds the verified 0.05 threshold
  - `top_3_drivers` — real-time SHAP explanation for that specific customer
  - `recommended_action` — a simple, transparent, rule-based mapping from the primary SHAP driver to a suggested intervention
- **Design decision made explicit:** the recommended-action logic is a transparent rule, not a separately trained model, because the project doesn't have historical intervention-outcome data to train such a model honestly — named directly as a limitation rather than overstated.

### End-to-End Verification
- Tested the live API with a real, high-risk-shaped customer profile (month-to-month, low tenure, fiber optic, no tech support).
- **Confirmed consistency between the live API and the offline Phase 4 analysis**: the returned risk score (0.6917) and top 3 SHAP drivers matched, in the same order and similar magnitude, what the offline validation-set analysis had already identified as the dominant churn factors — proof the deployed service behaves identically to the analysis it was built from, not something subtly different.

---

## Summary: Real Bugs and Methodology Issues Found and Fixed

1. Empty script files (twice) — caught via line-count verification before assuming code errors.
2. `TotalCharges` stored as string with 11 non-numeric rows — investigated to root cause (tenure=0 customers), not just patched blindly.
3. Logistic regression convergence warning — diagnosed as unscaled features, fixed with `StandardScaler`, fix-impact verified.
4. Redundant three-category encoding in service columns — identified before modeling, fixed, and later empirically validated via clean SHAP output.
5. Untuned XGBoost's misleading F1 improvement — recognized that ROC-AUC/PR-AUC told a different, more honest story.
6. GPU/CUDA driver mismatch — diagnosed precisely (old driver, new XGBoost, silent fallback + wrong parallelism setting), documented as a real aborted experiment.
7. Threshold-sweep boundary artifact — caught by recognizing a result sitting exactly at a search boundary, verified by extending the search range.
8. Extreme/implausible business assumption result — recognized as likely miscalibration, revised with more realistic cost assumptions, re-verified.
9. Uplift model validation failure — not hidden or reported as an unexplained anomaly, but investigated with a real, second experiment that tested and ultimately ruled out the original hypothesis.
10. Second uplift run hanging — diagnosed as the same unscaled-feature/solver issue from Phase 2, recognized by pattern-matching to an earlier lesson in the same project, fixed identically.

---

## Skills This Project Demonstrates, With Real Evidence

- **Data engineering:** star schema design, SQL-based feature pipelines, verified joins
- **Machine learning:** XGBoost, systematic hyperparameter tuning (GridSearchCV), class imbalance handling, baseline comparison discipline
- **Statistics:** stratified sampling, PR-AUC vs. ROC-AUC reasoning, threshold optimization
- **Business framing:** expected-value/ROI modeling, explicit assumption documentation
- **Explainability:** SHAP (global and local), pipeline-aware implementation
- **Causal inference:** real RCT data, X-learner meta-learning, hypothesis-driven investigation and revision
- **MLOps fundamentals:** artifact bundling, drift monitoring (PSI), production API deployment
- **Engineering judgment:** recognizing boundary artifacts, refusing to fabricate data, documenting real dead ends honestly

---

## Known, Honestly-Stated Limitations

- CLV, intervention cost, and success-rate figures are documented assumptions, not measured business data.
- The `recommended_action` logic in the API is rule-based, not learned from real intervention-outcome data (which doesn't exist for this project).
- Uplift/heterogeneous treatment effect estimates did not validate cleanly against held-out ground truth at the individual level — a genuine, documented limitation of the technique at this dataset's effect size and sample size, not a claimed success.
- Drift monitoring was verified only via synthetic injection, since no genuine time-series of incoming production data exists for this static dataset.
- GPU acceleration was attempted but not achieved due to a driver/library version mismatch; all model training in this project ran on CPU.