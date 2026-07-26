import pandas as pd
import numpy as np
import joblib

# -----------------------------------------------------------------------
# Load the tuned model and the VALIDATION set (still not test -- we are
# using this phase to choose a threshold, which is a modeling decision,
# so test must stay untouched until the truly final evaluation).
# -----------------------------------------------------------------------
model = joblib.load("tuned_xgb_model.joblib")
val_df = pd.read_parquet("val.parquet")

target_col = "Churn"
id_col = "customerID"

X_val = val_df.drop(columns=[target_col, id_col])
y_val = (val_df[target_col] == "Yes").astype(int)
monthly_charges = val_df["MonthlyCharges"].values

val_proba = model.predict_proba(X_val)[:, 1]

# -----------------------------------------------------------------------
# BUSINESS ASSUMPTIONS -- documented explicitly as assumptions, not
# measured facts. Each one is derived per-customer from real billing
# data (MonthlyCharges), not a flat number applied to everyone.
# -----------------------------------------------------------------------
CLV_MONTHS = 12               # assumed retained-customer value horizon
FLAT_OPERATIONAL_COST = 50    # assumed agent time / CRM / follow-up cost,
                               # flat regardless of customer bill size --
                               # a discount alone understates real
                               # retention campaign cost
DISCOUNT_PCT = 0.10           # assumed retention offer: 10% off
DISCOUNT_MONTHS = 2           # assumed offer duration: 2 months
INTERVENTION_SUCCESS_RATE = 0.30  # assumed fraction of true-positive
                                   # interventions that actually work

clv = monthly_charges * CLV_MONTHS
intervention_cost = FLAT_OPERATIONAL_COST + (monthly_charges * DISCOUNT_PCT * DISCOUNT_MONTHS)

print(f"Assumptions: CLV = MonthlyCharges x {CLV_MONTHS} months, "
      f"Intervention cost = ${FLAT_OPERATIONAL_COST} flat + (MonthlyCharges x {DISCOUNT_PCT} x {DISCOUNT_MONTHS} months), "
      f"Success rate = {INTERVENTION_SUCCESS_RATE}")
print(f"Median CLV in validation set: ${np.median(clv):.2f}")
print(f"Median intervention cost: ${np.median(intervention_cost):.2f}\n")

# -----------------------------------------------------------------------
# Sweep thresholds from 0.05 to 0.95 and compute total expected profit
# at each one, using the cost/benefit logic described above.
# -----------------------------------------------------------------------
thresholds = np.arange(0.01, 0.96, 0.01)
results = []

for t in thresholds:
    predicted_positive = val_proba >= t

    tp_mask = predicted_positive & (y_val.values == 1)
    fp_mask = predicted_positive & (y_val.values == 0)
    fn_mask = (~predicted_positive) & (y_val.values == 1)
    # true negatives contribute $0 -- no action, no cost, not needed in the sum

    tp_profit = np.sum(clv[tp_mask] * INTERVENTION_SUCCESS_RATE - intervention_cost[tp_mask])
    fp_cost = np.sum(intervention_cost[fp_mask])          # wasted spend, no benefit
    fn_cost = np.sum(clv[fn_mask])                         # full value lost, no action taken

    total_expected_value = tp_profit - fp_cost - fn_cost

    results.append({
        "threshold": round(t, 2),
        "expected_value": total_expected_value,
        "n_flagged": predicted_positive.sum(),
        "true_positives": tp_mask.sum(),
        "false_positives": fp_mask.sum(),
        "false_negatives": fn_mask.sum(),
    })

results_df = pd.DataFrame(results)

best_row = results_df.loc[results_df["expected_value"].idxmax()]
default_row = results_df.loc[results_df["threshold"] == 0.50].iloc[0]

print("--- Expected-Value Optimal Threshold ---")
print(f"Threshold: {best_row['threshold']}")
print(f"Expected value: ${best_row['expected_value']:,.2f}")
print(f"Customers flagged: {int(best_row['n_flagged'])}")
print(f"  True positives: {int(best_row['true_positives'])}, False positives: {int(best_row['false_positives'])}, False negatives: {int(best_row['false_negatives'])}")

print("\n--- Default Threshold (0.50) for Comparison ---")
print(f"Expected value: ${default_row['expected_value']:,.2f}")
print(f"Customers flagged: {int(default_row['n_flagged'])}")

improvement = best_row['expected_value'] - default_row['expected_value']
print(f"\nSwitching from default 0.50 to optimal {best_row['threshold']} threshold "
      f"is worth an estimated ${improvement:,.2f} across this validation set.")

results_df.to_csv("threshold_sweep_results.csv", index=False)
print("\nSaved full threshold sweep to threshold_sweep_results.csv")