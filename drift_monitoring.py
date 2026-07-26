import pandas as pd
import numpy as np

train_df = pd.read_parquet("train.parquet")
test_df = pd.read_parquet("test.parquet")

# -----------------------------------------------------------------------
# PSI (Population Stability Index) -- same formula and logic used in the
# NYC taxi anomaly detection project's drift monitor. Buckets a numeric
# feature into deciles based on the BASELINE (training) distribution,
# then compares what fraction of the COMPARISON (new/test) data falls
# into each bucket. Large differences in bucket proportions indicate
# the underlying distribution has shifted.
#
# Standard interpretation thresholds (industry convention):
#   PSI < 0.1  -- no significant shift
#   0.1 - 0.25 -- moderate shift, worth investigating
#   PSI > 0.25 -- significant shift, likely requires action
# -----------------------------------------------------------------------
def calculate_psi(baseline, comparison, n_buckets=10):
    breakpoints = np.percentile(baseline, np.linspace(0, 100, n_buckets + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf
    breakpoints = np.unique(breakpoints)  # guard against duplicate edges on skewed data

    baseline_counts = np.histogram(baseline, bins=breakpoints)[0]
    comparison_counts = np.histogram(comparison, bins=breakpoints)[0]

    baseline_pct = baseline_counts / len(baseline)
    comparison_pct = comparison_counts / len(comparison)

    # Avoid division by zero / log(0) for empty buckets
    baseline_pct = np.where(baseline_pct == 0, 0.0001, baseline_pct)
    comparison_pct = np.where(comparison_pct == 0, 0.0001, comparison_pct)

    psi_values = (comparison_pct - baseline_pct) * np.log(comparison_pct / baseline_pct)
    return np.sum(psi_values)

numeric_features = ["tenure", "MonthlyCharges", "TotalCharges"]

# -----------------------------------------------------------------------
# TEST 1: baseline vs. genuine (unmodified) test set. Since both came
# from the same stratified split of the same source data, PSI should be
# very low here -- this confirms our PSI code correctly reports "no
# drift" when there genuinely isn't any, before we trust it to detect
# drift that IS real.
# -----------------------------------------------------------------------
print("=== TEST 1: Baseline vs. Real (Unmodified) Test Set ===")
print("(Expect LOW PSI across the board -- same source distribution, no real drift)\n")
for feature in numeric_features:
    psi = calculate_psi(train_df[feature].values, test_df[feature].values)
    print(f"{feature}: PSI = {psi:.4f}")

# -----------------------------------------------------------------------
# TEST 2: baseline vs. a DELIBERATELY, EXPLICITLY shifted synthetic copy
# of the test set. We artificially inflate MonthlyCharges by 40% for
# every customer -- simulating, for example, a company-wide price
# increase. This is a clearly labeled synthetic scenario, not a claim
# about real customer behavior, used specifically to verify the PSI
# monitor actually catches a shift when one genuinely exists.
# -----------------------------------------------------------------------
print("\n=== TEST 2: Baseline vs. SYNTHETICALLY SHIFTED Test Set ===")
print("(Simulated 40% MonthlyCharges increase -- expect HIGH PSI for that feature specifically)\n")

shifted_test_df = test_df.copy()
shifted_test_df["MonthlyCharges"] = shifted_test_df["MonthlyCharges"] * 1.40

for feature in numeric_features:
    psi = calculate_psi(train_df[feature].values, shifted_test_df[feature].values)
    flag = " <-- DRIFT DETECTED" if psi > 0.25 else ""
    print(f"{feature}: PSI = {psi:.4f}{flag}")

print("\nNote: tenure and TotalCharges are expected to show LOW PSI in Test 2 as well --")
print("only MonthlyCharges was deliberately shifted. TotalCharges may show a smaller")
print("secondary shift since it is correlated with MonthlyCharges in the real data.")