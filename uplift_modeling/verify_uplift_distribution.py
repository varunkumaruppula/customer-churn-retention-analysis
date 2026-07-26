import pandas as pd
import numpy as np

df = pd.read_csv("uplift_predictions.csv")

print(f"Total test set customers: {len(df)}")
print(f"\nPredicted uplift distribution:")
print(df["predicted_uplift"].describe())

# -----------------------------------------------------------------------
# How many customers are genuinely predicted negative -- not just the
# single extreme minimum, but a real, sizable group below zero?
# -----------------------------------------------------------------------
negative_count = (df["predicted_uplift"] < 0).sum()
negative_pct = negative_count / len(df) * 100
print(f"\nCustomers with NEGATIVE predicted uplift: {negative_count} ({negative_pct:.1f}%)")

positive_count = (df["predicted_uplift"] > 0).sum()
positive_pct = positive_count / len(df) * 100
print(f"Customers with POSITIVE predicted uplift: {positive_count} ({positive_pct:.1f}%)")

# -----------------------------------------------------------------------
# Check the extreme tail specifically -- is the max (0.59) one bizarre
# outlier, or part of a genuine cluster of high-uplift customers?
# Look at the 99th percentile vs the true max to see if it's an isolated
# spike or a real tail.
# -----------------------------------------------------------------------
print(f"\n95th percentile: {df['predicted_uplift'].quantile(0.95):.4f}")
print(f"99th percentile: {df['predicted_uplift'].quantile(0.99):.4f}")
print(f"99.9th percentile: {df['predicted_uplift'].quantile(0.999):.4f}")
print(f"True max: {df['predicted_uplift'].max():.4f}")

# Same check on the negative tail
print(f"\n5th percentile: {df['predicted_uplift'].quantile(0.05):.4f}")
print(f"1st percentile: {df['predicted_uplift'].quantile(0.01):.4f}")
print(f"0.1th percentile: {df['predicted_uplift'].quantile(0.001):.4f}")
print(f"True min: {df['predicted_uplift'].min():.4f}")

# -----------------------------------------------------------------------
# Most important honest check: does the negative-uplift GROUP actually
# show worse real-world outcomes when treated, compared to when NOT
# treated? This directly tests whether "Sleeping Dogs" is a real,
# validated pattern in the actual held-out data, not just a model
# artifact with no basis in what really happened.
# -----------------------------------------------------------------------
negative_group = df[df["predicted_uplift"] < -0.02]  # meaningfully negative, not just barely below zero
print(f"\n--- Customers predicted MEANINGFULLY negative (uplift < -0.02): {len(negative_group)} ---")

if len(negative_group) > 20:  # only check if the group is big enough to be meaningful
    neg_treated_outcome = negative_group[negative_group["actual_treatment"] == 1]["actual_outcome"].mean()
    neg_control_outcome = negative_group[negative_group["actual_treatment"] == 0]["actual_outcome"].mean()
    print(f"Actual conversion rate, TREATED customers in this group: {neg_treated_outcome:.4f}")
    print(f"Actual conversion rate, CONTROL customers in this group: {neg_control_outcome:.4f}")
    print(f"(If Sleeping Dogs is real, treated should be LOWER than control here)")
else:
    print("Group too small (<20 customers) to draw a reliable conclusion from real outcomes.")