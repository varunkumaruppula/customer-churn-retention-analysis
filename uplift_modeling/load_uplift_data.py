import pandas as pd

df = pd.read_csv("Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv")

# -----------------------------------------------------------------------
# Scope this analysis to a clean two-arm comparison: Women's Email
# (treatment) vs. No Email (control). Setting aside Men's Email entirely
# for this phase -- a documented scoping decision, not an oversight.
# -----------------------------------------------------------------------
df_two_arm = df[df["segment"].isin(["Womens E-Mail", "No E-Mail"])].copy()

# Binary treatment flag: 1 = received the Women's Email campaign, 0 = control
df_two_arm["treatment"] = (df_two_arm["segment"] == "Womens E-Mail").astype(int)

print(f"Two-arm dataset shape: {df_two_arm.shape}")
print(f"Treatment group sizes:\n{df_two_arm['treatment'].value_counts()}")

# -----------------------------------------------------------------------
# Sanity check on randomization: conversion rate should differ between
# treatment and control (that's the actual effect we're studying), but
# let's look at it plainly before any modeling -- the simplest possible
# "does this experiment show anything at all" check.
# -----------------------------------------------------------------------
conversion_by_group = df_two_arm.groupby("treatment")["conversion"].mean()
print(f"\nConversion rate by group:\n{conversion_by_group}")

visit_by_group = df_two_arm.groupby("treatment")["visit"].mean()
print(f"\nVisit rate by group:\n{visit_by_group}")

df_two_arm.to_csv("two_arm_data.csv", index=False)
print("\nSaved two_arm_data.csv")