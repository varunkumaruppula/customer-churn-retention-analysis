import duckdb
import pandas as pd
from sklearn.model_selection import train_test_split

con = duckdb.connect("churn.duckdb")
df = con.execute("SELECT * FROM feature_table").df()
con.close()

print(f"Total rows loaded: {len(df)}")
print(f"Churn distribution:\n{df['Churn'].value_counts()}")
print(f"Churn rate: {df['Churn'].value_counts(normalize=True)['Yes']:.3f}")

# -----------------------------------------------------------------------
# NOTE ON VALIDATION STRATEGY -- this dataset is a single snapshot (one
# row per customer, no per-row timestamp), not a time-series log. The
# time-aware / rolling-origin validation approach used for datasets
# where features are derived from historical time windows does not
# apply here, because there is no temporal ordering to leak across.
# A stratified random split is the correct, honest choice for this
# specific dataset shape -- not a shortcut, a deliberate fit to what
# the data actually is.
#
# We stratify on Churn specifically because it's a meaningfully
# imbalanced target (confirmed below) -- a plain random split risks
# producing train/val/test sets with different churn rates purely by
# chance, which would make model evaluation less reliable.
# -----------------------------------------------------------------------

# First split: 60% train, 40% temp (which becomes val + test)
train_df, temp_df = train_test_split(
    df, test_size=0.40, stratify=df["Churn"], random_state=42
)

# Second split: split the 40% temp into two even 20% halves (val, test)
val_df, test_df = train_test_split(
    temp_df, test_size=0.50, stratify=temp_df["Churn"], random_state=42
)

print(f"\nTrain: {len(train_df)} rows, churn rate: {train_df['Churn'].value_counts(normalize=True)['Yes']:.3f}")
print(f"Validation: {len(val_df)} rows, churn rate: {val_df['Churn'].value_counts(normalize=True)['Yes']:.3f}")
print(f"Test: {len(test_df)} rows, churn rate: {test_df['Churn'].value_counts(normalize=True)['Yes']:.3f}")

# Save each split to its own file so every later step (baseline model,
# XGBoost, tuning, SHAP) reads from the exact same fixed split --
# critical for fair, apples-to-apples comparison between models.
train_df.to_parquet("train.parquet")
val_df.to_parquet("val.parquet")
test_df.to_parquet("test.parquet")
print("\nSaved train.parquet, val.parquet, test.parquet")