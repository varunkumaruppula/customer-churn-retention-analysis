import duckdb
import pandas as pd

# -----------------------------------------------------------------------
# Load the raw CSV, then immediately apply the one cleaning decision
# we've already verified and justified: drop the 11 tenure=0 rows,
# since they have no billing history and no behavioral signal for a
# churn model to learn from. Documented here, not silently done.
# -----------------------------------------------------------------------
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

before_count = len(df)
df = df[df["tenure"] > 0].copy()
after_count = len(df)

print(f"Dropped {before_count - after_count} rows with tenure=0 "
      f"(customers with no billing history, no churn signal).")
print(f"Remaining rows: {after_count}")

# Now that the problematic rows are gone, TotalCharges is safe to
# convert to numeric -- every remaining value is a genuine number.
df["TotalCharges"] = df["TotalCharges"].astype(float)

# -----------------------------------------------------------------------
# Connect to a local DuckDB database file (creates it if it doesn't exist)
# -----------------------------------------------------------------------
con = duckdb.connect("churn.duckdb")

# Load the cleaned dataframe into a staging table -- this is the raw,
# cleaned source everything else will be built from.
con.execute("CREATE OR REPLACE TABLE stg_customers AS SELECT * FROM df")

result = con.execute("SELECT COUNT(*) FROM stg_customers").fetchone()
print(f"Loaded into DuckDB staging table: {result[0]} rows")

con.close()