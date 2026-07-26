import duckdb

con = duckdb.connect("churn.duckdb")

# -----------------------------------------------------------------------
# dim_customers -- demographic attributes, one row per customer.
# -----------------------------------------------------------------------
con.execute("""
    CREATE OR REPLACE TABLE dim_customers AS
    SELECT
        customerID,
        gender,
        SeniorCitizen,
        Partner,
        Dependents,
        tenure
    FROM stg_customers
""")

# -----------------------------------------------------------------------
# dim_services -- which services each customer has subscribed to.
# -----------------------------------------------------------------------
con.execute("""
    CREATE OR REPLACE TABLE dim_services AS
    SELECT
        customerID,
        PhoneService,
        MultipleLines,
        InternetService,
        OnlineSecurity,
        OnlineBackup,
        DeviceProtection,
        TechSupport,
        StreamingTV,
        StreamingMovies
    FROM stg_customers
""")

# -----------------------------------------------------------------------
# fact_billing -- the billing/contract facts, including the churn label
# itself, which is what we'll ultimately be predicting.
# -----------------------------------------------------------------------
con.execute("""
    CREATE OR REPLACE TABLE fact_billing AS
    SELECT
        customerID,
        Contract,
        PaperlessBilling,
        PaymentMethod,
        MonthlyCharges,
        TotalCharges,
        Churn
    FROM stg_customers
""")

# -----------------------------------------------------------------------
# Verification: every table should have exactly 7,032 rows, and every
# customerID should be unique within each table (one row per customer
# per table -- this is what makes it a valid dimensional model, not
# just three copies of the same file with different columns).
# -----------------------------------------------------------------------
for table in ["dim_customers", "dim_services", "fact_billing"]:
    row_count = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    unique_customers = con.execute(f"SELECT COUNT(DISTINCT customerID) FROM {table}").fetchone()[0]
    print(f"{table}: {row_count} rows, {unique_customers} unique customerIDs")

con.close()