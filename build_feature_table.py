import duckdb

con = duckdb.connect("churn.duckdb")

# -----------------------------------------------------------------------
# Join the three star schema tables back into a single, flat, model-ready
# feature table. This is a deliberately separate step from the star
# schema itself -- dim_customers/dim_services/fact_billing remain the
# normalized source of truth; this table is a derived, purpose-built
# view for this specific downstream use (training a churn model).
#
# Encoding decisions applied here, and why:
#   - The six internet add-on columns (OnlineSecurity, OnlineBackup,
#     DeviceProtection, TechSupport, StreamingTV, StreamingMovies) are
#     collapsed from three categories to two: "No internet service" is
#     folded into "No", since it's structurally redundant with
#     InternetService = 'No' -- the customer doesn't have the add-on
#     either way. Keeping it as a separate value would let the same
#     underlying fact (no internet) get counted once per column instead
#     of once, distorting both the model and, later, SHAP explanations.
#   - MultipleLines gets the identical treatment: "No phone service" is
#     folded into "No", since it's redundant with PhoneService = 'No'.
#   - InternetService and PhoneService themselves are left untouched --
#     they're the source of the "do they have this at all" signal that
#     the other columns were redundant with, so they carry real,
#     independent information and stay as their own fields.
# -----------------------------------------------------------------------
con.execute("""
    CREATE OR REPLACE TABLE feature_table AS
    SELECT
        c.customerID,
        c.gender,
        c.SeniorCitizen,
        c.Partner,
        c.Dependents,
        c.tenure,

        s.PhoneService,
        CASE WHEN s.MultipleLines = 'No phone service' THEN 'No'
             ELSE s.MultipleLines END AS MultipleLines,

        s.InternetService,

        CASE WHEN s.OnlineSecurity = 'No internet service' THEN 'No'
             ELSE s.OnlineSecurity END AS OnlineSecurity,
        CASE WHEN s.OnlineBackup = 'No internet service' THEN 'No'
             ELSE s.OnlineBackup END AS OnlineBackup,
        CASE WHEN s.DeviceProtection = 'No internet service' THEN 'No'
             ELSE s.DeviceProtection END AS DeviceProtection,
        CASE WHEN s.TechSupport = 'No internet service' THEN 'No'
             ELSE s.TechSupport END AS TechSupport,
        CASE WHEN s.StreamingTV = 'No internet service' THEN 'No'
             ELSE s.StreamingTV END AS StreamingTV,
        CASE WHEN s.StreamingMovies = 'No internet service' THEN 'No'
             ELSE s.StreamingMovies END AS StreamingMovies,

        b.Contract,
        b.PaperlessBilling,
        b.PaymentMethod,
        b.MonthlyCharges,
        b.TotalCharges,
        b.Churn

    FROM dim_customers c
    JOIN dim_services s ON c.customerID = s.customerID
    JOIN fact_billing b ON c.customerID = b.customerID
""")

# -----------------------------------------------------------------------
# Verification: row count should still be exactly 7,032 (an inner join
# on a shared key across tables we built from the same source should
# never lose or duplicate rows -- if it does, something is wrong).
# Also confirm the encoding actually worked: OnlineSecurity should now
# only ever be 'Yes' or 'No', never 'No internet service'.
# -----------------------------------------------------------------------
row_count = con.execute("SELECT COUNT(*) FROM feature_table").fetchone()[0]
print(f"feature_table row count: {row_count}")

distinct_check = con.execute("SELECT DISTINCT OnlineSecurity FROM feature_table ORDER BY OnlineSecurity").fetchall()
print(f"OnlineSecurity distinct values after encoding: {[r[0] for r in distinct_check]}")

distinct_check2 = con.execute("SELECT DISTINCT MultipleLines FROM feature_table ORDER BY MultipleLines").fetchall()
print(f"MultipleLines distinct values after encoding: {[r[0] for r in distinct_check2]}")

con.close()