import duckdb

con = duckdb.connect("churn.duckdb")

service_cols = [
    "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies"
]

for col in service_cols:
    result = con.execute(f"SELECT DISTINCT {col} FROM dim_services ORDER BY {col}").fetchall()
    values = [row[0] for row in result]
    print(f"{col}: {values}")

con.close()