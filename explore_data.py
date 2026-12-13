import pandas as pd

df = pd.read_csv("claims_dataset.csv")

print("=== Basic shape ===")
print(f"Rows: {len(df)}, Columns: {len(df.columns)}")
print()

print("=== Denial rate ===")
denial_rate = df["will_deny"].mean()
print(f"Overall denial rate: {denial_rate:.2%}")
print()

print("=== Status counts ===")
print(df["status"].value_counts())
print()

print("=== Denial reason distribution (denied claims only) ===")
print(df[df["status"] == "Denied"]["denial_reason_code"].value_counts())
print()

print("=== Date range ===")
print(f"Earliest service date: {df['service_date'].min()}")
print(f"Latest service date:   {df['service_date'].max()}")
print()

print("=== Missing values per column ===")
print(df.isnull().sum()[df.isnull().sum() > 0])
print()

print("=== Payer type breakdown ===")
print(df["payer_type"].value_counts())
print()

print("=== Prior auth breakdown ===")
print(df["prior_auth_obtained"].value_counts())
print()

print("=== Provider rolling denial rate stats ===")
print(df["provider_rolling_denial_rate"].describe())