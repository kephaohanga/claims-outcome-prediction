import pandas as pd

df = pd.read_csv("claims_dataset.csv")
df["service_date"] = pd.to_datetime(df["service_date"])

# Split point: exactly one year into the two-year window. Everything before
# this trains the model; everything from this date onward tests it -- this
# mirrors the real-world use case of predicting future claims from past
# patterns, rather than a random split which would let the model "see the
# future" during training.
split_date = df["service_date"].min() + pd.DateOffset(years=1)

train = df[df["service_date"] < split_date].copy()
test = df[df["service_date"] >= split_date].copy()

print(f"Split date: {split_date.date()}")
print()
print(f"Train set: {len(train)} rows "
      f"({train['service_date'].min().date()} to {train['service_date'].max().date()})")
print(f"Test set:  {len(test)} rows "
      f"({test['service_date'].min().date()} to {test['service_date'].max().date()})")
print()

print("=== Denial rate comparison ===")
print(f"Train denial rate: {train['will_deny'].mean():.2%}")
print(f"Test denial rate:  {test['will_deny'].mean():.2%}")
print()

# Save both sets separately so later scripts (modeling) can just load these
# directly instead of re-doing the split every time.
train.to_csv("train.csv", index=False)
test.to_csv("test.csv", index=False)
print("Saved train.csv and test.csv")