
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs" / "eda"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load training data
train_path = DATA_DIR / "train-test.csv"

if not train_path.exists():
    train_path = DATA_DIR / "train_test.csv"

train = pd.read_csv(train_path)

train["date"] = pd.to_datetime(train["date"])

# Columns to inspect
columns = [
    "load_id",
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
    "market_index",
    "quote_signal",
    "posted_rate"
]

# 1. Negative weight records
negative_weights = train[train["weight"] < 0].copy()

print("\n1. NEGATIVE WEIGHT RECORDS")
print("-" * 50)
print("Total:", len(negative_weights))
print(negative_weights[columns].head(20).to_string(index=False))

negative_weights[columns].to_csv(
    OUTPUT_DIR / "negative_weight_records.csv",
    index=False
)

# 2. Extreme freight rates
high_rates = train[train["posted_rate"] > 8000].copy()

print("\n2. HIGH FREIGHT RATE RECORDS")
print("-" * 50)
print("Total:", len(high_rates))

print(
    high_rates[columns]
    .sort_values("posted_rate", ascending=False)
    .head(20)
    .to_string(index=False)
)

high_rates[columns].to_csv(
    OUTPUT_DIR / "high_rate_records.csv",
    index=False
)

# 3. Rate per mile
train["rate_per_mile"] = (
    train["posted_rate"] / train["distance"]
)

print("\n3. RATE PER MILE")
print("-" * 50)
print(train["rate_per_mile"].describe())

# 4. High rates by equipment
print("\n4. HIGH RATES BY EQUIPMENT")
print("-" * 50)

print(
    train.groupby("equipment")
    .agg(
        total_loads=("posted_rate", "size"),
        high_rate_loads=("posted_rate", lambda x: (x > 8000).sum()),
        median_rate=("posted_rate", "median"),
        maximum_rate=("posted_rate", "max")
    )
)

# 5. Monthly trend
print("\n5. MONTHLY TRAINING SUMMARY")
print("-" * 50)

monthly = (
    train.groupby(train["date"].dt.to_period("M"))
    .agg(
        loads=("posted_rate", "size"),
        average_rate=("posted_rate", "mean"),
        median_rate=("posted_rate", "median"),
        average_market_index=("market_index", "mean")
    )
)

print(monthly)

monthly.to_csv(OUTPUT_DIR / "monthly_summary.csv")

# 6. Weight summary
print("\n6. VALID WEIGHT SUMMARY")
print("-" * 50)

valid_weights = train.loc[train["weight"] > 0]

print(
    valid_weights.groupby("equipment")["weight"]
    .describe()
)

print("\nQUALITY INVESTIGATION COMPLETED!")
print("Saved reports to:", OUTPUT_DIR)
