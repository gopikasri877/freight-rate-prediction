
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs" / "eda" / "high_rate_audit"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load original training data
path = DATA_DIR / "train-test.csv"

if not path.exists():
    path = DATA_DIR / "train_test.csv"

df = pd.read_csv(path)

df["date"] = pd.to_datetime(df["date"])
df["weight"] = pd.to_numeric(df["weight"], errors="coerce").abs()

df["rate_per_mile"] = (
    df["posted_rate"] / df["distance"]
)

# Identify high-rate records
df["rate_group"] = np.where(
    df["posted_rate"] > 8000,
    "High Rate",
    "Normal Rate"
)

print("=" * 60)
print("HIGH-RATE SHIPMENT INVESTIGATION")
print("=" * 60)

# 1. Compare normal and high-rate records
print("\n1. NORMAL VS HIGH-RATE SUMMARY")
print("-" * 45)

numeric_columns = [
    "posted_rate",
    "distance",
    "weight",
    "market_index",
    "quote_signal",
    "rate_per_mile"
]

summary = df.groupby("rate_group")[numeric_columns].agg(
    ["count", "mean", "median", "min", "max"]
)

print(summary.to_string())

summary.to_csv(OUTPUT_DIR / "rate_group_summary.csv")

# 2. Equipment distribution
print("\n2. EQUIPMENT DISTRIBUTION")
print("-" * 45)

equipment_summary = pd.crosstab(
    df["equipment"],
    df["rate_group"]
)

print(equipment_summary.to_string())

equipment_summary.to_csv(
    OUTPUT_DIR / "equipment_distribution.csv"
)

# 3. Monthly high-rate records
print("\n3. MONTHLY HIGH-RATE RECORDS")
print("-" * 45)

df["month"] = df["date"].dt.to_period("M").astype(str)

monthly = (
    df.groupby(["month", "rate_group"])
    .size()
    .unstack(fill_value=0)
)

print(monthly.to_string())

monthly.to_csv(OUTPUT_DIR / "monthly_high_rates.csv")

# 4. Highest rate records
print("\n4. TOP 20 HIGHEST FREIGHT RATES")
print("-" * 45)

high = df[df["posted_rate"] > 8000].copy()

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
    "posted_rate",
    "rate_per_mile"
]

print(
    high.nlargest(20, "posted_rate")[columns]
    .to_string(index=False)
)

high[columns].to_csv(
    OUTPUT_DIR / "all_high_rate_records.csv",
    index=False
)

print("\nTotal high-rate records:", len(high))

print("\nINVESTIGATION COMPLETED!")
print("Saved results:", OUTPUT_DIR)
