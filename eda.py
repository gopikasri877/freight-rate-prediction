
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs" / "eda"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def find_file(*names):
    for name in names:
        path = DATA_DIR / name
        if path.exists():
            return path

    raise FileNotFoundError(
        f"Could not find any of these files in {DATA_DIR}: {names}"
    )


def main():
    print("=" * 60)
    print("FREIGHT RATE - EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    # Load datasets
    train_path = find_file("train_test.csv", "train-test.csv")
    validation_path = find_file("validation.csv")

    train = pd.read_csv(train_path)
    validation = pd.read_csv(validation_path)

    print("\n1. DATASET SIZE")
    print("-" * 40)
    print("Training shape:", train.shape)
    print("Validation shape:", validation.shape)

    # Column information
    print("\n2. COLUMN INFORMATION")
    print("-" * 40)
    print(train.dtypes)

    # Missing values
    print("\n3. MISSING VALUES")
    print("-" * 40)
    print(train.isnull().sum())

    print("\nValidation missing values:")
    print(validation.isnull().sum())

    # Duplicate records
    print("\n4. DUPLICATE LOAD IDS")
    print("-" * 40)
    print("Training duplicates:", train["load_id"].duplicated().sum())
    print("Validation duplicates:", validation["load_id"].duplicated().sum())

    # Data quality
    print("\n5. DATA QUALITY")
    print("-" * 40)
    print("Negative weights:", (train["weight"] < 0).sum())
    print("Zero weights:", (train["weight"] == 0).sum())
    print("Negative distances:", (train["distance"] < 0).sum())
    print("Zero distances:", (train["distance"] == 0).sum())

    # Target analysis
    print("\n6. TARGET VARIABLE: POSTED_RATE")
    print("-" * 40)
    print(train["posted_rate"].describe(
        percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
    ))

    print(
        "Rates above 8000:",
        (train["posted_rate"] > 8000).sum()
    )

    # Equipment distribution
    print("\n7. EQUIPMENT DISTRIBUTION")
    print("-" * 40)
    print(train["equipment"].value_counts(dropna=False))

    # Date analysis
    train["date"] = pd.to_datetime(train["date"], errors="coerce")
    validation["date"] = pd.to_datetime(
        validation["date"], errors="coerce"
    )

    print("\n8. DATE RANGE")
    print("-" * 40)
    print("Training:", train["date"].min(), "to", train["date"].max())
    print("Validation:", validation["date"].min(), "to", validation["date"].max())

    print("\nMonthly training records:")
    print(train.groupby(train["date"].dt.to_period("M")).size())

    # Unseen cities
    print("\n9. UNSEEN CITIES IN VALIDATION")
    print("-" * 40)

    for column in ["pickup", "delivery"]:
        train_cities = set(train[column].dropna().unique())
        validation_cities = set(validation[column].dropna().unique())

        unseen = sorted(validation_cities - train_cities)

        print(f"\n{column}:")
        print("Unseen cities:", unseen)
        print("Count:", len(unseen))

    # Market index comparison
    print("\n10. MARKET INDEX COMPARISON")
    print("-" * 40)
    print("Training mean:", train["market_index"].mean())
    print("Validation mean:", validation["market_index"].mean())
    print("Training median:", train["market_index"].median())
    print("Validation median:", validation["market_index"].median())

    # Correlation analysis
    print("\n11. CORRELATION WITH POSTED RATE")
    print("-" * 40)

    correlations = (
        train.select_dtypes(include=np.number)
        .corr()["posted_rate"]
        .sort_values(ascending=False)
    )

    print(correlations)

    correlations.to_csv(OUTPUT_DIR / "correlations.csv")

    # Chart 1: Rate distribution
    plt.figure(figsize=(9, 5))
    plt.hist(train["posted_rate"].dropna(), bins=50)
    plt.title("Distribution of Freight Rates")
    plt.xlabel("Posted Rate")
    plt.ylabel("Number of Loads")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "rate_distribution.png", dpi=150)
    plt.close()

    # Chart 2: Distance vs rate
    plt.figure(figsize=(9, 5))
    plt.scatter(
        train["distance"],
        train["posted_rate"],
        alpha=0.25,
        s=10
    )
    plt.title("Distance vs Freight Rate")
    plt.xlabel("Distance")
    plt.ylabel("Posted Rate")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "distance_vs_rate.png", dpi=150)
    plt.close()

    # Chart 3: Equipment vs rate
    plt.figure(figsize=(9, 5))
    train.boxplot(column="posted_rate", by="equipment")
    plt.title("Freight Rate by Equipment")
    plt.suptitle("")
    plt.xlabel("Equipment")
    plt.ylabel("Posted Rate")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "equipment_vs_rate.png", dpi=150)
    plt.close()

    print("\n" + "=" * 60)
    print("EDA COMPLETED SUCCESSFULLY!")
    print("Output folder:", OUTPUT_DIR)
    print("=" * 60)


if __name__ == "__main__":
    main()
