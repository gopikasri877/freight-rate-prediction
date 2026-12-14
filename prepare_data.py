
from pathlib import Path
import json

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def find_file(*names):
    for name in names:
        path = DATA_DIR / name
        if path.exists():
            return path
    raise FileNotFoundError(f"File not found: {names}")


def build_features(df, weight_medians, overall_weight_median):
    df = df.copy()

    # Parse dates
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    if df["date"].isna().any():
        raise ValueError("Invalid date values found.")

    # Clean categorical columns
    for col in ["pickup", "delivery", "equipment"]:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()

    # Weight cleaning
    original_weight = pd.to_numeric(df["weight"], errors="coerce")

    df["weight_missing"] = original_weight.isna().astype(int)
    df["weight_was_negative"] = (
        original_weight < 0
    ).astype(int)

    # Correct negative signs
    df["weight"] = original_weight.abs()

    # Equipment-specific median imputation
    equipment_medians = df["equipment"].map(weight_medians)

    df["weight"] = df["weight"].fillna(equipment_medians)
    df["weight"] = df["weight"].fillna(overall_weight_median)

    # Route feature
    df["route"] = (
        df["pickup"] + "_to_" + df["delivery"]
    )

    # Date features
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_year"] = df["date"].dt.dayofyear

    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    # Cyclical month features
    df["month_sin"] = np.sin(
        2 * np.pi * (df["month"] - 1) / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * (df["month"] - 1) / 12
    )

    # Distance and weight interaction
    df["distance_per_1000lb"] = (
        df["distance"] / (df["weight"] / 1000)
    )

    return df


def main():

    print("=" * 60)
    print("FREIGHT RATE DATA PREPARATION")
    print("=" * 60)

    # Load data
    train = pd.read_csv(
        find_file("train_test.csv", "train-test.csv")
    )

    validation = pd.read_csv(
        find_file("validation.csv")
    )

    december = pd.read_csv(
        find_file("december_chart_inputs.csv",
                  "december-chart-inputs.csv")
    )

    # Parse training dates
    train["date"] = pd.to_datetime(train["date"])

    # Derive cleaning medians from training data only
    valid_weight = train["weight"].abs()

    overall_median = float(valid_weight.median())

    equipment_medians = (
        pd.DataFrame({
            "equipment": train["equipment"],
            "weight": valid_weight
        })
        .groupby("equipment")["weight"]
        .median()
        .to_dict()
    )

    print("\n1. TRAINING MEDIANS")
    print("Overall weight median:", overall_median)
    print("Equipment medians:", equipment_medians)

    # Build features
    train = build_features(
        train, equipment_medians, overall_median
    )

    validation = build_features(
        validation, equipment_medians, overall_median
    )

    december = build_features(
        december, equipment_medians, overall_median

    )

    train.to_csv(
    OUTPUT_DIR / "full_train_features.csv",
    index=False
)

    # Common model features
    feature_columns = [
        "pickup",
        "delivery",
        "equipment",
        "route",
        "distance",
        "weight",
        "weight_missing",
        "weight_was_negative",
        "year",
        "month",
        "day",
        "day_of_week",
        "day_of_year",
        "is_weekend",
        "month_sin",
        "month_cos",
        "distance_per_1000lb"
    ]

    # Chronological internal split
    split_date = pd.Timestamp("2025-09-01")

    development_train = train[
        train["date"] < split_date
    ].copy()

    development_valid = train[
        train["date"] >= split_date
    ].copy()

    # Save prepared datasets
    development_train.to_csv(
        OUTPUT_DIR / "development_train.csv",
        index=False
    )

    development_valid.to_csv(
        OUTPUT_DIR / "development_valid.csv",
        index=False
    )

    validation.to_csv(
        OUTPUT_DIR / "validation_features.csv",
        index=False
    )

    december.to_csv(
        OUTPUT_DIR / "december_features.csv",
        index=False
    )

    # Save metadata
    metadata = {
        "overall_weight_median": overall_median,
        "equipment_weight_medians": equipment_medians,
        "split_date": str(split_date.date()),
        "feature_columns": feature_columns,
        "categorical_features": [
            "pickup",
            "delivery",
            "equipment",
            "route"
        ]
    }

    with open(
        OUTPUT_DIR / "preprocessing_metadata.json",
        "w"
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\n2. CHRONOLOGICAL SPLIT")
    print("Development training:", development_train.shape)
    print("Development validation:", development_valid.shape)

    print("\n3. FINAL PREDICTION DATA")
    print("Validation:", validation.shape)
    print("December:", december.shape)

    print("\n4. DATA QUALITY AFTER CLEANING")
    print("Negative weights remaining:",
          (train["weight"] < 0).sum())

    print("Missing weights remaining:",
          train["weight"].isna().sum())

    print("\n5. GENERATED FEATURES")
    print(feature_columns)

    print("\n" + "=" * 60)
    print("DATA PREPARATION COMPLETED!")
    print("Output:", OUTPUT_DIR)
    print("=" * 60)


if __name__ == "__main__":
    main()
