
from pathlib import Path
import json

import pandas as pd
from catboost import CatBoostRegressor

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "outputs" / "processed"
MODEL_DIR = BASE_DIR / "outputs" / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 60)
    print("FINAL FREIGHT RATE MODEL TRAINING")
    print("=" * 60)

    # Load all 48,000 prepared training records
    train = pd.read_csv(
        DATA_DIR / "full_train_features.csv"
    )

    print("\n1. FULL TRAINING DATA")
    print("Records:", len(train))

    # Common features
    common_features = [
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

    # Additional features available in validation.csv
    extra_features = [
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "market_index",
        "quote_signal"
    ]

    extended_features = common_features + extra_features

    categorical_features = [
        "pickup",
        "delivery",
        "equipment",
        "route"
    ]

    target = "posted_rate"

    # Validate columns
    required = extended_features + [target]

    missing = [
        col for col in required
        if col not in train.columns
    ]

    if missing:
        raise ValueError(
            f"Missing training columns: {missing}"
        )

    # Prepare training data
    X = train[extended_features].copy()
    y = train[target]

    for col in categorical_features:
        X[col] = X[col].fillna("Unknown").astype(str)

    print("\n2. TRAINING EXTENDED CATBOOST")
    print("Features:", len(extended_features))

    extended_model = CatBoostRegressor(
        iterations=281,
        depth=8,
        learning_rate=0.04,
        loss_function="RMSE",
        l2_leaf_reg=5,
        random_seed=42,
        allow_writing_files=False,
        verbose=100
    )

    extended_model.fit(
        X,
        y,
        cat_features=categorical_features,
        verbose=100
    )

    extended_model.save_model(
        MODEL_DIR / "final_extended_model.cbm"
    )

    print("Extended model saved.")

    # Train common-features model
    print("\n3. TRAINING COMMON FEATURES CATBOOST")
    print("Features:", len(common_features))

    X_common = train[common_features].copy()

    for col in categorical_features:
        X_common[col] = (
            X_common[col]
            .fillna("Unknown")
            .astype(str)
        )

    common_model = CatBoostRegressor(
        iterations=151,
        depth=8,
        learning_rate=0.04,
        loss_function="RMSE",
        l2_leaf_reg=5,
        random_seed=42,
        allow_writing_files=False,
        verbose=100
    )

    common_model.fit(
        X_common,
        y,
        cat_features=categorical_features,
        verbose=100
    )

    common_model.save_model(
        MODEL_DIR / "final_common_model.cbm"
    )

    print("Common model saved.")

    # Save model configuration
    metadata = {
        "target": target,
        "training_records": len(train),
        "extended_features": extended_features,
        "common_features": common_features,
        "categorical_features": categorical_features,
        "extended_iterations": 281,
        "common_iterations": 151,
        "random_seed": 42
    }

    with open(
        MODEL_DIR / "final_model_metadata.json",
        "w"
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 60)
    print("FINAL MODEL TRAINING COMPLETED!")
    print("Training records:", len(train))
    print("Models saved in:", MODEL_DIR)
    print("=" * 60)


if __name__ == "__main__":
    main()
