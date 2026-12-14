
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostRegressor

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "outputs" / "processed"
MODEL_DIR = BASE_DIR / "outputs" / "models"
RESULT_DIR = BASE_DIR / "outputs" / "validation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


def calculate_metrics(y_true, predictions):
    return {
        "MAE": mean_absolute_error(y_true, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_true, predictions)),
        "R2": r2_score(y_true, predictions)
    }


def main():

    print("=" * 65)
    print("FREIGHT RATE - MACHINE LEARNING MODEL TRAINING")
    print("=" * 65)

    # Load prepared datasets
    train = pd.read_csv(
        PROCESSED_DIR / "development_train.csv"
    )

    valid = pd.read_csv(
        PROCESSED_DIR / "development_valid.csv"
    )

    with open(
        PROCESSED_DIR / "preprocessing_metadata.json"
    ) as file:
        metadata = json.load(file)

    feature_columns = metadata["feature_columns"]

    categorical_features = [
        "pickup",
        "delivery",
        "equipment",
        "route"
    ]

    target = "posted_rate"

    X_train = train[feature_columns].copy()
    X_valid = valid[feature_columns].copy()

    y_train = train[target]
    y_valid = valid[target]

    # Ensure categorical data is treated as text
    for col in categorical_features:
        X_train[col] = X_train[col].fillna("Unknown").astype(str)
        X_valid[col] = X_valid[col].fillna("Unknown").astype(str)

    print("\n1. DATA LOADED")
    print("Training records:", len(X_train))
    print("Validation records:", len(X_valid))
    print("Features:", len(feature_columns))

    # Baseline model
    baseline_predictions = np.full(
        len(y_valid),
        y_train.median()
    )

    baseline_metrics = calculate_metrics(
        y_valid,
        baseline_predictions
    )

    print("\n2. BASELINE MODEL")
    print(baseline_metrics)

    # ------------------------------------------------
    # MODEL 1: CATBOOST
    # ------------------------------------------------

    print("\n3. TRAINING CATBOOST MODEL")
    print("-" * 45)

    catboost_model = CatBoostRegressor(
        iterations=1500,
        depth=8,
        learning_rate=0.04,
        loss_function="RMSE",
        eval_metric="RMSE",
        l2_leaf_reg=5,
        random_seed=42,
        allow_writing_files=False,
        verbose=200
    )

    catboost_model.fit(
        X_train,
        y_train,
        cat_features=categorical_features,
        eval_set=(X_valid, y_valid),
        early_stopping_rounds=100,
        verbose=200
    )

    catboost_predictions = catboost_model.predict(X_valid)

    catboost_metrics = calculate_metrics(
        y_valid,
        catboost_predictions
    )

    catboost_model.save_model(
        MODEL_DIR / "catboost_candidate.cbm"
    )

    print("\nCATBOOST RESULTS")
    print(catboost_metrics)

    # ------------------------------------------------
    # MODEL 2: RANDOM FOREST
    # ------------------------------------------------

    print("\n4. TRAINING RANDOM FOREST MODEL")
    print("-" * 45)

    # Exclude high-cardinality route from One-Hot Encoding
    rf_features = [
        col for col in feature_columns
        if col != "route"
    ]

    rf_categorical = [
        col for col in categorical_features
        if col in rf_features
    ]

    rf_numeric = [
        col for col in rf_features
        if col not in rf_categorical
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=10
                ),
                rf_categorical
            ),
            (
                "numeric",
                "passthrough",
                rf_numeric
            )
        ]
    )

    random_forest = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=250,
                    min_samples_leaf=2,
                    max_features=0.8,
                    random_state=42,
                    n_jobs=-1
                )
            )
        ]
    )

    X_train_rf = train[rf_features].copy()
    X_valid_rf = valid[rf_features].copy()

    for col in rf_categorical:
        X_train_rf[col] = X_train_rf[col].fillna("Unknown").astype(str)
        X_valid_rf[col] = X_valid_rf[col].fillna("Unknown").astype(str)

    random_forest.fit(X_train_rf, y_train)

    rf_predictions = random_forest.predict(X_valid_rf)

    rf_metrics = calculate_metrics(
        y_valid,
        rf_predictions
    )

    joblib.dump(
        random_forest,
        MODEL_DIR / "random_forest_candidate.joblib"
    )

    print("\nRANDOM FOREST RESULTS")
    print(rf_metrics)

    # ------------------------------------------------
    # MODEL COMPARISON
    # ------------------------------------------------

    print("\n5. MODEL COMPARISON")
    print("-" * 45)

    comparison = pd.DataFrame([
        {"Model": "Baseline", **baseline_metrics},
        {"Model": "CatBoost", **catboost_metrics},
        {"Model": "Random Forest", **rf_metrics}
    ])

    comparison = comparison.sort_values("MAE")

    print(comparison.to_string(index=False))

    comparison.to_csv(
        RESULT_DIR / "model_comparison.csv",
        index=False
    )

    # ------------------------------------------------
    # PER EQUIPMENT PERFORMANCE
    # ------------------------------------------------

    print("\n6. PERFORMANCE BY EQUIPMENT")
    print("-" * 45)

    evaluation = valid[["equipment", "load_id", "date"]].copy()
    evaluation["actual_rate"] = y_valid.to_numpy()
    evaluation["catboost_prediction"] = catboost_predictions
    evaluation["rf_prediction"] = rf_predictions

    equipment_results = []

    for equipment, group in evaluation.groupby("equipment"):
        equipment_results.append({
            "equipment": equipment,
            "loads": len(group),
            "CatBoost_MAE": mean_absolute_error(
                group["actual_rate"],
                group["catboost_prediction"]
            ),
            "RandomForest_MAE": mean_absolute_error(
                group["actual_rate"],
                group["rf_prediction"]
            )
        })

    equipment_results = pd.DataFrame(equipment_results)

    print(equipment_results.to_string(index=False))

    equipment_results.to_csv(
        RESULT_DIR / "equipment_metrics.csv",
        index=False
    )

    # Save validation predictions for reporting
    evaluation.to_csv(
        RESULT_DIR / "development_predictions.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("MODEL TRAINING AND COMPARISON COMPLETED!")
    print("Models saved in:", MODEL_DIR)
    print("Reports saved in:", RESULT_DIR)
    print("=" * 65)


if __name__ == "__main__":
    main()
