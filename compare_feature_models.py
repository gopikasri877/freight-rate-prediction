
from pathlib import Path
import json

import numpy as np
import pandas as pd

from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "outputs" / "processed"
MODEL_DIR = BASE_DIR / "outputs" / "models"
RESULT_DIR = BASE_DIR / "outputs" / "validation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


def metrics(actual, predicted):
    errors = np.abs(actual - predicted)
    high = actual > 8000

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
        "Normal_MAE": errors[~high].mean(),
        "High_Rate_MAE": (
            errors[high].mean() if high.any() else np.nan
        ),
        "High_Rate_Count": int(high.sum())
    }


def fit_model(name, features, X_train, X_valid,
              y_train, y_valid, categorical, log_target=False):

    print(f"\nTraining: {name}")
    print("-" * 50)

    model = CatBoostRegressor(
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

    train_target = (
        np.log1p(y_train) if log_target else y_train
    )

    valid_target = (
        np.log1p(y_valid) if log_target else y_valid
    )

    model.fit(
        X_train[features],
        train_target,
        cat_features=categorical,
        eval_set=(X_valid[features], valid_target),
        early_stopping_rounds=100,
        verbose=200
    )

    predictions = model.predict(X_valid[features])

    if log_target:
        predictions = np.expm1(predictions)

    predictions = np.maximum(predictions, 0.01)

    model.save_model(
        MODEL_DIR / f"{name}.cbm"
    )

    return predictions


def main():

    print("=" * 60)
    print("FEATURE MODEL COMPARISON")
    print("=" * 60)

    train = pd.read_csv(DATA_DIR / "development_train.csv")
    valid = pd.read_csv(DATA_DIR / "development_valid.csv")

    with open(DATA_DIR / "preprocessing_metadata.json") as f:
        metadata = json.load(f)

    common_features = metadata["feature_columns"]

    extra_features = [
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "market_index",
        "quote_signal"
    ]

    extended_features = common_features + [
        col for col in extra_features if col in train.columns
    ]

    categorical = [
        "pickup",
        "delivery",
        "equipment",
        "route"
    ]

    for col in categorical:
        train[col] = train[col].fillna("Unknown").astype(str)
        valid[col] = valid[col].fillna("Unknown").astype(str)

    # Make unseen / missing numeric values explicit.
    for col in extra_features:
        if col in train.columns:
            train[col] = pd.to_numeric(
                train[col], errors="coerce"
            )
            valid[col] = pd.to_numeric(
                valid[col], errors="coerce"
            )

    y_train = train["posted_rate"]
    y_valid = valid["posted_rate"]

    X_train = train.copy()
    X_valid = valid.copy()

    results = []
    prediction_frame = pd.DataFrame({
        "actual_rate": y_valid.to_numpy()
    })

    # Existing common-features model
    common_model = CatBoostRegressor()
    common_model.load_model(
        MODEL_DIR / "catboost_candidate.cbm"
    )

    common_predictions = common_model.predict(
        X_valid[common_features]
    )

    results.append({
        "Model": "Common Features - Existing",
        **metrics(y_valid, common_predictions)
    })

    prediction_frame["common_prediction"] = common_predictions

    # Expanded features with raw target
    expanded_raw = fit_model(
        "expanded_raw",
        extended_features,
        X_train,
        X_valid,
        y_train,
        y_valid,
        categorical,
        log_target=False
    )

    results.append({
        "Model": "Extended Features - Raw Target",
        **metrics(y_valid, expanded_raw)
    })

    prediction_frame["expanded_raw_prediction"] = expanded_raw

    # Expanded features with log-transformed target
    expanded_log = fit_model(
        "expanded_log",
        extended_features,
        X_train,
        X_valid,
        y_train,
        y_valid,
        categorical,
        log_target=True
    )

    results.append({
        "Model": "Extended Features - Log Target",
        **metrics(y_valid, expanded_log)
    })

    prediction_frame["expanded_log_prediction"] = expanded_log

    # Compare all models
    comparison = pd.DataFrame(results)
    comparison = comparison.sort_values("MAE")

    print("\nFINAL MODEL COMPARISON")
    print("=" * 90)
    print(comparison.to_string(index=False))

    comparison.to_csv(
        RESULT_DIR / "feature_model_comparison.csv",
        index=False
    )

    prediction_frame.to_csv(
        RESULT_DIR / "feature_model_predictions.csv",
        index=False
    )

    print("\nCompleted!")
    print("Comparison saved:", RESULT_DIR)
    print("Models saved:", MODEL_DIR)


if __name__ == "__main__":
    main()
