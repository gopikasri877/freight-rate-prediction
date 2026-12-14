
from pathlib import Path
import json

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor


BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = BASE_DIR / "outputs" / "processed"
MODEL_DIR = BASE_DIR / "outputs" / "models"


def find_file(folder, *names):
    for name in names:
        path = folder / name
        if path.exists():
            return path

    raise FileNotFoundError(
        f"Could not find files: {names} in {folder}"
    )


def prepare_features(df, features, categorical):
    X = df[features].copy()

    for col in categorical:
        if col in X.columns:
            X[col] = X[col].fillna("Unknown").astype(str)

    return X


def validate_predictions(predictions, label):
    if not np.isfinite(predictions).all():
        raise ValueError(f"{label} contains invalid predictions.")

    if (predictions <= 0).any():
        raise ValueError(f"{label} contains non-positive predictions.")


def main():

    print("=" * 65)
    print("FREIGHT RATE - FINAL PREDICTION GENERATION")
    print("=" * 65)

    # Load final model metadata
    with open(MODEL_DIR / "final_model_metadata.json") as file:
        metadata = json.load(file)

    categorical = metadata["categorical_features"]

    # ------------------------------------------------
    # PART 1: 12,000 VALIDATION PREDICTIONS
    # ------------------------------------------------

    print("\n1. GENERATING 12,000 VALIDATION PREDICTIONS")

    validation = pd.read_csv(
        PROCESSED_DIR / "validation_features.csv",
        dtype={"load_id": str}
    )

    template_path = find_file(
        DATA_DIR,
        "validation-predictions-template.csv",
        "validation_predictions_template.csv"
    )

    template = pd.read_csv(
        template_path,
        dtype={"load_id": str}
    )

    validation_model = CatBoostRegressor()

    validation_model.load_model(
        MODEL_DIR / "final_extended_model.cbm"
    )

    extended_features = metadata["extended_features"]

    X_validation = prepare_features(
        validation,
        extended_features,
        categorical
    )

    validation_predictions = validation_model.predict(
        X_validation
    )

    validate_predictions(
        validation_predictions,
        "Validation predictions"
    )

    if validation["load_id"].duplicated().any():
        raise ValueError("Duplicate load IDs in validation data.")

    if template["load_id"].duplicated().any():
        raise ValueError("Duplicate load IDs in template.")

    if set(validation["load_id"]) != set(template["load_id"]):
        raise ValueError("Validation IDs do not match template IDs.")

    prediction_map = pd.Series(
        validation_predictions,
        index=validation["load_id"]
    )

    # Preserve the original template order
    template["predicted_rate"] = (
        template["load_id"].map(prediction_map)
    )

    if template["predicted_rate"].isna().any():
        raise ValueError("Some validation predictions are missing.")

    output_file = BASE_DIR / "validation_predictions.csv"

    template[["load_id", "predicted_rate"]].to_csv(
        output_file,
        index=False
    )

    print("Validation records:", len(template))
    print("Saved:", output_file)

    print("\nPrediction summary:")
    print(template["predicted_rate"].describe())

    # ------------------------------------------------
    # PART 2: 31 DECEMBER PREDICTIONS
    # ------------------------------------------------

    print("\n2. GENERATING DECEMBER PREDICTIONS")

    december_features = pd.read_csv(
        PROCESSED_DIR / "december_features.csv"
    )

    december_path = find_file(
        DATA_DIR,
        "december-chart-inputs.csv",
        "december_chart_inputs.csv"
    )

    december_original = pd.read_csv(december_path)

    december_model = CatBoostRegressor()

    december_model.load_model(
        MODEL_DIR / "final_common_model.cbm"
    )

    common_features = metadata["common_features"]

    X_december = prepare_features(
        december_features,
        common_features,
        categorical
    )

    december_predictions = december_model.predict(
        X_december
    )

    validate_predictions(
        december_predictions,
        "December predictions"
    )

    if len(december_predictions) != 31:
        raise ValueError(
            "December predictions must contain exactly 31 rows."
        )

    if len(december_original) != len(december_predictions):
        raise ValueError(
            "December input and prediction row counts do not match."
        )

    # Fill the original December input file
    december_original["predicted_rate"] = december_predictions

    december_original.to_csv(
        december_path,
        index=False
    )

    print("December records:", len(december_original))
    print("Saved:", december_path)

    print("\nDecember prediction summary:")
    print(december_original["predicted_rate"].describe())

    print("\n" + "=" * 65)
    print("ALL FINAL PREDICTIONS GENERATED SUCCESSFULLY!")
    print("=" * 65)


if __name__ == "__main__":
    main()
