
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "outputs" / "validation"
OUTPUT_DIR = INPUT_DIR / "error_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 60)
    print("CATBOOST MODEL ERROR ANALYSIS")
    print("=" * 60)

    # Load previous validation predictions
    file_path = INPUT_DIR / "development_predictions.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {file_path}. "
            "Run train_model.py first."
        )

    df = pd.read_csv(file_path)
    df["date"] = pd.to_datetime(df["date"])

    required = [
        "actual_rate",
        "catboost_prediction",
        "equipment",
        "date"
    ]

    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Calculate prediction errors
    df["error"] = (
        df["catboost_prediction"] - df["actual_rate"]
    )

    df["absolute_error"] = df["error"].abs()

    df["percentage_error"] = (
        df["absolute_error"] /
        df["actual_rate"].replace(0, np.nan)
    ) * 100

    # 1. Overall error analysis
    print("\n1. OVERALL ERROR ANALYSIS")
    print("-" * 45)

    print("Total records:", len(df))
    print("Mean absolute error:", df["absolute_error"].mean())
    print("Median absolute error:", df["absolute_error"].median())
    print("Mean signed error:", df["error"].mean())
    print("Mean percentage error:", df["percentage_error"].mean())
    print("Maximum absolute error:", df["absolute_error"].max())

    print("\nErrors above 500:",
          (df["absolute_error"] > 500).sum())

    print("Errors above 1000:",
          (df["absolute_error"] > 1000).sum())

    # 2. Equipment-wise analysis
    print("\n2. ERRORS BY EQUIPMENT")
    print("-" * 45)

    equipment_summary = (
        df.groupby("equipment")
        .agg(
            loads=("actual_rate", "size"),
            MAE=("absolute_error", "mean"),
            median_error=("absolute_error", "median"),
            mean_bias=("error", "mean"),
            mean_percentage_error=("percentage_error", "mean")
        )
        .reset_index()
    )

    print(equipment_summary.to_string(index=False))

    equipment_summary.to_csv(
        OUTPUT_DIR / "equipment_error_analysis.csv",
        index=False
    )

    # 3. Monthly analysis
    print("\n3. MONTHLY ERROR ANALYSIS")
    print("-" * 45)

    df["month"] = df["date"].dt.to_period("M").astype(str)

    monthly_summary = (
        df.groupby("month")
        .agg(
            loads=("actual_rate", "size"),
            MAE=("absolute_error", "mean"),
            mean_bias=("error", "mean")
        )
        .reset_index()
    )

    print(monthly_summary.to_string(index=False))

    monthly_summary.to_csv(
        OUTPUT_DIR / "monthly_error_analysis.csv",
        index=False
    )

    # 4. High-rate shipment analysis
    print("\n4. HIGH-RATE SHIPMENT ANALYSIS")
    print("-" * 45)

    high_rate = df[df["actual_rate"] > 8000]

    print("High-rate records:", len(high_rate))

    if len(high_rate) > 0:
        print(
            "High-rate MAE:",
            high_rate["absolute_error"].mean()
        )

        print(
            "Other records MAE:",
            df.loc[
                df["actual_rate"] <= 8000,
                "absolute_error"
            ].mean()
        )

    # 5. Worst predictions
    print("\n5. TOP 20 LARGEST PREDICTION ERRORS")
    print("-" * 45)

    worst = df.nlargest(20, "absolute_error")

    columns = [
        "actual_rate",
        "catboost_prediction",
        "error",
        "absolute_error",
        "percentage_error",
        "equipment",
        "date"
    ]

    print(worst[columns].to_string(index=False))

    worst.to_csv(
        OUTPUT_DIR / "worst_predictions.csv",
        index=False
    )

    # 6. Prediction vs actual chart
    plt.figure(figsize=(8, 6))

    plt.scatter(
        df["actual_rate"],
        df["catboost_prediction"],
        alpha=0.3,
        s=12
    )

    chart_min = min(
        df["actual_rate"].min(),
        df["catboost_prediction"].min()
    )

    chart_max = max(
        df["actual_rate"].max(),
        df["catboost_prediction"].max()
    )

    plt.plot(
        [chart_min, chart_max],
        [chart_min, chart_max],
        linestyle="--"
    )

    plt.xlabel("Actual Freight Rate")
    plt.ylabel("Predicted Freight Rate")
    plt.title("CatBoost: Actual vs Predicted")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "actual_vs_predicted.png",
        dpi=150
    )

    plt.close()

    # 7. Absolute error distribution
    plt.figure(figsize=(8, 5))

    plt.hist(
        df["absolute_error"],
        bins=50
    )

    plt.xlabel("Absolute Prediction Error")
    plt.ylabel("Number of Loads")
    plt.title("CatBoost Prediction Error Distribution")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "error_distribution.png",
        dpi=150
    )

    plt.close()

    print("\n" + "=" * 60)
    print("ERROR ANALYSIS COMPLETED!")
    print("Results saved in:", OUTPUT_DIR)
    print("=" * 60)


if __name__ == "__main__":
    main()
