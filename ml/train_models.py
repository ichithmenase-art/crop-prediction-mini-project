"""Standalone training script to prepare datasets, clean data, train ML models, and save artifacts."""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config
from ml.data_preprocessing import clean_price_dataset, clean_yield_dataset, save_quality_reports
from ml.dataset_loader import ensure_datasets_exist
from ml.price_prediction import benchmark_price_models
from ml.yield_prediction import train_and_evaluate_yield_models


def _save_evaluation_charts(yield_artifact: dict) -> None:
    """Generate Matplotlib summary charts for model comparison and feature importance."""
    Config.STATIC_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Model R2 & RMSE comparison
    metrics = yield_artifact["metrics"]
    names = list(metrics.keys())
    r2_vals = [metrics[n]["r2"] for n in names]
    rmse_vals = [metrics[n]["rmse"] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colors = ["#2e7d32", "#43a047", "#66bb6a"]
    axes[0].bar(names, r2_vals, color=colors)
    axes[0].set_title("Yield Models: R² Score (Higher is Better)")
    axes[0].set_ylim(0, 1.05)
    axes[0].tick_params(axis="x", rotation=15)

    axes[1].bar(names, rmse_vals, color=["#ef6c00", "#fb8c00", "#ffa726"])
    axes[1].set_title("Yield Models: RMSE (Lower is Better)")
    axes[1].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    plt.savefig(Config.STATIC_IMAGES_DIR / "yield_model_comparison.png", dpi=130)
    plt.close(fig)

    # 2. Feature importance chart
    fi = yield_artifact.get("feature_importance", [])
    if fi:
        labels = [item["label"] for item in reversed(fi)]
        vals = [item["importance"] for item in reversed(fi)]
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        ax2.barh(labels, vals, color="#2e7d32")
        ax2.set_xlabel("Relative Importance (%)")
        ax2.set_title(f"Top Factors Influencing Yield ({yield_artifact['best_model_name']})")
        plt.tight_layout()
        plt.savefig(Config.STATIC_IMAGES_DIR / "feature_importance.png", dpi=130)
        plt.close(fig2)


def run_training_pipeline() -> None:
    print("[1/5] Ensuring datasets exist...")
    yield_raw, price_raw = ensure_datasets_exist()

    print("[2/5] Cleaning datasets and checking data quality...")
    yield_clean_path = Config.DATASET_PROCESSED_DIR / "crop_yield_clean.csv"
    price_clean_path = Config.DATASET_PROCESSED_DIR / "mandi_prices_clean.csv"

    df_yield, yield_report = clean_yield_dataset(yield_raw, yield_clean_path)
    df_price, price_report = clean_price_dataset(price_raw, price_clean_path)
    report_path = save_quality_reports(yield_report, price_report)
    print(f"      Saved data quality report -> {report_path}")

    if not yield_report["quality_passed"] or not price_report["quality_passed"]:
        raise RuntimeError("Data quality requirements failed; aborting model training.")

    print("[3/5] Training & evaluating Crop Yield models (Linear Regression, Random Forest, XGBoost)...")
    yield_artifact = train_and_evaluate_yield_models(df_yield)
    print(f"      Best Yield Model: {yield_artifact['best_model_name']} | Metrics: {yield_artifact['best_metrics']}")

    print("[4/5] Benchmarking Price Forecasting models (ARIMA vs LSTM)...")
    price_artifact = benchmark_price_models(df_price)
    print(f"      Best Price Benchmark Model: {price_artifact['best_model_name']} | Metrics: {price_artifact['benchmark_metrics']}")

    print("[5/5] Generating Matplotlib evaluation charts...")
    _save_evaluation_charts(yield_artifact)
    print("Training pipeline completed successfully.")


if __name__ == "__main__":
    run_training_pipeline()
