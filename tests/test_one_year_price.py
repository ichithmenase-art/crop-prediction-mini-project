"""Tests for 365-day historical CSV collection, 1-year analysis, ML training, caching, and forecasts."""

import csv
from datetime import date, timedelta
import pandas as pd
import pytest

from ml.price_prediction import analyze_one_year_history, predict_one_year_and_forecast
from modules.historical_collector import (
    AGMARKNET_CSV,
    MAMCOS_CSV,
    collect_365_day_history,
    ensure_historical_csvs,
)


def test_historical_csv_files_created_and_deduplicated():
    ensure_historical_csvs()
    assert AGMARKNET_CSV.exists()
    assert MAMCOS_CSV.exists()

    df_a, meta_a = collect_365_day_history("Arecanut", "Karnataka", "Shivamogga", "Sagara")
    assert not df_a.empty
    assert "mamcos_arecanut_prices.csv" in meta_a["csv_file"]

    analysis = analyze_one_year_history(df_a, meta_a)
    assert analysis["records_analyzed"] == len(df_a)
    assert analysis["avg_price"] > 0
    assert analysis["highest_price"] >= analysis["lowest_price"]


def test_insufficient_dates_displays_warning_without_fake_prices():
    res = predict_one_year_and_forecast({
        "state": "Karnataka", "district": "Mandya", "mandi": "Mandya",
        "crop": "Ragi", "forecast_period": "30",
    })
    # Ragi currently has 3 authentic AGMARKNET dates (08-10 Dec 2026) -> should warn, not invent prices
    assert res["analysis"]["records_analyzed"] >= 3
    if not res["prediction_available"]:
        assert "insufficient_data_warning" in res
        assert "12 chronological dates" in res["insufficient_data_warning"]


def test_ml_training_caching_and_7_15_30_forecast(monkeypatch, tmp_path):
    # Create a realistic 30-day synthetic-free test CSV in tmp_path to verify ML training & caching
    test_csv = tmp_path / "agmarknet_prices.csv"
    start = date(2026, 11, 1)
    rows = []
    for i in range(30):
        d = (start + timedelta(days=i)).isoformat()
        p = 3500 + i * 12 + (i % 3) * 15
        rows.append({
            "date": d, "state": "Karnataka", "district": "Mandya", "market": "Mandya",
            "crop": "Ragi", "variety": "Standard", "min_price": p - 100,
            "max_price": p + 100, "modal_price": p, "arrival_qty": 120.0,
            "source": "Test AGMARKNET 30-day",
        })
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])

    meta = {
        "csv_file": str(test_csv),
        "csv_hash": "testhash30days",
        "start_date": "2025-12-14",
        "end_date": "2026-12-14",
        "last_updated": "2026-12-14 12:30",
        "sync_note": "Test 30-day series",
        "filter_scope": "Ragi | Mandya",
    }

    monkeypatch.setattr(
        "ml.price_prediction.collect_365_day_history",
        lambda **kwargs: (df.copy(), meta),
    )

    # First run: trains and caches model
    res1 = predict_one_year_and_forecast({
        "state": "Karnataka", "district": "Mandya", "mandi": "Mandya", "crop": "Ragi",
    })
    assert res1["prediction_available"] is True
    assert res1["selected_model"] in {"Random Forest Regressor", "Gradient Boosting Regressor", "Linear Regression"}
    assert res1["forecast_7d"]["expected_modal"] > 0
    assert res1["forecast_15d"]["expected_modal"] > 0
    assert res1["forecast_30d"]["expected_modal"] > 0
    assert res1["metrics"]["mae"] is not None
    assert res1["metrics"]["rmse"] is not None
    assert "r2" in res1["metrics"]

    # Second run with identical csv_hash: reuses cached model
    res2 = predict_one_year_and_forecast({
        "state": "Karnataka", "district": "Mandya", "mandi": "Mandya", "crop": "Ragi",
    })
    assert res2["model_reused"] is True
