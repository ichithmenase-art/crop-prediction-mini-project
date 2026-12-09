"""ML pipeline, data cleaning, validation, and model loading tests."""

import pytest
from config import Config
from ml.crop_recommendation import calculate_profit, recommend_top_crops
from ml.data_preprocessing import clean_price_dataset, clean_yield_dataset
from ml.data_validation import validate_yield_input
from ml.price_prediction import predict_crop_price
from ml.yield_prediction import load_yield_artifact, predict_crop_yield


def test_missing_dataset_handling(tmp_path):
    with pytest.raises(FileNotFoundError):
        clean_yield_dataset(tmp_path / "does_not_exist.csv")
    with pytest.raises(FileNotFoundError):
        clean_price_dataset(tmp_path / "missing_prices.csv")


def test_input_validation_missing_and_invalid_numbers():
    ok, errors, _ = validate_yield_input({}, {"Karnataka"}, {"Mandya"}, {"Rice"})
    assert not ok
    assert len(errors) >= 1

    bad_payload = {
        "state": "Karnataka", "district": "Mandya", "crop": "Rice",
        "season": "Kharif", "soil_type": "Loamy", "irrigation": "Yes",
        "land_area_acres": "-5", "soil_ph": "14.0", "nitrogen": "abc",
        "phosphorus": "50", "potassium": "100", "rainfall": "-10",
        "temperature": "26", "humidity": "70", "fertilizer_usage": "120",
    }
    ok, errors, _ = validate_yield_input(bad_payload, {"Karnataka"}, {"Mandya"}, {"Rice"})
    assert not ok
    assert any("Land area" in e for e in errors)
    assert any("Soil pH" in e for e in errors)
    assert any("Nitrogen" in e for e in errors)
    assert any("Rainfall" in e for e in errors)


def test_model_loading_and_yield_prediction():
    art = load_yield_artifact()
    assert art["best_model_name"] in {"Linear Regression", "Random Forest Regressor", "XGBoost Regressor"}
    assert art["best_metrics"]["r2"] > 0.7

    res = predict_crop_yield({
        "state": "Karnataka", "district": "Mandya", "crop": "Rice",
        "season": "Kharif", "land_area_acres": Config.ACRES_PER_HECTARE,
        "soil_type": "Alluvial", "soil_ph": 6.3, "nitrogen": 150.0,
        "phosphorus": 65.0, "potassium": 130.0, "rainfall": 1150.0,
        "temperature": 27.0, "humidity": 75.0, "fertilizer_usage": 160.0,
        "irrigation": "Yes",
    })
    assert res["land_area_ha"] == pytest.approx(1.0, rel=1e-3)
    assert res["predicted_yield_qph"] > 10.0
    assert res["total_production_q"] == pytest.approx(res["predicted_yield_qph"], rel=1e-2)


def test_price_prediction_arima_lstm():
    res = predict_crop_price({
        "state": "Karnataka", "district": "Bengaluru Rural",
        "mandi": "Bengaluru (Binny Mill)", "crop": "Rice", "forecast_period": 30,
    })
    assert res["selected_model"] in {"ARIMA", "LSTM"}
    assert res["predicted_price"] > 500
    assert len(res["historical_prices"]) > 10
    assert len(res["forecast_prices"]) >= 4


def test_profit_and_recommendation():
    p = calculate_profit(40.0, Config.ACRES_PER_HECTARE, 2400.0, crop="Rice", custom_cultivation_cost=45000.0)
    assert p["total_production_q"] == pytest.approx(40.0, rel=1e-3)
    assert p["expected_revenue"] == pytest.approx(96000.0, rel=1e-3)
    assert p["estimated_profit"] == pytest.approx(51000.0, rel=1e-3)

    rec = recommend_top_crops({
        "state": "Karnataka", "district": "Mandya", "season": "Kharif",
        "land_area_acres": 2.5, "soil_type": "Red", "soil_ph": 6.4,
        "nitrogen": 130.0, "phosphorus": 60.0, "potassium": 120.0,
        "rainfall": 850.0, "temperature": 26.5, "humidity": 70.0,
        "fertilizer_usage": 140.0, "irrigation": "Yes",
    }, top_n=5)
    assert len(rec["top_crops"]) == 5
    profits = [c["estimated_profit"] for c in rec["top_crops"]]
    assert profits == sorted(profits, reverse=True)
