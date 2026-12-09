"""Database and authentication tests."""

import sqlite3
import pytest

from database.database import (
    authenticate_user,
    create_user,
    get_full_user_history,
    get_user_dashboard_data,
    init_db,
    save_crop_prediction,
    save_price_prediction,
    save_profit_calculation,
)


def test_database_tables_and_user_auth(tmp_path):
    db_file = str(tmp_path / "test_crop.db")
    init_db(db_file)

    uid = create_user(
        full_name="Ramesh Gowda",
        email="ramesh@example.com",
        password="securepassword123",
        state="Karnataka",
        district="Mandya",
        db_path=db_file,
    )
    assert uid > 0

    # Valid login
    user = authenticate_user("ramesh@example.com", "securepassword123", db_path=db_file)
    assert user is not None
    assert user["full_name"] == "Ramesh Gowda"
    assert user["password_hash"] != "securepassword123"

    # Invalid login
    bad_user = authenticate_user("ramesh@example.com", "wrongpass", db_path=db_file)
    assert bad_user is None

    # Duplicate email prevented
    with pytest.raises(sqlite3.IntegrityError):
        create_user("Dup", "ramesh@example.com", "pass1234", db_path=db_file)


def test_database_prediction_storage_and_history(tmp_path):
    db_file = str(tmp_path / "test_hist.db")
    init_db(db_file)
    uid = create_user("Sita Devi", "sita@example.com", "pass1234", db_path=db_file)

    cleaned_in = {
        "state": "Karnataka", "district": "Mysuru", "crop": "Ragi", "season": "Kharif",
        "soil_type": "Red", "soil_ph": 6.4, "nitrogen": 120, "phosphorus": 55,
        "potassium": 110, "rainfall": 700, "temperature": 26, "humidity": 65,
        "fertilizer_usage": 110, "irrigation": "No",
    }
    y_res = {
        "land_area_acres": 2.47105, "land_area_ha": 1.0,
        "predicted_yield_qph": 22.5, "total_production_q": 22.5,
        "selected_model": "XGBoost Regressor",
        "metrics": {"r2": 0.92, "mae": 2.1, "rmse": 3.0},
    }
    save_crop_prediction(uid, cleaned_in, y_res, db_path=db_file)

    save_price_prediction(
        uid,
        {"state": "Karnataka", "district": "Mysuru", "mandi": "Mysuru (Bandipalya)", "crop": "Ragi", "forecast_period": 30},
        {
            "latest_historical_price": 3800.0, "predicted_price": 3950.0,
            "expected_trend": "Rising (+3.9%)", "forecast_date": "2026-12-28",
            "selected_model": "ARIMA", "metrics": {"mae": 85.0, "rmse": 105.0},
        },
        db_path=db_file,
    )

    save_profit_calculation(
        uid,
        {
            "crop": "Ragi", "land_area_acres": 2.47105, "land_area_ha": 1.0,
            "predicted_yield_qph": 22.5, "predicted_price_pq": 3950.0,
            "total_production_q": 22.5, "expected_revenue": 88875.0,
            "cultivation_cost": 28000.0, "estimated_profit": 60875.0, "profit_margin_pct": 68.5,
        },
        db_path=db_file,
    )

    dash = get_user_dashboard_data(uid, db_path=db_file)
    assert dash["total_predictions"] == 3
    assert dash["latest_yield"]["crop"] == "Ragi"
    assert dash["latest_price"]["predicted_price"] == 3950.0
    assert dash["latest_profit"]["estimated_profit"] == 60875.0

    hist = get_full_user_history(uid, db_path=db_file)
    assert len(hist["timeline"]) == 3
