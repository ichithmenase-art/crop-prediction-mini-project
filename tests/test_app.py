"""End-to-end Flask web application tests."""

import pytest
from app import app
from database.database import init_db


@pytest.fixture
def client(tmp_path):
    db_file = str(tmp_path / "app_test.db")
    app.config["TESTING"] = True
    app.config["WTF_CSRF_ENABLED"] = False
    app.config["DATABASE_PATH"] = db_file
    init_db(db_file)
    with app.test_client() as client:
        yield client


def test_landing_and_kannada_language(client):
    r = client.get("/")
    assert r.status_code == 200
    assert b"Smart Crop Yield and Price Predictor" in r.data

    r_kn = client.get("/set-language/kn", follow_redirects=True)
    assert r_kn.status_code == 200
    assert "ಸ್ಮಾರ್ಟ್ ಬೆಳೆ ಇಳುವರಿ".encode("utf-8") in r_kn.data

    # Switch back to English
    client.get("/set-language/en", follow_redirects=True)


def test_register_login_and_full_module_flow(client):
    # Register
    r = client.post("/register", data={
        "full_name": "Kiran Kumar",
        "email": "kiran@example.com",
        "phone": "9876543210",
        "state": "Karnataka",
        "district": "Mandya",
        "password": "password123",
        "confirm_password": "password123",
    }, follow_redirects=True)
    assert r.status_code == 200
    assert b"Kiran Kumar" in r.data

    # Logout and test invalid login
    client.get("/logout", follow_redirects=True)
    bad = client.post("/login", data={"email": "kiran@example.com", "password": "wrong"})
    assert bad.status_code == 401

    # Valid login
    ok = client.post("/login", data={"email": "kiran@example.com", "password": "password123"}, follow_redirects=True)
    assert ok.status_code == 200

    # Yield prediction
    y_resp = client.post("/yield-prediction", data={
        "state": "Karnataka", "district": "Mandya", "crop": "Rice", "season": "Kharif",
        "land_area_acres": "2.5", "soil_type": "Alluvial", "soil_ph": "6.4",
        "nitrogen": "140", "phosphorus": "65", "potassium": "125",
        "rainfall": "1100", "temperature": "27", "humidity": "72",
        "fertilizer_usage": "150", "irrigation": "Yes",
    })
    assert y_resp.status_code == 200
    assert b"q/ha" in y_resp.data

    # Invalid yield input handled gracefully
    y_bad = client.post("/yield-prediction", data={"state": "Karnataka", "land_area_acres": "-2"})
    assert y_bad.status_code == 400

    # Price prediction (1-year historical analysis + forecast or honest insufficient-data warning)
    p_resp = client.post("/price-prediction", data={
        "state": "Karnataka", "district": "Mandya", "mandi": "Mandya",
        "crop": "Rice", "forecast_period": "30",
    })
    assert p_resp.status_code == 200
    assert b"Previous 1-Year Historical Analysis" in p_resp.data

    # Profit calculation
    pr_resp = client.post("/profit", data={
        "crop": "Rice", "predicted_yield_qph": "42", "land_area_acres": "2.5",
        "predicted_price_pq": "2400", "cultivation_cost": "",
    })
    assert pr_resp.status_code == 200
    assert b"Estimated Profit" in pr_resp.data

    # Crop recommendation
    rec_resp = client.post("/recommendation", data={
        "state": "Karnataka", "district": "Mandya", "season": "Kharif",
        "soil_type": "Red", "land_area_acres": "2.5", "irrigation": "Yes",
        "soil_ph": "6.5", "nitrogen": "130", "phosphorus": "60", "potassium": "120",
        "rainfall": "850", "temperature": "26.5", "humidity": "70", "fertilizer_usage": "140",
    })
    assert rec_resp.status_code == 200
    assert b"Top 5" in rec_resp.data

    # History page
    h_resp = client.get("/history")
    assert h_resp.status_code == 200
    assert b"Yield Prediction" in h_resp.data
