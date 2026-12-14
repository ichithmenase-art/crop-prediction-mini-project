"""Tests for Karnataka 31 districts, regional crops, government sync, and 7/15/30-day forecasts."""

from datetime import datetime, timedelta
import pytest

from app import app
from database.database import init_db
from modules.data_updater import get_sync_status_summary, run_daily_sync
from modules.database_manager import query_government_prices, seed_karnataka_data, upsert_government_prices
from modules.district_manager import get_all_karnataka_districts, get_crops_for_district
from modules.government_data import parse_agmarknet_csv
from modules.price_prediction import predict_karnataka_price_horizons


def test_all_31_karnataka_districts_and_regional_crops(tmp_path):
    db_file = str(tmp_path / "ka_test.db")
    seed_karnataka_data(db_file)

    districts = get_all_karnataka_districts(db_file)
    assert len(districts) == 31
    names = {d["name"] for d in districts}
    assert {"Bagalkot", "Kodagu", "Vijayanagara", "Yadgir", "Dakshina Kannada"}.issubset(names)

    kodagu_crops = {c["crop_name"] for c in get_crops_for_district("Kodagu", db_file)}
    kalaburagi_crops = {c["crop_name"] for c in get_crops_for_district("Kalaburagi", db_file)}
    assert "Coffee" in kodagu_crops
    assert "Tur (Arhar)" in kalaburagi_crops
    assert kodagu_crops != kalaburagi_crops


def test_government_csv_import_dedup_and_forecast(tmp_path):
    db_file = str(tmp_path / "ka_gov.db")
    seed_karnataka_data(db_file)

    # Build 20 realistic AGMARKNET-style CSV rows
    lines = ["State,District,Market,Commodity,Arrival_Date,Min_Price,Max_Price,Modal_Price"]
    start = datetime(2026, 10, 1)
    for i in range(20):
        dt = (start + timedelta(days=i)).strftime("%d/%m/%Y")
        modal = 3800 + i * 15
        lines.append(f"Karnataka,Mandya,Mandya,Ragi,{dt},{modal-100},{modal+100},{modal}")
    csv_text = "\n".join(lines)

    parsed = parse_agmarknet_csv(csv_text)
    assert len(parsed) == 20

    inserted_first = upsert_government_prices(parsed, db_path=db_file)
    inserted_second = upsert_government_prices(parsed, db_path=db_file)
    assert inserted_first == 20
    assert inserted_second == 0  # Deduplication verified

    stored = query_government_prices(district="Mandya", crop_name="Ragi", db_path=db_file)
    assert len(stored) == 20

    forecast = predict_karnataka_price_horizons("Mandya", "Ragi", "Mandya", db_path=db_file)
    assert forecast["available"] is True
    assert forecast["is_government"] is True
    assert forecast["forecast_7d"] > 0
    assert forecast["forecast_15d"] > 0
    assert forecast["forecast_30d"] > 0
    assert forecast["trend"] in {"Increasing", "Decreasing", "Stable"}


def test_daily_sync_offline_graceful(monkeypatch, tmp_path):
    db_file = str(tmp_path / "ka_sync.db")
    seed_karnataka_data(db_file)

    monkeypatch.setattr("modules.data_updater.is_internet_available", lambda: False)
    res = run_daily_sync(force=True, db_path=db_file)
    assert res["status"] == "OFFLINE"

    summary = get_sync_status_summary(db_file)
    assert summary["badge"] == "OFFLINE"


def test_karnataka_routes(tmp_path):
    db_file = str(tmp_path / "ka_app.db")
    app.config["TESTING"] = True
    app.config["WTF_CSRF_ENABLED"] = False
    app.config["DATABASE_PATH"] = db_file
    init_db(db_file)
    seed_karnataka_data(db_file)

    with app.test_client() as client:
        r1 = client.get("/karnataka?district=Kodagu&crop=Coffee")
        assert r1.status_code == 200
        assert b"Kodagu" in r1.data
        assert b"Coffee" in r1.data

        r2 = client.get("/api/karnataka/districts")
        assert r2.status_code == 200
        assert len(r2.get_json()) == 31

        r3 = client.get("/api/karnataka/crops/Tumakuru")
        assert r3.status_code == 200
        crop_names = [c["crop_name"] for c in r3.get_json()["crops"]]
        assert "Coconut" in crop_names and "Ragi" in crop_names


def test_agmarknet_2_wide_report_csv_parsing():
    from pathlib import Path
    csv_path = Path(__file__).resolve().parent.parent / "dataset" / "raw" / "agmarknet_10_12_2026.csv"
    recs = parse_agmarknet_csv(csv_path.read_text(encoding="utf-8"), "AGMARKNET 2.0 Test")
    assert len(recs) == 53
    crops = {r["crop_name"] for r in recs}
    assert {"Ragi", "Paddy", "Maize", "Cotton", "Tur (Arhar)", "Groundnut"}.issubset(crops)


def test_region_specific_crop_recommendations():
    from ml.crop_recommendation import recommend_top_crops

    base = {
        "state": "Karnataka", "season": "Kharif", "land_area_acres": 2.5,
        "soil_type": "Black", "soil_ph": 6.8, "nitrogen": 130.0,
        "phosphorus": 60.0, "potassium": 120.0, "rainfall": 600.0,
        "temperature": 27.0, "humidity": 65.0, "fertilizer_usage": 140.0, "irrigation": "Yes",
    }
    vij = recommend_top_crops({**base, "district": "Vijayapura"}, top_n=5)
    vij_crops = {c["crop"] for c in vij["top_crops"]}
    assert "Arecanut" not in vij_crops
    assert "Coffee" not in vij_crops
    assert "Cardamom (Yalakki)" not in vij_crops

    smg = recommend_top_crops({**base, "district": "Shivamogga", "soil_type": "Red", "rainfall": 1500.0}, top_n=5)
    smg_crops = {c["crop"] for c in smg["top_crops"]}
    assert "Raisins" not in smg_crops
    assert "Pomegranate" not in smg_crops
