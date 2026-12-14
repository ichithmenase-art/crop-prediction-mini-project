"""SQLite manager for Karnataka districts, regional crops, government market prices, and sync logs."""

import json
from typing import Any, Dict, List, Optional

from config import BASE_DIR
from database.database import get_connection, init_db
from utils.data_validation import validate_government_price_record


def seed_karnataka_data(db_path: Optional[str] = None) -> None:
    """Seed all 31 Karnataka districts and district-specific crops into SQLite."""
    init_db(db_path)
    districts_file = BASE_DIR / "data" / "karnataka_districts.json"
    crops_file = BASE_DIR / "data" / "district_crops.json"
    if not districts_file.exists() or not crops_file.exists():
        return

    d_data = json.loads(districts_file.read_text(encoding="utf-8"))
    c_data = json.loads(crops_file.read_text(encoding="utf-8"))
    catalog = c_data.get("crop_catalog", {})
    dist_crops = c_data.get("district_crops", {})

    conn = get_connection(db_path)
    try:
        for d in d_data.get("districts", []):
            conn.execute(
                """
                INSERT OR REPLACE INTO Karnataka_Districts
                    (name, zone, soils_json, avg_rainfall_mm, lat, lon, mandis_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    d["name"],
                    d["zone"],
                    json.dumps(d["soils"]),
                    float(d["avg_rainfall_mm"]),
                    float(d["lat"]),
                    float(d["lon"]),
                    json.dumps(d["mandis"]),
                ),
            )

        for district_name, crop_list in dist_crops.items():
            for crop_name in crop_list:
                info = catalog.get(crop_name, {})
                conn.execute(
                    """
                    INSERT OR REPLACE INTO District_Crops
                        (district_name, crop_name, category, seasons_json, ideal_soil, water_need, notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        district_name,
                        crop_name,
                        info.get("category", "Agricultural"),
                        json.dumps(info.get("seasons", ["Kharif"])),
                        info.get("ideal_soil", "Loamy"),
                        info.get("water_need", "Moderate"),
                        info.get("notes", ""),
                    ),
                )
        conn.commit()
    finally:
        conn.close()


def upsert_government_prices(
    records: List[Dict[str, Any]],
    db_path: Optional[str] = None,
) -> int:
    """Insert or ignore government market price records, avoiding duplicates."""
    if not records:
        return 0
    conn = get_connection(db_path)
    inserted = 0
    try:
        for rec in records:
            ok, _ = validate_government_price_record(rec)
            if not ok:
                continue
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO Government_Market_Prices
                    (state, district, market_name, crop_name, arrival_date,
                     min_price, max_price, modal_price, arrival_qty, source_name, is_government_verified)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(rec["state"]).strip(),
                    str(rec["district"]).strip(),
                    str(rec["market_name"]).strip(),
                    str(rec["crop_name"]).strip(),
                    str(rec["arrival_date"]).strip(),
                    float(rec["min_price"]) if rec.get("min_price") not in (None, "") else None,
                    float(rec["max_price"]) if rec.get("max_price") not in (None, "") else None,
                    float(rec["modal_price"]),
                    float(rec["arrival_qty"]) if rec.get("arrival_qty") not in (None, "") else None,
                    str(rec.get("source_name", "AGMARKNET / data.gov.in")).strip(),
                    int(rec.get("is_government_verified", 1)),
                ),
            )
            inserted += cur.rowcount
        conn.commit()
        return inserted
    finally:
        conn.close()


def query_government_prices(
    district: Optional[str] = None,
    crop_name: Optional[str] = None,
    market_name: Optional[str] = None,
    limit: int = 100,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Query locally stored authentic government market price records."""
    conn = get_connection(db_path)
    try:
        clauses = ["1=1"]
        params: List[Any] = []
        if district:
            clauses.append("LOWER(district) = LOWER(?)")
            params.append(district.strip())
        if crop_name:
            clauses.append("LOWER(crop_name) = LOWER(?)")
            params.append(crop_name.strip())
        if market_name:
            clauses.append("LOWER(market_name) = LOWER(?)")
            params.append(market_name.strip())

        sql = (
            f"SELECT * FROM Government_Market_Prices WHERE {' AND '.join(clauses)} "
            "ORDER BY arrival_date DESC, id DESC LIMIT ?"
        )
        params.append(limit)
        rows = conn.execute(sql, tuple(params)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def log_sync_event(
    sync_date: str,
    status: str,
    source_name: str,
    records_fetched: int,
    records_inserted: int,
    message: str,
    db_path: Optional[str] = None,
) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO Data_Sync_Logs
                (sync_date, status, source_name, records_fetched, records_inserted, message)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (sync_date, status, source_name, records_fetched, records_inserted, message),
        )
        conn.commit()
    finally:
        conn.close()


def get_latest_sync_log(db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM Data_Sync_Logs ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_last_successful_sync(db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM Data_Sync_Logs WHERE status = 'UPDATED' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def set_app_setting(key: str, value: str, db_path: Optional[str] = None) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO App_Settings (key, value, updated_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = CURRENT_TIMESTAMP
            """,
            (key, value),
        )
        conn.commit()
    finally:
        conn.close()


def get_app_setting(key: str, db_path: Optional[str] = None) -> Optional[str]:
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT value FROM App_Settings WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else None
    finally:
        conn.close()
