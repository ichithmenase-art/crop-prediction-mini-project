"""District and regional crop lookup manager for all 31 districts of Karnataka."""

import json
from typing import Any, Dict, List, Optional

from database.database import get_connection
from modules.database_manager import seed_karnataka_data


def _ensure_seeded(db_path: Optional[str] = None) -> None:
    conn = get_connection(db_path)
    try:
        cnt = conn.execute("SELECT COUNT(*) AS c FROM Karnataka_Districts").fetchone()["c"]
    finally:
        conn.close()
    if cnt < 31:
        seed_karnataka_data(db_path)


def get_all_karnataka_districts(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return all 31 Karnataka districts with parsed JSON fields."""
    _ensure_seeded(db_path)
    conn = get_connection(db_path)
    try:
        rows = conn.execute("SELECT * FROM Karnataka_Districts ORDER BY name ASC").fetchall()
        result = []
        for r in rows:
            d = dict(r)
            d["soils"] = json.loads(d["soils_json"])
            d["mandis"] = json.loads(d["mandis_json"])
            result.append(d)
        return result
    finally:
        conn.close()


def get_district_details(district_name: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    _ensure_seeded(db_path)
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM Karnataka_Districts WHERE LOWER(name) = LOWER(?)",
            (district_name.strip(),),
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["soils"] = json.loads(d["soils_json"])
        d["mandis"] = json.loads(d["mandis_json"])
        return d
    finally:
        conn.close()


def get_crops_for_district(district_name: str, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return regionally suitable crops and agronomic details for a specific Karnataka district."""
    _ensure_seeded(db_path)
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM District_Crops WHERE LOWER(district_name) = LOWER(?) ORDER BY crop_name ASC",
            (district_name.strip(),),
        ).fetchall()
        crops = []
        for r in rows:
            c = dict(r)
            c["seasons"] = json.loads(c["seasons_json"])
            crops.append(c)
        return crops
    finally:
        conn.close()
