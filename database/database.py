"""SQLite database schema, connection management, and parameterized CRUD operations."""

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from werkzeug.security import check_password_hash, generate_password_hash

from config import Config


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Return a SQLite connection with row_factory and foreign keys enabled."""
    target = db_path or Config.DATABASE_PATH
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Optional[str] = None) -> None:
    """Create all 6 required tables if they do not exist."""
    conn = get_connection(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS Users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                phone TEXT,
                state TEXT,
                district TEXT,
                preferred_language TEXT NOT NULL DEFAULT 'en',
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS Crop_Predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                state TEXT NOT NULL,
                district TEXT NOT NULL,
                crop TEXT NOT NULL,
                season TEXT NOT NULL,
                land_area_acres REAL NOT NULL,
                land_area_ha REAL NOT NULL,
                soil_type TEXT NOT NULL,
                soil_ph REAL NOT NULL,
                nitrogen REAL NOT NULL,
                phosphorus REAL NOT NULL,
                potassium REAL NOT NULL,
                rainfall REAL NOT NULL,
                temperature REAL NOT NULL,
                humidity REAL NOT NULL,
                fertilizer_usage REAL NOT NULL,
                irrigation TEXT NOT NULL,
                predicted_yield_qph REAL NOT NULL,
                total_production_q REAL NOT NULL,
                selected_model TEXT NOT NULL,
                r2_score REAL,
                mae REAL,
                rmse REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES Users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS Price_Predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                state TEXT NOT NULL,
                district TEXT NOT NULL,
                mandi TEXT NOT NULL,
                crop TEXT NOT NULL,
                forecast_period_days INTEGER NOT NULL,
                latest_historical_price REAL NOT NULL,
                predicted_price REAL NOT NULL,
                expected_trend TEXT NOT NULL,
                forecast_date TEXT NOT NULL,
                selected_model TEXT NOT NULL,
                mae REAL,
                rmse REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES Users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS Profit_Calculations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                crop TEXT NOT NULL,
                land_area_acres REAL NOT NULL,
                land_area_ha REAL NOT NULL,
                predicted_yield_qph REAL NOT NULL,
                predicted_price_pq REAL NOT NULL,
                total_production_q REAL NOT NULL,
                expected_revenue REAL NOT NULL,
                cultivation_cost REAL NOT NULL,
                estimated_profit REAL NOT NULL,
                profit_margin_pct REAL NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES Users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS Crop_Recommendations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                state TEXT NOT NULL,
                district TEXT NOT NULL,
                season TEXT NOT NULL,
                soil_type TEXT NOT NULL,
                land_area_acres REAL NOT NULL,
                top_crop TEXT NOT NULL,
                top_estimated_profit REAL NOT NULL,
                recommendations_json TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES Users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS Prediction_History (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                module_type TEXT NOT NULL,
                reference_id INTEGER NOT NULL,
                summary TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES Users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS Karnataka_Districts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                zone TEXT NOT NULL,
                soils_json TEXT NOT NULL,
                avg_rainfall_mm REAL NOT NULL,
                lat REAL NOT NULL,
                lon REAL NOT NULL,
                mandis_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS District_Crops (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                district_name TEXT NOT NULL,
                crop_name TEXT NOT NULL,
                category TEXT NOT NULL,
                seasons_json TEXT NOT NULL,
                ideal_soil TEXT NOT NULL,
                water_need TEXT NOT NULL,
                notes TEXT NOT NULL,
                UNIQUE(district_name, crop_name),
                FOREIGN KEY (district_name) REFERENCES Karnataka_Districts(name) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS Government_Market_Prices (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                state TEXT NOT NULL,
                district TEXT NOT NULL,
                market_name TEXT NOT NULL,
                crop_name TEXT NOT NULL,
                arrival_date TEXT NOT NULL,
                min_price REAL,
                max_price REAL,
                modal_price REAL NOT NULL,
                arrival_qty REAL,
                source_name TEXT NOT NULL,
                is_government_verified INTEGER NOT NULL DEFAULT 1,
                fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(state, district, market_name, crop_name, arrival_date)
            );

            CREATE TABLE IF NOT EXISTS Data_Sync_Logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sync_date TEXT NOT NULL,
                status TEXT NOT NULL,
                source_name TEXT NOT NULL,
                records_fetched INTEGER NOT NULL DEFAULT 0,
                records_inserted INTEGER NOT NULL DEFAULT 0,
                message TEXT,
                synced_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS App_Settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        conn.commit()
    finally:
        conn.close()


def create_user(
    full_name: str,
    email: str,
    password: str,
    phone: str = "",
    state: str = "Karnataka",
    district: str = "Bengaluru Rural",
    preferred_language: str = "en",
    db_path: Optional[str] = None,
) -> int:
    """Register a new farmer with hashed password."""
    conn = get_connection(db_path)
    try:
        pw_hash = generate_password_hash(password)
        cur = conn.execute(
            """
            INSERT INTO Users (full_name, email, phone, state, district, preferred_language, password_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (full_name.strip(), email.strip().lower(), phone.strip(), state, district, preferred_language, pw_hash),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def authenticate_user(email: str, password: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Verify user credentials and return user dict if valid."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM Users WHERE email = ?",
            (email.strip().lower(),),
        ).fetchone()
        if row and check_password_hash(row["password_hash"], password):
            return dict(row)
        return None
    finally:
        conn.close()


def get_user_by_id(user_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM Users WHERE id = ?", (user_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def update_user_language(user_id: int, lang: str, db_path: Optional[str] = None) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute("UPDATE Users SET preferred_language = ? WHERE id = ?", (lang, user_id))
        conn.commit()
    finally:
        conn.close()


def save_crop_prediction(
    user_id: int,
    cleaned_input: Dict[str, Any],
    result: Dict[str, Any],
    db_path: Optional[str] = None,
) -> int:
    conn = get_connection(db_path)
    try:
        m = result["metrics"]
        cur = conn.execute(
            """
            INSERT INTO Crop_Predictions (
                user_id, state, district, crop, season, land_area_acres, land_area_ha,
                soil_type, soil_ph, nitrogen, phosphorus, potassium, rainfall,
                temperature, humidity, fertilizer_usage, irrigation,
                predicted_yield_qph, total_production_q, selected_model, r2_score, mae, rmse
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                cleaned_input["state"],
                cleaned_input["district"],
                cleaned_input["crop"],
                cleaned_input["season"],
                result["land_area_acres"],
                result["land_area_ha"],
                cleaned_input["soil_type"],
                cleaned_input["soil_ph"],
                cleaned_input["nitrogen"],
                cleaned_input["phosphorus"],
                cleaned_input["potassium"],
                cleaned_input["rainfall"],
                cleaned_input["temperature"],
                cleaned_input["humidity"],
                cleaned_input["fertilizer_usage"],
                cleaned_input["irrigation"],
                result["predicted_yield_qph"],
                result["total_production_q"],
                result["selected_model"],
                m.get("r2"),
                m.get("mae"),
                m.get("rmse"),
            ),
        )
        ref_id = int(cur.lastrowid)
        summary = (
            f"{cleaned_input['crop']} ({cleaned_input['district']}, {cleaned_input['season']}): "
            f"{result['predicted_yield_qph']} q/ha | Total: {result['total_production_q']} q"
        )
        conn.execute(
            "INSERT INTO Prediction_History (user_id, module_type, reference_id, summary) VALUES (?, ?, ?, ?)",
            (user_id, "Yield Prediction", ref_id, summary),
        )
        conn.commit()
        return ref_id
    finally:
        conn.close()


def save_price_prediction(
    user_id: int,
    cleaned_input: Dict[str, Any],
    result: Dict[str, Any],
    db_path: Optional[str] = None,
) -> int:
    conn = get_connection(db_path)
    try:
        m = result["metrics"]
        cur = conn.execute(
            """
            INSERT INTO Price_Predictions (
                user_id, state, district, mandi, crop, forecast_period_days,
                latest_historical_price, predicted_price, expected_trend,
                forecast_date, selected_model, mae, rmse
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                cleaned_input["state"],
                cleaned_input["district"],
                cleaned_input["mandi"],
                cleaned_input["crop"],
                cleaned_input["forecast_period"],
                result["latest_historical_price"],
                result["predicted_price"],
                result["expected_trend"],
                result["forecast_date"],
                result["selected_model"],
                m.get("mae"),
                m.get("rmse"),
            ),
        )
        ref_id = int(cur.lastrowid)
        summary = (
            f"{cleaned_input['crop']} @ {cleaned_input['mandi']}: "
            f"₹{result['predicted_price']}/q ({result['expected_trend']}) by {result['forecast_date']}"
        )
        conn.execute(
            "INSERT INTO Prediction_History (user_id, module_type, reference_id, summary) VALUES (?, ?, ?, ?)",
            (user_id, "Price Prediction", ref_id, summary),
        )
        conn.commit()
        return ref_id
    finally:
        conn.close()


def save_profit_calculation(
    user_id: int,
    result: Dict[str, Any],
    db_path: Optional[str] = None,
) -> int:
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO Profit_Calculations (
                user_id, crop, land_area_acres, land_area_ha, predicted_yield_qph,
                predicted_price_pq, total_production_q, expected_revenue,
                cultivation_cost, estimated_profit, profit_margin_pct
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                result["crop"],
                result["land_area_acres"],
                result["land_area_ha"],
                result["predicted_yield_qph"],
                result["predicted_price_pq"],
                result["total_production_q"],
                result["expected_revenue"],
                result["cultivation_cost"],
                result["estimated_profit"],
                result["profit_margin_pct"],
            ),
        )
        ref_id = int(cur.lastrowid)
        summary = (
            f"{result['crop']} ({result['land_area_acres']} ac): "
            f"Revenue ₹{result['expected_revenue']:,.0f} | Profit ₹{result['estimated_profit']:,.0f}"
        )
        conn.execute(
            "INSERT INTO Prediction_History (user_id, module_type, reference_id, summary) VALUES (?, ?, ?, ?)",
            (user_id, "Profit Calculation", ref_id, summary),
        )
        conn.commit()
        return ref_id
    finally:
        conn.close()


def save_crop_recommendation(
    user_id: int,
    cleaned_input: Dict[str, Any],
    result: Dict[str, Any],
    db_path: Optional[str] = None,
) -> int:
    conn = get_connection(db_path)
    try:
        top = result["top_crops"][0]
        cur = conn.execute(
            """
            INSERT INTO Crop_Recommendations (
                user_id, state, district, season, soil_type, land_area_acres,
                top_crop, top_estimated_profit, recommendations_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                cleaned_input["state"],
                cleaned_input["district"],
                cleaned_input["season"],
                cleaned_input["soil_type"],
                result["land_area_acres"],
                top["crop"],
                top["estimated_profit"],
                json.dumps(result["top_crops"]),
            ),
        )
        ref_id = int(cur.lastrowid)
        summary = (
            f"Top: {top['crop']} (Est. Profit ₹{top['estimated_profit']:,.0f}) "
            f"for {cleaned_input['district']}, {cleaned_input['season']}"
        )
        conn.execute(
            "INSERT INTO Prediction_History (user_id, module_type, reference_id, summary) VALUES (?, ?, ?, ?)",
            (user_id, "Crop Recommendation", ref_id, summary),
        )
        conn.commit()
        return ref_id
    finally:
        conn.close()


def get_user_dashboard_data(user_id: int, db_path: Optional[str] = None) -> Dict[str, Any]:
    """Fetch aggregated dashboard metrics and recent history for a user."""
    conn = get_connection(db_path)
    try:
        total_preds = conn.execute(
            "SELECT COUNT(*) AS cnt FROM Prediction_History WHERE user_id = ?", (user_id,)
        ).fetchone()["cnt"]

        latest_yield = conn.execute(
            "SELECT * FROM Crop_Predictions WHERE user_id = ? ORDER BY created_at DESC, id DESC LIMIT 1",
            (user_id,),
        ).fetchone()

        latest_price = conn.execute(
            "SELECT * FROM Price_Predictions WHERE user_id = ? ORDER BY created_at DESC, id DESC LIMIT 1",
            (user_id,),
        ).fetchone()

        latest_profit = conn.execute(
            "SELECT * FROM Profit_Calculations WHERE user_id = ? ORDER BY created_at DESC, id DESC LIMIT 1",
            (user_id,),
        ).fetchone()

        latest_rec = conn.execute(
            "SELECT * FROM Crop_Recommendations WHERE user_id = ? ORDER BY created_at DESC, id DESC LIMIT 1",
            (user_id,),
        ).fetchone()

        recent_history = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM Prediction_History WHERE user_id = ? ORDER BY created_at DESC, id DESC LIMIT 10",
                (user_id,),
            ).fetchall()
        ]

        yield_history = [
            dict(r)
            for r in conn.execute(
                "SELECT crop, predicted_yield_qph, total_production_q, created_at FROM Crop_Predictions "
                "WHERE user_id = ? ORDER BY created_at DESC, id DESC LIMIT 6",
                (user_id,),
            ).fetchall()
        ]

        profit_history = [
            dict(r)
            for r in conn.execute(
                "SELECT crop, expected_revenue, cultivation_cost, estimated_profit, created_at "
                "FROM Profit_Calculations WHERE user_id = ? ORDER BY created_at DESC, id DESC LIMIT 6",
                (user_id,),
            ).fetchall()
        ]

        rec_crops = []
        if latest_rec:
            try:
                rec_crops = json.loads(latest_rec["recommendations_json"])
            except Exception:
                rec_crops = []

        return {
            "total_predictions": total_preds,
            "latest_yield": dict(latest_yield) if latest_yield else None,
            "latest_price": dict(latest_price) if latest_price else None,
            "latest_profit": dict(latest_profit) if latest_profit else None,
            "recommended_crops": rec_crops,
            "recent_history": recent_history,
            "yield_history": list(reversed(yield_history)),
            "profit_history": list(reversed(profit_history)),
        }
    finally:
        conn.close()


def get_full_user_history(user_id: int, db_path: Optional[str] = None) -> Dict[str, List[Dict[str, Any]]]:
    """Fetch full user-specific prediction history across all modules."""
    conn = get_connection(db_path)
    try:
        return {
            "timeline": [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM Prediction_History WHERE user_id = ? ORDER BY created_at DESC, id DESC",
                    (user_id,),
                ).fetchall()
            ],
            "yields": [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM Crop_Predictions WHERE user_id = ? ORDER BY created_at DESC, id DESC",
                    (user_id,),
                ).fetchall()
            ],
            "prices": [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM Price_Predictions WHERE user_id = ? ORDER BY created_at DESC, id DESC",
                    (user_id,),
                ).fetchall()
            ],
            "profits": [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM Profit_Calculations WHERE user_id = ? ORDER BY created_at DESC, id DESC",
                    (user_id,),
                ).fetchall()
            ],
            "recommendations": [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM Crop_Recommendations WHERE user_id = ? ORDER BY created_at DESC, id DESC",
                    (user_id,),
                ).fetchall()
            ],
        }
    finally:
        conn.close()
