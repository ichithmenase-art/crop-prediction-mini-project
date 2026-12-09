"""Karnataka 7 / 15 / 30-day Crop Price Prediction using Random Forest Regression."""

from datetime import timedelta
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from config import Config
from modules.database_manager import query_government_prices


def _build_lag_features(series_df: pd.DataFrame) -> pd.DataFrame:
    df = series_df.sort_values("date").reset_index(drop=True).copy()
    df["lag_1"] = df["modal_price"].shift(1)
    df["lag_2"] = df["modal_price"].shift(2)
    df["lag_3"] = df["modal_price"].shift(3)
    df["rolling_mean_4"] = df["modal_price"].rolling(4).mean()
    df["month"] = df["date"].dt.month
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    return df.dropna().reset_index(drop=True)


def _load_price_series(
    district: str,
    crop_name: str,
    market_name: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Load authentic government records first; fall back to clearly labeled experimental sample data only if needed."""
    gov_rows = query_government_prices(
        district=district, crop_name=crop_name, market_name=market_name, limit=500, db_path=db_path
    )
    if len(gov_rows) < 15:
        # Try statewide government records for the same crop
        gov_rows = query_government_prices(crop_name=crop_name, limit=500, db_path=db_path)

    if len(gov_rows) >= 15:
        df = pd.DataFrame(gov_rows)
        df["date"] = pd.to_datetime(df["arrival_date"], errors="coerce")
        df = df.dropna(subset=["date", "modal_price"]).sort_values("date")
        df = df.groupby("date", as_index=False)["modal_price"].mean()
        return {
            "df": df,
            "is_government": True,
            "data_basis": "Authentic Government Market Data (AGMARKNET / SQLite)",
        }

    # Fallback to local cleaned sample dataset ONLY with explicit experimental label
    clean_path = Config.DATASET_PROCESSED_DIR / "mandi_prices_clean.csv"
    if clean_path.exists():
        cdf = pd.read_csv(clean_path)
        cdf["date"] = pd.to_datetime(cdf["date"], errors="coerce")
        # Map "Paddy" -> "Rice" if needed for lookup
        lookup_crop = "Rice" if crop_name.lower() == "paddy" else crop_name
        sub = cdf[(cdf["state"] == "Karnataka") & (cdf["district"].str.lower() == district.lower()) & (cdf["crop"].str.lower() == lookup_crop.lower())]
        if len(sub) < 15:
            sub = cdf[(cdf["state"] == "Karnataka") & (cdf["crop"].str.lower() == lookup_crop.lower())]
        if len(sub) >= 15:
            sub = sub.groupby("date", as_index=False)["modal_price_inr_pq"].mean()
            sub = sub.rename(columns={"modal_price_inr_pq": "modal_price"})
            return {
                "df": sub.sort_values("date"),
                "is_government": False,
                "data_basis": "Experimental Estimate (Sample Demonstration History — no live government records for this pair yet)",
            }

    return {
        "df": pd.DataFrame(),
        "is_government": False,
        "data_basis": "Insufficient historical data",
    }


def predict_karnataka_price_horizons(
    district: str,
    crop_name: str,
    market_name: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Train/evaluate Random Forest Regressor on available historical prices and
    forecast 7-day, 15-day, and 30-day modal prices with confidence range.
    """
    loaded = _load_price_series(district, crop_name, market_name, db_path=db_path)
    df = loaded["df"]

    if df.empty or len(df) < 15:
        return {
            "available": False,
            "district": district,
            "crop_name": crop_name,
            "market_name": market_name or "District APMC",
            "data_basis": loaded["data_basis"],
            "is_government": loaded["is_government"],
            "message": (
                f"Prediction unavailable for {crop_name} in {district}: "
                "insufficient historical government or demonstration market price records (need at least 15 data points)."
            ),
        }

    feat_df = _build_lag_features(df)
    if len(feat_df) < 10:
        return {
            "available": False,
            "district": district,
            "crop_name": crop_name,
            "message": "Prediction unavailable: series too short after lag feature construction.",
        }

    feature_cols = ["lag_1", "lag_2", "lag_3", "rolling_mean_4", "month", "week_of_year"]
    X = feat_df[feature_cols]
    y = feat_df["modal_price"]

    # Chronological 80/20 validation split
    split = max(6, int(len(feat_df) * 0.8))
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    model = RandomForestRegressor(n_estimators=120, max_depth=8, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    if len(X_test) >= 2:
        val_preds = model.predict(X_test)
        mae = round(float(mean_absolute_error(y_test, val_preds)), 2)
        rmse = round(float(np.sqrt(mean_squared_error(y_test, val_preds))), 2)
    else:
        in_preds = model.predict(X_train)
        mae = round(float(mean_absolute_error(y_train, in_preds)), 2)
        rmse = round(float(np.sqrt(mean_squared_error(y_train, in_preds))), 2)

    # Refit on full available history and save model artifact
    model.fit(X, y)
    Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": feature_cols, "mae": mae, "rmse": rmse}, Config.MODELS_DIR / "price_prediction_model.pkl")

    # Recursive weekly steps (1 week ~ 7d, 2 weeks ~ 15d, 4 weeks ~ 30d)
    history_prices = list(df["modal_price"].astype(float).tail(6))
    last_date = df["date"].iloc[-1]
    forecasts: List[float] = []

    for step in range(1, 5):
        future_dt = last_date + timedelta(days=7 * step)
        row = pd.DataFrame([{
            "lag_1": history_prices[-1],
            "lag_2": history_prices[-2],
            "lag_3": history_prices[-3],
            "rolling_mean_4": float(np.mean(history_prices[-4:])),
            "month": future_dt.month,
            "week_of_year": int(future_dt.isocalendar().week),
        }])
        pred_val = max(50.0, float(model.predict(row)[0]))
        forecasts.append(round(pred_val, 2))
        history_prices.append(pred_val)

    current_price = round(float(df["modal_price"].iloc[-1]), 2)
    p7 = forecasts[0]
    p15 = forecasts[1]
    p30 = forecasts[3]

    pct_30 = ((p30 - current_price) / current_price) * 100.0
    if pct_30 > 2.0:
        trend = "Increasing"
    elif pct_30 < -2.0:
        trend = "Decreasing"
    else:
        trend = "Stable"

    hist_tail = df.tail(30)
    return {
        "available": True,
        "district": district,
        "crop_name": crop_name,
        "market_name": market_name or "District APMC",
        "current_modal_price": current_price,
        "latest_date": last_date.strftime("%Y-%m-%d"),
        "forecast_7d": p7,
        "forecast_15d": p15,
        "forecast_30d": p30,
        "trend": trend,
        "pct_change_30d": round(pct_30, 2),
        "confidence_mae": mae,
        "confidence_rmse": rmse,
        "model_name": "Random Forest Regressor (Scikit-learn)",
        "is_government": loaded["is_government"],
        "data_basis": loaded["data_basis"],
        "historical_dates": [d.strftime("%Y-%m-%d") for d in hist_tail["date"]],
        "historical_prices": [round(float(v), 2) for v in hist_tail["modal_price"]],
        "forecast_dates": [
            (last_date + timedelta(days=7)).strftime("%Y-%m-%d"),
            (last_date + timedelta(days=15)).strftime("%Y-%m-%d"),
            (last_date + timedelta(days=30)).strftime("%Y-%m-%d"),
        ],
        "forecast_prices": [p7, p15, p30],
    }
