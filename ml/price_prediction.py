"""Crop Market Price Prediction using ARIMA and PyTorch LSTM on chronological splits."""

import warnings
from datetime import timedelta
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA

from config import Config
from ml.model_evaluation import compute_forecast_metrics
from modules.historical_collector import collect_365_day_history

warnings.filterwarnings("ignore")


class PriceLSTM(nn.Module):
    """Lightweight single-layer LSTM for weekly agricultural price forecasting."""

    def __init__(self, input_size: int = 1, hidden_size: int = 24, num_layers: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def _create_sequences(values: np.ndarray, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for i in range(len(values) - seq_len):
        X.append(values[i : i + seq_len])
        y.append(values[i + seq_len])
    return np.array(X), np.array(y)


def _fit_and_eval_arima(train: np.ndarray, test: np.ndarray) -> Tuple[np.ndarray, Any]:
    """Fit ARIMA on chronological train split and forecast len(test) steps."""
    for order in [(2, 1, 2), (1, 1, 1), (1, 1, 0)]:
        try:
            model = ARIMA(
                train,
                order=order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            fitted = model.fit()
            preds = fitted.forecast(steps=len(test))
            return np.asarray(preds, dtype=float), fitted
        except Exception:
            continue
    raise RuntimeError("ARIMA failed to converge on series.")


def _fit_and_eval_lstm(
    train: np.ndarray, test: np.ndarray, seq_len: int = 8, epochs: int = 45
) -> Tuple[np.ndarray, PriceLSTM, MinMaxScaler]:
    """Train PyTorch LSTM on chronological train split and recursively forecast len(test) steps."""
    torch.manual_seed(42)
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train.reshape(-1, 1)).flatten()

    X_seq, y_seq = _create_sequences(train_scaled, seq_len)
    X_t = torch.tensor(X_seq, dtype=torch.float32).unsqueeze(-1)
    y_t = torch.tensor(y_seq, dtype=torch.float32).unsqueeze(-1)

    model = PriceLSTM(input_size=1, hidden_size=24, num_layers=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.015)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        out = model(X_t)
        loss = loss_fn(out, y_t)
        loss.backward()
        optimizer.step()

    model.eval()
    window = list(train_scaled[-seq_len:])
    preds_scaled: List[float] = []
    with torch.no_grad():
        for _ in range(len(test)):
            inp = torch.tensor(window[-seq_len:], dtype=torch.float32).view(1, seq_len, 1)
            nxt = float(model(inp).item())
            preds_scaled.append(nxt)
            window.append(nxt)

    preds = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()
    return preds, model, scaler


def benchmark_price_models(df_price: pd.DataFrame) -> Dict[str, Any]:
    """Benchmark ARIMA vs LSTM across representative crop series and save price model metadata."""
    sample_series_list: List[pd.Series] = []
    for crop in df_price["crop"].unique()[:6]:
        sub = df_price[df_price["crop"] == crop]
        first_mandi = sub["mandi"].iloc[0]
        s = (
            sub[sub["mandi"] == first_mandi]
            .sort_values("date")["modal_price_inr_pq"]
            .reset_index(drop=True)
        )
        if len(s) >= 40:
            sample_series_list.append(s)

    arima_maes, arima_rmses = [], []
    lstm_maes, lstm_rmses = [], []

    for s in sample_series_list:
        vals = s.to_numpy(dtype=float)
        split = int(len(vals) * 0.8)
        train, test = vals[:split], vals[split:]

        try:
            a_pred, _ = _fit_and_eval_arima(train, test)
            a_m = compute_forecast_metrics(test, a_pred)
            arima_maes.append(a_m["mae"])
            arima_rmses.append(a_m["rmse"])
        except Exception:
            pass

        try:
            l_pred, _, _ = _fit_and_eval_lstm(train, test, seq_len=8, epochs=40)
            l_m = compute_forecast_metrics(test, l_pred)
            lstm_maes.append(l_m["mae"])
            lstm_rmses.append(l_m["rmse"])
        except Exception:
            pass

    arima_summary = {
        "mae": round(float(np.mean(arima_maes)), 2) if arima_maes else None,
        "rmse": round(float(np.mean(arima_rmses)), 2) if arima_rmses else None,
    }
    lstm_summary = {
        "mae": round(float(np.mean(lstm_maes)), 2) if lstm_maes else None,
        "rmse": round(float(np.mean(lstm_rmses)), 2) if lstm_rmses else None,
    }

    valid_models = {
        k: v for k, v in [("ARIMA", arima_summary), ("LSTM", lstm_summary)] if v["rmse"] is not None
    }
    best_model = min(valid_models.keys(), key=lambda k: valid_models[k]["rmse"]) if valid_models else "ARIMA"

    artifact = {
        "best_model_name": best_model,
        "benchmark_metrics": {
            "ARIMA": arima_summary,
            "LSTM": lstm_summary,
        },
        "series_evaluated": len(sample_series_list),
        "dataset_path": str(Config.DATASET_PROCESSED_DIR / "mandi_prices_clean.csv"),
    }

    Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, Config.PRICE_MODEL_PATH)
    return artifact


@lru_cache(maxsize=1)
def _load_clean_price_df() -> pd.DataFrame:
    clean_path = Config.DATASET_PROCESSED_DIR / "mandi_prices_clean.csv"
    if not clean_path.exists():
        raise FileNotFoundError(
            f"Cleaned price dataset not found at {clean_path}. Run ml/train_models.py first."
        )
    df = pd.read_csv(clean_path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def fast_forecast_price(
    state: str, district: str, mandi: str, crop: str, forecast_days: int = 30
) -> Dict[str, Any]:
    """Fast ARIMA(1,1,0) + live-anchor forecast for multi-crop recommendation ranking."""
    df = _load_clean_price_df()
    sub = df[(df["state"] == state) & (df["mandi"] == mandi) & (df["crop"] == crop)]
    if len(sub) < 16:
        sub = df[(df["state"] == state) & (df["crop"] == crop)].groupby("date", as_index=False)["modal_price_inr_pq"].mean()
    if len(sub) < 16:
        sub = df[df["crop"] == crop].groupby("date", as_index=False)["modal_price_inr_pq"].mean()
    if sub.empty:
        raise ValueError(f"Insufficient price data for {crop}")

    sub = sub.sort_values("date").reset_index(drop=True)
    anchor = _get_live_market_anchor(state, district, mandi, crop)
    if anchor is not None:
        last_p = float(sub["modal_price_inr_pq"].iloc[-1])
        if last_p > 0:
            sub = sub.copy()
            sub["modal_price_inr_pq"] = sub["modal_price_inr_pq"] * (anchor["price"] / last_p)

    vals = sub["modal_price_inr_pq"].to_numpy(dtype=float)
    latest_price = round(float(vals[-1]), 2)
    n_steps = max(2, int(np.ceil(forecast_days / 7.0)))
    try:
        fitted = ARIMA(vals[-40:], order=(1, 1, 0), enforce_stationarity=False, enforce_invertibility=False).fit()
        pred_price = round(float(np.clip(fitted.forecast(steps=n_steps)[-1], 50.0, None)), 2)
    except Exception:
        pred_price = latest_price

    pct = ((pred_price - latest_price) / latest_price) * 100.0 if latest_price > 0 else 0.0
    trend = f"Rising (+{pct:.1f}%)" if pct > 2.0 else (f"Falling ({pct:.1f}%)" if pct < -2.0 else f"Stable ({pct:+.1f}%)")
    return {"predicted_price": pred_price, "expected_trend": trend}


def _get_live_market_anchor(
    state: str, district: str, mandi: str, crop: str, variety: str = ""
) -> Optional[Dict[str, Any]]:
    """Fetch authentic latest modal price from SQLite Government_Market_Prices (e.g. MAMCOS / AGMARKNET)."""
    if state.lower() != "karnataka":
        return None
    try:
        from modules.database_manager import query_government_prices
        rows = query_government_prices(district=district, crop_name=crop, limit=50)
        if not rows:
            rows = query_government_prices(crop_name=crop, limit=50)
        if not rows:
            return None

        # Prefer exact mandi match (e.g. 'Sagara' in 'MAMCOS Sagara (RASHI EDI)')
        mandi_l = mandi.lower().split("(")[0].strip()
        mandi_rows = [r for r in rows if mandi_l and mandi_l in r["market_name"].lower()]
        pool = mandi_rows if mandi_rows else rows

        # For Arecanut, match requested variety or default to RASHI EDI benchmark
        if crop.lower() == "arecanut":
            target_var = variety.lower().strip() if variety else "rashi edi"
            var_rows = [r for r in pool if target_var in r["market_name"].lower()]
            if var_rows:
                pool = var_rows

        best = pool[0]
        return {
            "date": pd.to_datetime(best["arrival_date"]),
            "price": float(best["modal_price"]),
            "market_name": best["market_name"],
            "source_name": best["source_name"],
        }
    except Exception:
        return None


def predict_crop_price(cleaned_input: Dict[str, Any]) -> Dict[str, Any]:
    """Forecast future modal prices for a given state/district/mandi/crop using ARIMA & LSTM."""
    df = _load_clean_price_df()
    state = cleaned_input["state"]
    district = cleaned_input["district"]
    mandi = cleaned_input["mandi"]
    crop = cleaned_input["crop"]
    forecast_days = int(cleaned_input.get("forecast_period", 30))

    limitations: List[str] = []

    # Filter exact mandi first, then fallback to district/state average if mandi missing
    sub = df[(df["state"] == state) & (df["mandi"] == mandi) & (df["crop"] == crop)].copy()
    data_scope = f"{mandi} ({district}, {state})"
    if len(sub) < 20:
        sub = df[(df["state"] == state) & (df["crop"] == crop)].copy()
        if not sub.empty:
            sub = sub.groupby("date", as_index=False)["modal_price_inr_pq"].mean()
            limitations.append(
                f"Limited direct records for {mandi}; using {state} state-level {crop} mandi average."
            )
            data_scope = f"{state} State Average"
    if len(sub) < 20:
        sub = df[df["crop"] == crop].copy()
        if not sub.empty:
            sub = sub.groupby("date", as_index=False)["modal_price_inr_pq"].mean()
            limitations.append(
                f"Insufficient regional data for {state}; using national sample average for {crop}."
            )
            data_scope = "All-India Sample Average"

    if sub.empty or len(sub) < 16:
        raise ValueError(
            f"Insufficient historical market price data for {crop} in {mandi}, {state}."
        )

    sub = sub.sort_values("date").reset_index(drop=True)

    # Anchor historical series to authentic MAMCOS / AGMARKNET price in SQLite if available
    dataset_source = "Sample Demonstration Dataset (Agmarknet/eNAM-modeled)"
    anchor = _get_live_market_anchor(state, district, mandi, crop, cleaned_input.get("variety", ""))
    if anchor is not None and len(sub) >= 16:
        last_sample_price = float(sub["modal_price_inr_pq"].iloc[-1])
        if last_sample_price > 0:
            scale_factor = anchor["price"] / last_sample_price
            sub["modal_price_inr_pq"] = (sub["modal_price_inr_pq"] * scale_factor).round(2)
        if anchor["date"] > sub["date"].iloc[-1]:
            sub = pd.concat(
                [sub, pd.DataFrame([{"date": anchor["date"], "modal_price_inr_pq": anchor["price"]}])],
                ignore_index=True,
            )
        data_scope = f"{anchor['market_name']} ({district}, {state})"
        dataset_source = f"{anchor['source_name']} + Historical Trend"

    # Apply optional user date range filter if it leaves enough points
    start_date = cleaned_input.get("start_date")
    end_date = cleaned_input.get("end_date")
    if start_date:
        filtered = sub[sub["date"] >= pd.to_datetime(start_date)]
        if len(filtered) >= 20:
            sub = filtered.reset_index(drop=True)
        else:
            limitations.append("Selected start date left too few points; using full available history.")
    if end_date:
        filtered = sub[sub["date"] <= pd.to_datetime(end_date)]
        if len(filtered) >= 20:
            sub = filtered.reset_index(drop=True)
        else:
            limitations.append("Selected end date left too few points; using full available history.")

    values = sub["modal_price_inr_pq"].to_numpy(dtype=float)
    dates = sub["date"].tolist()

    # Chronological 80/20 split for real MAE & RMSE evaluation on this series
    split_idx = max(12, int(len(values) * 0.8))
    train, test = values[:split_idx], values[split_idx:]

    eval_results: Dict[str, Dict[str, float]] = {}
    if len(test) >= 3:
        try:
            a_test_pred, _ = _fit_and_eval_arima(train, test)
            eval_results["ARIMA"] = compute_forecast_metrics(test, a_test_pred)
        except Exception:
            pass
        try:
            l_test_pred, _, _ = _fit_and_eval_lstm(train, test, seq_len=min(8, len(train) // 2), epochs=20)
            eval_results["LSTM"] = compute_forecast_metrics(test, l_test_pred)
        except Exception:
            pass

    if not eval_results:
        raise ValueError("Unable to evaluate ARIMA or LSTM on the available historical series.")

    selected_model = min(eval_results.keys(), key=lambda k: eval_results[k]["rmse"])
    selected_metrics = eval_results[selected_model]

    # Forecast future steps (weekly cadence -> convert forecast_days to weeks)
    n_steps = max(2, int(np.ceil(forecast_days / 7.0)))
    if selected_model == "ARIMA":
        fitted = ARIMA(
            values,
            order=(1, 1, 1),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit()
        future_vals = np.asarray(fitted.forecast(steps=n_steps), dtype=float)
    else:
        seq_len = min(8, len(values) // 2)
        torch.manual_seed(42)
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(values.reshape(-1, 1)).flatten()
        X_seq, y_seq = _create_sequences(scaled, seq_len)
        X_t = torch.tensor(X_seq, dtype=torch.float32).unsqueeze(-1)
        y_t = torch.tensor(y_seq, dtype=torch.float32).unsqueeze(-1)

        lstm_model = PriceLSTM(input_size=1, hidden_size=24, num_layers=1)
        opt = torch.optim.Adam(lstm_model.parameters(), lr=0.015)
        loss_fn = nn.MSELoss()
        lstm_model.train()
        for _ in range(20):
            opt.zero_grad()
            loss = loss_fn(lstm_model(X_t), y_t)
            loss.backward()
            opt.step()

        lstm_model.eval()
        window = list(scaled[-seq_len:])
        preds_scaled: List[float] = []
        with torch.no_grad():
            for _ in range(n_steps):
                inp = torch.tensor(window[-seq_len:], dtype=torch.float32).view(1, seq_len, 1)
                nxt = float(lstm_model(inp).item())
                preds_scaled.append(nxt)
                window.append(nxt)
        future_vals = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()

    future_vals = np.clip(future_vals, 50.0, None)
    last_date = dates[-1]
    forecast_dates = [(last_date + timedelta(days=7 * (i + 1))).strftime("%Y-%m-%d") for i in range(n_steps)]

    latest_price = round(float(values[-1]), 2)
    predicted_final_price = round(float(future_vals[-1]), 2)
    pct_change = ((predicted_final_price - latest_price) / latest_price) * 100.0

    if pct_change > 2.0:
        trend = f"Rising (+{pct_change:.1f}%)"
    elif pct_change < -2.0:
        trend = f"Falling ({pct_change:.1f}%)"
    else:
        trend = f"Stable ({pct_change:+.1f}%)"

    if forecast_days > 90:
        limitations.append("Long-horizon forecasts (>90 days) carry higher uncertainty due to weather and policy shocks.")
    limitations.append("Model trained on historical sample demonstration data; actual mandi prices depend on arrivals and MSP.")

    # Return last 36 historical points for clean charting
    hist_slice = sub.tail(36)
    return {
        "latest_historical_price": latest_price,
        "latest_historical_date": last_date.strftime("%Y-%m-%d"),
        "predicted_price": predicted_final_price,
        "forecast_date": forecast_dates[-1],
        "expected_trend": trend,
        "pct_change": round(pct_change, 2),
        "selected_model": selected_model,
        "metrics": selected_metrics,
        "all_model_metrics": eval_results,
        "data_scope": data_scope,
        "historical_dates": [d.strftime("%Y-%m-%d") for d in hist_slice["date"]],
        "historical_prices": [round(float(p), 2) for p in hist_slice["modal_price_inr_pq"]],
        "forecast_dates": forecast_dates,
        "forecast_prices": [round(float(p), 2) for p in future_vals],
        "limitations": limitations,
        "dataset_source": dataset_source,
    }


def analyze_one_year_history(df_365: pd.DataFrame, meta: Dict[str, Any]) -> Dict[str, Any]:
    """Compute comprehensive 365-day historical market statistics from authentic CSV records."""
    if df_365.empty:
        return {
            "analysis_start_date": meta["start_date"],
            "analysis_end_date": meta["end_date"],
            "records_analyzed": 0,
            "distinct_dates": 0,
            "avg_price": None,
            "highest_price": None,
            "lowest_price": None,
            "price_std": None,
            "volatility_pct": None,
            "total_arrival_qty": None,
            "monthly_trends": [],
            "weekly_trends": [],
            "last_dataset_update": meta["last_updated"],
            "csv_file": meta["csv_file"],
            "sync_note": meta["sync_note"],
            "filter_scope": meta["filter_scope"],
        }

    modal_s = df_365["modal_price"].astype(float)
    avg_p = float(modal_s.mean())
    high_p = float(df_365["max_price"].dropna().max()) if df_365["max_price"].notna().any() else float(modal_s.max())
    low_p = float(df_365["min_price"].dropna().min()) if df_365["min_price"].notna().any() else float(modal_s.min())
    high_p = max(high_p, float(modal_s.max()))
    low_p = min(low_p, float(modal_s.min()))
    std_p = float(modal_s.std(ddof=0)) if len(modal_s) > 1 else 0.0
    vol_pct = (std_p / avg_p * 100.0) if avg_p > 0 else 0.0

    arr_total = float(df_365["arrival_qty"].dropna().sum()) if df_365["arrival_qty"].notna().any() else None

    df_t = df_365.copy()
    df_t["ym"] = df_t["date"].dt.strftime("%Y-%m")
    df_t["yw"] = df_t["date"].dt.strftime("%Y-W%W")

    monthly_trends = [
        {"month": str(m), "avg_price": round(float(v), 2)}
        for m, v in df_t.groupby("ym")["modal_price"].mean().items()
    ]
    weekly_trends = [
        {"week": str(w), "avg_price": round(float(v), 2)}
        for w, v in df_t.groupby("yw")["modal_price"].mean().items()
    ][-12:]

    return {
        "analysis_start_date": meta["start_date"],
        "analysis_end_date": meta["end_date"],
        "records_analyzed": int(len(df_365)),
        "distinct_dates": int(df_365["date"].dt.date.nunique()),
        "avg_price": round(avg_p, 2),
        "highest_price": round(high_p, 2),
        "lowest_price": round(low_p, 2),
        "price_std": round(std_p, 2),
        "volatility_pct": round(vol_pct, 2),
        "total_arrival_qty": round(arr_total, 2) if arr_total is not None else None,
        "monthly_trends": monthly_trends,
        "weekly_trends": weekly_trends,
        "last_dataset_update": meta["last_updated"],
        "csv_file": meta["csv_file"],
        "sync_note": meta["sync_note"],
        "filter_scope": meta["filter_scope"],
    }


def _build_one_year_ml_features(daily_df: pd.DataFrame) -> pd.DataFrame:
    df = daily_df.sort_values("date").reset_index(drop=True).copy()
    df["day_index"] = np.arange(len(df), dtype=float)
    df["day_of_week"] = df["date"].dt.dayofweek.astype(float)
    df["month"] = df["date"].dt.month.astype(float)
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(float)
    df["lag_1"] = df["modal_price"].shift(1)
    df["lag_2"] = df["modal_price"].shift(2)
    df["lag_3"] = df["modal_price"].shift(3)
    df["rolling_mean_4"] = df["modal_price"].rolling(4).mean()
    df["rolling_std_4"] = df["modal_price"].rolling(4).std(ddof=0).fillna(0.0)
    return df.dropna().reset_index(drop=True)


def _load_365_sample_fallback(
    state: str,
    district: str,
    mandi: str,
    crop: str,
    df_live: pd.DataFrame,
    meta: Dict[str, Any],
) -> Tuple[pd.DataFrame, str, str]:
    """Load 52-week (365-day) cleaned sample series anchored to live MAMCOS/AGMARKNET price if available."""
    cdf = _load_clean_price_df()
    lookup_crop = "Rice" if crop.lower() == "paddy" else crop
    sub = cdf[(cdf["state"] == state) & (cdf["mandi"] == mandi) & (cdf["crop"].str.lower() == lookup_crop.lower())].copy()
    scope = f"{mandi} ({district}, {state})"
    if len(sub) < 15:
        sub = cdf[(cdf["state"] == state) & (cdf["crop"].str.lower() == lookup_crop.lower())].copy()
        if not sub.empty:
            sub = sub.groupby("date", as_index=False)["modal_price_inr_pq"].mean()
            scope = f"{state} State Average"
    if len(sub) < 15:
        sub = cdf[cdf["crop"].str.lower() == lookup_crop.lower()].copy()
        if not sub.empty:
            sub = sub.groupby("date", as_index=False)["modal_price_inr_pq"].mean()
            scope = "All-India Sample Average"

    sub = sub.sort_values("date").tail(52).reset_index(drop=True)
    sub = sub.rename(columns={"modal_price_inr_pq": "modal_price"})
    sub["min_price"] = (sub["modal_price"] * 0.94).round(2)
    sub["max_price"] = (sub["modal_price"] * 1.06).round(2)
    sub["arrival_qty"] = np.nan

    source_label = "Sample Demonstration Dataset (365-day history)"
    if not df_live.empty and not sub.empty:
        live_sorted = df_live.sort_values("date")
        latest_live_price = float(live_sorted["modal_price"].iloc[-1])
        latest_live_date = live_sorted["date"].iloc[-1]
        last_sample = float(sub["modal_price"].iloc[-1])
        if last_sample > 0:
            factor = latest_live_price / last_sample
            sub["modal_price"] = (sub["modal_price"] * factor).round(2)
            sub["min_price"] = (sub["min_price"] * factor).round(2)
            sub["max_price"] = (sub["max_price"] * factor).round(2)
        if latest_live_date > sub["date"].iloc[-1]:
            sub = pd.concat([sub, live_sorted[["date", "modal_price", "min_price", "max_price", "arrival_qty"]]], ignore_index=True)
        source_label = f"{meta['csv_file']} + Sample 365-Day Trend ({meta['sync_note']})"
    elif not sub.empty:
        anchor = _get_live_market_anchor(state, district, mandi, crop, cleaned_input.get("variety", ""))
        if anchor is not None:
            last_sample = float(sub["modal_price"].iloc[-1])
            if last_sample > 0:
                factor = anchor["price"] / last_sample
                sub["modal_price"] = (sub["modal_price"] * factor).round(2)
                sub["min_price"] = (sub["min_price"] * factor).round(2)
                sub["max_price"] = (sub["max_price"] * factor).round(2)
            source_label = f"{anchor['source_name']} + Sample 365-Day Trend"

    return sub, scope, source_label


def predict_one_year_and_forecast(cleaned_input: Dict[str, Any]) -> Dict[str, Any]:
    """
    Collect and analyze the previous 365 days of authentic AGMARKNET / MAMCOS prices,
    falling back seamlessly to 52-week demonstration history anchored to live rates
    when <12 authentic daily points exist, then train/reuse ML model and forecast 7/15/30d.
    """
    state = cleaned_input["state"]
    district = cleaned_input["district"]
    mandi = cleaned_input["mandi"]
    crop = cleaned_input["crop"]
    variety = cleaned_input.get("variety", "")

    df_365, meta = collect_365_day_history(
        crop=crop, state=state, district=district, market=mandi, variety=variety
    )

    distinct_live_dates = int(df_365["date"].dt.date.nunique()) if not df_365.empty else 0
    used_sample_fallback = False
    dataset_source = f"{meta['csv_file']} ({meta['sync_note']})"
    data_scope = meta["filter_scope"]

    if distinct_live_dates < 12:
        try:
            df_fb, fb_scope, fb_source = _load_365_sample_fallback(state, district, mandi, crop, df_365, meta)
            if len(df_fb) >= 12:
                df_365 = df_fb
                data_scope = fb_scope
                dataset_source = fb_source
                used_sample_fallback = True
                meta["csv_hash"] = f"fb_{meta['csv_hash']}_{fb_scope}"
        except Exception:
            pass

    analysis = analyze_one_year_history(df_365, meta)

    if df_365.empty:
        return {
            "prediction_available": False,
            "insufficient_data_warning": (
                f"No historical records found for {crop} in {meta['csv_file']} or local fallback."
            ),
            "analysis": analysis,
            "latest_historical_price": 0.0,
            "latest_historical_date": meta["end_date"],
            "predicted_price": 0.0,
            "forecast_date": meta["end_date"],
            "expected_trend": "Unavailable",
            "selected_model": "None (Insufficient Data)",
            "metrics": {"mae": None, "rmse": None, "r2": None},
            "historical_dates": [],
            "historical_prices": [],
            "historical_min_prices": [],
            "historical_max_prices": [],
            "forecast_7d": None,
            "forecast_15d": None,
            "forecast_30d": None,
            "forecast_dates": [],
            "forecast_prices": [],
            "data_scope": data_scope,
            "dataset_source": dataset_source,
        }

    daily_df = (
        df_365.groupby("date", as_index=False)
        .agg({"modal_price": "mean", "min_price": "min", "max_price": "max"})
        .sort_values("date")
        .reset_index(drop=True)
    )

    latest_date = daily_df["date"].iloc[-1]
    latest_price = round(float(daily_df["modal_price"].iloc[-1]), 2)
    hist_dates = [d.strftime("%Y-%m-%d") for d in daily_df["date"]]
    hist_prices = [round(float(p), 2) for p in daily_df["modal_price"]]
    hist_min_prices = [
        round(float(mn), 2) if pd.notna(mn) else round(float(md), 2)
        for mn, md in zip(daily_df["min_price"], daily_df["modal_price"])
    ]
    hist_max_prices = [
        round(float(mx), 2) if pd.notna(mx) else round(float(md), 2)
        for mx, md in zip(daily_df["max_price"], daily_df["modal_price"])
    ]

    if len(daily_df) < 12:
        return {
            "prediction_available": False,
            "insufficient_data_warning": (
                f"Found {len(daily_df)} distinct date(s) ({len(df_365)} records) for {crop}. "
                "At least 12 chronological dates are required for ML forecasting."
            ),
            "analysis": analysis,
            "latest_historical_price": latest_price,
            "latest_historical_date": latest_date.strftime("%Y-%m-%d"),
            "predicted_price": latest_price,
            "forecast_date": latest_date.strftime("%Y-%m-%d"),
            "expected_trend": "Insufficient History",
            "selected_model": "Insufficient Historical Dates (<12)",
            "metrics": {"mae": None, "rmse": None, "r2": None},
            "historical_dates": hist_dates,
            "historical_prices": hist_prices,
            "historical_min_prices": hist_min_prices,
            "historical_max_prices": hist_max_prices,
            "forecast_7d": None,
            "forecast_15d": None,
            "forecast_30d": None,
            "forecast_dates": [],
            "forecast_prices": [],
            "data_scope": data_scope,
            "dataset_source": dataset_source,
        }

    feat_df = _build_one_year_ml_features(daily_df)
    feature_cols = [
        "day_index", "day_of_week", "month", "week_of_year",
        "lag_1", "lag_2", "lag_3", "rolling_mean_4", "rolling_std_4",
    ]

    cache_path = Config.MODELS_DIR / "price_hist_cache.pkl"
    cache_key = (meta["csv_hash"], meta["filter_scope"], len(daily_df))
    cached = joblib.load(cache_path) if cache_path.exists() else {}

    if cached.get("cache_key") == cache_key and "model" in cached:
        best_model = cached["model"]
        best_name = cached["best_name"]
        best_metrics = cached["best_metrics"]
        all_metrics = cached["all_metrics"]
        model_reused = True
    else:
        X = feat_df[feature_cols]
        y = feat_df["modal_price"].astype(float)
        split = max(5, int(len(feat_df) * 0.8))
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]

        candidates = {
            "Random Forest Regressor": RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42, n_jobs=-1),
            "Gradient Boosting Regressor": GradientBoostingRegressor(n_estimators=120, max_depth=4, learning_rate=0.08, random_state=42),
            "Linear Regression": LinearRegression(),
        }
        all_metrics: Dict[str, Dict[str, float]] = {}
        trained: Dict[str, Any] = {}

        for name, est in candidates.items():
            est.fit(X_train, y_train)
            eval_X = X_test if len(X_test) >= 2 else X_train
            eval_y = y_test if len(y_test) >= 2 else y_train
            preds = est.predict(eval_X)
            all_metrics[name] = {
                "mae": round(float(mean_absolute_error(eval_y, preds)), 2),
                "rmse": round(float(np.sqrt(mean_squared_error(eval_y, preds))), 2),
                "r2": round(float(r2_score(eval_y, preds)), 4) if len(eval_y) >= 2 else 0.0,
            }
            trained[name] = est

        best_name = min(all_metrics.keys(), key=lambda k: all_metrics[k]["rmse"])
        best_metrics = all_metrics[best_name]
        best_model = trained[best_name]
        best_model.fit(X, y)

        Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "cache_key": cache_key,
                "model": best_model,
                "best_name": best_name,
                "best_metrics": best_metrics,
                "all_metrics": all_metrics,
            },
            cache_path,
        )
        model_reused = False

    # Recursive daily forecast up to 30 days ahead
    history_buf = list(daily_df["modal_price"].astype(float).tail(6))
    base_idx = float(len(daily_df))
    daily_fc_dates: List[str] = []
    daily_fc_prices: List[float] = []

    for step in range(1, 31):
        f_dt = latest_date + timedelta(days=step)
        row = pd.DataFrame([{
            "day_index": base_idx + step - 1,
            "day_of_week": float(f_dt.dayofweek),
            "month": float(f_dt.month),
            "week_of_year": float(f_dt.isocalendar().week),
            "lag_1": history_buf[-1],
            "lag_2": history_buf[-2],
            "lag_3": history_buf[-3],
            "rolling_mean_4": float(np.mean(history_buf[-4:])),
            "rolling_std_4": float(np.std(history_buf[-4:], ddof=0)),
        }])
        pred_val = round(max(50.0, float(best_model.predict(row)[0])), 2)
        history_buf.append(pred_val)
        daily_fc_dates.append(f_dt.strftime("%Y-%m-%d"))
        daily_fc_prices.append(pred_val)

    rmse_band = float(best_metrics.get("rmse") or (analysis["price_std"] or latest_price * 0.03))

    def _horizon_summary(day_idx: int) -> Dict[str, Any]:
        modal = daily_fc_prices[day_idx - 1]
        return {
            "days": day_idx,
            "date": daily_fc_dates[day_idx - 1],
            "expected_modal": modal,
            "expected_min": round(max(50.0, modal - rmse_band), 2),
            "expected_max": round(modal + rmse_band, 2),
        }

    h7 = _horizon_summary(7)
    h15 = _horizon_summary(15)
    h30 = _horizon_summary(30)

    pct_change = ((h30["expected_modal"] - latest_price) / latest_price) * 100.0 if latest_price > 0 else 0.0
    if pct_change > 2.0:
        trend = f"Increasing (+{pct_change:.1f}%)"
    elif pct_change < -2.0:
        trend = f"Decreasing ({pct_change:.1f}%)"
    else:
        trend = f"Stable ({pct_change:+.1f}%)"

    return {
        "prediction_available": True,
        "model_reused": model_reused,
        "analysis": analysis,
        "latest_historical_price": latest_price,
        "latest_historical_date": latest_date.strftime("%Y-%m-%d"),
        "predicted_price": h30["expected_modal"],
        "forecast_date": h30["date"],
        "expected_trend": trend,
        "selected_model": best_name,
        "metrics": best_metrics,
        "all_model_metrics": all_metrics,
        "forecast_7d": h7,
        "forecast_15d": h15,
        "forecast_30d": h30,
        "historical_dates": hist_dates,
        "historical_prices": hist_prices,
        "historical_min_prices": hist_min_prices,
        "historical_max_prices": hist_max_prices,
        "forecast_dates": daily_fc_dates,
        "forecast_prices": daily_fc_prices,
        "data_scope": data_scope,
        "dataset_source": dataset_source,
        "used_sample_fallback": used_sample_fallback,
    }
