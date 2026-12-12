"""Crop Market Price Prediction using ARIMA and PyTorch LSTM on chronological splits."""

import warnings
from datetime import timedelta
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA

from config import Config
from ml.model_evaluation import compute_forecast_metrics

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


def _load_clean_price_df() -> pd.DataFrame:
    clean_path = Config.DATASET_PROCESSED_DIR / "mandi_prices_clean.csv"
    if not clean_path.exists():
        raise FileNotFoundError(
            f"Cleaned price dataset not found at {clean_path}. Run ml/train_models.py first."
        )
    df = pd.read_csv(clean_path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def _get_live_market_anchor(state: str, district: str, mandi: str, crop: str) -> Optional[Dict[str, Any]]:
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

        # For Arecanut, prefer RASHI EDI benchmark grade when available
        if crop.lower() == "arecanut":
            rashi_rows = [r for r in pool if "rashi edi" in r["market_name"].lower()]
            if rashi_rows:
                pool = rashi_rows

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
    anchor = _get_live_market_anchor(state, district, mandi, crop)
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
            l_test_pred, _, _ = _fit_and_eval_lstm(train, test, seq_len=min(8, len(train) // 2), epochs=40)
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
        for _ in range(45):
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
