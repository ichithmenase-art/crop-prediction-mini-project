"""Authentic Indian Government agricultural market data integration (AGMARKNET / data.gov.in / e-NAM)."""

import csv
import io
import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import requests

from config import Config
from modules.database_manager import get_app_setting

logger = logging.getLogger(__name__)

# Official data.gov.in Agmarknet Daily Market Prices resource ID
DATA_GOV_AGMARKNET_URL = "https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070"


def _normalize_date(raw_date: str) -> str:
    raw = str(raw_date).strip()
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%d-%b-%Y"):
        try:
            return datetime.strptime(raw, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return raw


def fetch_agmarknet_karnataka_prices(
    api_key: Optional[str] = None,
    district: Optional[str] = None,
    commodity: Optional[str] = None,
    limit: int = 200,
    timeout: int = 8,
    db_path: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], str, str]:
    """
    Fetch authentic daily market prices for Karnataka from data.gov.in (AGMARKNET).

    Returns: (records, status_code, human_message)
    Never fabricates government prices when API key or live data is unavailable.
    """
    saved_key = get_app_setting("DATA_GOV_IN_API_KEY", db_path=db_path) or ""
    key = (api_key or os.environ.get("DATA_GOV_IN_API_KEY") or Config.DATA_GOV_IN_API_KEY or saved_key or "").strip()
    if not key:
        return (
            [],
            "NO_API_KEY",
            "DATA_GOV_IN_API_KEY is not configured. Set it to sync live AGMARKNET prices, or import an official AGMARKNET/e-NAM CSV.",
        )

    params: Dict[str, Any] = {
        "api-key": key,
        "format": "json",
        "limit": limit,
        "filters[state]": "Karnataka",
    }
    if district:
        params["filters[district]"] = district
    if commodity:
        params["filters[commodity]"] = commodity

    try:
        resp = requests.get(DATA_GOV_AGMARKNET_URL, params=params, timeout=timeout)
        if resp.status_code == 401 or resp.status_code == 403:
            return [], "AUTH_ERROR", "Invalid or unauthorized DATA_GOV_IN_API_KEY."
        if resp.status_code != 200:
            return [], "API_ERROR", f"data.gov.in returned HTTP {resp.status_code}."

        payload = resp.json()
        raw_records = payload.get("records", [])
        normalized: List[Dict[str, Any]] = []
        for r in raw_records:
            try:
                modal_val = float(r.get("modal_price", 0))
            except (TypeError, ValueError):
                continue
            if modal_val <= 0:
                continue

            normalized.append({
                "state": r.get("state", "Karnataka"),
                "district": r.get("district", ""),
                "market_name": r.get("market", ""),
                "crop_name": r.get("commodity", ""),
                "arrival_date": _normalize_date(r.get("arrival_date", "")),
                "min_price": float(r["min_price"]) if r.get("min_price") not in (None, "") else None,
                "max_price": float(r["max_price"]) if r.get("max_price") not in (None, "") else None,
                "modal_price": modal_val,
                "arrival_qty": None,
                "source_name": "AGMARKNET (data.gov.in Live API)",
                "is_government_verified": 1,
            })

        return normalized, "OK", f"Fetched {len(normalized)} authentic AGMARKNET records."
    except requests.Timeout:
        return [], "TIMEOUT", "Timed out connecting to data.gov.in AGMARKNET API."
    except Exception as exc:
        logger.warning("AGMARKNET fetch failed: %s", exc)
        return [], "API_ERROR", f"Unable to reach data.gov.in API: {exc}"


def parse_agmarknet_csv(file_content: str, source_label: str = "AGMARKNET Official CSV Upload") -> List[Dict[str, Any]]:
    """Parse an official AGMARKNET / e-NAM / DES CSV export into normalized records."""
    reader = csv.DictReader(io.StringIO(file_content))
    records: List[Dict[str, Any]] = []
    for row in reader:
        lower = {k.strip().lower(): (v.strip() if v is not None else "") for k, v in row.items() if k}
        crop = lower.get("commodity") or lower.get("crop") or lower.get("crop_name") or ""
        district = lower.get("district") or lower.get("district name") or ""
        market = lower.get("market") or lower.get("market name") or lower.get("market_name") or ""
        state = lower.get("state") or "Karnataka"
        arrival_date = _normalize_date(lower.get("arrival_date") or lower.get("price date") or lower.get("date") or "")
        modal_raw = lower.get("modal_price") or lower.get("modal price (rs./quintal)") or lower.get("modal price") or ""
        min_raw = lower.get("min_price") or lower.get("min price (rs./quintal)") or lower.get("min price") or ""
        max_raw = lower.get("max_price") or lower.get("max price (rs./quintal)") or lower.get("max price") or ""
        qty_raw = lower.get("arrival_qty") or lower.get("arrivals (tonnes)") or ""

        try:
            modal_val = float(modal_raw)
        except (TypeError, ValueError):
            continue
        if modal_val <= 0 or not crop or not district or not market or not arrival_date:
            continue

        def _opt_float(val: str) -> Optional[float]:
            try:
                return float(val) if val != "" else None
            except ValueError:
                return None

        records.append({
            "state": state,
            "district": district,
            "market_name": market,
            "crop_name": crop,
            "arrival_date": arrival_date,
            "min_price": _opt_float(min_raw),
            "max_price": _opt_float(max_raw),
            "modal_price": modal_val,
            "arrival_qty": _opt_float(qty_raw),
            "source_name": source_label,
            "is_government_verified": 1,
        })
    return records
