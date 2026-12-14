"""365-day historical price collector for AGMARKNET (all crops) and MAMCOS (Arecanut)."""

import csv
import hashlib
import logging
import os
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lxml.html
import pandas as pd
import requests

from config import BASE_DIR, Config
from modules.database_manager import get_app_setting, query_government_prices
from modules.government_data import DATA_GOV_AGMARKNET_URL, parse_agmarknet_csv

logger = logging.getLogger(__name__)

HIST_DIR = BASE_DIR / "data" / "historical_prices"
AGMARKNET_CSV = HIST_DIR / "agmarknet_prices.csv"
MAMCOS_CSV = HIST_DIR / "mamcos_arecanut_prices.csv"
MAMCOS_URL = "https://mamcos.info/public/areca-market-rates"

CSV_COLUMNS = [
    "date", "state", "district", "market", "crop", "variety",
    "min_price", "max_price", "modal_price", "arrival_qty", "source",
]

# Branch -> District mapping for MAMCOS Karnataka branches
MAMCOS_BRANCH_DISTRICT = {
    "shivamogga": "Shivamogga",
    "sagara": "Shivamogga",
    "hosanagara": "Shivamogga",
    "shikaripura": "Shivamogga",
    "bhadravathi": "Shivamogga",
    "thirthahalli": "Shivamogga",
    "soraba": "Shivamogga",
    "koppa": "Chikkamagaluru",
    "birur": "Chikkamagaluru",
    "tarikere": "Chikkamagaluru",
    "sringeri": "Chikkamagaluru",
    "jayapura": "Chikkamagaluru",
    "channagiri": "Davanagere",
}


def _clean_num(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = str(val).replace("₹", "").replace(",", "").strip()
    if s in ("", "-", "None", "nan"):
        return None
    try:
        num = float(s)
        return num if num > 0 else None
    except ValueError:
        return None


def _normalize_row(row: Dict[str, Any], default_source: str) -> Optional[Dict[str, Any]]:
    modal = _clean_num(row.get("modal_price"))
    dt = str(row.get("date") or row.get("arrival_date") or "").strip()
    crop = str(row.get("crop") or row.get("crop_name") or "").strip()
    if not dt or not crop or modal is None:
        return None

    return {
        "date": dt[:10],
        "state": str(row.get("state") or "Karnataka").strip(),
        "district": str(row.get("district") or "Karnataka State Report").strip(),
        "market": str(row.get("market") or row.get("market_name") or "APMC").strip(),
        "crop": crop,
        "variety": str(row.get("variety") or "Standard").strip(),
        "min_price": _clean_num(row.get("min_price")) or "",
        "max_price": _clean_num(row.get("max_price")) or "",
        "modal_price": round(modal, 2),
        "arrival_qty": _clean_num(row.get("arrival_qty")) or "",
        "source": str(row.get("source") or row.get("source_name") or default_source).strip(),
    }


def _merge_into_csv(csv_path: Path, new_rows: List[Dict[str, Any]]) -> int:
    """Merge records into CSV without creating duplicates on (date, state, district, market, crop, variety)."""
    HIST_DIR.mkdir(parents=True, exist_ok=True)
    existing: List[Dict[str, Any]] = []
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            existing = list(csv.DictReader(f))

    seen = {
        (
            r.get("date", ""), r.get("state", "").lower(), r.get("district", "").lower(),
            r.get("market", "").lower(), r.get("crop", "").lower(), r.get("variety", "").lower(),
        )
        for r in existing
    }

    added = 0
    for r in new_rows:
        key = (
            r["date"], r["state"].lower(), r["district"].lower(),
            r["market"].lower(), r["crop"].lower(), r["variety"].lower(),
        )
        if key not in seen:
            existing.append(r)
            seen.add(key)
            added += 1

    if added > 0 or not csv_path.exists():
        existing.sort(key=lambda x: x.get("date", ""))
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(existing)
    return added


def fetch_live_mamcos_arecanut(timeout: int = 8) -> Tuple[List[Dict[str, Any]], bool, str]:
    """Fetch live published Arecanut rates from mamcos.info."""
    try:
        resp = requests.get(MAMCOS_URL, timeout=timeout)
        if resp.status_code != 200:
            return [], False, f"MAMCOS returned HTTP {resp.status_code}"

        doc = lxml.html.fromstring(resp.text)
        tables = doc.xpath("//table")
        records: List[Dict[str, Any]] = []

        for tbl in tables:
            # Find closest preceding heading/card text containing branch & date
            preceding = tbl.xpath("preceding::*[self::h2 or self::h3 or self::h4 or self::h5 or self::p or self::div]")
            header_text = " ".join(" ".join(el.text_content().split()) for el in preceding[-4:])

            # Extract date like '12-December-2026' or '12 Dec 2026'
            iso_date = date.today().isoformat()
            m_dt = re.search(r"(\d{1,2})[-/\s]+([A-Za-z]+|\d{1,2})[-/\s]+(20\d{2})", header_text)
            if m_dt:
                raw_d = f"{m_dt.group(1)}-{m_dt.group(2)}-{m_dt.group(3)}"
                for fmt in ("%d-%B-%Y", "%d-%b-%Y", "%d-%m-%Y"):
                    try:
                        iso_date = datetime.strptime(raw_d, fmt).strftime("%Y-%m-%d")
                        break
                    except ValueError:
                        continue

            # Identify branch & district
            branch = "Shivamogga"
            district = "Shivamogga"
            for b_key, d_name in MAMCOS_BRANCH_DISTRICT.items():
                if b_key in header_text.lower():
                    branch = b_key.title()
                    district = d_name
                    break

            for tr in tbl.xpath(".//tr")[1:]:
                cells = [" ".join(c.text_content().split()) for c in tr.xpath("./td|./th")]
                if len(cells) < 4:
                    continue
                raw_var = cells[0]
                # Extract English variety name if bilingual (e.g. 'ರಾಶಿ ಇಡಿ RASHI EDI')
                ascii_parts = re.findall(r"[A-Za-z0-9 ]+", raw_var)
                variety = " ".join(p.strip() for p in ascii_parts if p.strip()) or raw_var
                min_p = _clean_num(cells[1])
                max_p = _clean_num(cells[2])
                avg_p = _clean_num(cells[3])
                if avg_p is None:
                    continue

                norm = _normalize_row(
                    {
                        "date": iso_date,
                        "state": "Karnataka",
                        "district": district,
                        "market": f"MAMCOS {branch}",
                        "crop": "Arecanut",
                        "variety": variety,
                        "min_price": min_p,
                        "max_price": max_p,
                        "modal_price": avg_p,
                        "source": "MAMCOS Official Live Rates (mamcos.info)",
                    },
                    "MAMCOS Official Live Rates (mamcos.info)",
                )
                if norm:
                    records.append(norm)

        return records, True, f"Fetched {len(records)} live MAMCOS Arecanut records."
    except Exception as exc:
        logger.info("Live MAMCOS fetch failed (%s); using stored CSV.", exc)
        return [], False, f"MAMCOS offline/unreachable ({exc})"


def fetch_live_agmarknet_history(
    crop: str,
    state: str = "Karnataka",
    district: Optional[str] = None,
    limit: int = 500,
    timeout: int = 8,
) -> Tuple[List[Dict[str, Any]], bool, str]:
    """Fetch available historical records from data.gov.in AGMARKNET API if API key is configured."""
    saved_key = get_app_setting("DATA_GOV_IN_API_KEY") or ""
    key = (os.environ.get("DATA_GOV_IN_API_KEY") or Config.DATA_GOV_IN_API_KEY or saved_key or "").strip()
    if not key:
        return [], False, "No DATA_GOV_IN_API_KEY configured; using stored AGMARKNET CSV."

    params: Dict[str, Any] = {
        "api-key": key,
        "format": "json",
        "limit": limit,
        "filters[state]": state,
        "filters[commodity]": crop,
    }
    if district:
        params["filters[district]"] = district

    try:
        resp = requests.get(DATA_GOV_AGMARKNET_URL, params=params, timeout=timeout)
        if resp.status_code != 200:
            return [], False, f"data.gov.in returned HTTP {resp.status_code}"
        raw_recs = resp.json().get("records", [])
        out: List[Dict[str, Any]] = []
        for r in raw_recs:
            raw_d = str(r.get("arrival_date", "")).strip()
            iso_d = raw_d
            for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y"):
                try:
                    iso_d = datetime.strptime(raw_d, fmt).strftime("%Y-%m-%d")
                    break
                except ValueError:
                    continue
            norm = _normalize_row(
                {
                    "date": iso_d,
                    "state": r.get("state", state),
                    "district": r.get("district", district or ""),
                    "market": r.get("market", ""),
                    "crop": r.get("commodity", crop),
                    "variety": r.get("variety", "Standard"),
                    "min_price": r.get("min_price"),
                    "max_price": r.get("max_price"),
                    "modal_price": r.get("modal_price"),
                    "source": "AGMARKNET (data.gov.in Live API)",
                },
                "AGMARKNET (data.gov.in Live API)",
            )
            if norm:
                out.append(norm)
        return out, True, f"Fetched {len(out)} live AGMARKNET records."
    except Exception as exc:
        logger.info("Live AGMARKNET fetch failed (%s); using stored CSV.", exc)
        return [], False, f"AGMARKNET API unreachable ({exc})"


def ensure_historical_csvs() -> None:
    """Seed historical CSVs from existing authentic raw files and SQLite Government_Market_Prices."""
    HIST_DIR.mkdir(parents=True, exist_ok=True)

    ag_rows: List[Dict[str, Any]] = []
    mamcos_rows: List[Dict[str, Any]] = []

    # 1. Seed from raw authentic CSVs if present
    raw_ag = BASE_DIR / "dataset" / "raw" / "agmarknet_10_12_2026.csv"
    if raw_ag.exists():
        for r in parse_agmarknet_csv(raw_ag.read_text(encoding="utf-8"), "AGMARKNET 2.0 Official Report"):
            norm = _normalize_row(r, "AGMARKNET 2.0 Official Report")
            if norm:
                ag_rows.append(norm)

    raw_ka = BASE_DIR / "dataset" / "raw" / "karnataka_official_horticulture_spices_dec2026.csv"
    if raw_ka.exists():
        with open(raw_ka, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                norm = _normalize_row(r, "Karnataka Official Market Report")
                if norm:
                    if norm["crop"].lower() == "arecanut":
                        mamcos_rows.append(norm)
                    else:
                        ag_rows.append(norm)

    raw_mamcos = BASE_DIR / "dataset" / "raw" / "mamcos_arecanut_dec2026.csv"
    if raw_mamcos.exists():
        with open(raw_mamcos, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                # Parse 'MAMCOS Sagara (RASHI EDI)' into market + variety
                mkt = r.get("market_name", "")
                var = "RASHI EDI"
                m_var = re.search(r"\(([^)]+)\)", mkt)
                if m_var:
                    var = m_var.group(1).strip()
                    mkt = re.sub(r"\s*\([^)]+\)", "", mkt).strip()
                norm = _normalize_row({**r, "market": mkt, "variety": var}, "MAMCOS Official Rates (mamcos.info)")
                if norm:
                    mamcos_rows.append(norm)

    # 2. Also include any records already in SQLite Government_Market_Prices
    try:
        for r in query_government_prices(limit=1000):
            norm = _normalize_row(r, r.get("source_name", "Government SQLite Store"))
            if norm:
                if norm["crop"].lower() == "arecanut":
                    mamcos_rows.append(norm)
                else:
                    ag_rows.append(norm)
    except Exception:
        pass

    _merge_into_csv(AGMARKNET_CSV, ag_rows)
    _merge_into_csv(MAMCOS_CSV, mamcos_rows)


def get_csv_hash(csv_path: Path) -> str:
    if not csv_path.exists():
        return "empty"
    return hashlib.sha256(csv_path.read_bytes()).hexdigest()[:16]


def collect_365_day_history(
    crop: str,
    state: str = "Karnataka",
    district: Optional[str] = None,
    market: Optional[str] = None,
    variety: Optional[str] = None,
    reference_date: Optional[date] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Ensure previous 365 days of authentic historical data are collected into CSVs,
    then filter and return the 365-day DataFrame + collection metadata.
    """
    ensure_historical_csvs()
    is_arecanut = crop.strip().lower() == "arecanut"
    target_csv = MAMCOS_CSV if is_arecanut else AGMARKNET_CSV

    end_dt = reference_date or date.today()
    start_dt = end_dt - timedelta(days=365)

    # Check if latest date in CSV is behind today; if so, try live collection
    df_existing = pd.read_csv(target_csv) if target_csv.exists() else pd.DataFrame(columns=CSV_COLUMNS)
    needs_refresh = True
    if not df_existing.empty:
        df_existing["date_dt"] = pd.to_datetime(df_existing["date"], errors="coerce")
        crop_sub = df_existing[df_existing["crop"].str.lower() == crop.strip().lower()]
        if not crop_sub.empty and crop_sub["date_dt"].max().date() >= end_dt:
            needs_refresh = False

    sync_note = "Loaded from local 365-day historical CSV."
    if needs_refresh:
        if is_arecanut:
            live_recs, ok, msg = fetch_live_mamcos_arecanut()
            if ok and live_recs:
                added = _merge_into_csv(MAMCOS_CSV, live_recs)
                sync_note = f"{msg} ({added} new added to mamcos_arecanut_prices.csv)"
            else:
                sync_note = f"{msg} Using stored mamcos_arecanut_prices.csv."
        else:
            live_recs, ok, msg = fetch_live_agmarknet_history(crop=crop, state=state, district=district)
            if ok and live_recs:
                added = _merge_into_csv(AGMARKNET_CSV, live_recs)
                sync_note = f"{msg} ({added} new added to agmarknet_prices.csv)"
            else:
                sync_note = f"{msg} Using stored agmarknet_prices.csv."

    df = pd.read_csv(target_csv) if target_csv.exists() else pd.DataFrame(columns=CSV_COLUMNS)
    if df.empty:
        return df, {
            "csv_file": str(target_csv.relative_to(BASE_DIR)),
            "csv_hash": get_csv_hash(target_csv),
            "start_date": start_dt.isoformat(),
            "end_date": end_dt.isoformat(),
            "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "sync_note": sync_note,
            "filter_scope": "No records found",
        }

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "modal_price"]).copy()
    df["modal_price"] = pd.to_numeric(df["modal_price"], errors="coerce")
    df["min_price"] = pd.to_numeric(df["min_price"], errors="coerce")
    df["max_price"] = pd.to_numeric(df["max_price"], errors="coerce")
    df["arrival_qty"] = pd.to_numeric(df["arrival_qty"], errors="coerce")
    df = df.dropna(subset=["modal_price"])

    # Filter to exact 365-day window
    df_365 = df[(df["date"].dt.date >= start_dt) & (df["date"].dt.date <= end_dt)].copy()

    # Map 'Rice' <-> 'Paddy' if needed
    crop_l = crop.strip().lower()
    crop_matches = {crop_l}
    if crop_l == "rice":
        crop_matches.add("paddy")
    elif crop_l == "paddy":
        crop_matches.add("rice")

    sub = df_365[df_365["crop"].str.lower().isin(crop_matches)].copy()
    scope_parts = [crop]

    if district:
        d_sub = sub[sub["district"].str.lower() == district.strip().lower()]
        if not d_sub.empty:
            sub = d_sub
            scope_parts.append(district)
    if market:
        mkt_key = market.lower().split("(")[0].strip()
        m_sub = sub[sub["market"].str.lower().str.contains(re.escape(mkt_key), na=False)]
        if not m_sub.empty:
            sub = m_sub
            scope_parts.append(market)
    if variety and variety.lower() not in ("all", ""):
        v_sub = sub[sub["variety"].str.lower() == variety.strip().lower()]
        if not v_sub.empty:
            sub = v_sub
            scope_parts.append(variety)

    sub = sub.sort_values("date").reset_index(drop=True)
    mtime = datetime.fromtimestamp(target_csv.stat().st_mtime).strftime("%Y-%m-%d %H:%M") if target_csv.exists() else "N/A"

    return sub, {
        "csv_file": str(target_csv.relative_to(BASE_DIR)),
        "csv_hash": get_csv_hash(target_csv),
        "start_date": start_dt.isoformat(),
        "end_date": end_dt.isoformat(),
        "last_updated": mtime,
        "sync_note": sync_note,
        "filter_scope": " | ".join(scope_parts),
    }
