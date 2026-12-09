"""Automatic daily government market data synchronization and offline fallback."""

import argparse
from datetime import date, datetime
from typing import Any, Dict, Optional

from modules.database_manager import (
    get_last_successful_sync,
    get_latest_sync_log,
    log_sync_event,
    upsert_government_prices,
)
from modules.government_data import fetch_agmarknet_karnataka_prices
from utils.internet_checker import is_internet_available


def run_daily_sync(force: bool = False, db_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Synchronize government market data once per day when online.
    Falls back cleanly to locally stored SQLite data when offline.
    """
    today = date.today().isoformat()
    last_ok = get_last_successful_sync(db_path)

    if not force and last_ok and last_ok.get("sync_date") == today:
        return {
            "status": "UP_TO_DATE",
            "message": f"Data already synchronized today ({today}).",
            "last_sync": last_ok,
            "records_inserted": 0,
        }

    if not is_internet_available():
        msg = "Internet unavailable. Using latest locally stored market data."
        log_sync_event(today, "OFFLINE", "Local SQLite Cache", 0, 0, msg, db_path=db_path)
        return {
            "status": "OFFLINE",
            "message": msg,
            "last_sync": last_ok,
            "records_inserted": 0,
        }

    records, api_status, api_msg = fetch_agmarknet_karnataka_prices(limit=300, db_path=db_path)
    if api_status == "OK":
        inserted = upsert_government_prices(records, db_path=db_path)
        log_sync_event(
            today, "UPDATED", "AGMARKNET (data.gov.in)", len(records), inserted, api_msg, db_path=db_path
        )
        return {
            "status": "UPDATED",
            "message": f"Synchronized {len(records)} records ({inserted} new).",
            "last_sync": get_last_successful_sync(db_path),
            "records_inserted": inserted,
        }

    # Graceful handling when API key is missing or API returns error
    log_sync_event(today, api_status, "AGMARKNET (data.gov.in)", 0, 0, api_msg, db_path=db_path)
    return {
        "status": api_status,
        "message": api_msg,
        "last_sync": last_ok,
        "records_inserted": 0,
    }


def get_sync_status_summary(db_path: Optional[str] = None) -> Dict[str, Any]:
    """Return human-readable sync status (Updated, Offline, Outdated, or Not Synced)."""
    latest = get_latest_sync_log(db_path)
    last_ok = get_last_successful_sync(db_path)
    today = date.today().isoformat()

    if not latest:
        return {
            "badge": "OUTDATED",
            "badge_class": "warning",
            "headline": "Not yet synchronized with live government API",
            "last_successful_at": "Never (using local / uploaded records)",
            "detail": "Configure DATA_GOV_IN_API_KEY or upload an official AGMARKNET CSV, then click Refresh Data.",
        }

    if latest["status"] == "NO_API_KEY":
        return {
            "badge": "LOCAL MODE",
            "badge_class": "info",
            "headline": "Running with Local SQLite & Sample Demonstration Data",
            "last_successful_at": last_ok["synced_at"] if last_ok else "Not synced yet (Local Mode)",
            "detail": "Enter a free data.gov.in API key below or upload an official AGMARKNET CSV to enable live government price sync.",
        }

    if latest["status"] == "OFFLINE":
        return {
            "badge": "OFFLINE",
            "badge_class": "secondary",
            "headline": "Offline Mode — Using locally stored SQLite data",
            "last_successful_at": last_ok["synced_at"] if last_ok else "No prior live sync",
            "detail": latest["message"],
        }

    if last_ok and last_ok.get("sync_date") == today:
        return {
            "badge": "UPDATED",
            "badge_class": "success",
            "headline": "Government Market Data Up-to-Date",
            "last_successful_at": last_ok["synced_at"],
            "detail": last_ok["message"],
        }

    # Check if outdated (> 1 day old)
    is_old = True
    if last_ok:
        try:
            delta = (datetime.today().date() - datetime.strptime(last_ok["sync_date"], "%Y-%m-%d").date()).days
            is_old = delta >= 1
        except ValueError:
            pass

    return {
        "badge": "OUTDATED" if is_old else "INFO",
        "badge_class": "warning",
        "headline": latest["status"].replace("_", " ").title(),
        "last_successful_at": last_ok["synced_at"] if last_ok else "Never",
        "detail": latest["message"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Daily Government Market Data Updater")
    parser.add_argument("--sync", action="store_true", help="Run daily sync check")
    parser.add_argument("--force", action="store_true", help="Force sync even if already synced today")
    args = parser.parse_args()
    if args.sync or args.force:
        res = run_daily_sync(force=args.force)
        print(f"[{res['status']}] {res['message']}")
