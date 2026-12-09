"""Validation helpers for Karnataka districts, crops, and government price records."""

from typing import Any, Dict, Tuple


def validate_government_price_record(rec: Dict[str, Any]) -> Tuple[bool, str]:
    """Validate an incoming government market price record before SQLite insertion."""
    required = ["crop_name", "state", "district", "market_name", "arrival_date", "modal_price"]
    for field in required:
        val = rec.get(field)
        if val is None or str(val).strip() == "":
            return False, f"Missing required field: {field}"

    try:
        modal = float(rec["modal_price"])
        if modal <= 0:
            return False, "Modal price must be positive."
        if rec.get("min_price") is not None and float(rec["min_price"]) < 0:
            return False, "Min price cannot be negative."
        if rec.get("max_price") is not None and float(rec["max_price"]) < 0:
            return False, "Max price cannot be negative."
    except (TypeError, ValueError):
        return False, "Price fields must be numeric."

    return True, "OK"
