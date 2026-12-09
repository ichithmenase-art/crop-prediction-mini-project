"""Input validation and dataset quality validation utilities."""

from typing import Any, Dict, List, Tuple

VALID_SEASONS = {"Kharif", "Rabi", "Zaid", "Whole Year"}
VALID_SOIL_TYPES = {"Alluvial", "Black", "Red", "Laterite", "Loamy", "Sandy", "Clay"}

NUMERIC_RANGES = {
    "land_area_acres": (0.1, 10000.0, "Land area (acres)"),
    "soil_ph": (3.5, 9.5, "Soil pH"),
    "nitrogen": (0.0, 500.0, "Nitrogen (kg/ha)"),
    "phosphorus": (0.0, 300.0, "Phosphorus (kg/ha)"),
    "potassium": (0.0, 500.0, "Potassium (kg/ha)"),
    "rainfall": (0.0, 5000.0, "Rainfall (mm)"),
    "temperature": (-5.0, 55.0, "Temperature (°C)"),
    "humidity": (5.0, 100.0, "Humidity (%)"),
    "fertilizer_usage": (0.0, 1000.0, "Fertilizer usage (kg/ha)"),
}


def validate_yield_input(
    data: Dict[str, Any],
    valid_states: set,
    valid_districts: set,
    valid_crops: set,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Validate and sanitize crop yield prediction form inputs."""
    errors: List[str] = []
    cleaned: Dict[str, Any] = {}

    if not data:
        return False, ["Form submission is empty. Please fill in all required fields."], {}

    required_text = ["state", "district", "crop", "season", "soil_type", "irrigation"]
    for field in required_text:
        val = str(data.get(field, "")).strip()
        if not val:
            errors.append(f"{field.replace('_', ' ').title()} is required.")
        else:
            cleaned[field] = val

    if "state" in cleaned and valid_states and cleaned["state"] not in valid_states:
        errors.append(f"Invalid state selected: '{cleaned['state']}'.")
    if "district" in cleaned and valid_districts and cleaned["district"] not in valid_districts:
        errors.append(f"Invalid district selected: '{cleaned['district']}'.")
    if "crop" in cleaned and valid_crops and cleaned["crop"] not in valid_crops:
        errors.append(f"Invalid crop selected: '{cleaned['crop']}'.")
    if "season" in cleaned and cleaned["season"] not in VALID_SEASONS:
        errors.append(f"Invalid season: '{cleaned['season']}'.")
    if "soil_type" in cleaned and cleaned["soil_type"] not in VALID_SOIL_TYPES:
        errors.append(f"Invalid soil type: '{cleaned['soil_type']}'.")

    if "irrigation" in cleaned:
        irr = cleaned["irrigation"].lower()
        if irr not in {"yes", "no", "1", "0", "true", "false"}:
            errors.append("Irrigation availability must be Yes or No.")
        else:
            cleaned["irrigation"] = "Yes" if irr in {"yes", "1", "true"} else "No"

    for field, (low, high, label) in NUMERIC_RANGES.items():
        raw = data.get(field)
        if raw is None or str(raw).strip() == "":
            errors.append(f"{label} is required.")
            continue
        try:
            num = float(raw)
        except (TypeError, ValueError):
            errors.append(f"{label} must be a valid number.")
            continue
        if num < low or num > high:
            errors.append(f"{label} must be between {low} and {high}.")
        else:
            cleaned[field] = num

    return len(errors) == 0, errors, cleaned


def validate_price_input(
    data: Dict[str, Any],
    valid_states: set,
    valid_crops: set,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Validate and sanitize crop price prediction form inputs."""
    errors: List[str] = []
    cleaned: Dict[str, Any] = {}

    if not data:
        return False, ["Form submission is empty. Please fill in all required fields."], {}

    for field in ["state", "district", "crop", "mandi"]:
        val = str(data.get(field, "")).strip()
        if not val:
            errors.append(f"{field.replace('_', ' ').title()} is required.")
        else:
            cleaned[field] = val

    if "state" in cleaned and valid_states and cleaned["state"] not in valid_states:
        errors.append(f"Invalid state selected: '{cleaned['state']}'.")
    if "crop" in cleaned and valid_crops and cleaned["crop"] not in valid_crops:
        errors.append(f"Invalid crop selected: '{cleaned['crop']}'.")

    try:
        forecast_days = int(data.get("forecast_period", 30))
        if forecast_days < 7 or forecast_days > 180:
            errors.append("Forecast period must be between 7 and 180 days.")
        else:
            cleaned["forecast_period"] = forecast_days
    except (TypeError, ValueError):
        errors.append("Forecast period must be a valid integer number of days.")

    cleaned["start_date"] = str(data.get("start_date", "")).strip()
    cleaned["end_date"] = str(data.get("end_date", "")).strip()

    return len(errors) == 0, errors, cleaned


def validate_profit_input(data: Dict[str, Any]) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Validate profit calculator inputs."""
    errors: List[str] = []
    cleaned: Dict[str, Any] = {}

    if not data:
        return False, ["Form submission is empty."], {}

    numeric_fields = {
        "predicted_yield_qph": (0.1, 2000.0, "Predicted yield (quintals/ha)"),
        "land_area_acres": (0.1, 10000.0, "Land area (acres)"),
        "predicted_price_pq": (10.0, 100000.0, "Predicted price (INR/quintal)"),
    }
    for field, (low, high, label) in numeric_fields.items():
        raw = data.get(field)
        try:
            num = float(raw)
            if num < low or num > high:
                errors.append(f"{label} must be between {low} and {high}.")
            else:
                cleaned[field] = num
        except (TypeError, ValueError):
            errors.append(f"{label} must be a valid number.")

    cost_raw = data.get("cultivation_cost")
    if cost_raw is not None and str(cost_raw).strip() != "":
        try:
            cost = float(cost_raw)
            if cost < 0:
                errors.append("Cultivation cost cannot be negative.")
            else:
                cleaned["cultivation_cost"] = cost
        except (TypeError, ValueError):
            errors.append("Cultivation cost must be a valid number.")
    else:
        cleaned["cultivation_cost"] = None

    cleaned["crop"] = str(data.get("crop", "Rice")).strip() or "Rice"
    return len(errors) == 0, errors, cleaned
