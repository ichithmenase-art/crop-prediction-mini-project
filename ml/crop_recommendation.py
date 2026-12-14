"""Profit Calculator and Intelligent Best Crop Recommendation Engine."""

from typing import Any, Dict, List, Optional

from config import Config
from ml.dataset_loader import CROP_PROFILES, LOCATION_METADATA
from ml.price_prediction import fast_forecast_price
from ml.yield_prediction import predict_crop_yield
from modules.district_manager import get_crops_for_district


def calculate_profit(
    predicted_yield_qph: float,
    land_area_acres: float,
    predicted_price_pq: float,
    crop: str = "Rice",
    custom_cultivation_cost: Optional[float] = None,
) -> Dict[str, Any]:
    """Calculate total production, expected revenue, cultivation cost, and estimated profit."""
    land_area_ha = land_area_acres / Config.ACRES_PER_HECTARE
    total_production_q = predicted_yield_qph * land_area_ha
    expected_revenue = total_production_q * predicted_price_pq

    if custom_cultivation_cost is not None:
        cultivation_cost = float(custom_cultivation_cost)
        cost_source = "User-provided cultivation cost"
    else:
        cost_per_ha = CROP_PROFILES.get(crop, {}).get("cost_per_ha", 40000.0)
        cultivation_cost = cost_per_ha * land_area_ha
        cost_source = f"Estimated Cultivation Cost (CACP-based reference: ₹{cost_per_ha:,.0f}/ha)"

    estimated_profit = expected_revenue - cultivation_cost
    profit_margin = (estimated_profit / expected_revenue * 100.0) if expected_revenue > 0 else 0.0

    return {
        "crop": crop,
        "land_area_acres": round(land_area_acres, 2),
        "land_area_ha": round(land_area_ha, 4),
        "predicted_yield_qph": round(predicted_yield_qph, 2),
        "predicted_price_pq": round(predicted_price_pq, 2),
        "total_production_q": round(total_production_q, 2),
        "expected_revenue": round(expected_revenue, 2),
        "cultivation_cost": round(cultivation_cost, 2),
        "cost_source": cost_source,
        "estimated_profit": round(estimated_profit, 2),
        "profit_margin_pct": round(profit_margin, 2),
        "disclaimer": (
            "This financial projection is an estimate based on ML yield/price forecasts "
            "and reference cultivation costs. Actual returns vary with weather, input prices, and mandi arrivals."
        ),
    }


def recommend_top_crops(cleaned_input: Dict[str, Any], top_n: int = 5) -> Dict[str, Any]:
    """Evaluate candidate crops for the farmer's conditions and return top N sorted by estimated profit."""
    state = cleaned_input["state"]
    district = cleaned_input["district"]
    season = cleaned_input["season"]
    soil_type = cleaned_input["soil_type"]
    irrigation = cleaned_input["irrigation"]
    land_area_acres = float(cleaned_input["land_area_acres"])
    land_area_ha = land_area_acres / Config.ACRES_PER_HECTARE

    mandis = LOCATION_METADATA.get(state, {}).get(district, {}).get("mandis", [])
    default_mandi = mandis[0] if mandis else district

    recommendations: List[Dict[str, Any]] = []
    skipped_crops: List[str] = []

    # Restrict Karnataka districts to their regionally suitable crops
    regional_names: Optional[List[str]] = None
    if state.lower() == "karnataka":
        dist_crops = get_crops_for_district(district)
        if dist_crops:
            mapped: List[str] = []
            for dc in dist_crops:
                cname = "Rice" if dc["crop_name"] == "Paddy" else dc["crop_name"]
                if cname in CROP_PROFILES and cname not in mapped:
                    mapped.append(cname)
            if mapped:
                regional_names = mapped

    candidate_items = [
        (c, CROP_PROFILES[c]) for c in regional_names
    ] if regional_names else list(CROP_PROFILES.items())

    # Filter by season when enough season-compatible regional crops exist
    season_filtered = [
        (c, p) for c, p in candidate_items
        if season == "Whole Year" or season in p["seasons"] or "Whole Year" in p["seasons"]
    ]
    if len(season_filtered) >= 2:
        candidate_items = season_filtered

    for crop_name, prof in candidate_items:

        try:
            yield_inp = {**cleaned_input, "crop": crop_name}
            y_res = predict_crop_yield(yield_inp)

            p_res = fast_forecast_price(
                state=state,
                district=district,
                mandi=default_mandi,
                crop=crop_name,
                forecast_days=30,
            )

            profit_res = calculate_profit(
                predicted_yield_qph=y_res["predicted_yield_qph"],
                land_area_acres=land_area_acres,
                predicted_price_pq=p_res["predicted_price"],
                crop=crop_name,
                custom_cultivation_cost=None,
            )

            reasons: List[str] = []
            if season in prof["seasons"]:
                reasons.append(f"Well-suited for {season} season")
            if soil_type in prof["soils"]:
                reasons.append(f"thrives in {soil_type} soil")
            if irrigation == "Yes":
                reasons.append("benefits from irrigation availability")
            elif prof["ideal_rain"] <= 700:
                reasons.append("moderate water requirement fits rainfed conditions")
            reasons.append(f"strong projected market price (₹{p_res['predicted_price']:,.0f}/q)")

            recommendations.append({
                "crop": crop_name,
                "predicted_yield_qph": y_res["predicted_yield_qph"],
                "total_production_q": profit_res["total_production_q"],
                "predicted_price_pq": p_res["predicted_price"],
                "expected_revenue": profit_res["expected_revenue"],
                "cultivation_cost": profit_res["cultivation_cost"],
                "estimated_profit": profit_res["estimated_profit"],
                "profit_margin_pct": profit_res["profit_margin_pct"],
                "price_trend": p_res["expected_trend"],
                "reason": "; ".join(reasons).capitalize() + ".",
            })
        except Exception:
            skipped_crops.append(crop_name)

    if not recommendations:
        raise ValueError(
            "Unable to generate crop recommendations because essential yield or price data was unavailable."
        )

    recommendations.sort(key=lambda r: r["estimated_profit"], reverse=True)
    return {
        "top_crops": recommendations[:top_n],
        "evaluated_count": len(recommendations),
        "skipped_crops": skipped_crops,
        "land_area_acres": round(land_area_acres, 2),
        "land_area_ha": round(land_area_ha, 4),
        "mandi_used": default_mandi,
        "uncertainty_note": (
            "Recommendations combine ML yield and 30-day price forecasts with CACP-based cost estimates. "
            "Crops with missing regional data are excluded rather than guessed."
        ),
    }
