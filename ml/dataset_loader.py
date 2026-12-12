"""Dataset loading, optional live API fetching, and sample dataset preparation."""

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from config import BASE_DIR, Config

logger = logging.getLogger(__name__)

def _load_karnataka_locations() -> Dict[str, Dict[str, Any]]:
    ka_file = BASE_DIR / "data" / "karnataka_districts.json"
    if ka_file.exists():
        raw = json.loads(ka_file.read_text(encoding="utf-8"))
        return {
            d["name"]: {"mandis": d["mandis"], "lat": d["lat"], "lon": d["lon"]}
            for d in raw.get("districts", [])
        }
    return {
        "Bengaluru Rural": {"mandis": ["Doddaballapura", "Devanahalli", "Hoskote"], "lat": 13.28, "lon": 77.54},
    }


# State -> District -> (Mandis, Latitude, Longitude)
LOCATION_METADATA: Dict[str, Dict[str, Dict[str, Any]]] = {
    "Karnataka": _load_karnataka_locations(),
    "Maharashtra": {
        "Pune": {"mandis": ["Pune (Gultekdi)", "Baramati", "Junnar"], "lat": 18.52, "lon": 73.86},
        "Nashik": {"mandis": ["Lasalgaon", "Pimpalgaon", "Nashik"], "lat": 20.00, "lon": 73.79},
        "Nagpur": {"mandis": ["Nagpur (Kalamna)", "Katol", "Kamptee"], "lat": 21.15, "lon": 79.09},
        "Kolhapur": {"mandis": ["Kolhapur", "Jaysingpur", "Gadhinglaj"], "lat": 16.70, "lon": 74.24},
    },
    "Punjab": {
        "Ludhiana": {"mandis": ["Ludhiana", "Khanna", "Jagraon"], "lat": 30.90, "lon": 75.85},
        "Amritsar": {"mandis": ["Amritsar", "Jandiala", "Rayya"], "lat": 31.63, "lon": 74.87},
        "Patiala": {"mandis": ["Patiala", "Rajpura", "Nabha"], "lat": 30.34, "lon": 76.38},
    },
    "Uttar Pradesh": {
        "Lucknow": {"mandis": ["Lucknow", "Malihabad", "Banthra"], "lat": 26.85, "lon": 80.95},
        "Agra": {"mandis": ["Agra", "Fatehabad", "Kheragarh"], "lat": 27.18, "lon": 78.01},
        "Varanasi": {"mandis": ["Varanasi", "Chiraigaon", "Pindra"], "lat": 25.32, "lon": 82.97},
    },
    "Madhya Pradesh": {
        "Indore": {"mandis": ["Indore", "Mhow", "Sanwer"], "lat": 22.72, "lon": 75.86},
        "Bhopal": {"mandis": ["Bhopal (Karond)", "Berasia", "Sehore"], "lat": 23.26, "lon": 77.41},
        "Ujjain": {"mandis": ["Ujjain", "Barnagar", "Nagda"], "lat": 23.18, "lon": 75.78},
    },
    "Tamil Nadu": {
        "Thanjavur": {"mandis": ["Thanjavur", "Kumbakonam", "Pattukkottai"], "lat": 10.79, "lon": 79.14},
        "Coimbatore": {"mandis": ["Coimbatore", "Pollachi", "Mettupalayam"], "lat": 11.02, "lon": 76.96},
        "Madurai": {"mandis": ["Madurai", "Melur", "Usilampatti"], "lat": 9.93, "lon": 78.12},
    },
    "Andhra Pradesh": {
        "Guntur": {"mandis": ["Guntur", "Tenali", "Narasaraopet"], "lat": 16.31, "lon": 80.44},
        "Krishna": {"mandis": ["Vijayawada", "Gudivada", "Machilipatnam"], "lat": 16.51, "lon": 80.65},
    },
    "Gujarat": {
        "Rajkot": {"mandis": ["Rajkot", "Gondal", "Jetpur"], "lat": 22.30, "lon": 70.80},
        "Ahmedabad": {"mandis": ["Ahmedabad", "Bavla", "Dholka"], "lat": 23.02, "lon": 72.57},
    },
}

# Agronomic crop profiles: (ideal_rain_mm, ideal_temp_c, ideal_ph, base_yield_qph, base_price_inr_pq, cost_per_ha_inr, preferred_seasons, preferred_soils)
CROP_PROFILES: Dict[str, Dict[str, Any]] = {
    "Rice": {
        "ideal_rain": 1200.0, "ideal_temp": 27.0, "ideal_ph": 6.2,
        "base_yield": 42.0, "base_price": 2350.0, "cost_per_ha": 48000.0,
        "seasons": ["Kharif", "Rabi"], "soils": ["Alluvial", "Clay", "Loamy"],
    },
    "Wheat": {
        "ideal_rain": 450.0, "ideal_temp": 20.0, "ideal_ph": 6.8,
        "base_yield": 38.0, "base_price": 2425.0, "cost_per_ha": 41000.0,
        "seasons": ["Rabi"], "soils": ["Alluvial", "Loamy", "Clay"],
    },
    "Maize": {
        "ideal_rain": 750.0, "ideal_temp": 25.0, "ideal_ph": 6.5,
        "base_yield": 36.0, "base_price": 2150.0, "cost_per_ha": 35000.0,
        "seasons": ["Kharif", "Rabi", "Zaid"], "soils": ["Loamy", "Red", "Alluvial"],
    },
    "Ragi": {
        "ideal_rain": 650.0, "ideal_temp": 26.0, "ideal_ph": 6.0,
        "base_yield": 22.0, "base_price": 3850.0, "cost_per_ha": 28000.0,
        "seasons": ["Kharif", "Rabi"], "soils": ["Red", "Loamy", "Laterite"],
    },
    "Jowar": {
        "ideal_rain": 550.0, "ideal_temp": 28.0, "ideal_ph": 6.8,
        "base_yield": 20.0, "base_price": 3250.0, "cost_per_ha": 26000.0,
        "seasons": ["Kharif", "Rabi"], "soils": ["Black", "Red", "Loamy"],
    },
    "Cotton": {
        "ideal_rain": 700.0, "ideal_temp": 29.0, "ideal_ph": 7.0,
        "base_yield": 21.0, "base_price": 6900.0, "cost_per_ha": 54000.0,
        "seasons": ["Kharif"], "soils": ["Black", "Alluvial", "Red"],
    },
    "Sugarcane": {
        "ideal_rain": 1350.0, "ideal_temp": 28.0, "ideal_ph": 6.8,
        "base_yield": 780.0, "base_price": 340.0, "cost_per_ha": 95000.0,
        "seasons": ["Whole Year"], "soils": ["Alluvial", "Black", "Loamy"],
    },
    "Groundnut": {
        "ideal_rain": 600.0, "ideal_temp": 27.0, "ideal_ph": 6.4,
        "base_yield": 20.0, "base_price": 6200.0, "cost_per_ha": 42000.0,
        "seasons": ["Kharif", "Rabi"], "soils": ["Sandy", "Red", "Loamy"],
    },
    "Soybean": {
        "ideal_rain": 750.0, "ideal_temp": 26.0, "ideal_ph": 6.5,
        "base_yield": 19.0, "base_price": 4800.0, "cost_per_ha": 33000.0,
        "seasons": ["Kharif"], "soils": ["Black", "Loamy"],
    },
    "Tur (Arhar)": {
        "ideal_rain": 650.0, "ideal_temp": 27.0, "ideal_ph": 6.6,
        "base_yield": 15.0, "base_price": 7400.0, "cost_per_ha": 32000.0,
        "seasons": ["Kharif"], "soils": ["Black", "Red", "Loamy"],
    },
    "Onion": {
        "ideal_rain": 550.0, "ideal_temp": 24.0, "ideal_ph": 6.5,
        "base_yield": 195.0, "base_price": 1850.0, "cost_per_ha": 68000.0,
        "seasons": ["Rabi", "Kharif"], "soils": ["Loamy", "Black", "Alluvial"],
    },
    "Tomato": {
        "ideal_rain": 650.0, "ideal_temp": 24.0, "ideal_ph": 6.4,
        "base_yield": 240.0, "base_price": 1650.0, "cost_per_ha": 72000.0,
        "seasons": ["Kharif", "Rabi", "Zaid"], "soils": ["Loamy", "Red", "Alluvial"],
    },
    "Arecanut": {
        "ideal_rain": 2000.0, "ideal_temp": 25.0, "ideal_ph": 6.0,
        "base_yield": 24.0, "base_price": 39500.0, "cost_per_ha": 135000.0,
        "seasons": ["Whole Year"], "soils": ["Laterite", "Red", "Loamy"],
    },
    "Coffee": {
        "ideal_rain": 2100.0, "ideal_temp": 21.0, "ideal_ph": 6.0,
        "base_yield": 11.0, "base_price": 43500.0, "cost_per_ha": 110000.0,
        "seasons": ["Whole Year"], "soils": ["Laterite", "Loamy"],
    },
    "Tea": {
        "ideal_rain": 2400.0, "ideal_temp": 20.0, "ideal_ph": 5.4,
        "base_yield": 20.0, "base_price": 18500.0, "cost_per_ha": 120000.0,
        "seasons": ["Whole Year"], "soils": ["Laterite", "Loamy"],
    },
    "Black Pepper": {
        "ideal_rain": 2200.0, "ideal_temp": 24.0, "ideal_ph": 5.8,
        "base_yield": 9.0, "base_price": 74000.0, "cost_per_ha": 95000.0,
        "seasons": ["Whole Year"], "soils": ["Laterite", "Loamy", "Red"],
    },
    "Ginger": {
        "ideal_rain": 1500.0, "ideal_temp": 24.0, "ideal_ph": 6.2,
        "base_yield": 150.0, "base_price": 5400.0, "cost_per_ha": 125000.0,
        "seasons": ["Kharif"], "soils": ["Loamy", "Laterite", "Red"],
    },
    "Raisins": {
        "ideal_rain": 550.0, "ideal_temp": 26.0, "ideal_ph": 7.0,
        "base_yield": 65.0, "base_price": 22000.0, "cost_per_ha": 160000.0,
        "seasons": ["Whole Year"], "soils": ["Black", "Loamy", "Red"],
    },
    "Pomegranate": {
        "ideal_rain": 600.0, "ideal_temp": 27.0, "ideal_ph": 6.8,
        "base_yield": 115.0, "base_price": 13600.0, "cost_per_ha": 140000.0,
        "seasons": ["Whole Year"], "soils": ["Black", "Red", "Loamy"],
    },
    "Pineapple": {
        "ideal_rain": 1800.0, "ideal_temp": 26.0, "ideal_ph": 5.6,
        "base_yield": 320.0, "base_price": 2800.0, "cost_per_ha": 115000.0,
        "seasons": ["Whole Year"], "soils": ["Laterite", "Loamy", "Sandy"],
    },
    "Cardamom (Yalakki)": {
        "ideal_rain": 2500.0, "ideal_temp": 20.0, "ideal_ph": 5.8,
        "base_yield": 4.5, "base_price": 262500.0, "cost_per_ha": 175000.0,
        "seasons": ["Whole Year"], "soils": ["Laterite", "Loamy"],
    },
    "Banana": {
        "ideal_rain": 1300.0, "ideal_temp": 27.0, "ideal_ph": 6.5,
        "base_yield": 360.0, "base_price": 4750.0, "cost_per_ha": 110000.0,
        "seasons": ["Whole Year"], "soils": ["Loamy", "Alluvial", "Red"],
    },
}


def fetch_nasa_power_weather(lat: float, lon: float, year: int = 2024) -> Optional[Dict[str, float]]:
    """Attempt to fetch annual/seasonal climate averages from NASA POWER API."""
    try:
        params = {
            "parameters": "T2M,RH2M,PRECTOTCORR",
            "community": "AG",
            "longitude": lon,
            "latitude": lat,
            "start": year,
            "end": year,
            "format": "JSON",
        }
        resp = requests.get(Config.NASA_POWER_API_URL, params=params, timeout=5)
        if resp.status_code == 200:
            data = resp.json().get("properties", {}).get("parameter", {})
            t2m = list(data.get("T2M", {}).values())
            rh2m = list(data.get("RH2M", {}).values())
            precip = list(data.get("PRECTOTCORR", {}).values())
            if t2m and rh2m and precip:
                return {
                    "temperature": round(float(np.mean([v for v in t2m if v > -900])), 2),
                    "humidity": round(float(np.mean([v for v in rh2m if v > -900])), 2),
                    "rainfall": round(float(np.sum([max(0.0, v) * 30.0 for v in precip if v > -900])), 1),
                    "source": "NASA POWER Live API",
                }
    except Exception as exc:
        logger.info("NASA POWER API unavailable (%s); using local dataset defaults.", exc)
    return None


def generate_sample_yield_dataset(output_path: Path, seed: int = 42) -> Path:
    """Create a realistic sample crop yield dataset with controlled data-quality issues for cleaning."""
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []

    soil_types = ["Alluvial", "Black", "Red", "Laterite", "Loamy", "Sandy", "Clay"]
    states = list(LOCATION_METADATA.keys())
    crops = list(CROP_PROFILES.keys())

    for _ in range(2600):
        state = rng.choice(states)
        district = rng.choice(list(LOCATION_METADATA[state].keys()))
        crop = rng.choice(crops)
        prof = CROP_PROFILES[crop]

        season = rng.choice(prof["seasons"]) if rng.random() < 0.85 else rng.choice(["Kharif", "Rabi", "Zaid", "Whole Year"])
        soil_type = rng.choice(prof["soils"]) if rng.random() < 0.8 else rng.choice(soil_types)
        irrigation = "Yes" if rng.random() < 0.65 else "No"

        soil_ph = round(float(rng.normal(prof["ideal_ph"], 0.65)), 2)
        soil_ph = float(np.clip(soil_ph, 4.5, 8.8))
        nitrogen = round(float(rng.uniform(40, 280)), 1)
        phosphorus = round(float(rng.uniform(20, 140)), 1)
        potassium = round(float(rng.uniform(30, 260)), 1)

        rainfall = round(float(max(120.0, rng.normal(prof["ideal_rain"], prof["ideal_rain"] * 0.25))), 1)
        temperature = round(float(rng.normal(prof["ideal_temp"], 3.2)), 1)
        humidity = round(float(np.clip(rng.normal(66.0, 12.0), 25.0, 95.0)), 1)
        fertilizer_usage = round(float(rng.uniform(50, 320)), 1)
        land_area_ha = round(float(rng.uniform(0.4, 12.0)), 2)

        # Agronomic yield response model
        rain_factor = np.exp(-((rainfall - prof["ideal_rain"]) ** 2) / (2 * (prof["ideal_rain"] * 0.45) ** 2))
        temp_factor = np.exp(-((temperature - prof["ideal_temp"]) ** 2) / (2 * 6.5 ** 2))
        ph_factor = np.exp(-((soil_ph - prof["ideal_ph"]) ** 2) / (2 * 1.4 ** 2))
        nutrient_factor = 0.72 + 0.38 * (
            0.4 * min(nitrogen / 180.0, 1.2)
            + 0.3 * min(phosphorus / 90.0, 1.2)
            + 0.3 * min(potassium / 160.0, 1.2)
        )
        fert_factor = 0.85 + 0.22 * min(fertilizer_usage / 220.0, 1.2)
        irr_factor = 1.16 if irrigation == "Yes" else 0.88
        soil_factor = 1.08 if soil_type in prof["soils"] else 0.90
        season_factor = 1.05 if season in prof["seasons"] else 0.82

        yield_qph = (
            prof["base_yield"]
            * (0.55 + 0.45 * rain_factor)
            * (0.65 + 0.35 * temp_factor)
            * (0.75 + 0.25 * ph_factor)
            * nutrient_factor
            * fert_factor
            * irr_factor
            * soil_factor
            * season_factor
        )
        yield_qph = round(float(max(1.5, yield_qph + rng.normal(0, prof["base_yield"] * 0.05))), 2)

        # Occasional inconsistent casing/whitespace to test data cleaning
        dist_val = f" {district.lower()} " if rng.random() < 0.02 else district
        crop_val = crop.lower() if rng.random() < 0.015 else crop

        rows.append({
            "state": state,
            "district": dist_val,
            "crop": crop_val,
            "season": season,
            "land_area_ha": land_area_ha,
            "soil_type": soil_type,
            "soil_ph": soil_ph,
            "nitrogen": nitrogen,
            "phosphorus": phosphorus,
            "potassium": potassium,
            "rainfall": rainfall,
            "temperature": temperature,
            "humidity": humidity,
            "fertilizer_usage": fertilizer_usage,
            "irrigation": irrigation,
            "yield_qph": yield_qph,
        })

    df = pd.DataFrame(rows)

    # Inject realistic missing values (~2.5%) for preprocessing pipeline to handle
    for col in ["rainfall", "temperature", "humidity", "nitrogen", "phosphorus", "potassium", "soil_ph", "soil_type"]:
        mask = rng.random(len(df)) < 0.022
        df.loc[mask, col] = np.nan

    # Inject a few invalid negative values and missing targets
    df.loc[rng.choice(df.index, size=8, replace=False), "rainfall"] = -45.0
    df.loc[rng.choice(df.index, size=6, replace=False), "yield_qph"] = -5.0
    df.loc[rng.choice(df.index, size=10, replace=False), "yield_qph"] = np.nan

    # Inject duplicate rows
    duplicates = df.sample(n=25, random_state=seed)
    df = pd.concat([df, duplicates], ignore_index=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def generate_sample_price_dataset(output_path: Path, seed: int = 42) -> Path:
    """Create a realistic weekly mandi market price time-series dataset (3 years)."""
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []

    end_date = datetime(2026, 11, 28)
    n_weeks = 156  # 3 years of weekly mandi records
    dates = [end_date - timedelta(weeks=w) for w in range(n_weeks - 1, -1, -1)]

    # Build representative state-district-mandi-crop series
    for state, districts in LOCATION_METADATA.items():
        # Pick up to 2 districts per state for rich coverage without bloat
        for district in list(districts.keys())[:3]:
            mandi = districts[district]["mandis"][0]
            for crop, prof in CROP_PROFILES.items():
                base_p = prof["base_price"] * rng.uniform(0.92, 1.08)
                annual_trend = rng.uniform(0.02, 0.06)  # 2-6% annual price drift
                phase = rng.uniform(0, 2 * np.pi)
                amp = base_p * (0.18 if crop in {"Onion", "Tomato"} else 0.09)

                prev_shock = 0.0
                for idx, dt in enumerate(dates):
                    seasonal = amp * np.sin(2 * np.pi * idx / 52.0 + phase)
                    trend = base_p * (annual_trend * (idx / 52.0))
                    prev_shock = 0.6 * prev_shock + rng.normal(0, base_p * 0.025)
                    modal_price = round(float(max(120.0, base_p + trend + seasonal + prev_shock)), 2)

                    rows.append({
                        "date": dt.strftime("%Y-%m-%d"),
                        "state": state,
                        "district": district,
                        "mandi": mandi,
                        "crop": crop,
                        "modal_price_inr_pq": modal_price,
                    })

    df = pd.DataFrame(rows)

    # Inject a few missing prices & duplicates to exercise time-series cleaning
    missing_idx = rng.choice(df.index, size=int(len(df) * 0.01), replace=False)
    df.loc[missing_idx, "modal_price_inr_pq"] = np.nan
    neg_idx = rng.choice(df.index, size=10, replace=False)
    df.loc[neg_idx, "modal_price_inr_pq"] = -100.0
    dups = df.sample(n=20, random_state=seed)
    df = pd.concat([df, dups], ignore_index=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def ensure_datasets_exist() -> Tuple[Path, Path]:
    """Ensure raw/sample datasets and metadata JSONs exist on disk."""
    Config.DATASET_RAW_DIR.mkdir(parents=True, exist_ok=True)
    Config.DATASET_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    Config.DATASET_SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    yield_sample = Config.DATASET_SAMPLE_DIR / "crop_yield_sample.csv"
    price_sample = Config.DATASET_SAMPLE_DIR / "mandi_prices_sample.csv"

    if not yield_sample.exists():
        generate_sample_yield_dataset(yield_sample)
    if not price_sample.exists():
        generate_sample_price_dataset(price_sample)

    meta_path = Config.DATASET_PROCESSED_DIR / "metadata.json"
    if not meta_path.exists():
        meta = {
            "locations": LOCATION_METADATA,
            "crops": CROP_PROFILES,
            "yield_dataset_source": "Sample Demonstration Dataset (modeled on DES & Kaggle Crop Production in India)",
            "price_dataset_source": "Sample Demonstration Dataset (modeled on Agmarknet / eNAM Weekly Modal Prices)",
            "cost_source": "Estimated Cultivation Cost (CACP-based reference)",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return yield_sample, price_sample
