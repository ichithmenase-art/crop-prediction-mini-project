"""Data cleaning, missing data handling, and data quality reporting."""

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from config import Config

CANONICAL_CROPS = {
    "tur (arhar)": "Tur (Arhar)",
    "tur": "Tur (Arhar)",
    "arhar": "Tur (Arhar)",
    "rice": "Rice",
    "wheat": "Wheat",
    "maize": "Maize",
    "ragi": "Ragi",
    "jowar": "Jowar",
    "cotton": "Cotton",
    "sugarcane": "Sugarcane",
    "groundnut": "Groundnut",
    "soybean": "Soybean",
    "onion": "Onion",
    "tomato": "Tomato",
    "arecanut": "Arecanut",
    "coffee": "Coffee",
    "tea": "Tea",
    "black pepper": "Black Pepper",
    "blackpepper": "Black Pepper",
    "pepper": "Black Pepper",
    "ginger": "Ginger",
    "raisins": "Raisins",
    "risins": "Raisins",
    "pomegranate": "Pomegranate",
    "pomogranate": "Pomegranate",
    "pineapple": "Pineapple",
    "pinapple": "Pineapple",
    "cardamom (yalakki)": "Cardamom (Yalakki)",
    "cardamom": "Cardamom (Yalakki)",
    "yalakki": "Cardamom (Yalakki)",
}


def _standardize_text(series: pd.Series, mapping: Dict[str, str] = None) -> pd.Series:
    cleaned = series.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    cleaned = cleaned.replace({"nan": np.nan, "None": np.nan, "": np.nan})
    if mapping:
        lower_map = {k.lower(): v for k, v in mapping.items()}
        cleaned = cleaned.apply(lambda x: lower_map.get(x.lower(), x.title()) if pd.notna(x) else x)
    else:
        cleaned = cleaned.apply(lambda x: x.title() if pd.notna(x) else x)
    return cleaned


def clean_yield_dataset(
    raw_path: Path,
    processed_path: Path = None,
    dataset_source: str = "Sample Demonstration Dataset (DES/Kaggle-modeled)",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean crop yield dataset, handle missing/invalid data, and generate quality report."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Yield dataset not found at {raw_path}")

    df = pd.read_csv(raw_path)
    total_records = int(len(df))

    required_cols = [
        "state", "district", "crop", "season", "land_area_ha", "soil_type",
        "soil_ph", "nitrogen", "phosphorus", "potassium", "rainfall",
        "temperature", "humidity", "fertilizer_usage", "irrigation", "yield_qph",
    ]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Yield dataset is missing required columns: {missing_cols}")

    missing_before = {col: int(df[col].isna().sum()) for col in required_cols if df[col].isna().sum() > 0}
    total_missing_cells = int(df[required_cols].isna().sum().sum())

    # Standardize categorical text
    df["state"] = _standardize_text(df["state"])
    df["district"] = _standardize_text(df["district"])
    df["crop"] = _standardize_text(df["crop"], CANONICAL_CROPS)
    df["season"] = _standardize_text(df["season"])
    df["soil_type"] = _standardize_text(df["soil_type"])
    df["irrigation"] = _standardize_text(df["irrigation"])

    # Remove duplicates
    before_dedup = len(df)
    df = df.drop_duplicates().copy()
    duplicate_records = int(before_dedup - len(df))

    # Enforce numeric types
    num_cols = [
        "land_area_ha", "soil_ph", "nitrogen", "phosphorus", "potassium",
        "rainfall", "temperature", "humidity", "fertilizer_usage", "yield_qph",
    ]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Do NOT blindly fill missing or invalid target values; drop them
    invalid_target_mask = df["yield_qph"].isna() | (df["yield_qph"] <= 0)
    invalid_target_count = int(invalid_target_mask.sum())
    df = df.loc[~invalid_target_mask].copy()

    # Flag invalid negative values in physical features -> set to NaN for median imputation
    invalid_feature_count = 0
    non_negative_cols = [
        "land_area_ha", "soil_ph", "nitrogen", "phosphorus",
        "potassium", "rainfall", "humidity", "fertilizer_usage",
    ]
    for col in non_negative_cols:
        bad = df[col] < 0
        invalid_feature_count += int(bad.sum())
        df.loc[bad, col] = np.nan

    bad_ph = (df["soil_ph"] < 3.0) | (df["soil_ph"] > 10.0)
    invalid_feature_count += int(bad_ph.sum())
    df.loc[bad_ph, "soil_ph"] = np.nan

    bad_temp = (df["temperature"] < -10.0) | (df["temperature"] > 58.0)
    invalid_feature_count += int(bad_temp.sum())
    df.loc[bad_temp, "temperature"] = np.nan

    # Median imputation for numerical input features
    for col in num_cols:
        if col == "yield_qph":
            continue
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # Mode imputation for categorical input features
    cat_cols = ["state", "district", "crop", "season", "soil_type", "irrigation"]
    for col in cat_cols:
        if df[col].isna().any():
            mode_val = df[col].mode()
            df[col] = df[col].fillna(mode_val.iloc[0] if not mode_val.empty else "Unknown")

    cleaned_records = int(len(df))
    quality_passed = cleaned_records >= 100 and df[required_cols].isna().sum().sum() == 0

    report = {
        "dataset_name": "Crop Yield Dataset",
        "dataset_source": dataset_source,
        "total_records": total_records,
        "missing_values_total": total_missing_cells,
        "missing_values_by_column": missing_before,
        "duplicate_records_removed": duplicate_records,
        "invalid_records_removed": invalid_target_count,
        "invalid_feature_values_repaired": invalid_feature_count,
        "cleaned_records": cleaned_records,
        "quality_passed": bool(quality_passed),
    }

    if processed_path is not None:
        processed_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(processed_path, index=False)

    return df, report


def clean_price_dataset(
    raw_path: Path,
    processed_path: Path = None,
    dataset_source: str = "Sample Demonstration Dataset (Agmarknet/eNAM-modeled)",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean mandi market price time-series dataset and generate quality report."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Price dataset not found at {raw_path}")

    df = pd.read_csv(raw_path)
    total_records = int(len(df))

    required_cols = ["date", "state", "district", "mandi", "crop", "modal_price_inr_pq"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Price dataset is missing required columns: {missing_cols}")

    total_missing_cells = int(df[required_cols].isna().sum().sum())
    missing_before = {col: int(df[col].isna().sum()) for col in required_cols if df[col].isna().sum() > 0}

    df["state"] = _standardize_text(df["state"])
    df["district"] = _standardize_text(df["district"])
    df["mandi"] = df["mandi"].astype(str).str.strip()
    df["crop"] = _standardize_text(df["crop"], CANONICAL_CROPS)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["modal_price_inr_pq"] = pd.to_numeric(df["modal_price_inr_pq"], errors="coerce")

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["date", "state", "district", "mandi", "crop"]).copy()
    duplicate_records = int(before_dedup - len(df))

    invalid_mask = df["date"].isna() | (df["modal_price_inr_pq"] <= 0)
    invalid_records = int(invalid_mask.sum())
    df.loc[df["modal_price_inr_pq"] <= 0, "modal_price_inr_pq"] = np.nan
    df = df.dropna(subset=["date"]).copy()

    # Sort chronologically and apply justified short-gap time-series interpolation per series
    df = df.sort_values(["state", "district", "mandi", "crop", "date"]).reset_index(drop=True)
    df["modal_price_inr_pq"] = df.groupby(["state", "district", "mandi", "crop"])[
        "modal_price_inr_pq"
    ].transform(lambda s: s.interpolate(method="linear", limit=2, limit_area="inside"))

    # Drop any remaining unrecoverable missing target prices
    remaining_missing = int(df["modal_price_inr_pq"].isna().sum())
    df = df.dropna(subset=["modal_price_inr_pq"]).copy()

    cleaned_records = int(len(df))
    quality_passed = cleaned_records >= 100

    report = {
        "dataset_name": "Mandi Market Price Dataset",
        "dataset_source": dataset_source,
        "total_records": total_records,
        "missing_values_total": total_missing_cells,
        "missing_values_by_column": missing_before,
        "duplicate_records_removed": duplicate_records,
        "invalid_records_removed": invalid_records + remaining_missing,
        "cleaned_records": cleaned_records,
        "quality_passed": bool(quality_passed),
    }

    if processed_path is not None:
        processed_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(processed_path, index=False)

    return df, report


def save_quality_reports(yield_report: Dict[str, Any], price_report: Dict[str, Any]) -> Path:
    """Persist data quality reports to processed directory."""
    out = Config.DATASET_PROCESSED_DIR / "data_quality_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"yield": yield_report, "price": price_report}, indent=2), encoding="utf-8")
    return out
