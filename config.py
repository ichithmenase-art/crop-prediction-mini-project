import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


class Config:
    """Application configuration loaded from environment with safe defaults."""

    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-smart-crop-predictor-secret-key-change-in-prod")
    WTF_CSRF_ENABLED = True
    WTF_CSRF_TIME_LIMIT = 3600

    DATABASE_PATH = os.environ.get(
        "DATABASE_PATH", str(BASE_DIR / "database" / "smart_crop.db")
    )

    DATASET_RAW_DIR = BASE_DIR / "dataset" / "raw"
    DATASET_PROCESSED_DIR = BASE_DIR / "dataset" / "processed"
    DATASET_SAMPLE_DIR = BASE_DIR / "dataset" / "sample"
    MODELS_DIR = BASE_DIR / "models"
    STATIC_IMAGES_DIR = BASE_DIR / "static" / "images"

    YIELD_MODEL_PATH = MODELS_DIR / "yield_model.pkl"
    PRICE_MODEL_PATH = MODELS_DIR / "price_model.pkl"
    PREPROCESSORS_PATH = MODELS_DIR / "preprocessors.pkl"

    # Unit conversion constant: 1 hectare = 2.47105 acres
    ACRES_PER_HECTARE = 2.47105

    # Supported languages
    LANGUAGES = ["en", "kn"]
    DEFAULT_LANGUAGE = "en"

    # External API endpoints (optional live fetch with graceful offline fallback)
    NASA_POWER_API_URL = "https://power.larc.nasa.gov/api/temporal/monthly/point"
    DATA_GOV_IN_API_KEY = os.environ.get("DATA_GOV_IN_API_KEY", "")
