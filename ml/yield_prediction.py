"""Crop Yield Prediction ML pipeline (Linear Regression, Random Forest, XGBoost)."""

from functools import lru_cache
from typing import Any, Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from config import Config
from ml.model_evaluation import compute_regression_metrics

CATEGORICAL_FEATURES = ["state", "district", "crop", "season", "soil_type", "irrigation"]
NUMERIC_FEATURES = [
    "land_area_ha", "soil_ph", "nitrogen", "phosphorus",
    "potassium", "rainfall", "temperature", "humidity", "fertilizer_usage",
]
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )


def _aggregate_feature_importance(pipeline: Pipeline) -> List[Dict[str, Any]]:
    """Aggregate one-hot encoded feature importances back to human-readable feature names."""
    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_)
    else:
        return []

    grouped: Dict[str, float] = {}
    for raw_name, imp in zip(feature_names, importances):
        # Names look like 'cat__crop_Rice' or 'num__rainfall'
        clean = raw_name.split("__", 1)[-1]
        base_feat = clean
        for cat in CATEGORICAL_FEATURES:
            if clean.startswith(f"{cat}_"):
                base_feat = cat
                break
        grouped[base_feat] = grouped.get(base_feat, 0.0) + float(imp)

    total = sum(grouped.values()) or 1.0
    label_map = {
        "crop": "Crop Type",
        "rainfall": "Rainfall (mm)",
        "temperature": "Temperature (°C)",
        "soil_ph": "Soil pH",
        "nitrogen": "Nitrogen (N)",
        "phosphorus": "Phosphorus (P)",
        "potassium": "Potassium (K)",
        "fertilizer_usage": "Fertilizer Usage",
        "irrigation": "Irrigation Availability",
        "soil_type": "Soil Type",
        "season": "Cropping Season",
        "humidity": "Humidity (%)",
        "state": "State",
        "district": "District",
        "land_area_ha": "Land Area",
    }

    ranked = sorted(
        [
            {"feature": k, "label": label_map.get(k, k.title()), "importance": round((v / total) * 100.0, 2)}
            for k, v in grouped.items()
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )
    return ranked[:8]


def train_and_evaluate_yield_models(df: pd.DataFrame) -> Dict[str, Any]:
    """Train Linear Regression, Random Forest, and XGBoost; select best by validation R2/RMSE."""
    X = df[ALL_FEATURES].copy()
    y = df["yield_qph"].astype(float).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=160, max_depth=16, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "XGBoost Regressor": XGBRegressor(
            n_estimators=220, max_depth=6, learning_rate=0.08, subsample=0.85,
            colsample_bytree=0.85, random_state=42, n_jobs=-1
        ),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results: Dict[str, Dict[str, Any]] = {}
    trained_pipelines: Dict[str, Pipeline] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline([
            ("preprocessor", _build_preprocessor()),
            ("model", estimator),
        ])
        cv_r2 = float(np.mean(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)))
        pipe.fit(X_train, y_train)
        preds = np.clip(pipe.predict(X_test), 0.5, None)
        metrics = compute_regression_metrics(y_test, preds)
        metrics["cv_r2"] = round(cv_r2, 4)

        results[name] = metrics
        trained_pipelines[name] = pipe

    # Select best model by lowest test RMSE (tie-breaker highest R2)
    best_name = min(results.keys(), key=lambda k: (results[k]["rmse"], -results[k]["r2"]))
    best_pipeline = trained_pipelines[best_name]
    feature_importance = _aggregate_feature_importance(best_pipeline)

    artifact = {
        "best_model_name": best_name,
        "pipeline": best_pipeline,
        "metrics": results,
        "best_metrics": results[best_name],
        "feature_importance": feature_importance,
        "valid_states": sorted(df["state"].unique().tolist()),
        "valid_districts": sorted(df["district"].unique().tolist()),
        "valid_crops": sorted(df["crop"].unique().tolist()),
        "dataset_rows": int(len(df)),
    }

    Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, Config.YIELD_MODEL_PATH)
    joblib.dump(best_pipeline.named_steps["preprocessor"], Config.PREPROCESSORS_PATH)
    return artifact


@lru_cache(maxsize=1)
def load_yield_artifact() -> Dict[str, Any]:
    """Load saved yield model artifact from disk (cached in memory for fast predictions)."""
    if not Config.YIELD_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained yield model not found at {Config.YIELD_MODEL_PATH}. Run ml/train_models.py first."
        )
    return joblib.load(Config.YIELD_MODEL_PATH)


def generate_farmer_explanation(cleaned_input: Dict[str, Any], top_factors: List[Dict[str, Any]]) -> List[str]:
    """Create simple farmer-friendly explanations for the yield prediction."""
    notes: List[str] = []
    if cleaned_input["irrigation"] == "Yes":
        notes.append("Irrigation availability supports stable moisture and improves expected yield.")
    else:
        notes.append("Rainfed farming depends heavily on seasonal rainfall; timely moisture conservation is advised.")

    ph = cleaned_input["soil_ph"]
    if 6.0 <= ph <= 7.5:
        notes.append(f"Soil pH ({ph}) is in the optimal range (6.0–7.5) for nutrient uptake.")
    elif ph < 6.0:
        notes.append(f"Soil pH ({ph}) is slightly acidic; agricultural lime may help balance soil acidity.")
    else:
        notes.append(f"Soil pH ({ph}) is alkaline; gypsum/organic matter can help improve nutrient availability.")

    if cleaned_input["nitrogen"] < 100 or cleaned_input["phosphorus"] < 40 or cleaned_input["potassium"] < 80:
        notes.append("One or more NPK soil nutrients are below moderate levels; balanced fertilization can boost yield.")
    else:
        notes.append("Soil NPK nutrient levels are well-balanced for healthy crop growth.")

    if top_factors:
        top_names = ", ".join(f["label"] for f in top_factors[:3])
        notes.append(f"Top model-identified drivers for this prediction: {top_names}.")
    return notes


def predict_crop_yield(cleaned_input: Dict[str, Any]) -> Dict[str, Any]:
    """Predict yield (quintals/ha) and total production (quintals) for validated user input."""
    artifact = load_yield_artifact()
    pipeline: Pipeline = artifact["pipeline"]

    land_area_ha = round(cleaned_input["land_area_acres"] / Config.ACRES_PER_HECTARE, 4)

    row = pd.DataFrame([{
        "state": cleaned_input["state"],
        "district": cleaned_input["district"],
        "crop": cleaned_input["crop"],
        "season": cleaned_input["season"],
        "land_area_ha": land_area_ha,
        "soil_type": cleaned_input["soil_type"],
        "soil_ph": cleaned_input["soil_ph"],
        "nitrogen": cleaned_input["nitrogen"],
        "phosphorus": cleaned_input["phosphorus"],
        "potassium": cleaned_input["potassium"],
        "rainfall": cleaned_input["rainfall"],
        "temperature": cleaned_input["temperature"],
        "humidity": cleaned_input["humidity"],
        "fertilizer_usage": cleaned_input["fertilizer_usage"],
        "irrigation": cleaned_input["irrigation"],
    }])

    predicted_yield_qph = float(np.clip(pipeline.predict(row)[0], 0.5, None))
    total_production_q = predicted_yield_qph * land_area_ha

    return {
        "predicted_yield_qph": round(predicted_yield_qph, 2),
        "land_area_acres": round(cleaned_input["land_area_acres"], 2),
        "land_area_ha": land_area_ha,
        "total_production_q": round(total_production_q, 2),
        "selected_model": artifact["best_model_name"],
        "metrics": artifact["best_metrics"],
        "all_model_metrics": artifact["metrics"],
        "feature_importance": artifact["feature_importance"],
        "explanations": generate_farmer_explanation(cleaned_input, artifact["feature_importance"]),
        "dataset_source": "Sample Demonstration Dataset (DES & Kaggle-modeled)",
    }
