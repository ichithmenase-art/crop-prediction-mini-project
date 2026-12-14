"""Main Flask application for Smart Crop Yield and Price Predictor."""

import json
import sqlite3
from functools import wraps
from typing import Any, Dict

from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from flask_wtf.csrf import CSRFError, CSRFProtect

from config import Config
from database.database import (
    authenticate_user,
    create_user,
    get_full_user_history,
    get_user_by_id,
    get_user_dashboard_data,
    init_db,
    save_crop_prediction,
    save_crop_recommendation,
    save_price_prediction,
    save_profit_calculation,
    update_user_language,
)
from ml.crop_recommendation import calculate_profit, recommend_top_crops
from ml.data_validation import (
    VALID_SEASONS,
    VALID_SOIL_TYPES,
    validate_price_input,
    validate_profit_input,
    validate_yield_input,
)
from ml.dataset_loader import CROP_PROFILES, LOCATION_METADATA, fetch_nasa_power_weather
from ml.price_prediction import predict_crop_price, predict_one_year_and_forecast
from modules.historical_collector import (
    AGMARKNET_CSV,
    MAMCOS_CSV,
    _merge_into_csv,
    _normalize_row,
    ensure_historical_csvs,
)
from ml.yield_prediction import load_yield_artifact, predict_crop_yield
from modules.data_updater import get_sync_status_summary, run_daily_sync
from modules.database_manager import (
    query_government_prices,
    seed_karnataka_data,
    set_app_setting,
    upsert_government_prices,
)
from modules.district_manager import (
    get_all_karnataka_districts,
    get_crops_for_district,
    get_district_details,
)
from modules.government_data import parse_agmarknet_csv
from modules.price_prediction import predict_karnataka_price_horizons
from translations import get_translations

app = Flask(__name__)
app.config.from_object(Config)
csrf = CSRFProtect(app)


def _get_lang() -> str:
    lang = session.get("lang", Config.DEFAULT_LANGUAGE)
    return lang if lang in Config.LANGUAGES else Config.DEFAULT_LANGUAGE


def _current_user() -> Dict[str, Any] | None:
    uid = session.get("user_id")
    if not uid:
        return None
    return get_user_by_id(uid, app.config["DATABASE_PATH"])


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            t = get_translations(_get_lang())
            flash(t["auth_required"], "warning")
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)

    return wrapped


def _load_quality_report() -> Dict[str, Any]:
    report_path = Config.DATASET_PROCESSED_DIR / "data_quality_report.json"
    if report_path.exists():
        try:
            return json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _valid_sets():
    states = set(LOCATION_METADATA.keys())
    districts = {d for s in LOCATION_METADATA.values() for d in s.keys()}
    crops = set(CROP_PROFILES.keys())
    return states, districts, crops


@app.context_processor
def inject_globals():
    lang = _get_lang()
    return {
        "t": get_translations(lang),
        "lang": lang,
        "current_user": _current_user(),
        "locations_map": LOCATION_METADATA,
        "crops_list": sorted(CROP_PROFILES.keys()),
        "seasons_list": sorted(VALID_SEASONS),
        "soil_types_list": sorted(VALID_SOIL_TYPES),
    }


@app.route("/set-language/<lang>")
def set_language(lang: str):
    if lang in Config.LANGUAGES:
        session["lang"] = lang
        if session.get("user_id"):
            update_user_language(session["user_id"], lang, app.config["DATABASE_PATH"])
    return redirect(request.referrer or url_for("index"))


@app.route("/")
def index():
    quality_report = _load_quality_report()
    yield_metrics = {}
    best_yield_model = "Not trained yet"
    try:
        art = load_yield_artifact()
        yield_metrics = art.get("best_metrics", {})
        best_yield_model = art.get("best_model_name", "Unknown")
    except FileNotFoundError:
        pass
    return render_template(
        "index.html",
        quality_report=quality_report,
        yield_metrics=yield_metrics,
        best_yield_model=best_yield_model,
    )


@app.route("/register", methods=["GET", "POST"])
def register():
    if session.get("user_id"):
        return redirect(url_for("dashboard"))

    t = get_translations(_get_lang())
    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        phone = request.form.get("phone", "").strip()
        state = request.form.get("state", "Karnataka").strip()
        district = request.form.get("district", "Bengaluru Rural").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        errors = []
        if len(full_name) < 2:
            errors.append("Full name must be at least 2 characters.")
        if "@" not in email or "." not in email:
            errors.append("Please enter a valid email address.")
        if len(password) < 6:
            errors.append("Password must be at least 6 characters.")
        if password != confirm_password:
            errors.append("Passwords do not match.")

        if errors:
            for err in errors:
                flash(err, "danger")
            return render_template("register.html"), 400

        try:
            user_id = create_user(
                full_name=full_name,
                email=email,
                password=password,
                phone=phone,
                state=state,
                district=district,
                preferred_language=_get_lang(),
                db_path=app.config["DATABASE_PATH"],
            )
            session["user_id"] = user_id
            session["user_name"] = full_name
            flash(t["register_success"], "success")
            return redirect(url_for("dashboard"))
        except sqlite3.IntegrityError:
            flash("An account with this email already exists.", "danger")
            return render_template("register.html"), 400
        except Exception as exc:
            flash(f"Registration failed: {exc}", "danger")
            return render_template("register.html"), 500

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user_id"):
        return redirect(url_for("dashboard"))

    t = get_translations(_get_lang())
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not email or not password:
            flash("Email and password are required.", "danger")
            return render_template("login.html"), 400

        user = authenticate_user(email, password, app.config["DATABASE_PATH"])
        if user:
            session["user_id"] = user["id"]
            session["user_name"] = user["full_name"]
            session["lang"] = user.get("preferred_language", "en")
            flash(t["login_success"], "success")
            next_url = request.args.get("next") or url_for("dashboard")
            return redirect(next_url)
        flash(t["login_failed"], "danger")
        return render_template("login.html"), 401

    return render_template("login.html")


@app.route("/logout")
def logout():
    lang = _get_lang()
    session.clear()
    session["lang"] = lang
    flash(get_translations(lang)["logout_success"], "info")
    return redirect(url_for("index"))


@app.route("/dashboard")
@login_required
def dashboard():
    data = get_user_dashboard_data(session["user_id"], app.config["DATABASE_PATH"])
    quality_report = _load_quality_report()
    return render_template("dashboard.html", dash=data, quality_report=quality_report)


@app.route("/yield-prediction", methods=["GET", "POST"])
@login_required
def yield_prediction():
    result = None
    form_data = {}
    if request.method == "POST":
        form_data = request.form.to_dict()
        states, districts, crops = _valid_sets()
        ok, errors, cleaned = validate_yield_input(form_data, states, districts, crops)
        if not ok:
            for err in errors:
                flash(err, "danger")
            return render_template("yield_prediction.html", result=None, form_data=form_data), 400
        try:
            result = predict_crop_yield(cleaned)
            save_crop_prediction(session["user_id"], cleaned, result, app.config["DATABASE_PATH"])
            session["last_yield_qph"] = result["predicted_yield_qph"]
            session["last_land_acres"] = result["land_area_acres"]
            session["last_crop"] = cleaned["crop"]
            flash("Crop yield prediction completed and saved to your history.", "success")
        except FileNotFoundError as exc:
            flash(str(exc), "danger")
            return render_template("yield_prediction.html", result=None, form_data=form_data), 500
        except Exception as exc:
            flash(f"Prediction error: {exc}", "danger")
            return render_template("yield_prediction.html", result=None, form_data=form_data), 500

    return render_template("yield_prediction.html", result=result, form_data=form_data)


@app.route("/price-prediction", methods=["GET", "POST"])
@login_required
def price_prediction():
    result = None
    form_data = {}
    try:
        ensure_historical_csvs()
    except Exception:
        pass

    if request.method == "POST":
        form_data = request.form.to_dict()
        states, _, crops = _valid_sets()
        ok, errors, cleaned = validate_price_input(form_data, states, crops)
        if not ok:
            for err in errors:
                flash(err, "danger")
            return render_template("price_prediction.html", result=None, form_data=form_data), 400
        cleaned["variety"] = form_data.get("variety", "").strip() if cleaned["crop"].lower() == "arecanut" else ""
        try:
            result = predict_one_year_and_forecast(cleaned)
            if result.get("latest_historical_price", 0) > 0:
                save_price_prediction(session["user_id"], cleaned, result, app.config["DATABASE_PATH"])
                session["last_price_pq"] = result["predicted_price"]
                session["last_crop"] = cleaned["crop"]
            if result.get("prediction_available"):
                flash("1-year historical analysis and future price forecast generated.", "success")
            else:
                flash(result.get("insufficient_data_warning", "Insufficient historical data for ML forecasting."), "warning")
        except (FileNotFoundError, ValueError) as exc:
            flash(str(exc), "danger")
            return render_template("price_prediction.html", result=None, form_data=form_data), 400
        except Exception as exc:
            flash(f"Price forecasting error: {exc}", "danger")
            return render_template("price_prediction.html", result=None, form_data=form_data), 500

    return render_template("price_prediction.html", result=result, form_data=form_data)


@app.route("/price-prediction/upload-csv", methods=["POST"])
@login_required
def price_prediction_upload_csv():
    """Upload a 1-year AGMARKNET or MAMCOS CSV directly into data/historical_prices/."""
    file = request.files.get("csv_file")
    dataset_type = request.form.get("dataset_type", "agmarknet")
    if not file or not file.filename:
        flash("Please select a historical CSV file to upload.", "warning")
        return redirect(url_for("price_prediction"))
    try:
        content = file.read().decode("utf-8", errors="ignore")
        parsed = parse_agmarknet_csv(content, source_label=f"User Historical CSV ({file.filename})")
        normalized = []
        for r in parsed:
            norm = _normalize_row(r, f"User Historical CSV ({file.filename})")
            if norm:
                normalized.append(norm)
        target_csv = MAMCOS_CSV if dataset_type == "mamcos" else AGMARKNET_CSV
        added = _merge_into_csv(target_csv, normalized)
        upsert_government_prices(parsed, db_path=app.config["DATABASE_PATH"])
        flash(f"Imported {len(normalized)} historical rows from {file.filename} ({added} new added to {target_csv.name}).", "success")
    except Exception as exc:
        flash(f"Failed to import historical CSV: {exc}", "danger")
    return redirect(url_for("price_prediction"))


@app.route("/profit", methods=["GET", "POST"])
@login_required
def profit():
    result = None
    form_data = {
        "crop": session.get("last_crop", "Rice"),
        "predicted_yield_qph": session.get("last_yield_qph", ""),
        "land_area_acres": session.get("last_land_acres", ""),
        "predicted_price_pq": session.get("last_price_pq", ""),
        "cultivation_cost": "",
    }
    if request.method == "POST":
        form_data = request.form.to_dict()
        ok, errors, cleaned = validate_profit_input(form_data)
        if not ok:
            for err in errors:
                flash(err, "danger")
            return render_template("profit.html", result=None, form_data=form_data), 400
        try:
            result = calculate_profit(
                predicted_yield_qph=cleaned["predicted_yield_qph"],
                land_area_acres=cleaned["land_area_acres"],
                predicted_price_pq=cleaned["predicted_price_pq"],
                crop=cleaned["crop"],
                custom_cultivation_cost=cleaned["cultivation_cost"],
            )
            save_profit_calculation(session["user_id"], result, app.config["DATABASE_PATH"])
            flash("Profit estimate calculated and saved.", "success")
        except Exception as exc:
            flash(f"Profit calculation error: {exc}", "danger")
            return render_template("profit.html", result=None, form_data=form_data), 500

    return render_template("profit.html", result=result, form_data=form_data)


@app.route("/recommendation", methods=["GET", "POST"])
@login_required
def recommendation():
    result = None
    form_data = {}
    if request.method == "POST":
        form_data = request.form.to_dict()
        # Use Rice as placeholder for shared agronomic validator
        probe = {**form_data, "crop": "Rice"}
        states, districts, crops = _valid_sets()
        ok, errors, cleaned = validate_yield_input(probe, states, districts, crops)
        if not ok:
            for err in errors:
                flash(err, "danger")
            return render_template("recommendation.html", result=None, form_data=form_data), 400
        try:
            result = recommend_top_crops(cleaned, top_n=5)
            save_crop_recommendation(session["user_id"], cleaned, result, app.config["DATABASE_PATH"])
            flash("Top 5 profitable crop recommendations generated.", "success")
        except Exception as exc:
            flash(f"Recommendation error: {exc}", "danger")
            return render_template("recommendation.html", result=None, form_data=form_data), 500

    return render_template("recommendation.html", result=result, form_data=form_data)


@app.route("/history")
@login_required
def history():
    hist = get_full_user_history(session["user_id"], app.config["DATABASE_PATH"])
    return render_template("history.html", hist=hist)


@app.route("/api/weather")
def api_weather():
    state = request.args.get("state", "Karnataka")
    district = request.args.get("district", "Bengaluru Rural")
    info = LOCATION_METADATA.get(state, {}).get(district)
    if not info:
        return jsonify({"error": "Unknown state or district"}), 404
    live = fetch_nasa_power_weather(info["lat"], info["lon"])
    if live:
        return jsonify(live)
    return jsonify({
        "temperature": 26.5,
        "humidity": 68.0,
        "rainfall": 820.0,
        "source": "Local Offline Fallback (NASA POWER unreachable)",
    })


@app.route("/api/quality-report")
def api_quality_report():
    return jsonify(_load_quality_report())


@app.route("/karnataka", methods=["GET", "POST"])
def karnataka_hub():
    db_path = app.config["DATABASE_PATH"]
    districts = get_all_karnataka_districts(db_path=db_path)
    selected_district = request.values.get("district", "Bengaluru Rural")
    dist_info = get_district_details(selected_district, db_path=db_path) or (districts[0] if districts else None)
    if dist_info:
        selected_district = dist_info["name"]

    district_crops = get_crops_for_district(selected_district, db_path=db_path)
    crop_names = [c["crop_name"] for c in district_crops]
    selected_crop = request.values.get("crop", crop_names[0] if crop_names else "Ragi")
    if crop_names and selected_crop not in crop_names:
        selected_crop = crop_names[0]

    selected_market = request.values.get(
        "market", dist_info["mandis"][0] if dist_info and dist_info["mandis"] else selected_district
    )

    # Automatic daily sync check (non-blocking if offline or already synced today)
    try:
        run_daily_sync(force=False, db_path=db_path)
    except Exception:
        pass

    sync_status = get_sync_status_summary(db_path=db_path)
    gov_prices = query_government_prices(district=selected_district, crop_name=selected_crop, limit=30, db_path=db_path)
    if not gov_prices:
        gov_prices = query_government_prices(crop_name=selected_crop, limit=20, db_path=db_path)

    prediction = predict_karnataka_price_horizons(
        district=selected_district,
        crop_name=selected_crop,
        market_name=selected_market,
        db_path=db_path,
    )

    return render_template(
        "karnataka.html",
        districts=districts,
        dist_info=dist_info,
        district_crops=district_crops,
        selected_district=selected_district,
        selected_crop=selected_crop,
        selected_market=selected_market,
        sync_status=sync_status,
        gov_prices=gov_prices,
        prediction=prediction,
    )


@app.route("/api/karnataka/districts")
def api_karnataka_districts():
    return jsonify(get_all_karnataka_districts(db_path=app.config["DATABASE_PATH"]))


@app.route("/api/karnataka/crops/<district_name>")
def api_karnataka_crops(district_name: str):
    db_path = app.config["DATABASE_PATH"]
    return jsonify({
        "district": get_district_details(district_name, db_path=db_path),
        "crops": get_crops_for_district(district_name, db_path=db_path),
    })


@app.route("/api/karnataka/prices")
def api_karnataka_prices():
    district = request.args.get("district")
    crop = request.args.get("crop")
    return jsonify(query_government_prices(district=district, crop_name=crop, limit=100, db_path=app.config["DATABASE_PATH"]))


@app.route("/api/karnataka/predict-price")
def api_karnataka_predict_price():
    district = request.args.get("district", "Bengaluru Rural")
    crop = request.args.get("crop", "Ragi")
    market = request.args.get("market")
    return jsonify(predict_karnataka_price_horizons(district, crop, market, db_path=app.config["DATABASE_PATH"]))


@app.route("/api/karnataka/sync", methods=["POST"])
def api_karnataka_sync():
    res = run_daily_sync(force=True, db_path=app.config["DATABASE_PATH"])
    flash(f"Data Sync [{res['status']}]: {res['message']}", "info" if res["status"] != "UPDATED" else "success")
    return redirect(request.referrer or url_for("karnataka_hub"))


@app.route("/api/karnataka/save-api-key", methods=["POST"])
def api_karnataka_save_key():
    api_key = request.form.get("api_key", "").strip()
    if not api_key:
        flash("Please enter a valid data.gov.in API key.", "warning")
        return redirect(url_for("karnataka_hub"))
    set_app_setting("DATA_GOV_IN_API_KEY", api_key, db_path=app.config["DATABASE_PATH"])
    res = run_daily_sync(force=True, db_path=app.config["DATABASE_PATH"])
    flash(f"API Key saved! Sync [{res['status']}]: {res['message']}", "success" if res["status"] == "UPDATED" else "info")
    return redirect(url_for("karnataka_hub"))


@app.route("/api/karnataka/upload-csv", methods=["POST"])
def api_karnataka_upload_csv():
    file = request.files.get("csv_file")
    if not file or not file.filename:
        flash("Please choose an official AGMARKNET/e-NAM CSV file to upload.", "warning")
        return redirect(url_for("karnataka_hub"))
    try:
        content = file.read().decode("utf-8", errors="ignore")
        records = parse_agmarknet_csv(content, source_label=f"Official CSV ({file.filename})")
        inserted = upsert_government_prices(records, db_path=app.config["DATABASE_PATH"])
        flash(f"Parsed {len(records)} government records from {file.filename} ({inserted} new stored).", "success")
    except Exception as exc:
        flash(f"Failed to parse CSV: {exc}", "danger")
    return redirect(url_for("karnataka_hub"))


@app.errorhandler(CSRFError)
def handle_csrf_error(e):
    flash("Session expired or invalid security token. Please submit the form again.", "warning")
    return redirect(request.referrer or url_for("index"))


@app.errorhandler(404)
def not_found(e):
    return render_template("index.html", quality_report=_load_quality_report(), yield_metrics={}, best_yield_model=""), 404


# Initialize SQLite schema & seed 31 Karnataka districts at startup
init_db(app.config["DATABASE_PATH"])
seed_karnataka_data(app.config["DATABASE_PATH"])

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
