# Smart Crop Yield and Price Predictor Using Machine Learning

**Empowering Farmers with Machine Learning and Smart Agricultural Predictions.**

A full-stack agricultural decision-support web application built with **Python, Flask, SQLite, Bootstrap 5, Chart.js, Scikit-learn, XGBoost, Statsmodels (ARIMA), and PyTorch (LSTM)**, featuring bilingual **English & Kannada (ಕನ್ನಡ)** support.

---

## 1. Project Architecture

- **Frontend (`templates/`, `static/`)**: Responsive Bootstrap 5 UI with green/white agricultural theme, Chart.js interactive visualizations, cascading State → District → Mandi selectors, NASA POWER weather auto-fill, and English/Kannada language toggle.
- **Backend (`app.py`, `config.py`, `translations.py`)**: Flask server with Flask-WTF CSRF protection, Werkzeug password hashing, session-based authentication, parameterized SQLite queries, and graceful error handling.
- **Database (`database/database.py`)**: SQLite schema with 6 relational tables (`Users`, `Crop_Predictions`, `Price_Predictions`, `Profit_Calculations`, `Crop_Recommendations`, `Prediction_History`) linked via foreign keys.
- **Machine Learning (`ml/`)**:
  - `dataset_loader.py`: Generates/loads structured sample demonstration datasets (modeled on DES/Kaggle Crop Production & Agmarknet/eNAM) and supports optional live NASA POWER API weather lookup.
  - `data_preprocessing.py`: Standardizes names, removes duplicates, handles missing values (median for numeric inputs, mode for categoricals, short-gap linear interpolation for price time series), drops invalid targets, and generates `data_quality_report.json`.
  - `yield_prediction.py`: Compares **Linear Regression**, **Random Forest Regressor**, and **XGBoost Regressor** using 5-fold CV & 80/20 test split (`R²`, `MAE`, `RMSE`), selects the best model, and computes feature importance.
  - `price_prediction.py`: Evaluates **ARIMA** vs **PyTorch LSTM** on chronological 80/20 splits (`MAE`, `RMSE`) and forecasts future mandi modal prices.
  - `crop_recommendation.py`: Combines yield predictions, price forecasts, and CACP-based cultivation cost estimates to calculate profit and rank the **Top 5 Most Profitable Crops**.

---

## 2. Folder Structure

```text
smart-crop-predictor/
├── app.py
├── config.py
├── translations.py
├── requirements.txt
├── README.md
├── dataset/
│   ├── raw/
│   ├── processed/
│   └── sample/
├── models/
│   ├── yield_model.pkl
│   ├── price_model.pkl
│   └── preprocessors.pkl
├── ml/
│   ├── data_preprocessing.py
│   ├── data_validation.py
│   ├── dataset_loader.py
│   ├── yield_prediction.py
│   ├── price_prediction.py
│   ├── crop_recommendation.py
│   ├── train_models.py
│   └── model_evaluation.py
├── database/
│   └── database.py
├── templates/
│   ├── base.html, index.html, login.html, register.html,
│   ├── dashboard.html, yield_prediction.html, price_prediction.html,
│   └── profit.html, recommendation.html, history.html
├── static/
│   ├── css/style.css
│   ├── js/script.js
│   └── images/
└── tests/
    ├── test_app.py
    ├── test_models.py
    └── test_database.py
```

---

## 3. Installation & Setup

1. Open terminal in `smart-crop-predictor/`:
   ```bash
   cd smart-crop-predictor
   ```
2. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
3. Prepare datasets, clean data, and train ML models:
   ```bash
   python ml/train_models.py
   ```
4. Run automated tests:
   ```bash
   pytest -v
   ```
5. Start the Flask web server:
   ```bash
   python app.py
   ```
6. Open in browser: `http://127.0.0.1:5000`

---

## 4. VS Code Execution Instructions

1. Open the `smart-crop-predictor` folder in **Visual Studio Code**.
2. Select your Python 3.12 interpreter (`Ctrl+Shift+P` → `Python: Select Interpreter`).
3. Open the integrated terminal (`Ctrl+\``) and run `python ml/train_models.py` once to generate `models/*.pkl` and `dataset/processed/*`.
4. Open `app.py` and click **Run Python File** (or press `F5`), then visit `http://127.0.0.1:5000`.

---

## 5. Sample Test Inputs & Expected Outputs

- **Yield Prediction**:
  - State: `Karnataka`, District: `Mandya`, Crop: `Rice`, Season: `Kharif`, Area: `2.5` acres (`1.0117` ha), Soil: `Alluvial`, pH: `6.4`, N/P/K: `140/65/125`, Rainfall: `1100` mm, Temp: `27` °C, Humidity: `72%`, Fertilizer: `150` kg/ha, Irrigation: `Yes`
  - Output: Predicted yield in `q/ha`, total production in `quintals`, selected best model, R²/MAE/RMSE, and top influencing factors.
- **Price Prediction**:
  - State: `Karnataka`, District: `Mandya`, Mandi: `Mandya`, Crop: `Rice`, Forecast: `30` days
  - Output: Latest historical modal price, forecasted price, trend %, ARIMA vs LSTM comparison, and interactive Chart.js graph.

---

## 6. Karnataka 31-District Hub & Automatic Daily Government Updates

- **All 31 Karnataka Districts**: Stored in `data/karnataka_districts.json` and seeded into SQLite (`Karnataka_Districts`), with district-specific regional crops in `data/district_crops.json` (`District_Crops`).
- **Authentic Government Data (`DATA_GOV_IN_API_KEY`)**:
  - Register for a free API key at [data.gov.in](https://data.gov.in/) and set it before starting the app:
    ```powershell
    $env:DATA_GOV_IN_API_KEY="your-api-key-here"
    python app.py
    ```
  - You can also download official CSVs from [agmarknet.gov.in](https://agmarknet.gov.in/) or [enam.gov.in](https://enam.gov.in/) and upload them directly on the `/karnataka` page.
- **How Daily Automatic Updates Work (Even When the App Is Closed)**:
  - When the web app is running, visiting `/karnataka` triggers `modules/data_updater.py` (`run_daily_sync`) once per day if online, deduplicating records into `Government_Market_Prices` and logging to `Data_Sync_Logs`.
  - When the web app is **closed**, schedule the standalone updater script via **Windows Task Scheduler** (daily at 8:00 AM):
    ```powershell
    python "C:\Users\ichit\OneDrive\Desktop\mini project\smart-crop-predictor\modules\data_updater.py" --sync
    ```
    Or on Linux/macOS via `cron`:
    ```bash
    0 8 * * * cd /path/to/smart-crop-predictor && python modules/data_updater.py --sync
    ```

---

## 7. Future Enhancements

- Live Agmarknet / data.gov.in API synchronization with scheduled background ingestion.
- Satellite NDVI / soil moisture integration via Sentinel/Bhuvan APIs.
- Voice-assisted Kannada input and SMS/WhatsApp price alerts for farmers.
