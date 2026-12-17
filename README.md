# Multi-Model Tropical Weather Forecasting Engine (v2.3)

A modular, multi-target machine learning pipeline built to provide high-resolution, short-term **Temperature** and **Chance of Rain** forecasts for tropical microclimates across the Negros Island Region (NIR).

By utilizing a **Direct Forecasting** strategy, the system trains 24 independent Random Forest models per municipality (`12` temperature regressors and `12` calibrated rain probability classifiers) on a weekly 90-day rolling window (`v2.1`), blending multi-source live telemetry with PAGASA Automated Weather Station (AWS) ground-truth sensors and syncing predictions, actual observations, and retrain diagnostics to Google Sheets.

---

## Core Features

*   **Multi-Page Read-Only Interactive Streamlit Dashboard (`app.py` + `src/ui/`):** Uses `st.navigation` and `st.Page` with a shared municipality selector (`sidebar.py`) across three focused pages:
    *   **🌦️ Live Forecast & Evaluation (`forecast_views.py`, `evaluation_views.py`):** Displays live station conditions (Open-Meteo, MET Norway, and PAGASA AWS ground rainfall), renders the latest 12-hour forecast batch without writing duplicate rows on refresh, and evaluates real-world Temperature and Rain accuracy.
    *   **🌀 NIR Wind & PAR Tracker (`regional_map_views.py`, `regional_map_data.py`):** Displays an interactive PyDeck regional wind vector map across all 62 municipalities in Negros Occidental, Negros Oriental, and Siquijor alongside an upper-right Philippines + Philippine Area of Responsibility (PAR) map tracking live Tropical Cyclones (GDACS) and Low Pressure Areas (`<1006 hPa`).
    *   **🧠 ML Pipeline & Retrain Monitor (`ml_process_views.py`):** Inspects town-specific weekly rolling-window retrain runs (`RETRAIN_LOGS`), held-out validation `MAE` & `Brier Score` drift trends, 90-day wet-hour base rates, and `+1h` vs. `+12h` atmospheric feature importance weights.
*   **Weekly 90-Day Rolling-Window Retraining (`v2.1` / `--retrain`):** Automatically refreshes the 90-day training window and recompiles all 1,488 models (`24` models × `62` municipalities) on a weekly schedule, logging held-out validation metrics, sample counts, and feature importances to Google Sheets (`RETRAIN_LOGS`) and `outputs/retrain_history.csv`.
*   **Dual Predicted vs. Actual Accuracy Evaluation:**
    *   **🌡️ Temperature Accuracy:** Aggregates overlapping multi-horizon forecasts (`+1h` to `+12h`) per observed timestamp (`±45 min` nearest-hour matching via `merge_asof`) to compute real-world **Mean Absolute Error (`± MAE °C`)** and plot smooth Predicted vs. Actual temperature curves.
    *   **🌧️ Rain Probability & PAGASA Intensity Evaluation:** Logs observed hourly precipitation (`actual_precip_mm` from Open-Meteo + PAGASA AWS) alongside every forecast batch and evaluates rain probability calibration using **Brier Score**, **Rain vs. Dry Hit Rate (%)**, **Peak Observed Rain (`mm/hr`)**, and a **dual-axis chart** pairing **Average Predicted Rain Probability (%)** (left axis) with **PAGASA Color-Coded Observed Rainfall Intensity (`mm/hr`)** bars (`🔵 Light 0.1–2.5`, `🟡 Moderate 2.5–7.5`, `🟠 Heavy 7.5–15.0`, `🔴 Intense/Torrential >15.0 mm/hr`) and binary rain-event shading (`> 0.1 mm`) on the right axis.
*   **PAGASA AWS Ground-Truth Sensor Boost (`src/pagasa_aws.py`):** Scrapes live observations from PAGASA Automated Weather Stations across Negros and Central Visayas using Python's built-in `html.parser`, blending near-station humidity (`≤ 35 km`) and applying a decaying near-term rain boost (`+1h` to `+3h`) whenever active ground rainfall (`mm/hr > 0`) is detected.
*   **Regularized Rain Classifier & Physical Sanity Checks (`v2.1`):** Uses strongly regularized `RandomForestClassifier` models (`max_depth=5`, `min_samples_leaf=30`, `max_features="sqrt"`, `.predict_proba()`) trained without class-weight inflation, paired with clear-sky physical caps (`cloud_cover < 20%` and `0.0 mm/hr` PAGASA rainfall) and atomic `.joblib` file recovery.
*   **Deduplicated Per-Municipality Google Sheets & CSV Storage (`src/sheets_db.py`):** Automatically creates and upgrades dedicated municipality tabs (`SIBULAN`, `DAUIN`, `SAN_JUAN`, etc.) plus the global `RETRAIN_LOGS` tab inside `NIR_Weather_Logs` via `gspread` with built-in duplicate-batch guards and schema-safe CSV fallbacks (`outputs/history_<town>.csv`).
*   **10-Feature Thermodynamic & Pressure-Delta Physics Engine (`v2.1`):** Evaluates temperature, relative humidity, surface pressure, cloud cover, wind speed, **Magnus-formula dew point spread (`dew_point_spread`)**, and **multi-hour barometric pressure tendencies (`pressure_delta_3h`, `pressure_delta_24h`)** alongside diurnal/seasonal signals (`hour`, `month`) to detect near-surface saturation and filter twice-daily tropical pressure tides.
*   **Negros Island Region Registry & Full-Region Batch Mode:** Covers all 62 municipalities and cities across Negros Oriental, Negros Occidental, and Siquijor with custom microclimate factors and `--all` / `--retrain` CLI batch support.
*   **Automated Cloud Pipeline (`cron-job.org` + GitHub Actions):** Uses `workflow_dispatch` webhooks triggered every 3 hours (`cron-job.org`) with dynamic `actions/cache` keys to log all 62 NIR municipalities and execute weekly rolling retrains.

---

## Release History

### **v2.3** — Damped 3-Hour Residual Bias-Correction Loop (Temperature & Rain)
*   Added `_compute_3h_bias()` in `main.py` so every 3-hour cron run compares recent logged predictions (`[now - 3.5h, now + 0.5h]`) against live observed temperature and precipitation (`actual - predicted`), applying clamped, damped bias offsets (`0.35x` clamped to `±2.0 °C` for temperature; `0.30x` clamped to `±35%` for rain probability) decaying linearly across horizons `+1h` through `+6h`.

*   Added a **`Last 24h | Last 7d | All Time`** evaluation window selector (`src/ui/evaluation_views.py`) with baseline delta comparisons (`MAE`, `Brier Score`, and `Hit Rate`) across both Temperature and Rain evaluation tabs.

*   Hardened hourly batch deduplication in `src/sheets_db.py` (`YYYY-MM-DD HH` key) and floored `obs_time` to exact hours in `src/ui/evaluation_views.py` to eliminate duplicate near-timestamp points and vertical chart zig-zags.

*   Replaced silent `except Exception:` blocks across `src/` and `main.py` with structured `logging` diagnostics (`logger.warning` / `logger.debug`) for transparent error observability.

### **v2.2** — NIR Regional Wind Flow Map, PAR Cyclone/LPA Tracker & Dual-Axis Zero Lock
*   Set **🌀 NIR Wind & PAR Tracker** (`src/ui/regional_map_views.py` + `src/regional_map_data.py`) as the default landing page featuring a PyDeck wind vector map across Negros Occidental, Negros Oriental, and Siquijor paired with an upper-right Philippines + Philippine Area of Responsibility (PAR) inset map detecting active Tropical Cyclones and Low Pressure Areas (`<1006 hPa`).
*   Locked dual Y-axis `0` baseline alignment on the **Rain Probability & Intensity** chart (`src/ui/evaluation_views.py`) by binding interactive zoom/pan strictly to the X-axis (`encodings=["x"]`) with `nice=False` scales.

*   Populated `category` and `status` metadata on PAR boundary and NIR marker tooltips (`src/ui/regional_map_views.py`).
*   Added **Bais, Manjuyod, Mabinay, and Pamplona** to `src/locations.json` (`map_only: true` for background data collection while keeping the sidebar selector scoped to the 58 primary towns via `src/ui/sidebar.py`), made CLI batch counts dynamic (`main.py`), and added responsive text wrapping across regional wind metric cards (`src/ui/regional_map_views.py`).

### **v2.1** — Thermodynamic Feature Engineering, Regularized Rain Classifier & Compass Wind UI
*   Upgraded model version to **`v2.1`** and replaced redundant 1-hour lags with high-signal thermodynamic and synoptic features: **Magnus-formula Dew Point Spread (`dew_point_spread`)** and **3-hour / 24-hour Barometric Pressure Deltas (`pressure_delta_3h`, `pressure_delta_24h`)** across `src/data_engine.py`, `src/config.py`, and `main.py`.
*   Removed `class_weight="balanced"` probability inflation and introduced strongly regularized `RandomForestClassifier` hyperparameters (`max_depth=5`, `min_samples_leaf=30`, `max_features="sqrt"`) in `src/model_manager.py`, improving Sibulan held-out validation Brier score (`0.232` → `0.230`).
*   Added live wind direction ingestion (`wind_direction_10m` / `wind_from_direction`) across all telemetry fallback tiers (`src/telemetry.py`) and updated the Current Conditions UI card (`src/ui/forecast_views.py`) to display **8-point compass direction (`NE`, `SW`, etc.) and degree bearing** alongside wind speed.

### **v2.0** — Weekly 90-Day Rolling Retrain Pipeline & Multi-Page ML Monitor UI
*   Upgraded model lifecycle to **`v2.1`** with automated weekly 90-day rolling-window retraining (`--retrain`) and dynamic GitHub Actions model caching.
*   Added held-out validation metric tracking (`val_temp_mae`, `val_rain_brier`, `rain_pos_rate`) and `+1h` / `+12h` feature importance serialization in `src/model_manager.py`, synced to the new `RETRAIN_LOGS` Google Sheets tab and `outputs/retrain_history.csv`.
*   Refactored `app.py` to multi-page `st.navigation` / `st.Page` architecture with a shared sidebar municipality selector and added the **ML Pipeline & Retrain Monitor** page (`src/ui/ml_process_views.py`).

### **v1.2.1** — PAGASA Rainfall Intensity Color Tiers
*   Color-coded the secondary right-hand **Observed Rainfall (`mm/hr`)** bars using official PAGASA rainfall intensity thresholds (`🔵 Light 0.1–2.5 mm/hr`, `🟡 Moderate 2.5–7.5 mm/hr`, `🟠 Heavy 7.5–15.0 mm/hr`, `🔴 Intense/Torrential >15.0 mm/hr`) with per-tier tooltips and legend indicators.

### **v1.2.0** — Modular UI Architecture, Smoothed Evaluation Curves & Dual-Axis Rainfall Intensity
*   Refactored `app.py` into focused UI modules inside `src/ui/` (`sidebar.py`, `forecast_views.py`, `evaluation_views.py`).
*   Aggregated overlapping multi-horizon forecasts (`+1h` to `+12h`) per observed timestamp (`obs_time`) to eliminate vertical zig-zags in Predicted vs. Actual charts.
*   Added a secondary right-hand axis displaying observed rainfall intensity (`mm/hr`) and peak rainfall metrics alongside Predicted Rain Probability (%).

### **v1.1** — Observed Precipitation Logging & Rain Probability Accuracy Evaluation
*   Added 8th schema column `actual_precip_mm` (`src/telemetry.py`, `main.py`, `src/sheets_db.py`) with automatic Google Sheet header migration and schema-safe CSV reading (`_read_local_csv()`).
*   Implemented duplicate-batch guards for both local CSVs and Google Sheets.
*   Added **Rain Probability Accuracy** evaluation tab computing **Brier Score**, **Rain vs. Dry Hit Rate (%)**, and **Predicted Rain Probability (%) vs. Observed Rain Event (`0%` / `100%`)**.

### **v1.0** — Production Read-Only Cloud Dashboard & 58-Town Automated Pipeline
*   Launched read-only Streamlit Community Cloud viewer (`app.py`) reading the latest 12-hour forecast batch without creating duplicate rows on refresh.
*   Automated 3-hour full-region logging across all 62 NIR municipalities via `cron-job.org` + GitHub Actions (`actions/cache@v5`), calibrated `v1_real` Random Forest models, PAGASA AWS ground-truth sensor fusion (`src/pagasa_aws.py`), and `±45 min` nearest-hour Temperature MAE evaluation.

---

## Production-Grade Machine Learning Architecture

1. **Rolling 90-Day Atmospheric Data, Multi-Source Telemetry & PAGASA Ground Truth:** Ingests real 90-day historical hourly weather from Open-Meteo (refreshed weekly via `--retrain`) and pulls live station telemetry + observed precipitation (`actual_precip_mm`) from Open-Meteo, MET Norway (`api.met.no`), and PAGASA Automated Weather Stations (`src/pagasa_aws.py`) locked to `Asia/Manila` time across all 62 towns in Negros Oriental, Negros Occidental, and Siquijor.
2. **Direct Multi-Horizon Calibrated ML Architecture (`v2.1`):** Runs 24 independent look-ahead models per town (`12` `RandomForestRegressor` temperature models and `12` balanced `RandomForestClassifier` rain probability models) using real historical lag features (`temp_lag_1`, `humidity_lag_1`, `pressure_diff`), clear-sky physical sanity checks, atomic `.joblib` persistence, and held-out validation logging (`RETRAIN_LOGS`).
3. **Multi-Page Read-Only Cloud Dashboard (`v2.1`):** Features a Streamlit Community Cloud web UI (`app.py` + `src/ui/`) with `st.navigation` and a shared municipality selector across two pages: **Live Forecast & Evaluation** (real-time conditions, 12-hour forecast batch, Temperature `MAE`, and PAGASA color-coded Rain Calibration) and **ML Pipeline & Retrain Monitor** (town-level weekly retrain history, validation error drift, and feature importance charts).
4. **Deduplicated Per-Town Cloud Persistence & Full-Region Webhook Automation:** Structured into a clean `src/` Python package with single-city, `--all`, and `--retrain` CLI modes (`main.py`), isolated per-municipality Google Sheet tabs + `RETRAIN_LOGS` (`src/sheets_db.py`), and scheduled 3-hour cloud logging + weekly rolling retraining via GitHub Actions + `cron-job.org`.

---

## Project Structure

```text
weatherPrediction/
├── .github/
│   └── workflows/
│       └── cron_logger.yml      # GitHub Actions workflow (3-hour logging + weekly rolling retrain)
├── data/                        # Caches downloaded 90-day real hourly training datasets
├── models/                      # Holds compiled binary .joblib model files (*_v2.1_*)
├── outputs/                     # Contains per-town local CSV backup logs & retrain history
│   ├── history_<town>.csv       # Isolated local forecast log files per municipality
│   └── retrain_history.csv      # Local backup log of weekly rolling retrain runs
├── src/
│   ├── ui/                      # Modular Streamlit UI components (v2.3)
│   │   ├── __init__.py          # Makes src.ui a structural Python package
│   │   ├── sidebar.py           # Shared municipality selector, coordinates, and status banner
│   │   ├── forecast_views.py    # Live conditions metrics & 12-hour Temperature/Rain timeline tabs
│   │   ├── evaluation_views.py  # ±45 min nearest-hour evaluation & PAGASA color-coded intensity chart
│   │   ├── ml_process_views.py  # Town-level ML architecture, weekly retrain drift & feature weights
│   │   └── regional_map_views.py # NIR 58-town wind vector map & Philippines PAR cyclone/LPA tracker
│   ├── __init__.py              # Makes src a structural Python package
│   ├── config.py                # Feature matrices, MODEL_VERSION ("v2_0"), and path setups
│   ├── data_engine.py           # 90-day real atmospheric data ingestion & caching
│   ├── locations.json           # Clean geographical database for the 62 NIR municipalities
│   ├── model_manager.py         # Training, validation evaluation, retrain logging & rain calibration
│   ├── pagasa_aws.py            # Lightweight PAGASA AWS HTML scraper & nearest-station matcher
│   ├── regional_map_data.py     # Batch 58-town wind field & PAR cyclone/LPA detection engine
│   ├── sheets_db.py             # Deduplicated per-town & RETRAIN_LOGS Google Sheets/CSV persistence
│   └── telemetry.py             # Multi-source live weather + observed precip + PAGASA fusion
├── app.py                       # Multi-page Streamlit entry point (st.navigation)
├── main.py                      # CLI orchestration script (single-city, --all, & --retrain modes)
├── run_logger.sh                # Optional shell wrapper for local Linux cron scheduling
├── .gitignore                   # Excludes virtual environments, secrets, and cached binaries
├── LICENSE                      # MIT License
├── requirements.txt             # Declares fixed library dependencies
└── README.md                    # Technical system documentation & release history
```

---

## Setup & Installation Instructions

### 1. Navigate to your project root folder
```bash
cd /path/to/your/weatherPrediction/
```

### 2. Configure Your Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Required Dependencies
```bash
pip3 install -r requirements.txt
```

### 4. Configure Google Sheets Persistence (Optional for Local Runs)
1. Create a Google Sheet named `NIR_Weather_Logs` (individual municipality worksheet tabs with headers `execution_time`, `location`, `data_source`, `current_temp`, `target_time`, `predicted_temp`, `predicted_rain_prob`, `actual_precip_mm` and the `RETRAIN_LOGS` tab are created automatically).
2. Enable the **Google Sheets API** and **Google Drive API** in Google Cloud Console, create a Service Account, and download the JSON key.
3. Share `NIR_Weather_Logs` with the Service Account's `client_email` as **Editor**.
4. Place the key locally as `service_account.json` (git-ignored) or add it to **Streamlit Secrets** (`[gcp_service_account]`) and **GitHub Repository Secrets** (`GCP_SERVICE_ACCOUNT_JSON`).

---

## How to Run the App

### Option 1: Interactive Read-Only Web Dashboard (Streamlit)
Launch the browser interface locally (or deploy `app.py` directly on Streamlit Community Cloud) to inspect live station telemetry, the latest scheduled 12-hour forecast batch, Temperature/Rain accuracy metrics, and town-level ML retrain diagnostics:
```bash
streamlit run app.py
```

### Option 2: Command Line Interface (CLI Mode)
Execute `main.py` for a single municipality via `--location`, run all 62 NIR municipalities at once with `--all`, or force a fresh 90-day rolling-window retrain with `--retrain`:

```bash
# Single town forecasts
python3 main.py --location Sibulan
python3 main.py --location Dauin
python3 main.py --location Canlaon
python3 main.py --location "San Juan"

# Full-region batch forecast across all 62 NIR towns & cities
python3 main.py --all

# Force 90-day rolling-window retrain & log validation metrics to RETRAIN_LOGS
python3 main.py --location Sibulan --retrain
python3 main.py --all --retrain
```

### Option 3: Automated Cloud Background Logging (`cron-job.org` + GitHub Actions)
The included `.github/workflows/cron_logger.yml` workflow exposes a `workflow_dispatch` trigger invoked every 3 hours via `cron-job.org` to run `python3 main.py --all` across all 62 NIR municipalities (with weekly `--retrain` execution), appending deduplicated predictions, actual precipitation observations, and retrain diagnostics to Google Sheets using your `GCP_SERVICE_ACCOUNT_JSON` repository secret.

---

## License & Disclaimer

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

**Disclaimer:** This software is provided free of charge, "as is," and without warranty of any kind, express or implied. Weather predictions generated by this application are experimental machine learning estimates and should not be relied upon for safety-critical, agricultural, marine, or emergency decisions. Any individual or entity using this software assumes full responsibility and all associated risks.
