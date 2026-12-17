import logging
import argparse
import datetime
import time
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from src.config import LOCATION_REGISTRY, DEFAULT_LOCATION, FORECAST_HORIZON, FEATURES
from src.data_engine import generate_synthetic_data
from src.model_manager import manage_models, predict_rain_probability
from src.telemetry import fetch_live_telemetry
from src.sheets_db import append_forecast_records, load_forecast_history

logger = logging.getLogger(__name__)


def _build_live_features(live_data: dict, historical_df: pd.DataFrame) -> pd.DataFrame:
    """Builds a 1-row feature DataFrame matching all v2.1 training features."""
    # Dew point spread via Magnus formula
    a, b = 17.625, 243.04
    rh = float(np.clip(live_data["humidity"], 1.0, 100.0))
    t = float(live_data["temp"])
    alpha = np.log(rh / 100.0) + (a * t) / (b + t)
    dew_point = (b * alpha) / (a - alpha)
    dew_point_spread = round(t - dew_point, 3)

    # 3h and 24h pressure deltas using historical_df lookback
    curr_p = float(live_data["pressure"])
    p_3h = float(historical_df["pressure"].iloc[-3]) if len(historical_df) >= 3 else (curr_p - float(live_data["pressure_diff"]))
    p_24h = float(historical_df["pressure"].iloc[-24]) if len(historical_df) >= 24 else (curr_p - float(live_data["pressure_diff"]))

    # Rolling 3h precipitation (current live precip + prior 2 historical hours)
    curr_precip = float(live_data.get("precip", 0.0))
    prev_2h_precip = float(historical_df["precip"].iloc[-2:].sum()) if len(historical_df) >= 2 else 0.0
    precip_rolling_3h = round(curr_precip + prev_2h_precip, 3)

    # Wind u/v vector components
    wind_spd = float(live_data["wind"])
    wind_rad = np.deg2rad(float(live_data.get("wind_deg", 45.0)))
    wind_u = round(-wind_spd * np.sin(wind_rad), 3)
    wind_v = round(-wind_spd * np.cos(wind_rad), 3)

    row = {
        "temp": live_data["temp"],
        "humidity": live_data["humidity"],
        "pressure": live_data["pressure"],
        "cloud_cover": live_data["cloud_cover"],
        "wind": live_data["wind"],
        "precip": curr_precip,
        "precip_rolling_3h": precip_rolling_3h,
        "wind_u": wind_u,
        "wind_v": wind_v,
        "temp_lag_1": live_data["temp_lag_1"],
        "humidity_lag_1": live_data["humidity_lag_1"],
        "pressure_diff": live_data["pressure_diff"],
        "dew_point_spread": dew_point_spread,
        "pressure_delta_3h": round(curr_p - p_3h, 3),
        "pressure_delta_24h": round(curr_p - p_24h, 3),
        "hour": live_data["time"].hour,
        "month": live_data["time"].month,
    }
    return pd.DataFrame([row])[FEATURES]

def _compute_3h_bias(
    location: str,
    observed_temp: float,
    observed_precip: float,
    now_dt: datetime.datetime,
) -> tuple[float, float, int]:
    """Compares past 3h predictions against observed temp & rain to compute damped bias offsets."""
    try:
        hist_df = load_forecast_history(location)
        if hist_df.empty or "target_time" not in hist_df.columns or "predicted_temp" not in hist_df.columns:
            return 0.0, 0.0, 0

        hist_df = hist_df.copy()
        hist_df["target_dt"] = pd.to_datetime(hist_df["target_time"], errors="coerce")
        hist_df["pred_t"] = pd.to_numeric(hist_df["predicted_temp"], errors="coerce")
        hist_df["pred_r"] = pd.to_numeric(hist_df.get("predicted_rain_prob", np.nan), errors="coerce")
        hist_df = hist_df.dropna(subset=["target_dt", "pred_t"])

        window_start = now_dt - datetime.timedelta(hours=3, minutes=30)
        window_end = now_dt + datetime.timedelta(minutes=30)
        recent = hist_df[(hist_df["target_dt"] >= window_start) & (hist_df["target_dt"] <= window_end)]
        if recent.empty:
            return 0.0, 0.0, 0

        # 1. Temperature bias (°C)
        mean_pred_t = float(recent["pred_t"].mean())
        clamped_err_t = float(np.clip(float(observed_temp) - mean_pred_t, -2.0, 2.0))
        damped_temp_bias = round(0.35 * clamped_err_t, 3)

        # 2. Rain probability bias (percentage points)
        damped_rain_bias = 0.0
        valid_rain = recent["pred_r"].dropna()
        if not valid_rain.empty:
            actual_rain_pct = 100.0 if float(observed_precip) > 0.0 else 0.0
            mean_pred_r = float(valid_rain.mean())
            clamped_err_r = float(np.clip(actual_rain_pct - mean_pred_r, -35.0, 35.0))
            damped_rain_bias = round(0.30 * clamped_err_r, 2)

        return damped_temp_bias, damped_rain_bias, int(len(recent))
    except Exception as exc:
        logger.warning(\"Handled error in main.py: %s - %s\", type(exc).__name__, exc)
        return 0.0, 0.0, 0

def run_for_location(location: str, quiet: bool = False, force_retrain: bool = False) -> str:
    """Trains/loads models, generates 12-hour forecast, and saves to that town's dedicated log."""
    historical_df = generate_synthetic_data(location, force_refresh=force_retrain)
    temp_models, rain_models = manage_models(historical_df, FORECAST_HORIZON, location, force_retrain=force_retrain)
    live_data = fetch_live_telemetry(location)

    live_features_row = _build_live_features(live_data, historical_df)


    source_label = live_data.get("source", "Unknown")
    actual_precip = round(float(live_data.get("precip", 0.0)), 2)
    execution_timestamp = datetime.datetime.now(ZoneInfo("Asia/Manila")).strftime("%Y-%m-%d %H:%M:%S")
    damped_temp_bias, damped_rain_bias, matched_count = _compute_3h_bias(
        location, float(live_data["temp"]), actual_precip, live_data["time"]
    )

    if not quiet:
        print("\n=======================================================")
        print(f"Location:    {location.upper()}")
        print(f"Data Source: {source_label}")
        print(f"Time:        {live_data['time'].strftime('%Y-%m-%d %I:%M %p')}")
        print(f"Conditions:  {live_data['temp']}°C | Humidity: {live_data['humidity']}% | Cloud Cover: {live_data['cloud_cover']}% | Precip: {actual_precip} mm")
        if matched_count > 0:
            print(f"3h Bias Adj: Temp {damped_temp_bias:+.2f}°C | Rain {damped_rain_bias:+.1f}% (damped from {matched_count} recent forecast(s))")
        print("-------------------------------------------------------")
        print(f"               {FORECAST_HORIZON}-HOUR FORECAST TIMELINE                ")
        print("-------------------------------------------------------")

    export_records = []
    for h in range(1, FORECAST_HORIZON + 1):
        future_dt = live_data["time"] + datetime.timedelta(hours=h)
        raw_pred_temp = temp_models[h].predict(live_features_row).item()
        decay = max(0.0, 1.0 - (h - 1) / 6.0)
        pred_temp = raw_pred_temp + (damped_temp_bias * decay)
        raw_pred_rain = predict_rain_probability(
            rain_models[h],
            live_features_row,
            horizon=h,
            pagasa_aws=live_data.get("pagasa_aws")
        )
        pred_rain = float(np.clip(raw_pred_rain + (damped_rain_bias * decay), 0.0, 100.0))

        if not quiet:
            future_time_str = future_dt.strftime("%I:%M %p")
            print(f"  [{future_time_str}] Temp: {round(pred_temp, 2)}°C | Chance of Rain: {round(pred_rain, 1)}%")

        export_records.append({
            "execution_time": execution_timestamp,
            "location": location.upper(),
            "data_source": source_label,
            "current_temp": round(live_data["temp"], 2),
            "target_time": future_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "predicted_temp": round(pred_temp, 2),
            "predicted_rain_prob": round(pred_rain, 1),
            "actual_precip_mm": actual_precip
        })

    if not quiet:
        print("-------------------------------------------------------")

    return append_forecast_records(export_records, location)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NIR Weather Forecasting Engine CLI")
    parser.add_argument("--location", type=str, default=DEFAULT_LOCATION, help="Target municipality or city")
    parser.add_argument("--all", action="store_true", help=f"Run and log forecasts for all {len(LOCATION_REGISTRY)} NIR municipalities")
    parser.add_argument("--retrain", action="store_true", help="Refresh rolling 90-day data and retrain models")
    args = parser.parse_args()

    if args.all:
        all_locations = sorted(LOCATION_REGISTRY.keys())
        mode_label = "RETRAIN + BATCH FORECAST" if args.retrain else "BATCH FORECAST"
        print(f"Running {mode_label} for all {len(all_locations)} NIR towns and cities...")

        for idx, loc in enumerate(all_locations, start=1):
            status = run_for_location(loc, quiet=True, force_retrain=args.retrain)
            print(f"[{idx}/{len(all_locations)}] {loc.upper()} -> {status}")
            time.sleep(2.2)

        print(f"Batch complete for all {len(all_locations)} NIR municipalities!")
    else:
        target_location = args.location.lower().replace(" ", "_")
        if target_location not in LOCATION_REGISTRY:
            print(f"Warning: '{args.location}' is unlisted. Defaulting to {DEFAULT_LOCATION.upper()}.")
            target_location = DEFAULT_LOCATION

        status = run_for_location(target_location, quiet=False, force_retrain=args.retrain)
        print(status)
        print("=======================================================")

