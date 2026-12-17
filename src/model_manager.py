import logging
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from src.config import FEATURES, MODEL_VERSION, get_model_prefixes
from src.sheets_db import append_retrain_record


logger = logging.getLogger(__name__)


def _atomic_dump(model, filepath: str):
    """Writes joblib binary to a temp file first, then atomically renames it."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    tmp_path = f"{filepath}.{os.getpid()}.tmp"
    try:
        joblib.dump(model, tmp_path)
        os.replace(tmp_path, filepath)
    except FileNotFoundError:
        joblib.dump(model, filepath)


def manage_models(training_df: pd.DataFrame, max_hours: int, location: str, force_retrain: bool = False):
    temp_registry = {}
    rain_registry = {}
    val_temp_maes = []
    val_rain_briers = []

    model_prefix_temp, model_prefix_rain = get_model_prefixes(location)

    for horizon in range(1, max_hours + 1):
        file_temp = f"{model_prefix_temp}_h{horizon}.joblib"
        file_rain = f"{model_prefix_rain}_h{horizon}.joblib"

        df_step = training_df.copy()
        df_step[f"target_temp_h{horizon}"] = df_step["temp"].shift(-horizon)
        df_step[f"target_rain_h{horizon}"] = (df_step["precip"].shift(-horizon) > 0.0).astype(int)
        clean_df = df_step.dropna()

        split_idx = int(len(clean_df) * 0.85)
        split_df = clean_df.iloc[:split_idx]
        val_df = clean_df.iloc[split_idx:]

        # --- Temperature Regressor ---
        model_t = None
        if os.path.exists(file_temp) and not force_retrain:
            try:
                model_t = joblib.load(file_temp)
            except Exception as exc:
                logger.warning(\"Handled error in src/model_manager.py: %s - %s\", type(exc).__name__, exc)
                os.remove(file_temp)

        if model_t is None:
            model_t = RandomForestRegressor(random_state=0, n_estimators=80, max_depth=10, min_samples_split=8)
            model_t.fit(split_df[FEATURES], split_df[f"target_temp_h{horizon}"])
            _atomic_dump(model_t, file_temp)
        temp_registry[horizon] = model_t

        # --- Regularized Rain Classifier (trained on 100% of split_df) ---
        model_r = None
        if os.path.exists(file_rain) and not force_retrain:
            try:
                model_r = joblib.load(file_rain)
            except Exception as exc:
                logger.warning(\"Handled error in src/model_manager.py: %s - %s\", type(exc).__name__, exc)
                os.remove(file_rain)

        if model_r is None:
            model_r = RandomForestClassifier(
                random_state=0,
                n_estimators=150,
                max_depth=5,
                min_samples_leaf=30,
                max_features="sqrt",
            )
            model_r.fit(split_df[FEATURES], split_df[f"target_rain_h{horizon}"])
            _atomic_dump(model_r, file_rain)
        rain_registry[horizon] = model_r

        # --- Held-Out Validation Metrics when Retraining ---
        if force_retrain and not val_df.empty:
            pred_t = model_t.predict(val_df[FEATURES])
            actual_t = val_df[f"target_temp_h{horizon}"].to_numpy()
            val_temp_maes.append(float(np.mean(np.abs(pred_t - actual_t)).item()))

            actual_r = val_df[f"target_rain_h{horizon}"].to_numpy()
            if hasattr(model_r, "predict_proba"):
                proba_mat = model_r.predict_proba(val_df[FEATURES])
                if proba_mat.shape[1] > 1:
                    pred_prob = proba_mat[:, -1]
                else:
                    only_cls = next(iter(model_r.classes_))
                    pred_prob = np.ones(len(val_df)) if only_cls == 1 else np.zeros(len(val_df))
            else:
                pred_prob = model_r.predict(val_df[FEATURES]).astype(float)
            val_rain_briers.append(float(np.mean((pred_prob - actual_r) ** 2).item()))

    if force_retrain and not training_df.empty:
        now_pst = datetime.now(ZoneInfo("Asia/Manila")).strftime("%Y-%m-%d %H:%M:%S")
        if isinstance(training_df.index, pd.DatetimeIndex):
            w_start = training_df.index.min().strftime("%Y-%m-%d")
            w_end = training_df.index.max().strftime("%Y-%m-%d")
        elif "time" in training_df.columns:
            t_series = pd.to_datetime(training_df["time"])
            w_start = t_series.min().strftime("%Y-%m-%d")
            w_end = t_series.max().strftime("%Y-%m-%d")
        else:
            w_start, w_end = "N/A", "N/A"

        rain_pos_rate = round(float((training_df["precip"] > 0.0).mean().item()) * 100.0, 2)

        imp_rows = []
        m_t1 = temp_registry.get(1)
        m_r1 = rain_registry.get(1)
        m_r12 = rain_registry.get(max_hours)
        if m_t1 is not None and m_r1 is not None:
            for idx, feat in enumerate(FEATURES):
                row_imp = {
                    "Feature": feat,
                    "Temp (+1h)": round(float(m_t1.feature_importances_[idx].item()), 4),
                    "Rain (+1h)": round(float(m_r1.feature_importances_[idx].item()), 4),
                }
                if m_r12 is not None:
                    row_imp[f"Rain (+{max_hours}h)"] = round(float(m_r12.feature_importances_[idx].item()), 4)
                imp_rows.append(row_imp)

        append_retrain_record({
            "retrain_timestamp": now_pst,
            "model_version": MODEL_VERSION,
            "location": location.lower(),
            "window_start": w_start,
            "window_end": w_end,
            "sample_count": int(len(training_df)),
            "rain_pos_rate": rain_pos_rate,
            "val_temp_mae": round(float(np.mean(val_temp_maes).item()), 3) if val_temp_maes else 0.0,
            "val_rain_brier": round(float(np.mean(val_rain_briers).item()), 4) if val_rain_briers else 0.0,
            "feature_importances": json.dumps(imp_rows),
        })

    print(f"Direct look-ahead prediction matrices compiled successfully for {location.upper()}.")
    return temp_registry, rain_registry


def predict_rain_probability(model, features_row: pd.DataFrame, horizon: int = 1, pagasa_aws: dict | None = None) -> float:
    """Extracts 0-100% rain probability and applies PAGASA AWS ground-truth boost if active rain is detected."""
    if hasattr(model, "predict_proba"):
        probs = next(iter(model.predict_proba(features_row)))
        if len(probs) > 1:
            raw_prob = float(probs[-1]) * 100.0
        else:
            only_class = next(iter(model.classes_))
            raw_prob = 100.0 if only_class == 1 else 0.0
    else:
        raw_prob = float(model.predict(features_row).item())

    # Apply decaying ground-truth rain boost for hours +1 to +3 when PAGASA AWS measures active rainfall
    if pagasa_aws and pagasa_aws.get("precip_mm", 0.0) > 0.0 and horizon <= 3:
        precip = float(pagasa_aws["precip_mm"])
        dist_factor = max(0.5, 1.0 - (pagasa_aws.get("distance_km", 0.0) / 150.0))
        decay = {1: 1.0, 2: 0.7, 3: 0.4}.get(horizon, 0.0)
        ground_floor = min(95.0, (72.0 + precip * 8.0) * dist_factor * decay)
        raw_prob = max(raw_prob, ground_floor)

    # Physical clear-sky sanity check: if live sky is <20% cloudy and PAGASA AWS reports 0 mm/hr, cap +1h/+2h rain
    live_clouds = float(features_row["cloud_cover"].iloc[0])
    active_ground_rain = pagasa_aws is not None and pagasa_aws.get("precip_mm", 0.0) > 0.0
    if not active_ground_rain and live_clouds < 20.0 and horizon <= 2:
        raw_prob = min(raw_prob, 20.0)

    return float(np.clip(raw_prob, 0, 100))

