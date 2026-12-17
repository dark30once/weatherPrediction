import logging
import json
import os
import altair as alt
import joblib
import pandas as pd
import streamlit as st
from src.config import FEATURES, LOCATION_REGISTRY, MODEL_VERSION, get_model_prefixes

try:
    from src.sheets_db import load_retrain_history
except ImportError:
    load_retrain_history = None


logger = logging.getLogger(__name__)


def _extract_local_model_metadata(location: str) -> dict | None:
    """Reads cached .joblib models for the selected municipality if present on disk."""
    prefix_temp, prefix_rain = get_model_prefixes(location)
    h1_temp_path = f"{prefix_temp}_h1.joblib"
    h1_rain_path = f"{prefix_rain}_h1.joblib"
    h12_rain_path = f"{prefix_rain}_h12.joblib"

    if not (os.path.exists(h1_temp_path) and os.path.exists(h1_rain_path)):
        return None

    try:
        m_temp_1 = joblib.load(h1_temp_path)
        m_rain_1 = joblib.load(h1_rain_path)
        rows = []
        for feat, imp_t, imp_r1 in zip(FEATURES, m_temp_1.feature_importances_, m_rain_1.feature_importances_):
            rows.append({"Feature": feat, "Temp (+1h)": float(imp_t), "Rain (+1h)": float(imp_r1)})

        if os.path.exists(h12_rain_path):
            m_rain_12 = joblib.load(h12_rain_path)
            for idx, imp_r12 in enumerate(m_rain_12.feature_importances_):
                rows[idx]["Rain (+12h)"] = float(imp_r12)

        return {
            "importances_df": pd.DataFrame(rows),
            "temp_estimators": getattr(m_temp_1, "n_estimators", 80),
            "rain_estimators": getattr(m_rain_1, "n_estimators", 120),
        }
    except Exception as exc:
        logger.debug(\"Handled error in src/ui/ml_process_views.py: %s - %s\", type(exc).__name__, exc)
        return None


def render_ml_process_page(target_location: str, selected_title: str) -> None:
    """Renders the town-specific ML pipeline architecture, weekly retrain runs, and feature weights."""
    st.title(f"🧠 Machine Learning Pipeline: {selected_title}")
    st.markdown(
        """
        <style>
        [data-testid="stMetricValue"] {
            font-size: 1.35rem;
            white-space: normal;
            word-break: break-word;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    
    st.markdown(
        f"Town-level inspection of the **24-model multi-horizon ensemble**, weekly 90-day rolling retraining, "
        f"and atmospheric feature weights for **{selected_title}**."
    )

    # --- Fetch Town-Specific Retrain Logs ---
    retrain_df = pd.DataFrame()
    if load_retrain_history is not None:
        with st.spinner(f"Loading weekly retrain history for {selected_title}..."):
            raw_retrain = load_retrain_history(target_location)
            if not raw_retrain.empty and "location" in raw_retrain.columns:
                retrain_df = raw_retrain[
                    raw_retrain["location"].astype(str).str.upper() == target_location.upper()
                ].copy()

    has_retrain_logs = not retrain_df.empty
    if has_retrain_logs:
        retrain_df["retrain_timestamp"] = pd.to_datetime(retrain_df["retrain_timestamp"])
        retrain_df = retrain_df.sort_values("retrain_timestamp")
        latest_run = retrain_df.iloc[-1]

    # --- 1. Status Banner & KPI Cards ---
    st.subheader("🔄 Weekly Rolling-Window Retrain Status")
    if has_retrain_logs:
        last_ts = latest_run["retrain_timestamp"].strftime("%Y-%m-%d %I:%M %p")
        st.success(f"✅ **Active Production Weights (`{latest_run.get('model_version', MODEL_VERSION)}`):** Last retrained for {selected_title} on **{last_ts} PST**")

        c1, c2, c3, c4, c5 = st.columns([0.55, 1.45, 0.9, 0.9, 0.9])
        c1.metric("Model Version", str(latest_run.get("model_version", MODEL_VERSION)))
        c2.metric("Rolling Window", f"{latest_run.get('window_start', 'N/A')} → {latest_run.get('window_end', 'N/A')}")
        c3.metric("Training Samples", f"{int(latest_run.get('sample_count', 0)):,} hrs")
        c4.metric("Val Temp MAE", f"±{float(latest_run.get('val_temp_mae', 0.0)):.2f} °C")
        c5.metric("Val Rain Brier", f"{float(latest_run.get('val_rain_brier', 0.0)):.3f}")
    else:
        st.info(
            f"⏳ **Baseline Model Active (`{MODEL_VERSION}`):** No weekly `--retrain` log recorded yet for **{selected_title}**. "
            "Once the `v2.0` Sunday retrain workflow executes, weekly rolling-window runs will appear here automatically."
        )
        c1, c2, c3, c4 = st.columns([0.55, 1.25, 0.95, 1.15])
        c1.metric("Active Model Version", MODEL_VERSION)
        c2.metric("Trained Models / Town", "24 (12 Temp + 12 Rain)")
        c3.metric("Training Split", "85% Train / 15% Val")
        c4.metric("Retrain Cadence", "Weekly (90-Day Window)")

    st.markdown("---")

    # --- 2. Weekly Retrain History & Drift Charts ---
    if has_retrain_logs:
        st.subheader(f"📈 Weekly Retrain Drift & Validation History ({selected_title})")
        tab_metrics, tab_balance, tab_table = st.tabs([
            "🎯 Validation Error Trend",
            "🌧️ 90-Day Rain Base Rate",
            "📋 Retrain Execution Log"
        ])

        with tab_metrics:
            chart_df = retrain_df[["retrain_timestamp", "val_temp_mae", "val_rain_brier"]].copy()
            base = alt.Chart(chart_df).encode(x=alt.X("retrain_timestamp:T", title="Retrain Run Date"))
            mae_line = base.mark_line(point=True, color="#ff4b4b").encode(
                y=alt.Y("val_temp_mae:Q", title="Temp MAE (°C)"),
                tooltip=["retrain_timestamp:T", "val_temp_mae:Q", "val_rain_brier:Q"]
            )
            brier_line = base.mark_line(point=True, color="#2b5c8f").encode(
                y=alt.Y("val_rain_brier:Q", title="Rain Brier Score"),
                tooltip=["retrain_timestamp:T", "val_temp_mae:Q", "val_rain_brier:Q"]
            )
            st.altair_chart(
                alt.layer(mae_line, brier_line).resolve_scale(y="independent").properties(height=320),
                width="stretch"
            )

        with tab_balance:
            if "rain_pos_rate" in retrain_df.columns:
                rate_chart = alt.Chart(retrain_df).mark_bar(color="#3b82f6").encode(
                    x=alt.X("retrain_timestamp:T", title="Retrain Run Date"),
                    y=alt.Y("rain_pos_rate:Q", title="Wet Hours in 90-Day Window (%)"),
                    tooltip=["retrain_timestamp:T", "sample_count:Q", "rain_pos_rate:Q"]
                ).properties(height=300)
                st.altair_chart(rate_chart, width="stretch")

        with tab_table:
            display_cols = [c for c in [
                "retrain_timestamp", "model_version", "window_start", "window_end",
                "sample_count", "rain_pos_rate", "val_temp_mae", "val_rain_brier"
            ] if c in retrain_df.columns]
            st.dataframe(retrain_df[display_cols].sort_values("retrain_timestamp", ascending=False), width="stretch")

        st.markdown("---")

    # --- 3. Feature Importance Breakdown ---
    st.subheader(f"🔬 Atmospheric Feature Importance ({selected_title})")
    imp_df = None

    if has_retrain_logs and "feature_importances" in latest_run and pd.notna(latest_run["feature_importances"]):
        try:
            parsed = json.loads(str(latest_run["feature_importances"]))
            imp_df = pd.DataFrame(parsed)
        except Exception as exc:
            logger.debug(\"Handled error in src/ui/ml_process_views.py: %s - %s\", type(exc).__name__, exc)
            imp_df = None

    if imp_df is None:
        local_meta = _extract_local_model_metadata(target_location)
        if local_meta is not None:
            imp_df = local_meta["importances_df"]

    if imp_df is not None and not imp_df.empty:
        melted = imp_df.melt(id_vars=["Feature"], var_name="Horizon Model", value_name="Importance")
        imp_chart = alt.Chart(melted).mark_bar().encode(
            x=alt.X("Importance:Q", title="Relative Split Importance", stack=None),
            y=alt.Y("Feature:N", sort="-x", title="Atmospheric Physics Feature"),
            yOffset="Horizon Model:N",
            color=alt.Color("Horizon Model:N", scale=alt.Scale(range=["#ff4b4b", "#2b5c8f", "#10b981"])),
            tooltip=["Feature", "Horizon Model", alt.Tooltip("Importance:Q", format=".3f")]
        ).properties(height=460)
        st.altair_chart(imp_chart, width="stretch")
    else:
        st.caption("Feature importance chart will populate automatically once `.joblib` artifacts or `retrain_logs` are available.")

    # --- 4. Town-Specific Pipeline Architecture & Physics Rules ---
    st.subheader("⚙️ Multi-Horizon Training & Ground-Truth Fusion Pipeline")
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### 1. 10-Feature Atmospheric Matrix")
        st.markdown(
            """
            * **Instantaneous State:** `temp`, `humidity`, `pressure`, `cloud_cover`, `wind`
            * **Temporal Lag Trends:** `temp_lag_1` (`t - 1h`), `humidity_lag_1` (`t - 1h`), `pressure_diff` (`3h` barometric tendency)
            * **Diurnal & Seasonal Encoding:** Cyclical hour-of-day / month signals capturing Sibulan & NIR land-sea breeze convection
            * **Target Shifting:** Supervised targets shifted `+1h` through `+12h` ahead (`precip > 0.0 mm` binary rain label)
            """
        )

    with col_right:
        coords = LOCATION_REGISTRY.get(target_location, {})
        st.markdown(f"#### 2. Ensemble & PAGASA AWS Fusion ({selected_title})")
        st.markdown(
            f"""
            * **Target Coordinates:** `{coords.get('lat', 'N/A')}° N, {coords.get('lon', 'N/A')}° E`
            * **24 Independent Estimators:** `12` `RandomForestRegressor` (`n_estimators=80`, `max_depth=10`) + `12` `RandomForestClassifier` (`n_estimators=120`, `class_weight="balanced"`)
            * **PAGASA AWS Ground Boost:** Stations within `≤ 35 km` blend live humidity and apply a decaying rain probability floor (`+1h: 100%`, `+2h: 70%`, `+3h: 40%`) when active rainfall (`> 0.0 mm/hr`) is detected
            * **Clear-Sky Physical Cap:** Caps `+1h/+2h` rain probability at `≤ 20%` when `cloud_cover < 20%` and ground rain is `0.0 mm/hr`
            """
        )
