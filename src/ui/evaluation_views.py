import altair as alt
import pandas as pd
import streamlit as st

def _classify_pagasa_rain(mm_hr: float) -> str:
    """Classifies hourly rainfall (mm/hr) according to PAGASA intensity thresholds."""
    if mm_hr <= 0.1:
        return "Dry / Trace"
    if mm_hr < 2.5:
        return "Light Rain (0.1–2.5 mm/hr)"
    if mm_hr < 7.5:
        return "Moderate Rain (2.5–7.5 mm/hr)"
    if mm_hr < 15.0:
        return "Heavy Rain (7.5–15.0 mm/hr)"
    return "Intense / Torrential (>15.0 mm/hr)"

def render_accuracy_evaluation(loc_logs: pd.DataFrame) -> None:
    """Evaluates past forecasts against nearest actual observations (±45 min) for Temp and Rain."""
    hdr_col, filter_col = st.columns(list((2.4, 1.3)))
    with hdr_col:
        st.subheader("🎯 Model Accuracy & Evaluation (Predicted vs. Actual)")
    with filter_col:
        window_choice = st.segmented_control(
            "Evaluation Window",
            options=["Last 24h", "Last 7d", "All Time"],
            default="All Time",
            label_visibility="collapsed",
        )

    actuals = (
        loc_logs[["execution_time", "current_temp", "actual_precip_mm"]]
        .drop_duplicates(subset=["execution_time"], keep="last")
        .rename(columns={
            "execution_time": "obs_time",
            "current_temp": "actual_temp",
            "actual_precip_mm": "observed_precip_mm"
        })
        .sort_values("obs_time")
    )
    preds = loc_logs.sort_values("target_time").copy()

    eval_df = pd.merge_asof(
        preds,
        actuals,
        left_on="target_time",
        right_on="obs_time",
        tolerance=pd.Timedelta("45min"),
        direction="nearest"
    ).dropna(subset=["actual_temp"])

    eval_df = eval_df[(eval_df["obs_time"] - eval_df["execution_time"]).dt.total_seconds() >= 1800]
    eval_df["obs_time"] = eval_df["obs_time"].dt.floor("h")

    if eval_df.empty:
        st.info("⏳ Waiting for target hours to pass so past predictions can be matched against new actual observations.")
        return

    eval_df["abs_error"] = (eval_df["predicted_temp"] - eval_df["actual_temp"]).abs()
    eval_df["actual_rain_binary"] = (eval_df["observed_precip_mm"] > 0.1).astype(float)
    eval_df["actual_rain_pct"] = eval_df["actual_rain_binary"] * 100.0
    eval_df["pred_rain_frac"] = eval_df["predicted_rain_prob"] / 100.0

    # All-time baselines for delta comparison
    all_mae = float(eval_df["abs_error"].mean())
    all_brier = float(((eval_df["pred_rain_frac"] - eval_df["actual_rain_binary"]) ** 2).mean())
    all_hit_rate = float((((eval_df["predicted_rain_prob"] >= 50.0).astype(float) == eval_df["actual_rain_binary"]).mean()) * 100.0)

    # Filter eval_df to selected window (fallback to full eval_df if recent window has no rows yet)
    max_obs = eval_df["obs_time"].max()
    if window_choice == "Last 24h":
        filtered_df = eval_df[eval_df["obs_time"] >= (max_obs - pd.Timedelta(hours=24))]
    elif window_choice == "Last 7d":
        filtered_df = eval_df[eval_df["obs_time"] >= (max_obs - pd.Timedelta(days=7))]
    else:
        filtered_df = eval_df

    if filtered_df.empty:
        filtered_df = eval_df

    eval_df = filtered_df
    overall_mae = float(eval_df["abs_error"].mean())
    brier_score = float(((eval_df["pred_rain_frac"] - eval_df["actual_rain_binary"]) ** 2).mean())
    rain_hit_rate = float((((eval_df["predicted_rain_prob"] >= 50.0).astype(float) == eval_df["actual_rain_binary"]).mean()) * 100.0)

    is_filtered = window_choice in ("Last 24h", "Last 7d")
    mae_delta = f"{overall_mae - all_mae:+.2f} °C vs All" if is_filtered else None
    brier_delta = f"{brier_score - all_brier:+.3f} vs All" if is_filtered else None
    hit_delta = f"{rain_hit_rate - all_hit_rate:+.1f}% vs All" if is_filtered else None

    eval_tab1, eval_tab2 = st.tabs(["🌡️ Temperature Accuracy", "🌧️ Rain Probability & Intensity"])

    with eval_tab1:
        m1, m2 = st.columns(2)
        m1.metric("Evaluated Forecast Points", f"{len(eval_df)} hours")
        m2.metric(
            "Real-World Temperature MAE",
            f"± {round(overall_mae, 2)} °C",
            delta=mae_delta,
            delta_color="inverse",
        )

        temp_grouped = (
            eval_df.groupby("obs_time", as_index=False)
            .agg(predicted_temp=("predicted_temp", "mean"), actual_temp=("actual_temp", "mean"))
            .sort_values("obs_time")
        )

        eval_chart_data = temp_grouped.rename(
            columns={"predicted_temp": "Avg Predicted Temp (°C)", "actual_temp": "Observed Actual Temp (°C)"}
        ).melt(
            id_vars=["obs_time"],
            value_vars=["Avg Predicted Temp (°C)", "Observed Actual Temp (°C)"],
            var_name="Metric",
            value_name="Temperature (°C)"
        )
        eval_chart = alt.Chart(eval_chart_data).mark_line(point=True, strokeWidth=2.5).encode(
            x=alt.X("obs_time:T", title="Observed Timestamp"),
            y=alt.Y("Temperature (°C):Q", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(
                    domain=["Avg Predicted Temp (°C)", "Observed Actual Temp (°C)"],
                    range=["#29b5e8", "#ff6b6b"]
                )
            ),
            tooltip=["obs_time:T", "Metric:N", alt.Tooltip("Temperature (°C):Q", format=".2f")]
        ).properties(height=320).interactive()
        st.altair_chart(eval_chart, width="stretch")

    with eval_tab2:
        rain_grouped = (
            eval_df.groupby("obs_time", as_index=False)
            .agg(
                avg_pred_rain=("predicted_rain_prob", "mean"),
                actual_rain_pct=("actual_rain_pct", "max"),
                observed_precip_mm=("observed_precip_mm", "max")
            )
            .sort_values("obs_time")
        )
        rain_grouped["Intensity Category"] = rain_grouped["observed_precip_mm"].apply(_classify_pagasa_rain)
        peak_rain_mm = float(rain_grouped["observed_precip_mm"].max())

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Evaluated Points", f"{len(eval_df)} hours")
        r2.metric("Rain Brier Score", f"{round(brier_score, 3)}")
        r3.metric("Rain vs. Dry Hit Rate", f"{round(rain_hit_rate, 1)} %")
        r4.metric("Peak Observed Rain", f"{round(peak_rain_mm, 2)} mm/hr")

        base = alt.Chart(rain_grouped).encode(
            x=alt.X("obs_time:T", title="Observed Timestamp")
        )

        # Left Axis Layer 1: Binary Rain Event shading (100% when > 0.1 mm)
        event_shading = base.mark_bar(color="#94a3b8", opacity=0.14, width=16).encode(
            y=alt.Y("actual_rain_pct:Q", scale=alt.Scale(domain=[0, 100], nice=False), title="Rain Probability (%)")
        )

        # Left Axis Layer 2: Predicted Rain Probability (%) curve
        prob_line = base.mark_line(point=True, color="#29b5e8", strokeWidth=2.5).encode(
            y=alt.Y("avg_pred_rain:Q", scale=alt.Scale(domain=[0, 100], nice=False)),
            tooltip=[
                alt.Tooltip("obs_time:T", title="Time"),
                alt.Tooltip("avg_pred_rain:Q", title="Avg Predicted Rain (%)", format=".1f"),
                alt.Tooltip("observed_precip_mm:Q", title="Observed Rain (mm/hr)", format=".2f"),
                alt.Tooltip("Intensity Category:N", title="PAGASA Tier")
            ]
        )

        # Right Axis Layer 3: Explicit PAGASA Color-Coded Rainfall Intensity (mm/hr) bars
        max_axis_mm = max(2.5, round(peak_rain_mm * 1.25, 1))
        right_y = alt.Y(
            "observed_precip_mm:Q",
            scale=alt.Scale(domain=[0, max_axis_mm], nice=False),
            axis=alt.Axis(title="Observed Rainfall (mm/hr)", titleColor="#3b82f6", labelColor="#3b82f6")
        )
        bar_tooltips = [
            alt.Tooltip("obs_time:T", title="Time"),
            alt.Tooltip("observed_precip_mm:Q", title="Observed Rain (mm/hr)", format=".2f"),
            alt.Tooltip("Intensity Category:N", title="PAGASA Tier"),
            alt.Tooltip("avg_pred_rain:Q", title="Avg Predicted Rain (%)", format=".1f")
        ]

        light_bars = base.transform_filter(
            (alt.datum.observed_precip_mm > 0.1) & (alt.datum.observed_precip_mm < 2.5)
        ).mark_bar(color="#3b82f6", opacity=0.9, width=10).encode(y=right_y, tooltip=bar_tooltips)

        moderate_bars = base.transform_filter(
            (alt.datum.observed_precip_mm >= 2.5) & (alt.datum.observed_precip_mm < 7.5)
        ).mark_bar(color="#eab308", opacity=0.9, width=10).encode(y=right_y, tooltip=bar_tooltips)

        heavy_bars = base.transform_filter(
            (alt.datum.observed_precip_mm >= 7.5) & (alt.datum.observed_precip_mm < 15.0)
        ).mark_bar(color="#f97316", opacity=0.9, width=10).encode(y=right_y, tooltip=bar_tooltips)

        intense_bars = base.transform_filter(
            alt.datum.observed_precip_mm >= 15.0
        ).mark_bar(color="#ef4444", opacity=0.9, width=10).encode(y=right_y, tooltip=bar_tooltips)

        left_layers = alt.layer(event_shading, prob_line)
        right_layers = alt.layer(light_bars, moderate_bars, heavy_bars, intense_bars)

        zoom_x = alt.selection_interval(bind="scales", encodings=["x"])
        rain_eval_chart = (
            alt.layer(left_layers, right_layers)
            .resolve_scale(y="independent")
            .properties(height=340)
            .add_params(zoom_x)
        )
        st.altair_chart(rain_eval_chart, width="stretch")
        st.caption(
            "📈 **Cyan Line (Left Axis):** Avg Predicted Rain Probability (%) | "
            "📊 **Intensity Bars (Right Axis):** "
            "🔵 **Light** (`0.1–2.5 mm/hr`) · "
            "🟡 **Moderate** (`2.5–7.5 mm/hr`) · "
            "🟠 **Heavy** (`7.5–15.0 mm/hr`) · "
            "🔴 **Intense/Torrential** (`>15.0 mm/hr`)"
        )
