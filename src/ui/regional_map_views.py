import logging
import pandas as pd
import pydeck as pdk
import streamlit as st
from src.regional_map_data import (
    PAR_POLYGON,
    fetch_nir_mask_polygons,
    fetch_nir_wind_field,
    fetch_par_disturbances,
)

logger = logging.getLogger(__name__)


def _detect_is_dark() -> bool:
    try:
        theme = getattr(getattr(st, "context", None), "theme", None)
        if theme is not None:
            t_type = str(getattr(theme, "type", "") or "").lower()
            if t_type == "light":
                return False
            if t_type == "dark":
                return True
            bg = str(getattr(theme, "backgroundColor", "") or "").lstrip("#")
            if len(bg) >= 6:
                r, g, b = int(bg[0:2], 16), int(bg[2:4], 16), int(bg[4:6], 16)
                return (0.299 * r + 0.587 * g + 0.114 * b) < 128
    except Exception as exc:
        logger.debug(\"Handled error in src/ui/regional_map_views.py: %s - %s\", type(exc).__name__, exc)
        pass
    return True

def _get_map_theme(is_dark: bool):
    """Returns synchronized tile style, cutout sea color, and tooltip styling."""
    if is_dark:
        return (
            list((14, 17, 23, 248)),
            list((56, 189, 248, 95)),
            {"backgroundColor": "#111827", "color": "white"},
        )
    return (
        list((212, 218, 220, 252)),
        list((14, 116, 144, 140)),
        {"backgroundColor": "#ffffff", "color": "#0f172a", "border": "1px solid #cbd5e1"},
    )

def _wind_color(speed_kmh: float) -> list[int]:
    if speed_kmh < 12.0:
        return list((16, 185, 129, 220))
    if speed_kmh < 22.0:
        return list((59, 130, 246, 230))
    if speed_kmh < 35.0:
        return list((245, 158, 11, 240))
    return list((239, 68, 68, 250))

def _base_tile_layer(layer_id: str, is_dark: bool) -> pdk.Layer:
    """Renders Carto dark_all or light_all XYZ tiles matching the active map theme."""
    style_slug = "dark_all" if is_dark else "light_all"
    tile_url = "".join(["https://", "a.basemaps.", "cartocdn.com", f"/{style_slug}/{{z}}/{{x}}/{{y}}.png"])
    return pdk.Layer(
        "TileLayer",
        id=layer_id,
        data=tile_url,
        min_zoom=0,
        max_zoom=19,
        tile_size=256,
    )

def render_regional_wind_and_par_page() -> None:
    """Renders isolated NIR (Negros + Siquijor) wind flow map alongside centered Philippines + PAR tracker."""
    st.title("🌀 Negros Island Region Wind Flow & PAR Cyclone Monitor")
    st.markdown(
        """
        <style>
        div[data-testid="stMetricValue"] > div {
            white-space: normal !important;
            overflow-wrap: break-word !important;
            word-break: break-word !important;
            line-height: 1.2 !important;
            font-size: clamp(1.1rem, 1.45vw, 1.45rem) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    is_dark = _detect_is_dark()
    mask_fill, mask_border, tooltip_style = _get_map_theme(is_dark)

    st.caption("Real-time regional wind vectors across Negros Occidental, Negros Oriental, and Siquijor with Philippine Area of Responsibility (PAR) disturbance tracking.")

    with st.spinner("Loading regional wind vectors and scanning Philippine Area of Responsibility (PAR)..."):
        wind_df = fetch_nir_wind_field()
        disturbances = fetch_par_disturbances()
        nir_mask = fetch_nir_mask_polygons()

    col_main, col_right = st.columns(list((2.3, 1.0)), gap="medium")

    with col_main:
        st.subheader("🌬️ Negros Island Region & Siquijor Live Wind Flow")

        if not wind_df.empty:
            wind_df["color"] = wind_df["wind_speed"].apply(_wind_color)

            paths = []
            for _, r in wind_df.iterrows():
                meta = {
                    "name": r["name"],
                    "wind_speed": r["wind_speed"],
                    "compass": r["compass"],
                    "wind_deg": r["wind_deg"],
                    "temp": r["temp"],
                    "color": r["color"],
                }
                paths.append({**meta, "path": [[r["lon"], r["lat"]], [r["end_lon"], r["end_lat"]]]})
                paths.append({
                    **meta,
                    "path": [[r["wing1_lon"], r["wing1_lat"]], [r["end_lon"], r["end_lat"]], [r["wing2_lon"], r["wing2_lat"]]],
                })

            nir_layers = [_base_tile_layer("nir-tiles", is_dark)]

            if nir_mask:
                mask_layer = pdk.Layer(
                    "PolygonLayer",
                    data=[{"polygon": nir_mask}],
                    get_polygon="polygon",
                    get_fill_color=mask_fill,
                    stroked=True,
                    get_line_color=mask_border,
                    line_width_min_pixels=1,
                    pickable=False,
                )
                nir_layers.append(mask_layer)

            vector_layer = pdk.Layer(
                "PathLayer",
                data=paths,
                get_path="path",
                get_color="color",
                width_scale=20,
                width_min_pixels=2,
                pickable=True,
            )

            station_layer = pdk.Layer(
                "ScatterplotLayer",
                data=wind_df,
                get_position=["lon", "lat"],
                get_fill_color="color",
                get_radius=2400,
                pickable=True,
            )
            nir_layers.extend([station_layer, vector_layer])

            nir_view = pdk.ViewState(latitude=9.95, longitude=123.05, zoom=7.4, pitch=0)
            nir_deck = pdk.Deck(
                layers=nir_layers,
                initial_view_state=nir_view,
                map_provider=None,
                map_style=None,
                tooltip={
                    "html": "<b>{name}</b><br/>Wind: {wind_speed} km/h ({compass} / {wind_deg}°)<br/>Temp: {temp} °C",
                    "style": tooltip_style,
                },
            )
            st.pydeck_chart(nir_deck, width="stretch", height=580)

            m1, m2, m3 = st.columns(list((1.0, 1.5, 1.95)))
            avg_wind = round(float(wind_df["wind_speed"].mean()), 1)
            max_row = wind_df.loc[wind_df["wind_speed"].idxmax()]
            dominant_dir = wind_df["compass"].mode().iloc[0]
            m1.metric("Regional Mean Wind", f"{avg_wind} km/h")
            m2.metric("Dominant Wind Flow", f"{dominant_dir} Monsoon/Breeze")
            m3.metric("Strongest Gust/Flow", f"{max_row['wind_speed']} km/h ({max_row['name']})")

    with col_right:
        st.subheader("🇵🇭 Philippines & PAR Tracker")

        par_df = pd.DataFrame([{
            "name": "Philippine Area of Responsibility (PAR)",
            "category": "PAGASA Monitoring Domain",
            "status": "5°N–25°N, 115°E–135°E",
            "path": PAR_POLYGON,
        }])
        par_layer = pdk.Layer(
            "PathLayer",
            data=par_df,
            get_path="path",
            get_color=list((2, 132, 199, 235)) if not is_dark else list((56, 189, 248, 230)),
            width_scale=20,
            width_min_pixels=2,
            pickable=True,
        )

        nir_marker_df = pd.DataFrame([{
            "name": "Negros Island Region (NIR)",
            "category": "58 Monitored Municipalities",
            "status": "Active Regional Forecast Zone",
            "lat": 9.88,
            "lon": 123.08,
        }])
        nir_pin_layer = pdk.Layer(
            "ScatterplotLayer",
            data=nir_marker_df,
            get_position=["lon", "lat"],
            get_fill_color=list((16, 185, 129, 230)),
            get_radius=45000,
            pickable=True,
        )

        layers = [_base_tile_layer("ph-tiles", is_dark), par_layer, nir_pin_layer]

        if disturbances:
            dist_df = pd.DataFrame(disturbances)
            cyclone_layer = pdk.Layer(
                "ScatterplotLayer",
                data=dist_df,
                get_position=["lon", "lat"],
                get_fill_color="color",
                get_radius=120000,
                stroked=True,
                get_line_color=list((255, 255, 255, 255)),
                line_width_min_pixels=2,
                pickable=True,
            )
            layers.append(cyclone_layer)

        ph_view = pdk.ViewState(latitude=15.0, longitude=125.0, zoom=3.1, pitch=0)
        ph_deck = pdk.Deck(
            layers=layers,
            initial_view_state=ph_view,
            map_provider=None,
            map_style=None,
            tooltip={
                "html": "<b>{name}</b><br/>{category}<br/>{status}",
                "style": tooltip_style,
            },
        )
        st.pydeck_chart(ph_deck, width="stretch", height=340)

        if disturbances:
            for d in disturbances:
                st.error(
                    f"⚠️ **{d['name']}** — {d['category']}\n\n"
                    f"📍 Coordinates: `{d['lat']}°N, {d['lon']}°E` ({d['status']})"
                )
        else:
            st.success(
                "✅ **PAR Status: Clear**\n\n"
                "No active Tropical Cyclone, Storm, or Low Pressure Area (<1006 hPa) detected inside the Philippine Area of Responsibility."
            )
