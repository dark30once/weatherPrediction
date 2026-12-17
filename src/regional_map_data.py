import logging
import math
import pandas as pd
import requests
import streamlit as st
from src.config import LOCATION_REGISTRY

PAR_POLYGON = [
    [120.0, 25.0],
    [135.0, 25.0],
    [135.0, 5.0],
    [115.0, 5.0],
    [115.0, 15.0],
    [120.0, 21.0],
    [120.0, 25.0],
]


logger = logging.getLogger(__name__)


def _deg_to_compass(deg: float) -> str:
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return dirs[int((float(deg) + 22.5) // 45) % 8]


@st.cache_data(ttl=900, show_spinner=False)

def fetch_nir_wind_field() -> pd.DataFrame:
    """Fetches batch live wind speed & direction across all 58 NIR municipalities in one API call."""
    locs = sorted(LOCATION_REGISTRY.items())
    names = [k.replace("_", " ").title() for k, _ in locs]
    lats = [float(v["lat"]) for _, v in locs]
    lons = [float(v["lon"]) for _, v in locs]

    url = "".join(["https://", "api.", "open-meteo.com", "/v1/forecast"])
    params = {
        "latitude": ",".join(str(x) for x in lats),
        "longitude": ",".join(str(x) for x in lons),
        "current": "temperature_2m,wind_speed_10m,wind_direction_10m,precipitation",
        "timezone": "Asia/Manila",
    }

    rows = []
    try:
        resp = requests.get(url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=12)
        resp.raise_for_status()
        payload = resp.json()
        entries = payload if isinstance(payload, list) else [payload]

        for idx, item in enumerate(entries):
            curr = item.get("current", {})
            lat, lon = lats[idx], lons[idx]
            spd = float(curr.get("wind_speed_10m", 10.0))
            deg = float(curr.get("wind_direction_10m", 45.0))
            temp = float(curr.get("temperature_2m", 28.0))
            precip = float(curr.get("precipitation", 0.0))

            flow_rad = math.radians((deg + 180.0) % 360.0)
            arrow_len = min(0.14, max(0.045, spd * 0.0045))
            end_lon = lon + arrow_len * math.sin(flow_rad)
            end_lat = lat + arrow_len * math.cos(flow_rad)

            wing_len = arrow_len * 0.35
            left_rad = math.radians((deg + 35.0) % 360.0)
            right_rad = math.radians((deg - 35.0) % 360.0)

            rows.append({
                "name": names[idx],
                "lat": lat,
                "lon": lon,
                "end_lat": end_lat,
                "end_lon": end_lon,
                "wing1_lat": end_lat + wing_len * math.cos(left_rad),
                "wing1_lon": end_lon + wing_len * math.sin(left_rad),
                "wing2_lat": end_lat + wing_len * math.cos(right_rad),
                "wing2_lon": end_lon + wing_len * math.sin(right_rad),
                "wind_speed": round(spd, 1),
                "wind_deg": round(deg),
                "compass": _deg_to_compass(deg),
                "temp": round(temp, 1),
                "precip": round(precip, 2),
            })
    except Exception as exc:
        logger.warning(\"Handled error in src/regional_map_data.py: %s - %s\", type(exc).__name__, exc)
        for idx, (lat, lon) in enumerate(zip(lats, lons)):
            deg, spd = 45.0, 12.0
            flow_rad = math.radians(225.0)
            arrow_len = 0.065
            end_lon = lon + arrow_len * math.sin(flow_rad)
            end_lat = lat + arrow_len * math.cos(flow_rad)
            wing_len = arrow_len * 0.35
            rows.append({
                "name": names[idx],
                "lat": lat,
                "lon": lon,
                "end_lat": end_lat,
                "end_lon": end_lon,
                "wing1_lat": end_lat + wing_len * math.cos(math.radians(80.0)),
                "wing1_lon": end_lon + wing_len * math.sin(math.radians(80.0)),
                "wing2_lat": end_lat + wing_len * math.cos(math.radians(10.0)),
                "wing2_lon": end_lon + wing_len * math.sin(math.radians(10.0)),
                "wind_speed": spd,
                "wind_deg": 45,
                "compass": "NE",
                "temp": 28.0,
                "precip": 0.0,
            })

    return pd.DataFrame(rows)


@st.cache_data(ttl=900, show_spinner=False)
def fetch_par_disturbances() -> list[dict]:
    """Detects active Tropical Cyclones (GDACS feed) and Low Pressure Areas (<1006 hPa) in/near PAR."""
    disturbances = []

    try:
        gdacs_url = "https://gdacs.org"
        resp = requests.get(gdacs_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
        if resp.status_code == 200:
            for feat in resp.json().get("features", []):
                coords = feat.get("geometry", {}).get("coordinates", [])
                props = feat.get("properties", {})
                if len(coords) >= 2:
                    lon, lat = float(coords[0]), float(coords[1])
                    if 3.0 <= lat <= 28.0 and 112.0 <= lon <= 140.0:
                        in_par = (5.0 <= lat <= 25.0) and (115.0 <= lon <= 135.0)
                        disturbances.append({
                            "name": props.get("name", "Tropical Cyclone"),
                            "category": f"Tropical Cyclone ({props.get('alertlevel', 'Active')})",
                            "lat": round(lat, 2),
                            "lon": round(lon, 2),
                            "pressure_hpa": props.get("severitydata", {}).get("severity", "N/A"),
                            "status": "Inside PAR" if in_par else "Approaching PAR",
                            "color": [239, 68, 68, 240],
                        })
    except Exception as exc:
        logger.warning(\"Handled error in src/regional_map_data.py: %s - %s\", type(exc).__name__, exc)
        pass

    try:
        grid_lats = [8.0, 12.0, 16.0, 20.0]
        grid_lons = [118.0, 123.0, 128.0, 133.0]
        pts_lat = [la for la in grid_lats for _ in grid_lons]
        pts_lon = [lo for _ in grid_lats for lo in grid_lons]

        om_url = "".join(["https://", "api.", "open-meteo.com", "/v1/forecast"])
        params = {
            "latitude": ",".join(str(x) for x in pts_lat),
            "longitude": ",".join(str(x) for x in pts_lon),
            "current": "pressure_msl,wind_speed_10m",
            "timezone": "Asia/Manila",
        }
        resp = requests.get(om_url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        if resp.status_code == 200 and isinstance(resp.json(), list):
            min_pt = None
            for idx, item in enumerate(resp.json()):
                p_msl = float(item.get("current", {}).get("pressure_msl", 1012.0))
                if min_pt is None or p_msl < min_pt[2]:
                    min_pt = (pts_lat[idx], pts_lon[idx], p_msl)

            if min_pt and min_pt[2] < 1006.0:
                already_listed = any(
                    abs(d["lat"] - min_pt[0]) < 4.0 and abs(d["lon"] - min_pt[1]) < 4.0
                    for d in disturbances
                )
                if not already_listed:
                    disturbances.append({
                        "name": "Low Pressure Area (LPA)",
                        "category": f"LPA ({round(min_pt[2], 1)} hPa)",
                        "lat": min_pt[0],
                        "lon": min_pt[1],
                        "pressure_hpa": round(min_pt[2], 1),
                        "status": "Active Inside PAR",
                        "color": [245, 158, 11, 240],
                    })
    except Exception as exc:
        logger.warning(\"Handled error in src/regional_map_data.py: %s - %s\", type(exc).__name__, exc)
        pass

    return disturbances


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_nir_mask_polygons() -> list[list[list[float]]]:
    """Builds a world-covering polygon with Negros Island & Siquijor punched out as holes."""
    import json
    import os

    cache_file = os.path.join("data", "nir_island_mask.json")
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as exc:
            logger.warning(\"Handled error in src/regional_map_data.py: %s - %s\", type(exc).__name__, exc)
            pass

    # World outer ring (counter-clockwise)
    world_ring = [
        [110.0, 0.0],
        [140.0, 0.0],
        [140.0, 25.0],
        [110.0, 25.0],
        [110.0, 0.0],
    ]
    holes = []

    try:
        # geoBoundaries Philippines ADM2 (Provinces) simplified GeoJSON
        meta_url = "".join(["https://", "www.geoboundaries.org", "/api/current/gbOpen/PHL/ADM2/"])
        meta_resp = requests.get(meta_url, timeout=10)
        if meta_resp.status_code == 200:
            gj_url = meta_resp.json().get("simplifiedGeometryGeoJSON")
            if gj_url:
                gj = requests.get(gj_url, timeout=15).json()
                target_provs = {"negros occidental", "negros oriental", "siquijor"}
                for feat in gj.get("features", []):
                    props = feat.get("properties", {})
                    shape_name = str(props.get("shapeName", "")).strip().lower()
                    if shape_name in target_provs:
                        geom = feat.get("geometry", {})
                        gtype = geom.get("type")
                        coords = geom.get("coordinates", [])
                        if gtype == "Polygon":
                            holes.append(coords[0])
                        elif gtype == "MultiPolygon":
                            for poly in coords:
                                # Keep main island & major islets (> 8 vertices)
                                if len(poly[0]) >= 8:
                                    holes.append(poly[0])
    except Exception as exc:
        logger.warning(\"Handled error in src/regional_map_data.py: %s - %s\", type(exc).__name__, exc)
        pass

    if not holes:
        return []

    mask_poly = [world_ring] + holes
    try:
        os.makedirs("data", exist_ok=True)
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(mask_poly, f)
    except Exception as exc:
        logger.warning(\"Handled error in src/regional_map_data.py: %s - %s\", type(exc).__name__, exc)
        pass

    return mask_poly
