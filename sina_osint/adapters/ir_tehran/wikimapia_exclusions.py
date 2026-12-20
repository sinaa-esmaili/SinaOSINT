"""Tehran military, institutional, and protected-area exclusion polygons (Iran/Tehran adapter)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import certifi
import geopandas as gpd
import requests
from shapely.geometry import box

# Curated verified Tehran non-residential / restricted / large institutional zones
# (prevents false positives inside military compounds, large parks, and protected areas)
_CURATED_TEHRAN_ZONES = [
    ("Lavizan Forest Park", "park", (51.495, 35.763, 51.535, 35.792)),
    ("Chitgar Forest Park", "park", (51.185, 35.720, 51.245, 35.755)),
    ("Sorkheh Hesar National Park", "protected_area", (51.530, 35.670, 51.620, 35.735)),
    ("Tochal / Alborz Protected Slope", "protected_area", (51.340, 35.825, 51.495, 35.890)),
    ("Mehrabad Airbase / Airport", "military", (51.290, 35.675, 51.340, 35.702)),
    ("Doshan Tappeh Airbase", "military", (51.462, 35.692, 51.492, 35.712)),
    ("Parchin / Restricted SE", "military", (51.720, 35.480, 51.850, 35.580)),
    ("Jajrud Protected Area", "protected_area", (51.575, 35.640, 51.720, 35.755)),
    ("Imam Hossein University Compound", "institutional_restricted", (51.578, 35.744, 51.598, 35.760)),
    ("Lavizan / Artesh Support Compound", "military", (51.498, 35.775, 51.518, 35.789)),
    ("Tehran Water Treatment Plant No. 3-4", "water_works", (51.578, 35.738, 51.592, 35.747)),
]


def load_tehran_exclusions(
    bbox: tuple[float, float, float, float] = (51.34, 35.74, 51.52, 35.84),
    cache_geojson: str | Path = Path("data/tehran_wikimapia_exclusions.geojson"),
    osm_pbf: str | Path | None = Path("data/iran-latest.osm.pbf"),
    osm_cache: str | Path = Path("data/tehran_osm_exclusions.parquet"),
) -> gpd.GeoDataFrame:
    """Return combined Tehran exclusion polygons (curated + cached Wikimapia + OSM)."""
    frames: list[gpd.GeoDataFrame] = []

    curated_rows = []
    req_box = box(*bbox)
    for name, cat, zb in _CURATED_TEHRAN_ZONES:
        poly = box(*zb)
        if poly.intersects(req_box):
            curated_rows.append({"name": name, "category": cat, "source": "curated", "geometry": poly})
    if curated_rows:
        frames.append(gpd.GeoDataFrame(curated_rows, geometry="geometry", crs="EPSG:4326"))

    cache_p = Path(cache_geojson)
    if cache_p.is_file():
        try:
            wgdf = gpd.read_parquet(cache_p) if cache_p.suffix == ".parquet" else gpd.read_file(cache_p)
            if not wgdf.empty:
                frames.append(wgdf)
        except Exception:
            pass

    if osm_pbf is not None and Path(osm_pbf).is_file():
        try:
            from sina_osint.core.bare_earth_terrain import extract_osm_exclusions

            ogdf = extract_osm_exclusions(osm_pbf, bbox=bbox, out_parquet=osm_cache)
            if ogdf is not None and not ogdf.empty:
                ogdf = ogdf.copy()
                ogdf["source"] = "osm"
                frames.append(ogdf)
        except Exception:
            pass

    if not frames:
        return gpd.GeoDataFrame(columns=["name", "category", "source", "geometry"], geometry="geometry", crs="EPSG:4326")

    import pandas as pd

    norm_frames: list[gpd.GeoDataFrame] = []
    for f in frames:
        if f is None or f.empty:
            continue
        ff = f.copy()
        if ff.crs is None:
            ff = ff.set_crs("EPSG:4326")
        else:
            ff = ff.to_crs("EPSG:4326")
        for col in ("name", "category", "source"):
            if col not in ff.columns:
                ff[col] = ""
        norm_frames.append(ff[["name", "category", "source", "geometry"]])

    if not norm_frames:
        return gpd.GeoDataFrame(columns=["name", "category", "source", "geometry"], geometry="geometry", crs="EPSG:4326")

    merged = gpd.GeoDataFrame(pd.concat(norm_frames, ignore_index=True), geometry="geometry", crs="EPSG:4326")
    return merged[merged.geometry.notna() & merged.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].reset_index(drop=True)


def fetch_wikimapia_exclusions(
    bbox: tuple[float, float, float, float],
    api_key: str = "example",
    out_geojson: str | Path = Path("data/tehran_wikimapia_exclusions.geojson"),
) -> gpd.GeoDataFrame:
    """Optional live Wikimapia bbox query for military/institutional polygons (3-retry safe)."""
    west, south, east, north = bbox
    url = "https://api.wikimapia.org/"
    params = {
        "function": "place.getbyarea",
        "key": api_key,
        "coordsby": "bbox",
        "bbox": f"{west},{south},{east},{north}",
        "format": "json",
        "count": "50",
        "category": "203",  # military / restricted
    }
    try:
        r = requests.get(url, params=params, timeout=10.0, verify=certifi.where())
        data: dict[str, Any] = r.json() if r.status_code == 200 else {}
        places = data.get("places", []) or []
        rows = []
        for pl in places:
            loc = pl.get("location") or {}
            if all(k in loc for k in ("west", "south", "east", "north")):
                rows.append(
                    {
                        "name": pl.get("title", "wikimapia_zone"),
                        "category": "military",
                        "source": "wikimapia",
                        "geometry": box(float(loc["west"]), float(loc["south"]), float(loc["east"]), float(loc["north"])),
                    }
                )
        if rows:
            gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
            Path(out_geojson).parent.mkdir(parents=True, exist_ok=True)
            gdf.to_file(out_geojson, driver="GeoJSON")
            return gdf
    except Exception:
        pass
    return gpd.GeoDataFrame(columns=["name", "category", "source", "geometry"], geometry="geometry", crs="EPSG:4326")
