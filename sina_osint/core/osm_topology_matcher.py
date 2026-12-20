"""OSM street topology & intersection-angle matcher (100% global core module)."""

from __future__ import annotations

import math
from typing import Any

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

from sina_osint.core.evidential_board import haversine_m

_ARTERIAL_CLASSES = {
    "primary",
    "secondary",
    "tertiary",
    "trunk",
    "primary_link",
    "secondary_link",
    "tertiary_link",
}


def score_uphill_junction_topology(
    candidates_df: pd.DataFrame,
    roads_gdf: gpd.GeoDataFrame,
    max_junc_dist_m: float = 120.0,
) -> pd.DataFrame:
    """Score how well each candidate's uphill end meets an intersecting cross-street/arterial."""
    if candidates_df.empty or roads_gdf is None or roads_gdf.empty:
        out = candidates_df.copy()
        out["uphill_junc_dist_m"] = 999.0
        out["s_topology"] = 0.5
        return out

    r = roads_gdf
    if r.crs is None:
        r = r.set_crs("EPSG:4326")
    elif str(r.crs) != "EPSG:4326":
        r = r.to_crs("EPSG:4326")

    r = r[r.geometry.notna() & r.geometry.geom_type.isin(["LineString", "MultiLineString"])].copy()
    if "highway" in r.columns:
        art = r[r["highway"].isin(_ARTERIAL_CLASSES)]
        if not art.empty:
            r = art

    sindex = r.sindex
    dists: list[float] = []
    scores: list[float] = []

    for _, row in candidates_df.iterrows():
        lat = float(row["lat"])
        lon = float(row["lon"])
        az = float(row["az_uphill_deg"])
        half_len = max(35.0, min(140.0, float(row.get("length_m", 120.0)) * 0.5))

        # Project to approximate uphill end of the consolidated alley
        az_rad = math.radians(az)
        up_lat = lat + (half_len * math.cos(az_rad)) / 110574.0
        up_lon = lon + (half_len * math.sin(az_rad)) / (111320.0 * max(0.2, math.cos(math.radians(lat))))
        pt = Point(up_lon, up_lat)

        dlat = max_junc_dist_m / 110574.0 * 1.5
        dlon = max_junc_dist_m / (111320.0 * max(0.2, math.cos(math.radians(up_lat)))) * 1.5
        cand_idx = list(sindex.intersection((up_lon - dlon, up_lat - dlat, up_lon + dlon, up_lat + dlat)))

        best_d = 999.0
        for ci in cand_idx:
            geom = r.geometry.iloc[ci]
            np_pt = geom.interpolate(geom.project(pt))
            d = haversine_m(up_lat, up_lon, np_pt.y, np_pt.x)
            if d < best_d:
                best_d = d

        dists.append(round(best_d, 1))
        # High score when uphill end terminates within <= 120 m of a cross-arterial
        s_top = math.exp(-max(0.0, best_d - 20.0) / 80.0) if best_d < 400.0 else 0.1
        scores.append(round(s_top, 4))

    out = candidates_df.copy()
    out["uphill_junc_dist_m"] = dists
    out["s_topology"] = scores
    return out
