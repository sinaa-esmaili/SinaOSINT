"""Urban street morphometry & canopy periodicity matcher (100% global core module).

Inspired by pysal/momepy, osm2streets, and practitioner urban-canyon tradecraft:
- Bilateral curb-to-facade setback & canyon width (m)
- Along-alley building frontage spacing & periodicity regularity
- Exact uphill/downhill junction intersection angles (T-perp vs Y-oblique vs 4-way)
- Left-curb tree-canopy continuity & 1D FFT periodicity from rotated satellite patches
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
from scipy.spatial import cKDTree
from shapely.geometry import Point

from sina_osint.core.bare_earth_terrain import local_utm_epsg
from sina_osint.core.evidential_board import haversine_m

_ARTERIAL_OR_CROSS = {
    "primary",
    "secondary",
    "tertiary",
    "trunk",
    "residential",
    "living_street",
    "unclassified",
    "primary_link",
    "secondary_link",
    "tertiary_link",
}


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _line_bearing_at_proj(geom: Any, pt: Point) -> float:
    """Estimate local tangent bearing (deg) of a LineString/MultiLineString at nearest point to pt."""
    if geom.geom_type == "MultiLineString":
        geom = min(geom.geoms, key=lambda g: g.distance(pt))
    d = float(geom.project(pt))
    total = max(float(geom.length), 1e-6)
    d0 = max(0.0, d - 0.0001)
    d1 = min(total, d + 0.0001)
    if abs(d1 - d0) < 1e-9:
        coords = list(geom.coords)
        return _bearing_deg(coords[0][1], coords[0][0], coords[-1][1], coords[-1][0])
    p0 = geom.interpolate(d0)
    p1 = geom.interpolate(d1)
    return _bearing_deg(p0.y, p0.x, p1.y, p1.x)


def _acute_intersection_angle_deg(b1: float, b2: float) -> float:
    """Return acute intersection angle in [0, 90] degrees between two undirected road bearings."""
    diff = abs((b1 - b2 + 180.0) % 180.0)
    return min(diff, 180.0 - diff)


def _classify_junction_type(dist_m: float, angle_deg: float) -> str:
    if dist_m > 120.0:
        return "dead_end_or_far"
    if angle_deg >= 70.0:
        return "T_perp"
    if angle_deg >= 35.0:
        return "Y_oblique"
    return "colinear_merge"


def compute_street_morphometry(
    candidates_df: pd.DataFrame,
    roads_gdf: gpd.GeoDataFrame | None = None,
    buildings_parquet: str | Path | None = None,
    target_canyon_width_m: float = 14.0,
    canyon_sigma_m: float = 6.0,
    target_junc_angle_deg: float = 90.0,
) -> pd.DataFrame:
    """Compute canyon width, setback asymmetry, frontage spacing, and junction angles."""
    if candidates_df.empty:
        return candidates_df.copy()

    out = candidates_df.copy().reset_index(drop=True)
    n = len(out)

    left_setback = np.full(n, 25.0, dtype=np.float64)
    right_setback = np.full(n, 25.0, dtype=np.float64)
    canyon_width = np.full(n, 50.0, dtype=np.float64)
    setback_asym = np.zeros(n, dtype=np.float64)
    frontage_spacing = np.full(n, 0.0, dtype=np.float64)
    frontage_reg = np.zeros(n, dtype=np.float64)

    # 1. Building-footprint canyon width & frontage spacing via DuckDB Spatial
    if buildings_parquet is not None and Path(buildings_parquet).is_file():
        minx = float(out["lon"].min()) - 0.008
        maxx = float(out["lon"].max()) + 0.008
        miny = float(out["lat"].min()) - 0.008
        maxy = float(out["lat"].max()) + 0.008

        utm_epsg = local_utm_epsg((minx + maxx) / 2.0, (miny + maxy) / 2.0)
        tf = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)

        con = duckdb.connect()
        con.execute("LOAD spatial;")
        bldg_p = str(Path(buildings_parquet).as_posix())
        rows = con.execute(
            f"""
            SELECT
                (bbox.xmin + bbox.xmax) * 0.5 AS bx,
                (bbox.ymin + bbox.ymax) * 0.5 AS by,
                ST_Area(ST_Transform(geometry, 'EPSG:4326', 'EPSG:{utm_epsg}', true)) AS area_m2
            FROM '{bldg_p}'
            WHERE bbox.xmax >= ? AND bbox.xmin <= ?
              AND bbox.ymax >= ? AND bbox.ymin <= ?
            """,
            [minx, maxx, miny, maxy],
        ).fetchall()
        con.close()

        if rows:
            bx = np.array([r[0] for r in rows], dtype=np.float64)
            by = np.array([r[1] for r in rows], dtype=np.float64)
            b_area = np.array([r[2] for r in rows], dtype=np.float64)
            b_ux, b_uy = tf.transform(bx, by)
            b_ux = np.asarray(b_ux, dtype=np.float64)
            b_uy = np.asarray(b_uy, dtype=np.float64)
            # Approximate half-width of building footprint from area (sqrt(A)/2)
            b_half_w = np.sqrt(np.clip(b_area, 25.0, 2500.0)) * 0.45
            b_tree = cKDTree(np.column_stack([b_ux, b_uy]))

            for i, (_, row) in enumerate(out.iterrows()):
                rx, ry = tf.transform(float(row["lon"]), float(row["lat"]))
                half_len = max(40.0, min(140.0, float(row.get("length_m", 120.0)) * 0.5))
                nb_idx = b_tree.query_ball_point([rx, ry], r=half_len + 32.0)
                if not nb_idx:
                    continue
                nb_arr = np.asarray(nb_idx, dtype=np.int64)
                az_rad = math.radians(float(row["az_uphill_deg"]))
                fx, fy = math.sin(az_rad), math.cos(az_rad)
                px, py = math.cos(az_rad), -math.sin(az_rad)

                dx = b_ux[nb_arr] - rx
                dy = b_uy[nb_arr] - ry
                along = dx * fx + dy * fy
                across = dx * px + dy * py

                in_corridor = (np.abs(along) <= half_len) & (np.abs(across) >= 4.0) & (np.abs(across) <= 30.0)
                if not in_corridor.any():
                    continue

                # Approximate curb-to-facade distance = |across| - b_half_w
                facade_dist = np.maximum(2.5, np.abs(across) - b_half_w[nb_arr])
                l_mask = in_corridor & (across < 0)
                r_mask = in_corridor & (across > 0)

                l_sb = float(np.median(facade_dist[l_mask])) if l_mask.any() else 25.0
                r_sb = float(np.median(facade_dist[r_mask])) if r_mask.any() else 25.0
                left_setback[i] = round(l_sb, 2)
                right_setback[i] = round(r_sb, 2)
                canyon_width[i] = round(l_sb + r_sb, 2)
                setback_asym[i] = round(abs(r_sb - l_sb) / max(r_sb + l_sb, 1e-6), 4)

                # Along-alley frontage spacing regularity
                all_along = np.sort(along[in_corridor])
                if len(all_along) >= 3:
                    diffs = np.diff(all_along)
                    diffs = diffs[diffs >= 4.0]
                    if len(diffs) >= 2:
                        med_sp = float(np.median(diffs))
                        cv_sp = float(np.std(diffs) / max(med_sp, 1.0))
                        frontage_spacing[i] = round(med_sp, 2)
                        frontage_reg[i] = round(float(math.exp(-cv_sp)), 4)

    # 2. Uphill & downhill junction angle matching
    up_dist = np.full(n, 999.0, dtype=np.float64)
    up_angle = np.full(n, 0.0, dtype=np.float64)
    up_type: list[str] = ["unknown"] * n
    dn_dist = np.full(n, 999.0, dtype=np.float64)
    dn_angle = np.full(n, 0.0, dtype=np.float64)

    if roads_gdf is not None and not roads_gdf.empty:
        r = roads_gdf
        if r.crs is None:
            r = r.set_crs("EPSG:4326")
        elif str(r.crs) != "EPSG:4326":
            r = r.to_crs("EPSG:4326")
        r = r[r.geometry.notna() & r.geometry.geom_type.isin(["LineString", "MultiLineString"])].copy()
        if "highway" in r.columns:
            sub = r[r["highway"].isin(_ARTERIAL_OR_CROSS)]
            if not sub.empty:
                r = sub
        sindex = r.sindex

        for i, (_, row) in enumerate(out.iterrows()):
            lat = float(row["lat"])
            lon = float(row["lon"])
            az = float(row["az_uphill_deg"])
            half_len = max(35.0, min(140.0, float(row.get("length_m", 120.0)) * 0.5))
            az_rad = math.radians(az)

            for is_up in (True, False):
                sign = 1.0 if is_up else -1.0
                end_lat = lat + (sign * half_len * math.cos(az_rad)) / 110574.0
                end_lon = lon + (sign * half_len * math.sin(az_rad)) / (111320.0 * max(0.2, math.cos(math.radians(lat))))
                pt = Point(end_lon, end_lat)
                dlat = 120.0 / 110574.0 * 1.4
                dlon = 120.0 / (111320.0 * max(0.2, math.cos(math.radians(end_lat)))) * 1.4
                cands = list(sindex.intersection((end_lon - dlon, end_lat - dlat, end_lon + dlon, end_lat + dlat)))

                best_d = 999.0
                best_ang = 0.0
                for ci in cands:
                    geom = r.geometry.iloc[ci]
                    np_pt = geom.interpolate(geom.project(pt))
                    d = haversine_m(end_lat, end_lon, np_pt.y, np_pt.x)
                    cross_b = _line_bearing_at_proj(geom, np_pt)
                    ang = _acute_intersection_angle_deg(az, cross_b)
                    # Ignore colinear self-segment (< 15 deg) when searching for a cross-street
                    if ang < 15.0:
                        continue
                    if d < best_d:
                        best_d = d
                        best_ang = ang

                if is_up:
                    up_dist[i] = round(best_d, 1)
                    up_angle[i] = round(best_ang, 1)
                    up_type[i] = _classify_junction_type(best_d, best_ang)
                else:
                    dn_dist[i] = round(best_d, 1)
                    dn_angle[i] = round(best_ang, 1)

    # 3. Composite morphometry score in [0, 1]
    s_canyon = np.exp(-((canyon_width - target_canyon_width_m) ** 2) / (2.0 * canyon_sigma_m**2))
    s_junc_ang = np.where(
        up_dist <= 120.0,
        np.exp(-((up_angle - target_junc_angle_deg) ** 2) / (2.0 * 25.0**2)),
        0.15,
    )
    s_morph = np.round(0.45 * s_canyon + 0.35 * s_junc_ang + 0.20 * frontage_reg, 4)

    out["left_setback_m"] = left_setback
    out["right_setback_m"] = right_setback
    out["canyon_width_m"] = canyon_width
    out["setback_asymmetry"] = setback_asym
    out["frontage_spacing_m"] = frontage_spacing
    out["frontage_regularity"] = frontage_reg
    out["uphill_junc_angle_deg"] = up_angle
    out["uphill_junc_type"] = up_type
    out["downhill_junc_dist_m"] = dn_dist
    out["downhill_junc_angle_deg"] = dn_angle
    out["s_morphometry"] = s_morph
    return out


def compute_canopy_periodicity(sat_patch_bgr: np.ndarray, az_uphill_deg: float) -> dict[str, float]:
    """Measure uphill-left tree-canopy continuity and FFT periodicity from a satellite patch."""
    if sat_patch_bgr is None or sat_patch_bgr.size == 0:
        return {"canopy_continuity": 0.0, "canopy_periodicity": 0.0}

    h, w = sat_patch_bgr.shape[:2]
    center = (w / 2.0, h / 2.0)
    # Rotate so az_uphill_deg points straight up (-Y in image coords)
    rot_mat = cv2.getRotationMatrix2D(center, float(az_uphill_deg), 1.0)
    rot = cv2.warpAffine(sat_patch_bgr, rot_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    b, g, r = [rot[:, :, i].astype(np.float32) for i in range(3)]
    exg = 2.0 * g - r - b
    # Left-curb strip: [0.20*w .. 0.48*w], central 70% along-alley [0.15*h .. 0.85*h]
    y0, y1 = int(h * 0.15), int(h * 0.85)
    x0, x1 = int(w * 0.20), int(w * 0.48)
    strip = exg[y0:y1, x0:x1]
    if strip.size == 0:
        return {"canopy_continuity": 0.0, "canopy_periodicity": 0.0}

    row_veg = np.mean(strip > 12.0, axis=1)
    continuity = float(np.mean(row_veg > 0.12))

    # 1D FFT periodicity on mean-centered row vegetation profile
    sig = row_veg - np.mean(row_veg)
    if np.std(sig) < 1e-4 or len(sig) < 16:
        periodicity = 0.0
    else:
        spec = np.abs(np.fft.rfft(sig)) ** 2
        spec[0] = 0.0
        total_p = float(np.sum(spec))
        # Exclude very low-freq DC/drift (bin 1) and check dominant tree-cadence peak
        peak_p = float(np.max(spec[2:])) if len(spec) > 2 else float(np.max(spec))
        periodicity = float(np.clip(peak_p / max(total_p, 1e-9), 0.0, 1.0))

    return {
        "canopy_continuity": round(continuity, 4),
        "canopy_periodicity": round(periodicity, 4),
    }
