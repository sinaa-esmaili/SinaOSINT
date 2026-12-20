"""Bare-earth FABDEM terrain, OSM colinear consolidation, and Zero-Drop scoring.

100% global core module (zero region hardcoding).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import time
from typing import Iterable

import certifi
import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import rasterio
from shapely.geometry import LineString, MultiLineString, Point, box
from shapely.ops import linemerge

os.environ.setdefault("GEO_DEVICE", "cpu")
os.environ.setdefault("SSL_CERT_FILE", certifi.where())


def local_utm_epsg(lon: float, lat: float) -> int:
    """Return local WGS84 UTM EPSG code for any (lon, lat) on Earth."""
    zone = int((lon + 180.0) // 6.0) + 1
    zone = max(1, min(60, zone))
    return (32600 + zone) if lat >= 0.0 else (32700 + zone)


def ensure_fabdem(
    bounds: tuple[float, float, float, float],
    output_path: str | Path,
    cache_dir: str | Path = Path("data/fabdem"),
    max_retries: int = 3,
) -> Path:
    """Download/cache bare-earth FABDEM via Bristol Accept-Ranges partial ZIP extraction."""
    os.environ["SSL_CERT_FILE"] = certifi.where()
    import fabdem

    out_p = Path(output_path)
    cache_p = Path(cache_dir)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cache_p.mkdir(parents=True, exist_ok=True)

    if out_p.is_file() and out_p.stat().st_size > 0:
        try:
            with rasterio.open(out_p) as src:
                if src.width > 0 and src.height > 0:
                    return out_p
        except Exception:
            pass

    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            fabdem.download(
                bounds=bounds,
                output_path=out_p,
                show_progress=False,
                cache=cache_p,
            )
            if out_p.is_file():
                with rasterio.open(out_p) as src:
                    if src.width > 0 and src.height > 0:
                        return out_p
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(1.5 * (2 ** (attempt - 1)))
    raise RuntimeError(f"FABDEM download failed after {max_retries} attempts: {last_exc}")


def _unit_vec(p0: tuple[float, float], p1: tuple[float, float]) -> tuple[float, float]:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    norm = math.hypot(dx, dy)
    if norm <= 1e-9:
        return (0.0, 0.0)
    return (dx / norm, dy / norm)


def _angle_diff_deg(v1: tuple[float, float], v2: tuple[float, float]) -> float:
    dot = max(-1.0, min(1.0, v1[0] * v2[0] + v1[1] * v2[1]))
    return math.degrees(math.acos(dot))


def _norm_name(val: object) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    return str(val).strip()


def consolidate_residential_ways(
    roads_gdf: gpd.GeoDataFrame,
    highway_col: str = "highway",
    name_col: str = "name",
    target_classes: Iterable[str] = ("residential", "living_street", "unclassified"),
    angle_tol_deg: float = 25.0,
    snap_tol_m: float = 2.5,
    min_length_m: float = 35.0,
) -> gpd.GeoDataFrame:
    """Consolidate colinear split OSM residential ways across junctions without dropping alleys."""
    if roads_gdf.empty:
        return roads_gdf.copy()

    gdf = roads_gdf.copy()
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    elif str(gdf.crs) != "EPSG:4326":
        gdf = gdf.to_crs("EPSG:4326")

    if highway_col in gdf.columns and target_classes:
        allowed = set(target_classes)
        gdf = gdf[gdf[highway_col].isin(allowed)].copy()

    if gdf.empty:
        return gdf

    # Explode MultiLineStrings into simple LineStrings
    gdf = gdf.explode(index_parts=False).reset_index(drop=True)
    gdf = gdf[gdf.geometry.geom_type == "LineString"].copy()
    if gdf.empty:
        return gdf

    minx, miny, maxx, maxy = gdf.total_bounds
    utm_epsg = local_utm_epsg((minx + maxx) / 2.0, (miny + maxy) / 2.0)
    gdf_utm = gdf.to_crs(f"EPSG:{utm_epsg}")

    # Build segment records in UTM
    segments: list[dict] = []
    for idx, row in gdf_utm.iterrows():
        coords = list(row.geometry.coords)
        if len(coords) < 2:
            continue
        length_m = float(row.geometry.length)
        if length_m < 1.0:
            continue
        segments.append(
            {
                "coords": [(float(x), float(y)) for x, y in coords],
                "name": _norm_name(row.get(name_col)) if name_col in gdf_utm.columns else "",
                "highway": str(row.get(highway_col, "residential")) if highway_col in gdf_utm.columns else "residential",
                "feature_id": str(row.get("feature_id", f"seg_{idx}")),
                "n_merged": 1,
            }
        )

    # Spatial endpoint snapping into grid cells of size snap_tol_m
    cell_size = max(0.5, float(snap_tol_m))
    clusters: dict[tuple[int, int], list[tuple[float, float]]] = {}

    def _snap_pt(pt: tuple[float, float]) -> int:
        gx, gy = int(round(pt[0] / cell_size)), int(round(pt[1] / cell_size))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                key = (gx + dx, gy + dy)
                if key in clusters:
                    for cid, cx, cy in clusters[key]:
                        if math.hypot(pt[0] - cx, pt[1] - cy) <= snap_tol_m:
                            return cid
        cid = sum(len(v) for v in clusters.values())
        clusters.setdefault((gx, gy), []).append((cid, pt[0], pt[1]))
        return cid

    # Rebuild clusters cleanly with integer IDs
    clusters_idx: dict[tuple[int, int], list[tuple[int, float, float]]] = {}
    next_cid = 0

    def _get_node(pt: tuple[float, float]) -> int:
        nonlocal next_cid
        gx, gy = int(round(pt[0] / cell_size)), int(round(pt[1] / cell_size))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for cid, cx, cy in clusters_idx.get((gx + dx, gy + dy), []):
                    if math.hypot(pt[0] - cx, pt[1] - cy) <= snap_tol_m:
                        return cid
        cid = next_cid
        next_cid += 1
        clusters_idx.setdefault((gx, gy), []).append((cid, pt[0], pt[1]))
        return cid

    for seg in segments:
        seg["u"] = _get_node(seg["coords"][0])
        seg["v"] = _get_node(seg["coords"][-1])
        seg["active"] = True

    # Build node -> active segment indices adjacency
    adj: dict[int, set[int]] = {}
    for i, seg in enumerate(segments):
        adj.setdefault(seg["u"], set()).add(i)
        adj.setdefault(seg["v"], set()).add(i)

    def _out_dir(seg_idx: int, node: int) -> tuple[float, float]:
        c = segments[seg_idx]["coords"]
        if segments[seg_idx]["u"] == node:
            return _unit_vec(c[0], c[min(1, len(c) - 1)])
        return _unit_vec(c[-1], c[max(0, len(c) - 2)])

    def _orient_from(seg_idx: int, start_node: int) -> tuple[list[tuple[float, float]], int]:
        seg = segments[seg_idx]
        if seg["u"] == start_node:
            return list(seg["coords"]), seg["v"]
        return list(reversed(seg["coords"])), seg["u"]

    # Iteratively merge best colinear pair at each junction
    merged_any = True
    while merged_any:
        merged_any = False
        for node, incident in list(adj.items()):
            active_inc = [idx for idx in incident if segments[idx]["active"]]
            if len(active_inc) < 2:
                continue

            best_pair: tuple[float, int, int] | None = None
            for a_i in range(len(active_inc)):
                i = active_inc[a_i]
                si = segments[i]
                if si["u"] == si["v"]:
                    continue
                vi = _out_dir(i, node)
                for b_i in range(a_i + 1, len(active_inc)):
                    j = active_inc[b_i]
                    sj = segments[j]
                    if sj["u"] == sj["v"]:
                        continue
                    # If both are named and names differ, do not merge across different street names
                    if si["name"] and sj["name"] and si["name"] != sj["name"]:
                        continue
                    vj = _out_dir(j, node)
                    # Opposite outgoing vectors => straight continuation (angle between vi and -vj)
                    turn_deg = _angle_diff_deg(vi, (-vj[0], -vj[1]))
                    if turn_deg <= angle_tol_deg:
                        if best_pair is None or turn_deg < best_pair[0]:
                            best_pair = (turn_deg, i, j)

            if best_pair is not None:
                _, i, j = best_pair
                coords_i_rev, other_u = _orient_from(i, node)
                coords_j_fwd, other_v = _orient_from(j, node)
                new_coords = list(reversed(coords_i_rev)) + coords_j_fwd[1:]
                si, sj = segments[i], segments[j]
                si["active"] = False
                sj["active"] = False
                adj[node].discard(i)
                adj[node].discard(j)
                adj[other_u].discard(i)
                adj[other_v].discard(j)

                new_idx = len(segments)
                segments.append(
                    {
                        "coords": new_coords,
                        "name": si["name"] or sj["name"],
                        "highway": si["highway"],
                        "feature_id": si["feature_id"],
                        "n_merged": si["n_merged"] + sj["n_merged"],
                        "u": other_u,
                        "v": other_v,
                        "active": True,
                    }
                )
                adj.setdefault(other_u, set()).add(new_idx)
                adj.setdefault(other_v, set()).add(new_idx)
                merged_any = True

    out_rows = []
    for seg in segments:
        if not seg["active"]:
            continue
        geom = LineString(seg["coords"])
        if geom.length < min_length_m:
            continue
        out_rows.append(
            {
                "feature_id": seg["feature_id"],
                "name": seg["name"],
                "highway": seg["highway"],
                "n_merged": seg["n_merged"],
                "length_m": float(geom.length),
                "geometry": geom,
            }
        )

    if not out_rows:
        return gpd.GeoDataFrame(
            columns=["feature_id", "name", "highway", "n_merged", "length_m", "geometry"],
            geometry="geometry",
            crs="EPSG:4326",
        )

    out_utm = gpd.GeoDataFrame(out_rows, geometry="geometry", crs=f"EPSG:{utm_epsg}")
    return out_utm.to_crs("EPSG:4326").reset_index(drop=True)


def extract_osm_exclusions(
    pbf_path: str | Path,
    bbox: tuple[float, float, float, float],
    out_parquet: str | Path | None = None,
) -> gpd.GeoDataFrame:
    """Extract OSM military, protected_area, nature_reserve, park, and water_works polygons."""
    if out_parquet is not None and Path(out_parquet).is_file():
        return gpd.read_parquet(out_parquet)

    import quackosm as qosm

    geom_filter = box(*bbox)
    tags = {
        "military": True,
        "landuse": ["military"],
        "boundary": ["protected_area"],
        "leisure": ["nature_reserve", "park"],
        "man_made": ["water_works"],
    }
    gdf = qosm.convert_pbf_to_geodataframe(
        str(pbf_path),
        tags_filter=tags,
        geometry_filter=geom_filter,
        keep_all_tags=True,
    )
    if gdf is not None and not gdf.empty:
        gdf = gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")

    if out_parquet is not None:
        Path(out_parquet).parent.mkdir(parents=True, exist_ok=True)
        gdf.to_parquet(out_parquet)
    return gdf


def filter_excluded_roads(
    roads_gdf: gpd.GeoDataFrame,
    exclusions_gdf: gpd.GeoDataFrame,
    max_overlap_ratio: float = 0.5,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Remove roads whose midpoint or >=50% length lies inside any exclusion polygon."""
    if roads_gdf.empty or exclusions_gdf is None or exclusions_gdf.empty:
        return roads_gdf.copy(), gpd.GeoDataFrame(columns=roads_gdf.columns, geometry="geometry", crs=roads_gdf.crs)

    r = roads_gdf.copy()
    ex = exclusions_gdf.copy()
    if r.crs is None:
        r = r.set_crs("EPSG:4326")
    if ex.crs is None:
        ex = ex.set_crs("EPSG:4326")
    if str(ex.crs) != str(r.crs):
        ex = ex.to_crs(r.crs)

    ex = ex[ex.geometry.notna() & ex.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    if ex.empty:
        return r, gpd.GeoDataFrame(columns=r.columns, geometry="geometry", crs=r.crs)

    sindex = ex.sindex
    keep_mask = np.ones(len(r), dtype=bool)

    for idx_pos, (_, row) in enumerate(r.iterrows()):
        geom = row.geometry
        if geom is None or geom.is_empty:
            keep_mask[idx_pos] = False
            continue
        cand_idx = list(sindex.intersection(geom.bounds))
        if not cand_idx:
            continue
        mid = geom.interpolate(0.5, normalized=True)
        total_len = max(geom.length, 1e-12)
        for ci in cand_idx:
            poly = ex.geometry.iloc[ci]
            if poly.contains(mid):
                keep_mask[idx_pos] = False
                break
            inter_len = geom.intersection(poly).length
            if (inter_len / total_len) >= max_overlap_ratio:
                keep_mask[idx_pos] = False
                break

    kept = r[keep_mask].copy().reset_index(drop=True)
    removed = r[~keep_mask].copy().reset_index(drop=True)
    return kept, removed


def _bearing_deg(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _sample_road_dem(
    geom_wgs84: LineString,
    length_m: float,
    src: rasterio.DatasetReader,
    step_m: float = 15.0,
) -> dict[str, float] | None:
    n_pts = max(3, int(math.ceil(length_m / step_m)) + 1)
    fracs = np.linspace(0.0, 1.0, n_pts)
    pts = [geom_wgs84.interpolate(float(f), normalized=True) for f in fracs]
    coords = [(p.x, p.y) for p in pts]
    vals = np.array([v[0] for v in src.sample(coords)], dtype=np.float64)
    nodata = src.nodata
    if nodata is not None:
        vals = np.where(vals == nodata, np.nan, vals)
    if np.isnan(vals).all() or np.sum(~np.isnan(vals)) < 2:
        return None

    # Linearly interpolate occasional nodata
    valid = ~np.isnan(vals)
    if not valid.all():
        vals = np.interp(np.arange(len(vals)), np.where(valid)[0], vals[valid])

    elev_start = float(vals[0])
    elev_end = float(vals[-1])
    mean_elev = float(np.mean(vals))

    # Orient uphill
    if elev_end >= elev_start:
        az_uphill = _bearing_deg(coords[0][0], coords[0][1], coords[-1][0], coords[-1][1])
        signed_drop = elev_end - elev_start
    else:
        az_uphill = _bearing_deg(coords[-1][0], coords[-1][1], coords[0][0], coords[0][1])
        signed_drop = elev_start - elev_end

    mean_grade_pct = 100.0 * abs(signed_drop) / max(length_m, 1.0)

    # 90m rolling window max grade
    win_steps = max(1, int(round(90.0 / step_m)))
    if len(vals) > win_steps:
        seg_len = length_m * (win_steps / (len(vals) - 1))
        diffs = np.abs(vals[win_steps:] - vals[:-win_steps])
        max90_grade_pct = float(100.0 * np.max(diffs) / max(seg_len, 1.0))
    else:
        max90_grade_pct = mean_grade_pct

    mid = geom_wgs84.interpolate(0.5, normalized=True)
    return {
        "lat": float(mid.y),
        "lon": float(mid.x),
        "elev_m": mean_elev,
        "mean_grade_pct": float(mean_grade_pct),
        "max90_grade_pct": float(max90_grade_pct),
        "az_uphill_deg": float(az_uphill),
    }


def _compute_bilateral_canyon_duckdb(
    df: pd.DataFrame,
    buildings_parquet: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute bilateral residential canyon counts (6-22 m each side) & asymmetry via DuckDB Spatial."""
    if df.empty:
        empty_f = np.array([], dtype=np.float64)
        empty_i = np.array([], dtype=np.int32)
        return empty_f, empty_i, empty_i

    minx = float(df["lon"].min()) - 0.01
    maxx = float(df["lon"].max()) + 0.01
    miny = float(df["lat"].min()) - 0.01
    maxy = float(df["lat"].max()) + 0.01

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

    if not rows:
        z_f = np.zeros(len(df), dtype=np.float64)
        z_i = np.zeros(len(df), dtype=np.int32)
        return z_f, z_i, z_i

    from scipy.spatial import cKDTree

    bx = np.array([r[0] for r in rows], dtype=np.float64)
    by = np.array([r[1] for r in rows], dtype=np.float64)
    b_area = np.array([r[2] for r in rows], dtype=np.float64)
    b_ux, b_uy = tf.transform(bx, by)
    b_ux = np.asarray(b_ux, dtype=np.float64)
    b_uy = np.asarray(b_uy, dtype=np.float64)
    b_tree = cKDTree(np.column_stack([b_ux, b_uy]))

    scores = np.zeros(len(df), dtype=np.float64)
    b_left = np.zeros(len(df), dtype=np.int32)
    b_right = np.zeros(len(df), dtype=np.int32)
    for i, (_, row) in enumerate(df.iterrows()):
        rx, ry = tf.transform(float(row["lon"]), float(row["lat"]))
        half_len = max(40.0, min(140.0, float(row["length_m"]) * 0.5))
        nb_idx = b_tree.query_ball_point([rx, ry], r=half_len + 25.0)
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

        canyon = (np.abs(along) <= half_len) & (np.abs(across) >= 6.0) & (np.abs(across) <= 22.0)
        if not canyon.any():
            continue
        right_m = canyon & (across > 0)
        left_m = canyon & (across < 0)
        b_right[i] = int(np.sum(right_m))
        b_left[i] = int(np.sum(left_m))
        r_area = float(np.sum(b_area[nb_arr][right_m]))
        l_area = float(np.sum(b_area[nb_arr][left_m]))
        total = r_area + l_area
        if total > 0:
            scores[i] = abs(r_area - l_area) / total
    return scores, b_left, b_right


def _dedup_min_sep(df: pd.DataFrame, min_sep_m: float) -> pd.DataFrame:
    """Greedy spatial deduplication preserving highest-scoring candidate per min_sep_m."""
    if df.empty or min_sep_m <= 0:
        return df
    from sina_osint.core.evidential_board import haversine_m

    kept_idx: list[int] = []
    kept_coords: list[tuple[float, float]] = []
    for idx, row in df.iterrows():
        lat, lon = float(row["lat"]), float(row["lon"])
        if all(haversine_m(lat, lon, kl, ko) >= min_sep_m for kl, ko in kept_coords):
            kept_idx.append(idx)
            kept_coords.append((lat, lon))
    return df.loc[kept_idx].reset_index(drop=True)


def _stratified_grade_select(df: pd.DataFrame, top_k: int) -> pd.DataFrame:
    """Select top_k stratified across [3.0-5.5), [5.5-8.0), [8.0-12.5] so moderate alleys survive."""
    if df.empty or top_k <= 0 or len(df) <= top_k:
        return df.head(top_k).reset_index(drop=True) if top_k > 0 else df

    g = df["mean_grade_pct"].astype(float)
    b1 = df[(g >= 3.0) & (g < 5.5)]
    b2 = df[(g >= 5.5) & (g < 8.0)]
    b3 = df[g >= 8.0]

    q1 = max(1, int(round(top_k * 0.30)))
    q2 = max(1, int(round(top_k * 0.40)))
    q3 = max(1, top_k - q1 - q2)

    p1 = b1.head(q1)
    p2 = b2.head(q2)
    p3 = b3.head(q3)
    chosen = pd.concat([p1, p2, p3])
    if len(chosen) < top_k:
        rem = df.drop(index=chosen.index).head(top_k - len(chosen))
        chosen = pd.concat([chosen, rem])
    return chosen.sort_values(by=["s_terrain", "s_slope", "max90_grade_pct"], ascending=False).reset_index(drop=True)


def score_terrain_candidates(
    roads_gdf: gpd.GeoDataFrame,
    dem_tif: str | Path,
    buildings_parquet: str | Path | None = None,
    min_grade_pct: float = 3.0,
    g_target: float = 7.5,
    sigma_g: float = 3.5,
    elev_target: float | None = None,
    elev_sigma: float = 200.0,
    top_k: int = 350,
    require_bilateral: bool = True,
    min_sep_m: float = 150.0,
    stratified: bool = True,
) -> pd.DataFrame:
    """Stratified Zero-Drop FABDEM bare-earth soft slope scoring + bilateral canyon enclosure."""
    if roads_gdf.empty:
        return pd.DataFrame()

    r = roads_gdf.copy()
    if r.crs is None:
        r = r.set_crs("EPSG:4326")
    elif str(r.crs) != "EPSG:4326":
        r = r.to_crs("EPSG:4326")

    minx, miny, maxx, maxy = r.total_bounds
    utm_epsg = local_utm_epsg((minx + maxx) / 2.0, (miny + maxy) / 2.0)
    r_utm = r.to_crs(f"EPSG:{utm_epsg}")

    records: list[dict] = []
    with rasterio.open(dem_tif) as src:
        for idx, row in r.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty or geom.geom_type != "LineString":
                continue
            length_m = float(row["length_m"]) if "length_m" in row and pd.notna(row["length_m"]) else float(r_utm.loc[idx].geometry.length)
            dem_stats = _sample_road_dem(geom, length_m, src)
            if dem_stats is None:
                continue
            eff_grade = max(dem_stats["mean_grade_pct"], dem_stats["max90_grade_pct"])
            if eff_grade < min_grade_pct:
                continue

            g = dem_stats["mean_grade_pct"]
            s_slope = math.exp(-((g - g_target) ** 2) / (2.0 * sigma_g * sigma_g))
            if elev_target is not None:
                s_elev = math.exp(-((dem_stats["elev_m"] - elev_target) ** 2) / (2.0 * elev_sigma * elev_sigma))
            else:
                s_elev = 0.5

            records.append(
                {
                    "feature_id": str(row.get("feature_id", f"road_{idx}")),
                    "name": _norm_name(row.get("name", "")),
                    "highway": str(row.get("highway", "residential")),
                    "n_merged": int(row.get("n_merged", 1)),
                    "length_m": round(length_m, 1),
                    "lat": round(dem_stats["lat"], 6),
                    "lon": round(dem_stats["lon"], 6),
                    "elev_m": round(dem_stats["elev_m"], 1),
                    "mean_grade_pct": round(dem_stats["mean_grade_pct"], 2),
                    "max90_grade_pct": round(dem_stats["max90_grade_pct"], 2),
                    "az_uphill_deg": round(dem_stats["az_uphill_deg"], 1),
                    "s_slope": round(s_slope, 4),
                    "s_elev": round(s_elev, 4),
                }
            )

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    if buildings_parquet is not None and Path(buildings_parquet).is_file():
        bldg_asym, b_left, b_right = _compute_bilateral_canyon_duckdb(df, buildings_parquet)
        df["buildings_left"] = b_left
        df["buildings_right"] = b_right
        df["s_bldg_asym"] = np.round(bldg_asym, 4)
        if require_bilateral:
            df = df[(df["buildings_left"] >= 2) & (df["buildings_right"] >= 2)].copy()
            if df.empty:
                return df
        df["s_terrain"] = np.round(
            0.60 * df["s_slope"] + 0.20 * df["s_elev"] + 0.20 * df["s_bldg_asym"],
            4,
        )
    else:
        df["buildings_left"] = 0
        df["buildings_right"] = 0
        df["s_bldg_asym"] = 0.0
        df["s_terrain"] = np.round(0.80 * df["s_slope"] + 0.20 * df["s_elev"], 4)

    df = df.sort_values(by=["s_terrain", "s_slope", "max90_grade_pct"], ascending=False).reset_index(drop=True)
    df = _dedup_min_sep(df, min_sep_m=min_sep_m)
    if stratified:
        df = _stratified_grade_select(df, top_k=top_k)
    elif top_k > 0:
        df = df.head(top_k).copy()
    return df
