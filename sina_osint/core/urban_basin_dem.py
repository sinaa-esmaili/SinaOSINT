"""Mode B Urban Basin DEM v2 (FABDEM + GlobalBuildingAtlas LoD1 + 0-300m Local Gate + Exclusions).

100% global core module (zero region hardcoding).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
from typing import Any

import certifi
import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import rasterio
from scipy.optimize import minimize
from shapely.geometry import Point

from sina_osint.core.bare_earth_terrain import local_utm_epsg

os.environ.setdefault("GEO_DEVICE", "cpu")
os.environ.setdefault("SSL_CERT_FILE", certifi.where())


def _frustum_polygon_wkt(
    ux: float,
    uy: float,
    az_deg: float,
    hfov_deg: float,
    r_min: float = 1000.0,
    r_max: float = 15000.0,
    n_arc: int = 16,
) -> str:
    half = hfov_deg / 2.0
    angles = np.linspace(az_deg - half, az_deg + half, n_arc)
    pts = []
    for a in angles:
        rad = math.radians(a)
        pts.append((ux + r_min * math.sin(rad), uy + r_min * math.cos(rad)))
    for a in reversed(angles):
        rad = math.radians(a)
        pts.append((ux + r_max * math.sin(rad), uy + r_max * math.cos(rad)))
    pts.append(pts[0])
    coords = ", ".join(f"{x:.2f} {y:.2f}" for x, y in pts)
    return f"POLYGON(({coords}))"


def _gba_tile_key(lat: float, lon: float) -> str:
    """Return 5-deg GlobalBuildingAtlas LoD1 tile name prefix for (lat, lon)."""
    w = int(math.floor(lon / 5.0) * 5)
    s = int(math.floor(lat / 5.0) * 5)
    e, n = w + 5, s + 5
    ew_w = f"{'e' if w >= 0 else 'w'}{abs(w):03d}"
    ns_n = f"{'n' if n >= 0 else 's'}{abs(n):02d}"
    ew_e = f"{'e' if e >= 0 else 'w'}{abs(e):03d}"
    ns_s = f"{'n' if s >= 0 else 's'}{abs(s):02d}"
    return f"{ew_w}_{ns_n}_{ew_e}_{ns_s}"


def list_gba_lod1_tiles(lat: float, lon: float, timeout: float = 10.0) -> dict[str, Any]:
    """Query source.coop GlobalBuildingAtlas LoD1 bucket index for matching 5-deg Parquet tile(s)."""
    import re
    import requests

    prefix = _gba_tile_key(lat, lon)
    direct_url = f"https://data.source.coop/tge-labs/globalbuildingatlas-lod1/{prefix}.parquet"
    bucket_url = "https://data.source.coop/tge-labs/globalbuildingatlas-lod1/"
    try:
        r = requests.get(
            bucket_url,
            params={"list-type": "2", "prefix": f"globalbuildingatlas-lod1/{prefix}"},
            headers={"User-Agent": "SinaOSINT/4.1"},
            timeout=timeout,
            verify=certifi.where(),
        )
        if r.status_code == 200:
            keys = re.findall(r"<Key>([^<]+\.parquet)</Key>", r.text)
            matching = [f"https://data.source.coop/tge-labs/{k}" for k in keys if prefix in k]
            if matching:
                return {"ok": True, "tile_prefix": prefix, "urls": matching}
        # Direct HEAD fallback for exact 5-deg tile URL
        rh = requests.head(direct_url, allow_redirects=True, timeout=timeout, verify=certifi.where())
        if rh.status_code == 200:
            return {"ok": True, "tile_prefix": prefix, "urls": [direct_url]}
    except Exception as exc:
        return {"ok": False, "tile_prefix": prefix, "urls": [], "error": str(exc)}
    return {"ok": False, "tile_prefix": prefix, "urls": []}


def fetch_gba_lod1_buildings(
    bbox: tuple[float, float, float, float],
    cache_dir: str | Path = Path("data/gba_lod1_cache"),
    min_height_m: float = 0.0,
) -> Path | None:
    """Fetch & locally cache a bbox subset of GlobalBuildingAtlas LoD1 3D heights via DuckDB httpfs.

    Args:
        bbox: (min_lon, min_lat, max_lon, max_lat) in WGS84.
        cache_dir: Local Parquet cache directory for fast repeated queries (<0.1 s).
        min_height_m: Optional minimum height filter to keep cache files compact.

    Returns:
        Path to cached Parquet file, or None if unavailable offline/network failure.
    """
    min_lon, min_lat, max_lon, max_lat = [float(v) for v in bbox]
    # Collect intersecting 5-deg tiles
    lon_starts = list(range(int(math.floor(min_lon / 5.0) * 5), int(math.floor(max_lon / 5.0) * 5) + 1, 5))
    lat_starts = list(range(int(math.floor(min_lat / 5.0) * 5), int(math.floor(max_lat / 5.0) * 5) + 1, 5))
    tile_keys = sorted({_gba_tile_key(la + 0.5, lo + 0.5) for lo in lon_starts for la in lat_starts})
    tag = "_".join(tile_keys)
    h_tag = f"_h{int(round(min_height_m))}" if min_height_m > 0 else ""
    out_path = Path(cache_dir) / f"{tag}_{min_lon:.3f}_{min_lat:.3f}_{max_lon:.3f}_{max_lat:.3f}{h_tag}.parquet"
    if out_path.is_file() and out_path.stat().st_size > 1000:
        return out_path

    urls = [f"https://data.source.coop/tge-labs/globalbuildingatlas-lod1/{tk}.parquet" for tk in tile_keys]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    con: duckdb.DuckDBPyConnection | None = None
    try:
        con = duckdb.connect()
        con.execute("INSTALL httpfs; LOAD httpfs; LOAD spatial;")
        out_posix = out_path.as_posix()
        src_expr = f"read_parquet({urls!r})" if len(urls) > 1 else f"read_parquet('{urls[0]}')"
        h_clause = f"AND height >= {float(min_height_m)}" if min_height_m > 0 else ""
        con.execute(
            f"""
            COPY (
                SELECT
                    id,
                    source,
                    height,
                    var,
                    (bbox.xmin + bbox.xmax) * 0.5 AS lon,
                    (bbox.ymin + bbox.ymax) * 0.5 AS lat,
                    bbox,
                    geometry
                FROM {src_expr}
                WHERE bbox.xmax >= {min_lon} AND bbox.xmin <= {max_lon}
                  AND bbox.ymax >= {min_lat} AND bbox.ymin <= {max_lat}
                  AND height IS NOT NULL
                  {h_clause}
            ) TO '{out_posix}' (FORMAT PARQUET, COMPRESSION ZSTD);
            """
        )
        con.close()
        return out_path if out_path.is_file() and out_path.stat().st_size > 100 else None
    except Exception:
        if con is not None:
            try:
                con.close()
            except Exception:
                pass
        if out_path.is_file():
            try:
                out_path.unlink()
            except Exception:
                pass
        return None


def _safe_parquet_path(p: str | Path) -> str:
    """Resolve a Parquet path and reject SQL-metacharacter injection filenames."""
    rp = Path(p).resolve()
    name = rp.name
    if "\x00" in name or ";" in name or "--" in name or "/*" in name or "*/" in name:
        raise ValueError(f"Unsafe parquet filename rejected: {name!r}")
    return rp.as_posix()


def load_merged_tall_buildings(
    bbox: tuple[float, float, float, float],
    overture_parquet: str | Path,
    gba_parquet: str | Path | None = None,
    min_height_m: float = 45.0,
    min_floors: int = 15,
    dedup_m: float = 25.0,
) -> list[dict[str, Any]]:
    """Merge tall buildings from Overture (named/tagged) + GlobalBuildingAtlas LoD1 (ML heights).

    Deduplicates buildings within `dedup_m` in local UTM, preferring records with higher height
    or non-empty names.
    """
    min_lon, min_lat, max_lon, max_lat = [float(v) for v in bbox]
    utm_epsg = local_utm_epsg((min_lon + max_lon) * 0.5, (min_lat + max_lat) * 0.5)
    tf = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)

    raw: list[dict[str, Any]] = []
    con = duckdb.connect()
    try:
        con.execute("LOAD spatial;")
        if Path(overture_parquet).is_file():
            ov_p = _safe_parquet_path(overture_parquet)
            ov_cols = {r[0] for r in (con.execute("SELECT * FROM read_parquet(?) LIMIT 0", [ov_p]).description or [])}
            nm_expr = "COALESCE(names.primary, SUBSTR(id, 1, 8))" if "names" in ov_cols else "SUBSTR(CAST(id AS VARCHAR), 1, 8)"
            if "height" in ov_cols and "num_floors" in ov_cols:
                h_expr = "COALESCE(height, num_floors * 3.2, 0.0)"
                where_h = f"(height >= {float(min_height_m)} OR num_floors >= {int(min_floors)})"
            elif "height" in ov_cols:
                h_expr = "COALESCE(height, 0.0)"
                where_h = f"height >= {float(min_height_m)}"
            else:
                h_expr = "0.0"
                where_h = "FALSE"
            rows = con.execute(
                f"""
                SELECT {nm_expr} AS name,
                       (bbox.xmin + bbox.xmax) * 0.5 AS lon,
                       (bbox.ymin + bbox.ymax) * 0.5 AS lat,
                       {h_expr} AS h_m
                FROM read_parquet(?)
                WHERE bbox.xmax >= ? AND bbox.xmin <= ?
                  AND bbox.ymax >= ? AND bbox.ymin <= ?
                  AND {where_h}
                """,
                [ov_p, min_lon, max_lon, min_lat, max_lat],
            ).fetchall()
            for r in rows:
                ex, ey = tf.transform(float(r[1]), float(r[2]))
                raw.append({"name": str(r[0]), "lon": float(r[1]), "lat": float(r[2]), "height_m": float(r[3]), "src": "overture", "e": float(ex), "n": float(ey)})

        if gba_parquet is not None and Path(gba_parquet).is_file():
            gb_p = _safe_parquet_path(gba_parquet)
            rows_g = con.execute(
                """
                SELECT SUBSTR(CAST(id AS VARCHAR), 1, 10) AS name,
                       (bbox.xmin + bbox.xmax) * 0.5 AS lon,
                       (bbox.ymin + bbox.ymax) * 0.5 AS lat,
                       CAST(height AS DOUBLE) AS h_m
                FROM read_parquet(?)
                WHERE bbox.xmax >= ? AND bbox.xmin <= ?
                  AND bbox.ymax >= ? AND bbox.ymin <= ?
                  AND height >= ?
                """,
                [gb_p, min_lon, max_lon, min_lat, max_lat, float(min_height_m)],
            ).fetchall()
            for r in rows_g:
                ex, ey = tf.transform(float(r[1]), float(r[2]))
                raw.append({"name": f"gba:{r[0]}", "lon": float(r[1]), "lat": float(r[2]), "height_m": float(r[3]), "src": "gba_lod1", "e": float(ex), "n": float(ey)})
    finally:
        con.close()

    # Sort descending by height (tie-break: prefer named overture over gba id)
    raw.sort(key=lambda d: (d["height_m"], 0 if d["src"] == "gba_lod1" else 1), reverse=True)
    merged: list[dict[str, Any]] = []
    for item in raw:
        dup = False
        for m in merged:
            if math.hypot(item["e"] - m["e"], item["n"] - m["n"]) <= float(dedup_m):
                # Transfer human-readable Overture name if GBA won height
                if m["src"] == "gba_lod1" and item["src"] == "overture" and not item["name"].startswith("gba:"):
                    m["name"] = item["name"]
                    m["src"] = "merged"
                dup = True
                break
        if not dup:
            merged.append(item)
    for m in merged:
        m.pop("e", None)
        m.pop("n", None)
    return merged


def load_building_heights_xyh(
    bbox: tuple[float, float, float, float],
    overture_parquet: str | Path,
    gba_parquet: str | Path | None = None,
    min_height_m: float = 0.0,
) -> dict[str, np.ndarray]:
    """Load vectorized (lons, lats, heights_m) for local tall-neighbor & height queries."""
    min_lon, min_lat, max_lon, max_lat = [float(v) for v in bbox]
    lons: list[float] = []
    lats: list[float] = []
    heights: list[float] = []
    con = duckdb.connect()
    try:
        con.execute("LOAD spatial;")
        src_p = Path(gba_parquet) if (gba_parquet is not None and Path(gba_parquet).is_file()) else Path(overture_parquet)
        if src_p.is_file():
            sp = _safe_parquet_path(src_p)
            cols = {r[0] for r in (con.execute("SELECT * FROM read_parquet(?) LIMIT 0", [sp]).description or [])}
            if "height" in cols and "num_floors" in cols:
                h_expr = "COALESCE(height, num_floors * 3.2, 0.0)"
            elif "height" in cols:
                h_expr = "COALESCE(height, 0.0)"
            else:
                h_expr = "0.0"
            h_where = f"AND ({h_expr}) >= {float(min_height_m)}" if min_height_m > 0 else ""
            rows = con.execute(
                f"""
                SELECT (bbox.xmin + bbox.xmax) * 0.5 AS lon,
                       (bbox.ymin + bbox.ymax) * 0.5 AS lat,
                       {h_expr} AS h_m
                FROM read_parquet(?)
                WHERE bbox.xmax >= ? AND bbox.xmin <= ?
                  AND bbox.ymax >= ? AND bbox.ymin <= ?
                  {h_where}
                """,
                [sp, min_lon, max_lon, min_lat, max_lat],
            ).fetchall()
            for r in rows:
                lons.append(float(r[0]))
                lats.append(float(r[1]))
                heights.append(float(r[2]))
    finally:
        con.close()
    return {
        "lons": np.asarray(lons, dtype=np.float64),
        "lats": np.asarray(lats, dtype=np.float64),
        "heights_m": np.asarray(heights, dtype=np.float64),
    }


def evaluate_horizon_at_point(
    lat: float,
    lon: float,
    z_obs: float,
    ridge_pts_640: np.ndarray | list[list[float]],
    dem_sampler: Any,
    hfov_grid: tuple[float, ...] = (58.0, 62.0, 66.0, 70.0, 74.0),
    az_range_deg: tuple[float, float] = (315.0, 45.0),
    az_step_deg: float = 2.0,
    max_roll_deg: float = 2.5,
    dists_m: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate partial DEM horizon fit across (az, hfov) with centered OLS pitch+roll at (lat, lon)."""
    pts = np.asarray(ridge_pts_640, dtype=np.float32)
    rx, ry = pts[:, 0], pts[:, 1]
    xs = _partial_horizon_sample_xs(rx, n_samples=33, width=640.0)
    ty = np.interp(xs, rx, ry)
    u_norm = (xs - 320.0) / 320.0

    if dists_m is None:
        dists = np.geomspace(1500.0, 48000.0, 80).astype(np.float32)
    else:
        dists = np.asarray(dists_m, dtype=np.float32)
    curv = (1.0 - 0.143) * (dists**2) / (2.0 * 6371000.0)
    max_c1 = math.tan(math.radians(float(max_roll_deg))) * 320.0
    m_lat = 110950.0
    m_lon = 111320.0 * math.cos(math.radians(float(lat)))

    # Build azimuth array inside az_range_deg (supports wrap-around like 315..45)
    lo, hi = float(az_range_deg[0]) % 360.0, float(az_range_deg[1]) % 360.0
    step = max(0.5, float(az_step_deg))
    if lo <= hi:
        az_vals = np.arange(lo, hi + 1e-6, step, dtype=np.float32) % 360.0
    else:
        az_vals = np.concatenate([
            np.arange(lo, 360.0, step, dtype=np.float32),
            np.arange(0.0, hi + 1e-6, step, dtype=np.float32),
        ]) % 360.0

    if len(az_vals) == 0:
        return {"rms": 99.0, "az": lo, "hfov": float(hfov_grid[0]), "roll": 0.0, "pitch_offset_px": 0.0}

    # Pre-sample DEM rays across [min_az - half_max_hfov .. max_az + half_max_hfov]
    # Simpler & exact: evaluate unique column azimuths on a 1-deg ring inside the needed arc
    az_grid_1 = np.arange(0.0, 360.0, 1.0, dtype=np.float32)
    half_max = 0.5 * float(max(hfov_grid)) + 2.0
    need_mask = np.zeros(360, dtype=bool)
    for a in az_vals:
        diff = np.abs((az_grid_1 - a + 180.0) % 360.0 - 180.0)
        need_mask |= diff <= half_max
    need_idx = np.where(need_mask)[0]
    ang_max = np.full(360, -1e3, dtype=np.float32)
    if np.any(need_mask):
        col_rad = np.deg2rad(az_grid_1[need_idx])
        el = dem_sampler(
            float(lat) + np.cos(col_rad)[:, None] * dists[None, :] / m_lat,
            float(lon) + np.sin(col_rad)[:, None] * dists[None, :] / m_lon,
        ) - curv[None, :]
        ang_max[need_idx] = np.max((el - float(z_obs)) / dists[None, :], axis=1)

    best = {"rms": 99.0, "az": float(az_vals[0]), "hfov": float(hfov_grid[0]), "roll": 0.0, "pitch_offset_px": 0.0}
    for hfov in hfov_grid:
        hf = float(hfov)
        f_px = 320.0 / math.tan(math.radians(hf * 0.5))
        rel_az = np.rad2deg(np.arctan(u_norm * (320.0 / f_px)))
        idx_mat = np.round(az_vals[:, None] + rel_az[None, :]).astype(np.int32) % 360
        y_dem = 320.0 - f_px * ang_max[idx_mat]
        res_y = ty[None, :] - y_dem
        c0, c1 = _fit_horizon_tilt_offset(res_y, u_norm, max_c1)
        rms = np.sqrt(np.mean((y_dem + c0[:, None] + c1[:, None] * u_norm[None, :] - ty[None, :]) ** 2, axis=1))
        bi = int(np.argmin(rms))
        if float(rms[bi]) < best["rms"]:
            best = {
                "rms": round(float(rms[bi]), 3),
                "az": round(float(az_vals[bi]), 2),
                "hfov": round(hf, 2),
                "roll": round(math.degrees(math.atan(float(c1[bi]) / 320.0)), 2),
                "pitch_offset_px": round(float(c0[bi]), 2),
            }
    return best


def evaluate_local_tall_neighbor(
    lat: float,
    lon: float,
    cam_az_deg: float,
    rel_bearing_range_deg: tuple[float, float],
    dist_range_m: tuple[float, float],
    min_height_m: float,
    bldg_lons: np.ndarray,
    bldg_lats: np.ndarray,
    bldg_heights: np.ndarray,
) -> dict[str, Any]:
    """Check whether a local tall neighbor building exists at the observed relative bearing & distance."""
    if len(bldg_lons) == 0:
        return {"found": False, "count": 0, "max_height_m": 0.0, "best_dist_m": None, "best_rel_az_deg": None}
    m_lat = 110950.0
    m_lon = 111320.0 * math.cos(math.radians(float(lat)))
    dx = (bldg_lons - float(lon)) * m_lon
    dy = (bldg_lats - float(lat)) * m_lat
    dist = np.hypot(dx, dy)
    d_lo, d_hi = float(dist_range_m[0]), float(dist_range_m[1])
    brg = (np.rad2deg(np.arctan2(dx, dy)) + 360.0) % 360.0
    rel = ((brg - float(cam_az_deg) + 180.0) % 360.0) - 180.0
    r_lo, r_hi = float(rel_bearing_range_deg[0]), float(rel_bearing_range_deg[1])
    mask = (dist >= d_lo) & (dist <= d_hi) & (rel >= r_lo) & (rel <= r_hi) & (bldg_heights >= float(min_height_m))
    cnt = int(np.sum(mask))
    if cnt == 0:
        return {"found": False, "count": 0, "max_height_m": 0.0, "best_dist_m": None, "best_rel_az_deg": None}
    idxs = np.where(mask)[0]
    best_i = int(idxs[np.argmax(bldg_heights[idxs])])
    return {
        "found": True,
        "count": cnt,
        "max_height_m": round(float(bldg_heights[best_i]), 2),
        "best_dist_m": round(float(dist[best_i]), 1),
        "best_rel_az_deg": round(float(rel[best_i]), 2),
    }


def enrich_foreground_lod1_heights(
    candidates: list[dict[str, Any]],
    buildings_parquet: str | Path,
    fg_r_min_m: float = 30.0,
    fg_r_max_m: float = 300.0,
) -> list[dict[str, Any]]:
    """Enrich candidates with 0-300m local density and 30-300m foreground LoD1 building heights."""
    if not candidates or not Path(buildings_parquet).is_file():
        return candidates

    lats = [float(c["lat"]) for c in candidates]
    lons = [float(c["lon"]) for c in candidates]
    minx, maxx = min(lons) - 0.006, max(lons) + 0.006
    miny, maxy = min(lats) - 0.006, max(lats) + 0.006

    utm_epsg = local_utm_epsg((minx + maxx) / 2.0, (miny + maxy) / 2.0)
    tf = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)

    con = duckdb.connect()
    con.execute("LOAD spatial;")
    bldg_p = _safe_parquet_path(buildings_parquet)
    cols = {r[0] for r in (con.execute("SELECT * FROM read_parquet(?) LIMIT 0", [bldg_p]).description or [])}

    if "height" in cols and "num_floors" in cols:
        h_expr = "COALESCE(height, num_floors * 3.2, 12.0)"
    elif "height" in cols:
        h_expr = "COALESCE(height, 12.0)"
    else:
        h_expr = "12.0"

    rows = con.execute(
        f"""
        SELECT
            (bbox.xmin + bbox.xmax) * 0.5 AS bx,
            (bbox.ymin + bbox.ymax) * 0.5 AS by,
            {h_expr} AS h_m
        FROM read_parquet(?)
        WHERE bbox.xmax >= ? AND bbox.xmin <= ?
          AND bbox.ymax >= ? AND bbox.ymin <= ?
        """,
        [bldg_p, minx, maxx, miny, maxy],
    ).fetchall()
    con.close()

    if not rows:
        for c in candidates:
            c["local_buildings_300m"] = 0
            c["fg_buildings_300m"] = 0
            c["fg_mean_height_m"] = 0.0
            c["fg_max_height_m"] = 0.0
        return candidates

    bx = np.array([r[0] for r in rows], dtype=np.float64)
    by = np.array([r[1] for r in rows], dtype=np.float64)
    bh = np.array([r[2] for r in rows], dtype=np.float64)
    b_ux, b_uy = tf.transform(bx, by)
    b_ux = np.asarray(b_ux, dtype=np.float64)
    b_uy = np.asarray(b_uy, dtype=np.float64)

    for c in candidates:
        cx, cy = tf.transform(float(c["lon"]), float(c["lat"]))
        dx = b_ux - cx
        dy = b_uy - cy
        dist = np.hypot(dx, dy)
        local_mask = dist <= fg_r_max_m
        c["local_buildings_300m"] = int(np.sum(local_mask))

        az = float(c.get("az", 0.0))
        half_fov = float(c.get("hfov", 50.0)) * 0.5
        b_az = np.rad2deg(np.arctan2(dx, dy)) % 360.0
        ang_diff = np.abs((b_az - az + 180.0) % 360.0 - 180.0)
        fg_mask = (dist >= fg_r_min_m) & (dist <= fg_r_max_m) & (ang_diff <= half_fov)
        c["fg_buildings_300m"] = int(np.sum(fg_mask))
        if np.any(fg_mask):
            c["fg_mean_height_m"] = round(float(np.mean(bh[fg_mask])), 2)
            c["fg_max_height_m"] = round(float(np.max(bh[fg_mask])), 2)
        else:
            c["fg_mean_height_m"] = 0.0
            c["fg_max_height_m"] = 0.0

    return candidates


def filter_excluded_viewpoints(
    candidates: list[dict[str, Any]],
    exclusions_gdf: gpd.GeoDataFrame | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Remove any candidate viewpoint falling inside military, protected, or restricted polygons."""
    if not candidates or exclusions_gdf is None or exclusions_gdf.empty:
        return list(candidates), []

    ex = exclusions_gdf.copy()
    if ex.crs is None:
        ex = ex.set_crs("EPSG:4326")
    elif str(ex.crs) != "EPSG:4326":
        ex = ex.to_crs("EPSG:4326")
    ex = ex[ex.geometry.notna() & ex.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    if ex.empty:
        return list(candidates), []

    sindex = ex.sindex
    kept: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    for c in candidates:
        pt = Point(float(c["lon"]), float(c["lat"]))
        hits = list(sindex.intersection(pt.bounds))
        excl_name = None
        for hi in hits:
            if ex.geometry.iloc[hi].contains(pt):
                excl_name = str(ex.iloc[hi].get("name", "") or ex.iloc[hi].get("category", "excluded"))
                break
        if excl_name is not None:
            cc = dict(c)
            cc["excluded_by"] = excl_name
            removed.append(cc)
        else:
            kept.append(c)
    return kept, removed


def _az_in_range(az_deg: np.ndarray | float, az_range_deg: tuple[float, float] | None) -> np.ndarray | bool:
    """Return boolean mask checking if azimuth(s) fall within [start, end] (supports wrap-around)."""
    if az_range_deg is None:
        return True if np.isscalar(az_deg) else np.ones(np.shape(az_deg), dtype=bool)
    lo, hi = float(az_range_deg[0]) % 360.0, float(az_range_deg[1]) % 360.0
    a = np.asarray(az_deg, dtype=np.float64) % 360.0
    if lo <= hi:
        mask = (a >= lo) & (a <= hi)
    else:
        mask = (a >= lo) | (a <= hi)
    return bool(mask) if np.isscalar(az_deg) else mask


def _partial_horizon_sample_xs(rx: np.ndarray, n_samples: int = 33, width: float = 640.0) -> np.ndarray:
    """Sample horizon x-coordinates strictly within observed ridge span (no edge clamping)."""
    x_min = max(0.0, float(np.min(rx)))
    x_max = min(width - 1.0, float(np.max(rx)))
    if x_max <= x_min + 1.0:
        return np.linspace(0.0, width - 1.0, n_samples, dtype=np.float32)
    return np.linspace(x_min, x_max, n_samples, dtype=np.float32)


def _fit_horizon_tilt_offset(
    res_y: np.ndarray,
    u_norm: np.ndarray,
    max_c1: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Centered OLS fit for (intercept c0, roll slope c1) safe for partial horizons (mean(u_norm) != 0)."""
    u_c = u_norm - float(np.mean(u_norm))
    u_c_ss = max(float(np.sum(u_c**2)), 1e-6)
    res_c = res_y - np.mean(res_y, axis=1, keepdims=True)
    c1 = np.clip(np.sum(res_c * u_c[None, :], axis=1) / u_c_ss, -max_c1, max_c1)
    c0 = np.mean(res_y - c1[:, None] * u_norm[None, :], axis=1)
    return c0, c1


def run_urban_basin_dem_v2(
    dem_tif: str | Path,
    ridge_path: str | Path,
    buildings_parquet: str | Path,
    exclusions_gdf: gpd.GeoDataFrame | None = None,
    bbox: tuple[float, float, float, float] = (51.12, 35.58, 51.62, 35.85),
    basin_bbox: tuple[float, float, float, float] = (51.08, 35.54, 51.66, 35.86),
    elev_range_m: tuple[float, float] = (1500.0, 1980.0),
    min_basin_buildings: int = 1000,
    min_local_buildings_300m: int = 8,
    min_fg_buildings_300m: int = 3,
    basin_r_min_m: float = 1000.0,
    basin_r_max_m: float = 15000.0,
    az_range_deg: tuple[float, float] | None = None,
    max_coarse_rms: float = 4.5,
    min_y_std: float = 1.5,
    out_json: str | Path | None = None,
) -> dict[str, Any]:
    """Run Mode B Urban Basin DEM v2 with 0-300m density gate, LoD1 heights, and exclusions."""
    t_start = time.time()
    ridge_pts = json.loads(Path(ridge_path).read_text(encoding="utf-8"))["points"]
    rx = np.array([p[0] for p in ridge_pts], dtype=np.float32)
    ry = np.array([p[1] for p in ridge_pts], dtype=np.float32)
    xs = _partial_horizon_sample_xs(rx, n_samples=33, width=640.0)
    target_y = np.interp(xs, rx, ry)
    u_norm = (xs - 320.0) / 320.0

    with rasterio.open(dem_tif) as src:
        dem = src.read(1).astype(np.float32)
        b = src.bounds
        dem_h, dem_w = dem.shape

    lon_left, lat_bot, lon_right, lat_top = b.left, b.bottom, b.right, b.top
    res_lon = (lon_right - lon_left) / dem_w
    res_lat = (lat_top - lat_bot) / dem_h

    def sample_dem_masked(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        in_b = (lons >= lon_left) & (lons <= lon_right) & (lats >= lat_bot) & (lats <= lat_top)
        cols = np.clip(((lons - lon_left) / res_lon).astype(np.int32), 0, dem_w - 1)
        rows = np.clip(((lat_top - lats) / res_lat).astype(np.int32), 0, dem_h - 1)
        return np.where(in_b, dem[rows, cols], -9999.0)

    w, s, e, n = bbox
    bw, bs, be, bn = basin_bbox
    utm_epsg = local_utm_epsg((w + e) / 2.0, (s + n) / 2.0)
    bldg_p = _safe_parquet_path(buildings_parquet)

    con = duckdb.connect()
    con.execute("LOAD spatial;")

    q_cells = f"""
    WITH bldgs AS (
        SELECT
            ST_Transform(geometry, 'OGC:CRS84', 'EPSG:{utm_epsg}', true) AS g_utm,
            ST_Centroid(geometry) AS c_wgs
        FROM read_parquet(?)
        WHERE bbox.xmin BETWEEN ? AND ?
          AND bbox.ymin BETWEEN ? AND ?
    ),
    filtered AS (
        SELECT
            ST_X(ST_Centroid(g_utm)) AS ux,
            ST_Y(ST_Centroid(g_utm)) AS uy,
            ST_X(c_wgs) AS lon,
            ST_Y(c_wgs) AS lat
        FROM bldgs
        WHERE ST_Area(g_utm) BETWEEN 100.0 AND 2500.0
    ),
    cells AS (
        SELECT
            CAST(FLOOR(ux / 200.0) AS BIGINT) AS cx,
            CAST(FLOOR(uy / 200.0) AS BIGINT) AS cy,
            COUNT(*) AS n_bldgs,
            ARG_MIN(lon, ABS(ux - (FLOOR(ux/200.0)*200.0 + 100.0)) + ABS(uy - (FLOOR(uy/200.0)*200.0 + 100.0))) AS anchor_lon,
            ARG_MIN(lat, ABS(ux - (FLOOR(ux/200.0)*200.0 + 100.0)) + ABS(uy - (FLOOR(uy/200.0)*200.0 + 100.0))) AS anchor_lat,
            ARG_MIN(ux, ABS(ux - (FLOOR(ux/200.0)*200.0 + 100.0)) + ABS(uy - (FLOOR(uy/200.0)*200.0 + 100.0))) AS anchor_ux,
            ARG_MIN(uy, ABS(ux - (FLOOR(ux/200.0)*200.0 + 100.0)) + ABS(uy - (FLOOR(uy/200.0)*200.0 + 100.0))) AS anchor_uy
        FROM filtered
        GROUP BY 1, 2
        HAVING COUNT(*) >= 5
    )
    SELECT cx, cy, n_bldgs, anchor_lat, anchor_lon, anchor_ux, anchor_uy FROM cells
    """
    arr = np.array(con.execute(q_cells, [bldg_p, float(w), float(e), float(s), float(n)]).fetchall(), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        con.close()
        empty_summary = {
            "elapsed_s": round(time.time() - t_start, 2),
            "raw_foothill_cells": 0,
            "excluded_viewpoints": 0,
            "refined_before_300m_gate": 0,
            "surviving_after_300m_gate": 0,
            "hits": [],
        }
        if out_json is not None:
            out_p = Path(out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(empty_summary, indent=2), encoding="utf-8")
        return empty_summary
    c_lat, c_lon, c_ux, c_uy, c_nb = arr[:, 3], arr[:, 4], arr[:, 5], arr[:, 6], arr[:, 2].astype(np.int32)
    c_z = sample_dem_masked(c_lat, c_lon)
    idx_hi = np.where((c_z >= elev_range_m[0]) & (c_z <= elev_range_m[1]))[0]

    # Pre-filter viewpoint cells against OSM/Wikimapia exclusions BEFORE skyline sweep
    raw_vps = [
        {"idx": int(i), "lat": float(c_lat[i]), "lon": float(c_lon[i]), "ux": float(c_ux[i]), "uy": float(c_uy[i]), "z": float(c_z[i]), "nb": int(c_nb[i])}
        for i in idx_hi
    ]
    kept_vps, excl_vps = filter_excluded_viewpoints(raw_vps, exclusions_gdf)
    if not kept_vps:
        con.close()
        empty_summary = {
            "elapsed_s": round(time.time() - t_start, 2),
            "raw_foothill_cells": len(raw_vps),
            "excluded_viewpoints": len(excl_vps),
            "refined_before_300m_gate": 0,
            "surviving_after_300m_gate": 0,
            "hits": [],
        }
        if out_json is not None:
            out_p = Path(out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(empty_summary, indent=2), encoding="utf-8")
        return empty_summary
    vp_lat = np.array([v["lat"] for v in kept_vps], dtype=np.float64)
    vp_lon = np.array([v["lon"] for v in kept_vps], dtype=np.float64)
    vp_ux = np.array([v["ux"] for v in kept_vps], dtype=np.float64)
    vp_uy = np.array([v["uy"] for v in kept_vps], dtype=np.float64)
    vp_z = np.array([v["z"] for v in kept_vps], dtype=np.float64)
    vp_nb = np.array([v["nb"] for v in kept_vps], dtype=np.int32)

    q_grid = f"""
    WITH bldgs AS (
        SELECT ST_Transform(geometry, 'OGC:CRS84', 'EPSG:{utm_epsg}', true) AS g_utm
        FROM read_parquet(?)
        WHERE bbox.xmin BETWEEN ? AND ?
          AND bbox.ymin BETWEEN ? AND ?
    ),
    res AS (
        SELECT ST_X(ST_Centroid(g_utm)) AS ux, ST_Y(ST_Centroid(g_utm)) AS uy
        FROM bldgs
        WHERE ST_Area(g_utm) BETWEEN 60.0 AND 3000.0
    )
    SELECT
        FLOOR(ux / 200.0) * 200.0 + 100.0 AS b_ux,
        FLOOR(uy / 200.0) * 200.0 + 100.0 AS b_uy,
        COUNT(*)::INT AS b_cnt
    FROM res
    GROUP BY 1, 2
    """
    bgrid = np.array(con.execute(q_grid, [bldg_p, float(bw), float(be), float(bs), float(bn)]).fetchall(), dtype=np.float64)
    con.close()
    if bgrid.ndim != 2 or bgrid.shape[0] == 0:
        empty_summary = {
            "elapsed_s": round(time.time() - t_start, 2),
            "raw_foothill_cells": len(raw_vps),
            "excluded_viewpoints": len(excl_vps),
            "refined_before_300m_gate": 0,
            "surviving_after_300m_gate": 0,
            "hits": [],
        }
        if out_json is not None:
            out_p = Path(out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(empty_summary, indent=2), encoding="utf-8")
        return empty_summary
    b_ux = bgrid[:, 0].astype(np.float32)
    b_uy = bgrid[:, 1].astype(np.float32)
    b_cnt = bgrid[:, 2].astype(np.int32)

    n_vp = len(vp_lat)
    ang_hist = np.zeros((n_vp, 360), dtype=np.int32)
    r2_min = basin_r_min_m**2
    r2_max = basin_r_max_m**2
    for s0 in range(0, n_vp, 80):
        s1 = min(n_vp, s0 + 80)
        dx = b_ux[None, :] - vp_ux[s0:s1, None].astype(np.float32)
        dy = b_uy[None, :] - vp_uy[s0:s1, None].astype(np.float32)
        d2 = dx * dx + dy * dy
        mask = (d2 >= r2_min) & (d2 <= r2_max)
        az_b = (np.rad2deg(np.arctan2(dx, dy)).astype(np.int32)) % 360
        for bi in range(s1 - s0):
            m = mask[bi]
            if np.any(m):
                ang_hist[s0 + bi] = np.bincount(az_b[bi, m], weights=b_cnt[m], minlength=360)
    hist_csum = np.concatenate([np.zeros((n_vp, 1), dtype=np.int32), np.cumsum(np.concatenate([ang_hist, ang_hist], axis=1), axis=1)], axis=1)

    az_deg = np.arange(0, 360, 1, dtype=np.float32)
    az_rad = np.deg2rad(az_deg)
    dists = np.geomspace(1200.0, 120000.0, 170).astype(np.float32)
    curv_drop = (1.0 - 0.143) * (dists**2) / (2.0 * 6371000.0)
    m_per_deg_lat = 110950.0
    m_per_deg_lon = 111320.0 * math.cos(math.radians((s + n) / 2.0))
    dlat_ray = (np.cos(az_rad)[:, None] * dists[None, :] / m_per_deg_lat).astype(np.float32)
    dlon_ray = (np.sin(az_rad)[:, None] * dists[None, :] / m_per_deg_lon).astype(np.float32)

    hfov_grid = [28.0, 34.0, 40.0, 46.0, 52.0, 58.0, 64.0, 70.0, 76.0]
    dz_grid = [-25.0, 0.0, 25.0]
    max_c1 = math.tan(math.radians(2.0)) * 320.0

    coarse_hits: list[dict[str, Any]] = []
    az_range_mask = np.asarray(_az_in_range(az_deg, az_range_deg), dtype=bool)
    for s0 in range(0, n_vp, 50):
        s1 = min(n_vp, s0 + 50)
        elev_b = sample_dem_masked(vp_lat[s0:s1, None, None] + dlat_ray[None, :, :], vp_lon[s0:s1, None, None] + dlon_ray[None, :, :]) - curv_drop[None, None, :]
        for bi in range(s1 - s0):
            gi = s0 + bi
            z0_base = float(vp_z[gi])
            el_mat = elev_b[bi]
            cs = hist_csum[gi]
            for hfov in hfov_grid:
                half_b = int(round(hfov / 2.0))
                lo_idx = (np.arange(360) - half_b) % 360
                basin_cnts = cs[lo_idx + 2 * half_b + 1] - cs[lo_idx]
                valid_az_mask = (basin_cnts >= min_basin_buildings) & az_range_mask
                if not np.any(valid_az_mask):
                    continue
                f_px = 320.0 / math.tan(math.radians(hfov / 2.0))
                rel_az = np.rad2deg(np.arctan(u_norm * (320.0 / f_px)))
                idx_mat = (np.round(az_deg[:, None] + rel_az[None, :]).astype(np.int32)) % 360
                for dz in dz_grid:
                    ang_max = np.max((el_mat - (z0_base + dz)) / dists[None, :], axis=1)
                    y_dem = 320.0 - f_px * ang_max[idx_mat]
                    res_y = target_y[None, :] - y_dem
                    c0, c1 = _fit_horizon_tilt_offset(res_y, u_norm, max_c1)
                    rms = np.sqrt(np.mean((y_dem + c0[:, None] + c1[:, None] * u_norm[None, :] - target_y[None, :]) ** 2, axis=1))
                    y_std = np.std(y_dem, axis=1)
                    for az_i in np.where(valid_az_mask & (rms <= max_coarse_rms) & (y_std >= min_y_std))[0]:
                        coarse_hits.append(
                            {
                                "gi": gi,
                                "lat": float(vp_lat[gi]),
                                "lon": float(vp_lon[gi]),
                                "ux": float(vp_ux[gi]),
                                "uy": float(vp_uy[gi]),
                                "z": z0_base,
                                "nb": int(vp_nb[gi]),
                                "az": float(az_i),
                                "hfov": hfov,
                                "dz": dz,
                                "roll": math.degrees(math.atan(float(c1[az_i]) / 320.0)),
                                "rms": float(rms[az_i]),
                                "basin_buildings": int(basin_cnts[az_i]),
                            }
                        )

    coarse_hits.sort(key=lambda x: x["rms"])
    dedup: list[dict[str, Any]] = []
    for h in coarse_hits:
        if any(math.hypot(h["ux"] - d["ux"], h["uy"] - d["uy"]) <= 350.0 and abs((h["az"] - d["az"] + 180) % 360 - 180) < 15.0 for d in dedup):
            continue
        dedup.append(h)
        if len(dedup) >= 60:
            break

    def eval_skyline(lat: float, lon: float, z0: float, az: float, hfov: float, roll_deg: float, dz: float) -> float:
        f_px = 320.0 / math.tan(math.radians(hfov / 2.0))
        col_az = np.deg2rad(az + np.rad2deg(np.arctan(u_norm * (320.0 / f_px))))
        la_r = lat + np.cos(col_az)[:, None] * dists[None, :] / m_per_deg_lat
        lo_r = lon + np.sin(col_az)[:, None] * dists[None, :] / m_per_deg_lon
        el_r = sample_dem_masked(la_r, lo_r) - curv_drop[None, :]
        y_dem = 320.0 - f_px * np.max((el_r - (z0 + dz)) / dists[None, :], axis=1)
        c1 = math.tan(math.radians(roll_deg)) * 320.0
        c0 = float(np.mean(target_y - (y_dem + c1 * u_norm)))
        return float(np.sqrt(np.mean((y_dem + c0 + c1 * u_norm - target_y) ** 2)))

    refined: list[dict[str, Any]] = []
    for h in dedup:
        def obj(p: np.ndarray) -> float:
            az_p, hf_p, rl_p, dz_p = p
            if not (28.0 <= hf_p <= 78.0 and -2.0 <= rl_p <= 2.0 and -40.0 <= dz_p <= 40.0):
                return 999.0
            if not _az_in_range(float(az_p % 360.0), az_range_deg):
                return 999.0
            return eval_skyline(h["lat"], h["lon"], h["z"], az_p % 360.0, hf_p, rl_p, dz_p)

        res = minimize(obj, [h["az"], h["hfov"], h["roll"], h["dz"]], method="Powell", options={"maxiter": 100, "ftol": 0.03})
        az_f = float(res.x[0] % 360.0)
        hf_f = float(np.clip(res.x[1], 28.0, 78.0))
        rl_f = float(np.clip(res.x[2], -2.0, 2.0))
        dz_f = float(np.clip(res.x[3], -40.0, 40.0))
        rms_f = eval_skyline(h["lat"], h["lon"], h["z"], az_f, hf_f, rl_f, dz_f)

        half_b = int(round(hf_f / 2.0))
        lo_i = (int(round(az_f)) - half_b) % 360
        basin_approx = int(hist_csum[h["gi"], lo_i + 2 * half_b + 1] - hist_csum[h["gi"], lo_i])
        if basin_approx < min_basin_buildings:
            continue

        refined.append(
            {
                "lat": round(h["lat"], 6),
                "lon": round(h["lon"], 6),
                "ux": round(h["ux"], 2),
                "uy": round(h["uy"], 2),
                "z": round(h["z"], 1),
                "az": round(az_f, 2),
                "hfov": round(hf_f, 2),
                "roll": round(rl_f, 2),
                "dz": round(dz_f, 1),
                "rms": round(rms_f, 3),
                "basin_buildings": basin_approx,
                "gba_tile_key": _gba_tile_key(h["lat"], h["lon"]),
            }
        )

    # Enforce 0-300m local urban-density gate + foreground LoD1 heights
    enrich_foreground_lod1_heights(refined, buildings_parquet, fg_r_min_m=30.0, fg_r_max_m=300.0)
    surviving = [
        r
        for r in refined
        if r.get("local_buildings_300m", 0) >= min_local_buildings_300m
        and r.get("fg_buildings_300m", 0) >= min_fg_buildings_300m
    ]
    surviving.sort(key=lambda x: x["rms"])

    summary = {
        "elapsed_s": round(time.time() - t_start, 2),
        "raw_foothill_cells": len(raw_vps),
        "excluded_viewpoints": len(excl_vps),
        "refined_before_300m_gate": len(refined),
        "surviving_after_300m_gate": len(surviving),
        "hits": surviving,
    }
    if out_json is not None:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def score_park_skyline_sightline(
    lat: float,
    lon: float,
    az_deg: float,
    parks_latlon: list[tuple[float, float]] | np.ndarray,
    towers_latlon: list[tuple[float, float]] | np.ndarray,
    park_dist_range_m: tuple[float, float] = (150.0, 2200.0),
    tower_dist_range_m: tuple[float, float] = (900.0, 4800.0),
    half_angle_deg: float = 28.0,
) -> dict[str, Any]:
    """Score cross-photo sightline consistency: green-belt park midground + distant tower cluster.

    100% global helper used when a secondary/tertiary view looks over a wooded park/valley
    toward a distant high-rise skyline cluster.
    """
    m_lat = 110950.0
    m_lon = 111320.0 * math.cos(math.radians(float(lat)))
    half = float(half_angle_deg)

    def _count_in_cone(pts: list[tuple[float, float]] | np.ndarray, d_lo: float, d_hi: float) -> int:
        if pts is None or len(pts) == 0:
            return 0
        arr = np.asarray(pts, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 2:
            return 0
        dx = (arr[:, 1] - float(lon)) * m_lon
        dy = (arr[:, 0] - float(lat)) * m_lat
        dist = np.hypot(dx, dy)
        brg = (np.rad2deg(np.arctan2(dx, dy)) + 360.0) % 360.0
        ang = np.abs((brg - float(az_deg) + 180.0) % 360.0 - 180.0)
        return int(np.sum((dist >= float(d_lo)) & (dist <= float(d_hi)) & (ang <= half)))

    n_parks = _count_in_cone(parks_latlon, park_dist_range_m[0], park_dist_range_m[1])
    n_towers = _count_in_cone(towers_latlon, tower_dist_range_m[0], tower_dist_range_m[1])

    park_term = 1.0 if n_parks >= 1 else 0.0
    tower_term = min(1.0, float(n_towers) / 10.0)
    score = round(float(0.55 * park_term + 0.45 * tower_term) if (n_parks >= 1 or n_towers >= 2) else 0.0, 4)
    return {
        "n_parks_in_cone": n_parks,
        "n_towers_in_cone": n_towers,
        "park_skyline_score": score,
    }
