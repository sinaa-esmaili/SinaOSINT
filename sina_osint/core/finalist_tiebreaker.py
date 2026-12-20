"""Stage 5 Top-10 Finalist Forensic Tie-Breaker (100% global core module).

Runs ONLY on the Top-10 alleys surviving Stage 4 micro-zone resection, applying
high-precision forensics that are too expensive for 7,000+ alleys:
  5A. Parcel-level multi-epoch construction detector (not patch-average)
  5B. Sidewalk tree-canopy asymmetry (ExG 3-10 m left vs right curb)
  5C. 3D canyon W/H ratio & uphill mouth topology (T/X/Y/dead-end)
  5D. Surgical exact-alley visual & listing pivot (strict outdoor_classifier gate)
  5E. Transparent bounded LLR fusion, ablation table, and visual contact sheets
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
from typing import Any, Callable

import certifi
import cv2
import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import requests
from shapely import wkt as shapely_wkt
from shapely.geometry import Point

from sina_osint.core.bare_earth_terrain import local_utm_epsg
from sina_osint.core.evidential_board import haversine_m
from sina_osint.core.multitemporal_change import (
    _ndbi_bsi_construction_proxy,
    _shadow_free_structural_diff,
    fetch_multi_epoch_stack,
    rotate_patch_uphill,
)
from sina_osint.core.outdoor_classifier import classify_outdoor_exterior
from sina_osint.core.street_morphometry import _acute_intersection_angle_deg, _line_bearing_at_proj
from sina_osint.core.visual_matcher import VisualMatcher

os.environ.setdefault("GEO_DEVICE", "cpu")
os.environ.setdefault("SSL_CERT_FILE", certifi.where())


def _sigmoid(x: float) -> float:
    x_c = max(-20.0, min(20.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x_c))


def _meters_to_rotated_px(
    along_m: np.ndarray,
    across_m: np.ndarray,
    out_px: int = 256,
    radius_m: float = 65.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Map alley-aligned (along_m = +uphill, across_m = +right) to rotated patch (x, y) pixels."""
    half_px = out_px * 0.5
    px_per_m = half_px / max(radius_m, 1.0)
    px_x = half_px + across_m * px_per_m
    px_y = half_px - along_m * px_per_m
    return px_x, px_y


def _query_nearby_footprints(
    lat: float,
    lon: float,
    buildings_parquet: str | Path | None,
    search_m: float = 85.0,
) -> list[dict[str, Any]]:
    """Fetch individual building footprints + height/floors within search_m via DuckDB Spatial."""
    if buildings_parquet is None or not Path(buildings_parquet).is_file():
        return []
    dlat = search_m / 110574.0
    dlon = search_m / (111320.0 * max(0.2, math.cos(math.radians(lat))))
    bldg_p = str(Path(buildings_parquet).as_posix())
    con = duckdb.connect()
    try:
        con.execute("LOAD spatial;")
        cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM '{bldg_p}'").fetchall()}
        h_expr = "height" if "height" in cols else "NULL::DOUBLE AS height"
        f_expr = "num_floors" if "num_floors" in cols else "NULL::DOUBLE AS num_floors"
        rows = con.execute(
            f"""
            SELECT ST_AsText(geometry) AS wkt, {h_expr}, {f_expr}
            FROM '{bldg_p}'
            WHERE bbox.xmax >= ? AND bbox.xmin <= ?
              AND bbox.ymax >= ? AND bbox.ymin <= ?
            """,
            [lon - dlon, lon + dlon, lat - dlat, lat + dlat],
        ).fetchall()
    except Exception:
        rows = []
    finally:
        con.close()

    out: list[dict[str, Any]] = []
    for wkt_str, h_val, f_val in rows:
        if not wkt_str:
            continue
        try:
            geom = shapely_wkt.loads(wkt_str)
            if geom.is_empty:
                continue
            out.append(
                {
                    "geom": geom,
                    "height": float(h_val) if h_val is not None and np.isfinite(float(h_val)) else None,
                    "num_floors": float(f_val) if f_val is not None and np.isfinite(float(f_val)) else None,
                }
            )
        except Exception:
            continue
    return out


def _parcel_delta_on_mask(
    rot_before: np.ndarray,
    rot_after: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Shadow-masked structural + BSI delta inside a specific parcel/lot boolean mask."""
    if not np.any(mask):
        return 0.0
    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sub_b = rot_before[y0:y1, x0:x1]
    sub_a = rot_after[y0:y1, x0:x1]
    sub_m = mask[y0:y1, x0:x1]

    b_hsv = cv2.cvtColor(sub_b, cv2.COLOR_BGR2HSV)
    a_hsv = cv2.cvtColor(sub_a, cv2.COLOR_BGR2HSV)
    valid = sub_m & (b_hsv[:, :, 2] >= 65) & (a_hsv[:, :, 2] >= 65)
    if np.sum(valid) < 12:
        return 0.0

    b_lab = cv2.cvtColor(sub_b, cv2.COLOR_BGR2LAB).astype(np.float32)
    a_lab = cv2.cvtColor(sub_a, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.abs(a_lab[:, :, 1] - b_lab[:, :, 1]) + np.abs(a_lab[:, :, 2] - b_lab[:, :, 2])
    l_diff = np.abs(a_lab[:, :, 0] - b_lab[:, :, 0]) * 0.40
    struct = chroma * 0.65 + l_diff
    struct_p85 = float(np.percentile(struct[valid], 85))

    # Add BSI/NDBI bright bare-soil/concrete increase
    bsi = _ndbi_bsi_construction_proxy(sub_b, sub_a) * 30.0
    return float(struct_p85 + bsi)


def score_parcel_level_construction(
    lat: float,
    lon: float,
    az_deg: float,
    epochs: dict[str, np.ndarray | None],
    buildings_parquet: str | Path | None = None,
    radius_m: float = 65.0,
) -> dict[str, Any]:
    """5A. Parcel-level multi-epoch construction detector on 3-25 m right & left strips."""
    latest = epochs.get("esri_2025")
    if latest is None or latest.size == 0:
        return {
            "max_single_lot_right_delta": 0.0,
            "max_single_lot_left_delta": 0.0,
            "median_neighborhood_roof_delta": 0.0,
            "lot_concentration_ratio": 1.0,
            "parcel_right_vs_left_ratio": 1.0,
            "n_right_parcels": 0,
            "n_left_parcels": 0,
            "parcel_heatmap": None,
        }

    h, w = latest.shape[:2]
    rot_latest = rotate_patch_uphill(latest, az_deg)

    # Collect rotated prior epochs: strictly prefer same-provider Esri Wayback pairs
    # to eliminate cross-provider Bing/Yandex roof-shift noise from inflating median_neighborhood_roof_delta.
    wb_keys = [k for k in ("wb_2021", "wb_2023", "wb_2024") if epochs.get(k) is not None and epochs.get(k).size > 0]
    use_keys = wb_keys if wb_keys else [k for k in ("bing_19", "yandex_18") if epochs.get(k) is not None and epochs.get(k).size > 0]
    prior_rots: list[np.ndarray] = []
    for k in use_keys:
        ep = epochs.get(k)
        if ep is None or ep.size == 0:
            continue
        if ep.shape[:2] != (h, w):
            ep = cv2.resize(ep, (w, h), interpolation=cv2.INTER_LINEAR)
        prior_rots.append(rotate_patch_uphill(ep, az_deg))

    if not prior_rots:
        return {
            "max_single_lot_right_delta": 0.0,
            "max_single_lot_left_delta": 0.0,
            "median_neighborhood_roof_delta": 0.0,
            "lot_concentration_ratio": 1.0,
            "parcel_right_vs_left_ratio": 1.0,
            "n_right_parcels": 0,
            "n_left_parcels": 0,
            "parcel_heatmap": np.zeros((h, w), dtype=np.float32),
        }

    utm_epsg = local_utm_epsg(lon, lat)
    tf = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
    rx, ry = tf.transform(lon, lat)
    az_rad = math.radians(az_deg)
    fx, fy = math.sin(az_rad), math.cos(az_rad)
    px_u, py_u = math.cos(az_rad), -math.sin(az_rad)

    footprints = _query_nearby_footprints(lat, lon, buildings_parquet, search_m=radius_m + 20.0)
    right_masks: list[np.ndarray] = []
    left_masks: list[np.ndarray] = []
    neigh_masks: list[np.ndarray] = []

    for fp in footprints:
        geom = fp["geom"]
        polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        for poly in polys:
            if poly.geom_type != "Polygon":
                continue
            ext = np.asarray(poly.exterior.coords, dtype=np.float64)
            if len(ext) < 3:
                continue
            ux, uy = tf.transform(ext[:, 0], ext[:, 1])
            dx = np.asarray(ux) - rx
            dy = np.asarray(uy) - ry
            along = dx * fx + dy * fy
            across = dx * px_u + dy * py_u

            med_ac = float(np.median(across))
            med_al = float(np.median(along))
            px_x, px_y = _meters_to_rotated_px(along, across, out_px=w, radius_m=radius_m)
            pts = np.round(np.column_stack([px_x, px_y])).astype(np.int32)
            mask = np.zeros((h, w), dtype=bool)
            cv2.fillPoly(mask.view(np.uint8), [pts], 1)
            if np.sum(mask) < 16:
                continue
            if 3.0 <= med_ac <= 25.0 and -45.0 <= med_al <= 55.0:
                right_masks.append(mask)
            elif -25.0 <= med_ac <= -3.0 and -45.0 <= med_al <= 55.0:
                left_masks.append(mask)
            else:
                neigh_masks.append(mask)

    n_right_fp = len(right_masks)
    n_left_fp = len(left_masks)

    # Also add 12m x 12m regular lot cells along right [3, 25] m and left [-25, -3] m
    # so demolished/vacant excavation lots missing from building footprints are captured.
    for al0 in range(-36, 48, 12):
        for side_masks, ac0, ac1 in ((right_masks, 4.0, 22.0), (left_masks, -22.0, -4.0)):
            al_c = np.array([al0, al0 + 12, al0 + 12, al0], dtype=np.float64)
            ac_c = np.array([ac0, ac0, ac1, ac1], dtype=np.float64)
            px_x, px_y = _meters_to_rotated_px(al_c, ac_c, out_px=w, radius_m=radius_m)
            pts = np.round(np.column_stack([px_x, px_y])).astype(np.int32)
            m = np.zeros((h, w), dtype=bool)
            cv2.fillPoly(m.view(np.uint8), [pts], 1)
            if np.sum(m) >= 16:
                side_masks.append(m)

    def _eval_masks(masks: list[np.ndarray], heatmap: np.ndarray | None = None) -> list[float]:
        deltas: list[float] = []
        for m in masks:
            vals = [_parcel_delta_on_mask(pr, rot_latest, m) for pr in prior_rots]
            # Median across Wayback epochs suppresses single-epoch sun/registration jitter
            med_d = float(np.median(vals)) if vals else 0.0
            deltas.append(med_d)
            if heatmap is not None:
                heatmap[m] = np.maximum(heatmap[m], med_d)
        return deltas

    heatmap = np.zeros((h, w), dtype=np.float32)
    r_deltas = _eval_masks(right_masks, heatmap=heatmap)
    l_deltas = _eval_masks(left_masks, heatmap=heatmap)
    n_deltas = _eval_masks(neigh_masks, heatmap=None)

    max_r = max(r_deltas) if r_deltas else 0.0
    max_l = max(l_deltas) if l_deltas else 0.0
    med_neigh = float(np.median(n_deltas)) if n_deltas else float(np.median(l_deltas + r_deltas) if (l_deltas or r_deltas) else 8.0)

    conc_ratio = max_r / max(med_neigh, 5.0)
    r_vs_l = (max_r + 2.0) / (max_l + 2.0)

    return {
        "max_single_lot_right_delta": round(max_r, 3),
        "max_single_lot_left_delta": round(max_l, 3),
        "median_neighborhood_roof_delta": round(med_neigh, 3),
        "lot_concentration_ratio": round(conc_ratio, 3),
        "parcel_right_vs_left_ratio": round(r_vs_l, 3),
        "n_right_parcels": n_right_fp,
        "n_left_parcels": n_left_fp,
        "parcel_heatmap": heatmap,
    }


def score_sidewalk_canopy_asymmetry(
    epochs: dict[str, np.ndarray | None],
    az_deg: float,
    expected_canopy_side: str = "left",
    radius_m: float = 65.0,
) -> dict[str, Any]:
    """5B. Sample 3-10 m left vs right road-edge strips across leaf-on satellite epochs."""
    # Evaluate across leaf-on epochs (Esri 2025, Wayback 2024, Bing z=19)
    cand_epochs = [epochs.get(k) for k in ("esri_2025", "wb_2024", "bing_19") if epochs.get(k) is not None]
    if not cand_epochs:
        return {
            "canopy_left_edge": 0.0,
            "canopy_right_edge": 0.0,
            "canopy_left_minus_right": 0.0,
            "canopy_side_match": 0.5,
        }

    ref = cand_epochs[0]
    h, w = ref.shape[:2]

    # Build exact 2.5-9.5 m curbside tree-crown strips in rotated space (excludes 10-14 m backyard gardens)
    al_pts = np.array([-40.0, 45.0, 45.0, -40.0], dtype=np.float64)
    lx, ly = _meters_to_rotated_px(al_pts, np.array([-9.5, -9.5, -2.5, -2.5]), out_px=w, radius_m=radius_m)
    rx, ry = _meters_to_rotated_px(al_pts, np.array([2.5, 2.5, 9.5, 9.5]), out_px=w, radius_m=radius_m)

    l_mask = np.zeros((h, w), dtype=bool)
    r_mask = np.zeros((h, w), dtype=bool)
    cv2.fillPoly(l_mask.view(np.uint8), [np.round(np.column_stack([lx, ly])).astype(np.int32)], 1)
    cv2.fillPoly(r_mask.view(np.uint8), [np.round(np.column_stack([rx, ry])).astype(np.int32)], 1)

    def _edge_exg(rot_bgr: np.ndarray, mask: np.ndarray) -> float:
        if not np.any(mask):
            return 0.0
        f = rot_bgr.astype(np.float32) / 255.0
        hsv = cv2.cvtColor(rot_bgr, cv2.COLOR_BGR2HSV)
        b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
        exg = 2.0 * g - r - b
        green = (exg > 0.11) & (g > r + 0.02) & (g > b + 0.01) & (hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 35)
        return float(np.clip(np.mean(green[mask]) * 3.0, 0.0, 1.0))

    l_scores: list[float] = []
    r_scores: list[float] = []
    diffs: list[float] = []
    for ep in cand_epochs:
        if ep.shape[:2] != (h, w):
            ep = cv2.resize(ep, (w, h), interpolation=cv2.INTER_LINEAR)
        rot_ep = rotate_patch_uphill(ep, az_deg)
        cl_e = _edge_exg(rot_ep, l_mask)
        cr_e = _edge_exg(rot_ep, r_mask)
        l_scores.append(cl_e)
        r_scores.append(cr_e)
        diffs.append(cl_e - cr_e)

    # Same-epoch median prevents cross-provider saturation
    c_left = float(np.median(l_scores))
    c_right = float(np.median(r_scores))
    diff = float(np.median(diffs))

    if expected_canopy_side == "left":
        match = float(np.clip(0.5 + 1.2 * diff, 0.0, 1.0))
    elif expected_canopy_side == "right":
        match = float(np.clip(0.5 - 1.2 * diff, 0.0, 1.0))
    else:
        match = 0.5

    return {
        "canopy_left_edge": round(c_left, 4),
        "canopy_right_edge": round(c_right, 4),
        "canopy_left_minus_right": round(diff, 4),
        "canopy_side_match": round(match, 4),
    }


def score_3d_canyon_and_mouth(
    row: dict[str, Any],
    roads_gdf: gpd.GeoDataFrame | None = None,
    buildings_parquet: str | Path | None = None,
) -> dict[str, Any]:
    """5C. Compute 3D canyon W/H ratio from LoD1 heights/levels + uphill mouth topology."""
    lat = float(row["lat"])
    lon = float(row["lon"])
    az = float(row.get("eval_az_deg", row.get("az_uphill_deg", 0.0)))
    length_m = float(row.get("length_m", 120.0))
    canyon_w = float(row.get("canyon_width_m", 15.0))

    footprints = _query_nearby_footprints(lat, lon, buildings_parquet, search_m=60.0)
    heights: list[float] = []
    for fp in footprints:
        if fp["height"] is not None and fp["height"] > 2.0:
            heights.append(fp["height"])
        elif fp["num_floors"] is not None and fp["num_floors"] >= 1.0:
            heights.append(fp["num_floors"] * 3.2)

    height_source = "lod1_parquet" if heights else "default_fallback_12m"
    mean_h = float(np.median(heights)) if heights else 12.0
    wh_ratio = canyon_w / max(mean_h, 3.0)

    # Uphill mouth topology against roads_gdf
    mouth_type = "unknown"
    mouth_dist_m = 999.0
    cross_angle_deg = 0.0
    cross_hw = ""

    if roads_gdf is not None and not roads_gdf.empty:
        r = roads_gdf
        if r.crs is None:
            r = r.set_crs("EPSG:4326")
        elif str(r.crs) != "EPSG:4326":
            r = r.to_crs("EPSG:4326")
        sindex = r.sindex

        half_len = max(35.0, min(140.0, length_m * 0.5))
        az_rad = math.radians(az)
        end_lat = lat + (half_len * math.cos(az_rad)) / 110574.0
        end_lon = lon + (half_len * math.sin(az_rad)) / (111320.0 * max(0.2, math.cos(math.radians(lat))))
        pt = Point(end_lon, end_lat)

        dlat = 90.0 / 110574.0
        dlon = 90.0 / (111320.0 * max(0.2, math.cos(math.radians(end_lat))))
        cands = list(sindex.intersection((end_lon - dlon, end_lat - dlat, end_lon + dlon, end_lat + dlat)))

        best_d = 999.0
        best_ang = 0.0
        best_hw = ""
        n_cross_ways = 0
        for ci in cands:
            geom = r.geometry.iloc[ci]
            if geom is None or geom.is_empty or geom.geom_type not in ("LineString", "MultiLineString"):
                continue
            np_pt = geom.interpolate(geom.project(pt))
            d_m = haversine_m(end_lat, end_lon, float(np_pt.y), float(np_pt.x))
            if d_m > 75.0:
                continue
            b_cross = _line_bearing_at_proj(geom, pt)
            ang = _acute_intersection_angle_deg(az, b_cross)
            if ang >= 40.0:
                n_cross_ways += 1
                if d_m < best_d:
                    best_d = d_m
                    best_ang = ang
                    best_hw = str(r["highway"].iloc[ci]) if "highway" in r.columns else ""

        mouth_dist_m = round(best_d, 1)
        cross_angle_deg = round(best_ang, 1)
        cross_hw = best_hw
        if best_d > 75.0:
            mouth_type = "dead_end"
        elif best_ang >= 70.0:
            mouth_type = "X_cross" if n_cross_ways >= 2 else "T_perp"
        elif best_ang >= 40.0:
            mouth_type = "Y_oblique"
        else:
            mouth_type = "dead_end"

    # Reward well-formed residential canyon (W/H in [0.7, 2.2]) and perpendicular uphill mouth (T_perp/X_cross)
    s_wh = math.exp(-((wh_ratio - 1.25) ** 2) / (2.0 * 0.65 ** 2))
    s_mouth = 1.0 if mouth_type in ("T_perp", "X_cross") else (0.55 if mouth_type == "Y_oblique" else 0.15)
    s_3d = 0.45 * s_wh + 0.55 * s_mouth

    return {
        "mean_canyon_height_m": round(mean_h, 2),
        "canyon_wh_ratio": round(wh_ratio, 3),
        "height_source": height_source,
        "mouth_type": mouth_type,
        "uphill_mouth_dist_m": mouth_dist_m,
        "uphill_cross_angle_deg": cross_angle_deg,
        "uphill_cross_highway": cross_hw,
        "s_3d_canyon": round(s_3d, 4),
    }


def _color_facade_similarity(bgr_a: np.ndarray, bgr_b: np.ndarray) -> float:
    """Fast CPU LAB histogram correlation between enhanced keyframe and outdoor photo."""
    if bgr_a is None or bgr_b is None or bgr_a.size == 0 or bgr_b.size == 0:
        return 0.0
    la = cv2.cvtColor(cv2.resize(bgr_a, (160, 120)), cv2.COLOR_BGR2LAB)
    lb = cv2.cvtColor(cv2.resize(bgr_b, (160, 120)), cv2.COLOR_BGR2LAB)
    ha = cv2.calcHist([la], [1, 2], None, [16, 16], [0, 256, 0, 256])
    hb = cv2.calcHist([lb], [1, 2], None, [16, 16], [0, 256, 0, 256])
    cv2.normalize(ha, ha)
    cv2.normalize(hb, hb)
    corr = float(cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL))
    return float(np.clip(0.5 * (corr + 1.0), 0.0, 1.0))


def _query_divar_exact_alley_photos(
    alley_name: str,
    out_dir: Path,
    max_photos: int = 2,
    timeout: float = 8.0,
) -> list[dict[str, Any]]:
    """Surgical Divar query by exact alley name across sell/rent/presell/old-house (outdoor-filtered)."""
    if not alley_name or len(alley_name.strip()) < 3:
        return []
    from sina_osint.adapters.ir_tehran.divar_balad_pivot import _download_and_filter_outdoor

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SinaOSINT/3.2",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    photos: list[dict[str, Any]] = []
    seen_toks: set[str] = set()

    queries = [
        ("presell", alley_name),
        ("apartment-sell", f"{alley_name} کلنگی"),
        ("apartment-sell", alley_name),
        ("apartment-rent", alley_name),
    ]
    for cat, q_str in queries:
        if len(photos) >= max_photos:
            break
        payload = {
            "city_ids": ["1"],
            "pagination_data": {"@type": "type.googleapis.com/post_list.PaginationData"},
            "search_data": {
                "form_data": {"data": {"category": {"str": {"value": cat}}}},
                "query": q_str,
            },
        }
        try:
            r = requests.post(
                "https://api.divar.ir/v8/postlist/w/search",
                json=payload,
                headers=headers,
                timeout=timeout,
                verify=certifi.where(),
            )
            if r.status_code != 200:
                continue
            for w in (r.json().get("list_widgets") or [])[:6]:
                if w.get("widget_type") != "POST_ROW":
                    continue
                wd = w.get("data", {})
                tok = str(wd.get("action", {}).get("payload", {}).get("token", "")).strip()
                if not tok or tok in seen_toks:
                    continue
                seen_toks.add(tok)
                safe_tok = re.sub(r"[^A-Za-z0-9_-]", "", tok)[:64] or "post"
                rp = requests.get(
                    f"https://api.divar.ir/v8/posts-v2/web/{safe_tok}",
                    headers={"User-Agent": headers["User-Agent"], "Accept": "application/json"},
                    timeout=timeout,
                    verify=certifi.where(),
                )
                if rp.status_code != 200:
                    continue
                out_p = Path(out_dir)
                out_root = out_p.resolve()
                imgs = re.findall(r"https://s100\.divarcdn\.com/static/photo/[^\"'\\\s<>]+", rp.text)
                for u in [u for u in dict.fromkeys(imgs) if "thumbnail" not in u][:3]:
                    dest = out_p / f"divar_{safe_tok}.jpg"
                    if not dest.resolve().is_relative_to(out_root):
                        continue
                    ok, local_p, _ = _download_and_filter_outdoor(u, dest, headers, timeout)
                    if ok:
                        photos.append(
                            {
                                "source": f"divar:{cat}",
                                "local_path": local_p,
                                "title": str(wd.get("title", ""))[:60],
                            }
                        )
                        break
                if len(photos) >= max_photos:
                    break
        except Exception:
            continue
    return photos


def run_surgical_alley_pivot(
    finalists_df: pd.DataFrame,
    enh_keyframes: list[np.ndarray],
    out_dir: str | Path,
    region: str = "ir_tehran",
    radius_m: float = 60.0,
) -> dict[str, dict[str, Any]]:
    """5D. Surgical exact-alley visual & listing pivot on Top-10 finalists ONLY."""
    from sina_osint.adapters.ir_tehran.street_fallbacks import (
        balad_poi_exterior_photos,
        kartaview_street_peek,
        panoramax_street_peek,
        wikimedia_geosearch_photos,
    )

    import json

    out_p = Path(out_dir) / "stage5_pivot"
    out_p.mkdir(parents=True, exist_ok=True)
    cache_p = out_p / "pivot_cache.json"
    pivot_cache: dict[str, dict[str, Any]] = {}
    if cache_p.is_file():
        try:
            pivot_cache = json.loads(cache_p.read_text(encoding="utf-8"))
        except Exception:
            pivot_cache = {}

    matcher = VisualMatcher()
    results: dict[str, dict[str, Any]] = {}

    for idx, row in finalists_df.iterrows():
        fid = str(row.get("feature_id", f"f_{idx}"))
        if fid in pivot_cache:
            cached = dict(pivot_cache[fid])
            kept_photos = []
            for ph in cached.get("matched_photos") or []:
                lp = ph.get("local_path", "")
                if lp and Path(lp).is_file() and classify_outdoor_exterior(lp)["is_outdoor_exterior"]:
                    kept_photos.append(ph)
            cached["matched_photos"] = kept_photos
            cached["n_verified_outdoor_photos"] = len(kept_photos)
            if not kept_photos:
                cached["best_geom_inliers"] = 0
                cached["best_inlier_ratio"] = 0.0
            results[fid] = cached
            continue
        la, lo = float(row["lat"]), float(row["lon"])
        az = float(row.get("eval_az_deg", row.get("az_uphill_deg", 0.0)))
        name = str(row.get("name", "") or "").strip()
        cand_dir = out_p / f"cand_{idx:02d}"
        cand_dir.mkdir(parents=True, exist_ok=True)

        photos: list[dict[str, Any]] = []
        n_street_360 = 0

        # 1. Open street-level 360/photo APIs within 60 m
        kv = kartaview_street_peek(f"c{idx:02d}", la, lo, az, cand_dir, radius_m=radius_m, timeout=6.0)
        if kv is not None and kv.ok and kv.crop_path:
            n_street_360 += 1
            photos.append({"source": "kartaview", "local_path": kv.crop_path, "title": kv.note})

        px = panoramax_street_peek(f"c{idx:02d}", la, lo, az, cand_dir, radius_m=radius_m, timeout=6.0)
        if px is not None and px.ok and px.crop_path:
            n_street_360 += 1
            photos.append({"source": "panoramax", "local_path": px.crop_path, "title": px.note})

        # 2. Wikimedia Commons geosearch within 60 m
        for wm in wikimedia_geosearch_photos(la, lo, cand_dir, neighborhood=name, radius_m=int(radius_m), max_photos=1, timeout=6.0):
            photos.append({"source": "wikimedia", "local_path": wm.local_path, "title": wm.title})

        # 3. Regional adapter exterior photos (Balad POI + exact-alley Divar, strictly outdoor-filtered)
        if region == "ir_tehran":
            for bp in balad_poi_exterior_photos(la, lo, cand_dir, neighborhood=name, radius_m=radius_m, max_photos=1, timeout=6.0):
                photos.append({"source": "balad_poi", "local_path": bp.local_path, "title": bp.title})
            if name:
                photos.extend(_query_divar_exact_alley_photos(name, cand_dir, max_photos=2, timeout=6.0))

        # 4. Double-verify every photo with outdoor_classifier + match against enhanced keyframes
        verified_photos: list[dict[str, Any]] = []
        best_inliers = 0
        best_inlier_ratio = 0.0
        for ph in photos:
            lp = ph.get("local_path", "")
            if not lp or not Path(lp).is_file():
                continue
            audit = classify_outdoor_exterior(lp)
            if not audit["is_outdoor_exterior"]:
                Path(lp).unlink(missing_ok=True)
                continue
            im = cv2.imread(lp, cv2.IMREAD_COLOR)
            if im is None:
                continue
            for kf in enh_keyframes[:3]:
                mr = matcher.match_pair(kf, im, multiview=True)
                if int(mr.n_inliers) > best_inliers or (
                    int(mr.n_inliers) == best_inliers and float(mr.inlier_ratio) > best_inlier_ratio
                ):
                    best_inliers = int(mr.n_inliers)
                    best_inlier_ratio = float(mr.inlier_ratio)
            verified_photos.append(ph)

        results[fid] = {
            "n_verified_outdoor_photos": len(verified_photos),
            "n_street_verified_360": n_street_360,
            "best_geom_inliers": best_inliers,
            "best_inlier_ratio": round(best_inlier_ratio, 3),
            "best_visual_sim": 0.0,
            "matched_photos": verified_photos,
        }
        pivot_cache[fid] = results[fid]

    try:
        cache_p.write_text(json.dumps(pivot_cache, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass

    return results


def rank_stage5_finalists(
    top10_df: pd.DataFrame,
    roads_gdf: gpd.GeoDataFrame | None,
    buildings_parquet: str | Path | None,
    enh_keyframes: list[np.ndarray],
    video_cues: dict[str, Any],
    out_dir: str | Path,
    cache_dir: str | Path = Path("data/tile_cache"),
    region: str = "ir_tehran",
    epochs_fn: Callable[[float, float], dict[str, np.ndarray | None]] | None = None,
    pivot_fn: Callable[..., dict[str, dict[str, Any]]] | None = None,
    max_finalists: int = 30,
    video_seq: np.ndarray | None = None,
    pivot_top_k: int = 12,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """5E. Fuse 5A-5E into bounded LLRs and re-rank up to max_finalists (<=30) with full ablation log."""
    if top10_df is None or top10_df.empty:
        return pd.DataFrame(), {"pivot_results": {}, "overlays": [], "barcode_results": {}}

    from sina_osint.core.qa_gate import check_and_neutralize_5d_collapse
    from sina_osint.core.sequence_fingerprinter import (
        build_candidate_spatial_barcode,
        extract_video_spatial_sequence,
        match_sequence_dtw,
    )

    work_df = top10_df.head(max_finalists).copy().reset_index(drop=True)
    work_df["pre_stage5_rank"] = np.arange(1, len(work_df) + 1)

    fetcher = epochs_fn or (
        lambda la, lo: fetch_multi_epoch_stack(la, lo, zoom=19, out_px=256, radius_m=65.0, cache_dir=cache_dir)
    )

    if video_seq is None and enh_keyframes:
        raw_kfs = video_cues.get("raw_frames") or enh_keyframes
        video_seq = extract_video_spatial_sequence(raw_kfs, enh_keyframes)

    exp_canopy = str(video_cues.get("expected_canopy_side", "left"))
    exp_const = str(video_cues.get("expected_construction_side", "right"))

    rows: list[dict[str, Any]] = []
    overlays: list[dict[str, Any]] = []
    barcode_results: dict[str, dict[str, Any]] = {}

    rrf_vals = work_df["rrf_score"].astype(float) if "rrf_score" in work_df.columns else pd.Series(0.03, index=work_df.index)
    rrf_min = float(rrf_vals.min())
    rrf_span = max(float(rrf_vals.max()) - rrf_min, 1e-6)

    for _, row in work_df.iterrows():
        rec = row.to_dict()
        fid = str(rec.get("feature_id", ""))
        mid_lat = float(rec["lat"])
        mid_lon = float(rec["lon"])
        ala = float(rec.get("app_lat", mid_lat))
        alo = float(rec.get("app_lon", mid_lon))
        az = float(rec.get("eval_az_deg", rec.get("az_uphill_deg", 0.0)))
        length_m = float(rec.get("length_m", 90.0))

        epochs = fetcher(ala, alo)
        m5a = score_parcel_level_construction(ala, alo, az, epochs, buildings_parquet=buildings_parquet, radius_m=65.0)
        if haversine_m(mid_lat, mid_lon, ala, alo) > 40.0:
            mid_epochs = fetcher(mid_lat, mid_lon)
            m5a_mid = score_parcel_level_construction(
                mid_lat, mid_lon, az, mid_epochs, buildings_parquet=buildings_parquet, radius_m=65.0
            )
            if m5a_mid["lot_concentration_ratio"] > m5a["lot_concentration_ratio"]:
                m5a = m5a_mid
        m5b = score_sidewalk_canopy_asymmetry(epochs, az, expected_canopy_side=exp_canopy, radius_m=65.0)
        m5c = score_3d_canyon_and_mouth(rec, roads_gdf=roads_gdf, buildings_parquet=buildings_parquet)

        bc_info = build_candidate_spatial_barcode(
            mid_lat, mid_lon, az, length_m, epochs, buildings_parquet=buildings_parquet, step_m=5.0, radius_m=65.0
        )
        dtw_res = match_sequence_dtw(
            video_seq,
            bc_info["barcode"],
            bc_info["station_lats"],
            bc_info["station_lons"],
            stations_m=bc_info["stations_m"],
        )
        barcode_results[fid] = {**bc_info, **dtw_res}

        # Bounded calibrated log-likelihood ratios preserving Stage 3 cluster + RRF + wb_right_change consensus
        s4 = float(rec.get("s_micro", 0.5))
        wb_r = float(rec.get("wb_right_change", 0.5))
        c_prior = float(rec.get("s_cluster_prior", 0.85))
        rrf_norm = (float(rec.get("rrf_score", rrf_min)) - rrf_min) / rrf_span
        llr_prior = float(
            np.clip(
                0.60 * (s4 - 0.52) * 2.0
                + 0.60 * (wb_r - 0.80) * 3.0
                + 0.45 * (rrf_norm - 0.45)
                + 0.40 * (c_prior - 0.85) * 4.0,
                -0.8,
                1.3,
            )
        )

        # 5A: Localized single-lot construction signature on expected side
        if exp_const == "left":
            lot_delta = m5a["max_single_lot_left_delta"]
            side_ratio = 1.0 / max(m5a["parcel_right_vs_left_ratio"], 0.25)
        else:
            lot_delta = m5a["max_single_lot_right_delta"]
            side_ratio = m5a["parcel_right_vs_left_ratio"]
        llr_5a = float(
            np.clip(
                0.65 * math.tanh((m5a["lot_concentration_ratio"] - 1.35) * 0.9)
                + 0.50 * math.tanh((lot_delta - 30.0) / 22.0)
                + 0.40 * math.tanh((side_ratio - 1.15) * 1.2),
                -1.0,
                1.5,
            )
        )

        # 5B: Sidewalk tree-canopy asymmetry scaled by video cue margin
        vid_canopy_margin = abs(float(video_cues.get("canopy_left_score", 0.0)) - float(video_cues.get("canopy_right_score", 0.0)))
        b_gain = 0.75 if vid_canopy_margin >= 0.05 else 0.35
        b_cap = 0.40 if vid_canopy_margin >= 0.05 else 0.18
        llr_5b = float(np.clip((m5b["canopy_side_match"] - 0.5) * b_gain, -b_cap, b_cap))

        # 5C: 3D canyon W/H + uphill mouth topology (bounded so static mouths don't drown 5A/5B/5E)
        llr_5c = float(np.clip((m5c["s_3d_canyon"] - 0.65) * 1.2, -0.50, 0.45))

        # 5E: 1D Spatial Barcode DTW sequence alignment
        llr_5e = float(np.clip((dtw_res["seq_match_score"] - 0.55) * 3.0, -1.0, 1.4))
        pre_5d_llr = llr_prior + llr_5a + llr_5b + llr_5c + llr_5e

        rec["alley_mid_lat"] = mid_lat
        rec["alley_mid_lon"] = mid_lon
        if float(dtw_res["seq_match_score"]) >= 0.75 and abs(float(dtw_res["best_offset_m"])) <= 25.0 and dtw_res["best_lat"] != 0.0:
            rec["lat"] = float(dtw_res["best_lat"])
            rec["lon"] = float(dtw_res["best_lon"])

        rec.update({k: v for k, v in m5a.items() if k != "parcel_heatmap"})
        rec.update(m5b)
        rec.update(m5c)
        rec.update(
            {
                "seq_match_score": dtw_res["seq_match_score"],
                "best_offset_m": dtw_res["best_offset_m"],
                "best_lat": dtw_res["best_lat"],
                "best_lon": dtw_res["best_lon"],
                "llr_prior": round(llr_prior, 4),
                "llr_5a": round(llr_5a, 4),
                "llr_5b": round(llr_5b, 4),
                "llr_5c": round(llr_5c, 4),
                "llr_5e": round(llr_5e, 4),
                "pre_5d_llr": round(pre_5d_llr, 4),
            }
        )
        rows.append(rec)

        latest = epochs.get("esri_2025")
        rot_latest = rotate_patch_uphill(latest, az) if latest is not None else np.zeros((256, 256, 3), dtype=np.uint8)
        overlays.append(
            {
                "feature_id": fid,
                "name": str(rec.get("name", "")),
                "pre_rank": int(rec["pre_stage5_rank"]),
                "rot_latest": rot_latest,
                "parcel_heatmap": m5a.get("parcel_heatmap"),
                "stage5_score": round(_sigmoid(pre_5d_llr), 4),
                "llr_5a": rec["llr_5a"],
                "llr_5b": rec["llr_5b"],
                "llr_5c": rec["llr_5c"],
                "llr_5d": 0.0,
                "llr_5e": rec["llr_5e"],
                "conc": rec["lot_concentration_ratio"],
                "canopy_diff": rec["canopy_left_minus_right"],
                "mouth": rec["mouth_type"],
            }
        )

    pre5d_df = pd.DataFrame(rows).sort_values("pre_5d_llr", ascending=False).reset_index(drop=True)
    pivot_input = pre5d_df.head(pivot_top_k).copy().reset_index(drop=True)
    pivot_results = (
        pivot_fn(pivot_input, enh_keyframes, out_dir, region=region)
        if pivot_fn is not None
        else run_surgical_alley_pivot(pivot_input, enh_keyframes, out_dir, region=region, radius_m=60.0)
    )

    # Apply strict RANSAC-gated Stage 5D (inliers >= 18 AND inlier_ratio >= 0.25; no color-hist fallback)
    llr_5d_list: list[float] = []
    n_out_list: list[int] = []
    n_360_list: list[int] = []
    inl_list: list[int] = []
    rat_list: list[float] = []
    tot_list: list[float] = []
    s5_list: list[float] = []

    ov_map = {o["feature_id"]: o for o in overlays}
    for _, r in pre5d_df.iterrows():
        fid = str(r.get("feature_id", ""))
        m5d = pivot_results.get(
            fid,
            {
                "n_verified_outdoor_photos": 0,
                "n_street_verified_360": 0,
                "best_geom_inliers": 0,
                "best_inlier_ratio": 0.0,
                "best_visual_sim": 0.0,
                "matched_photos": [],
            },
        )
        inl = int(m5d.get("best_geom_inliers", 0))
        rat = float(m5d.get("best_inlier_ratio", 0.0))
        if inl >= 18 and rat >= 0.25:
            llr_5d = float(np.clip(0.35 + 0.03 * (inl - 18) + 0.6 * (rat - 0.25), 0.0, 1.5))
        else:
            llr_5d = 0.0

        tot = float(r["pre_5d_llr"]) + llr_5d
        s5 = round(_sigmoid(tot), 4)
        n_out_list.append(int(m5d.get("n_verified_outdoor_photos", 0)))
        n_360_list.append(int(m5d.get("n_street_verified_360", 0)))
        inl_list.append(inl)
        rat_list.append(round(rat, 3))
        llr_5d_list.append(round(llr_5d, 4))
        tot_list.append(round(tot, 4))
        s5_list.append(s5)
        if fid in ov_map:
            ov_map[fid]["llr_5d"] = round(llr_5d, 4)
            ov_map[fid]["stage5_score"] = s5

    pre5d_df["n_verified_outdoor_photos"] = n_out_list
    pre5d_df["n_street_verified_360"] = n_360_list
    pre5d_df["best_geom_inliers"] = inl_list
    pre5d_df["best_inlier_ratio"] = rat_list
    pre5d_df["best_visual_sim"] = 0.0
    pre5d_df["llr_5d"] = llr_5d_list
    pre5d_df["stage5_total_llr"] = tot_list
    pre5d_df["stage5_score"] = s5_list

    out_df = pre5d_df.sort_values("stage5_score", ascending=False).reset_index(drop=True)
    out_df["stage5_rank"] = np.arange(1, len(out_df) + 1)
    out_df["rank_delta"] = out_df["pre_stage5_rank"].astype(int) - out_df["stage5_rank"].astype(int)

    # Oracle-free anti-collapse 5D QA guard
    out_df, collapse_meta = check_and_neutralize_5d_collapse(out_df)
    if collapse_meta.get("collapsed"):
        for fid, ov in ov_map.items():
            ov["llr_5d"] = 0.0

    # Sort overlays in final Stage 5 rank order
    order_map = {str(r["feature_id"]): int(r["stage5_rank"]) for _, r in out_df.iterrows()}
    overlays.sort(key=lambda o: order_map.get(o["feature_id"], 999))

    return out_df, {
        "pivot_results": pivot_results,
        "overlays": overlays,
        "barcode_results": barcode_results,
        "collapse_5d_meta": collapse_meta,
    }


def render_stage5_parcel_canopy_sheet(
    ranked_df: pd.DataFrame,
    overlays: list[dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Render 02_V9_STAGE5_PARCEL_CANOPY.png for Top-10 finalists."""
    pw, ph = 320, 260
    cols = 5
    rows_n = 2
    cards: list[np.ndarray] = []

    for idx in range(min(10, len(overlays))):
        ov = overlays[idx]
        base = cv2.resize(ov["rot_latest"], (220, 220), interpolation=cv2.INTER_AREA)
        hm = ov.get("parcel_heatmap")
        if hm is not None and np.max(hm) > 0:
            hm_u8 = np.clip((hm / max(float(np.max(hm)), 1.0)) * 255.0, 0, 255).astype(np.uint8)
            hm_c = cv2.applyColorMap(cv2.resize(hm_u8, (220, 220)), cv2.COLORMAP_INFERNO)
            vis = cv2.addWeighted(base, 0.60, hm_c, 0.40, 0)
        else:
            vis = base.copy()

        # Overlay left/right 3-10m canopy edge strip guides
        cv2.rectangle(vis, (76, 35), (99, 178), (0, 255, 100), 1)
        cv2.rectangle(vis, (121, 35), (144, 178), (0, 180, 255), 1)

        card = np.full((ph, pw, 3), 18, dtype=np.uint8)
        card[34:254, 6:226] = vis

        # Header
        cv2.rectangle(card, (0, 0), (pw, 30), (10, 14, 20), -1)
        hdr = f"#{idx+1} (pre #{ov['pre_rank']}) s5={ov['stage5_score']:.3f} {ov['mouth']}"
        cv2.putText(card, hdr[:42], (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 180), 1, cv2.LINE_AA)

        # Right-hand LLR bars for 5A-5D
        bars = [
            ("5A", ov["llr_5a"], (0, 165, 255)),
            ("5B", ov["llr_5b"], (80, 240, 100)),
            ("5C", ov["llr_5c"], (255, 200, 60)),
            ("5D", ov["llr_5d"], (240, 120, 255)),
        ]
        for bi, (lbl, val, col) in enumerate(bars):
            by = 55 + bi * 42
            cv2.putText(card, f"{lbl}:{val:+.2f}", (232, by), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 220, 220), 1, cv2.LINE_AA)
            bw = int(np.clip(abs(val) * 52.0, 2, 78))
            cv2.rectangle(card, (232, by + 6), (232 + bw, by + 18), col, -1)

        cv2.putText(card, f"conc={ov['conc']:.2f}", (232, 226), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 200, 220), 1, cv2.LINE_AA)
        cv2.putText(card, f"exg={ov['canopy_diff']:+.2f}", (232, 244), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 240, 180), 1, cv2.LINE_AA)
        cards.append(card)

    while len(cards) < cols * rows_n:
        cards.append(np.full((ph, pw, 3), 18, dtype=np.uint8))

    sheet = np.vstack([np.hstack(cards[:cols]), np.hstack(cards[cols : cols * 2])])
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), sheet)
    return out_p


def render_stage5_exterior_pivot_sheet(
    ranked_df: pd.DataFrame,
    pivot_results: dict[str, dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Render 03_V9_STAGE5_EXTERIOR_PIVOT.png showing verified outdoor photos or honest NO_MATCH tiles."""
    pw, ph = 320, 220
    cols = 5
    cards: list[np.ndarray] = []

    for idx, row in ranked_df.head(10).iterrows():
        fid = str(row.get("feature_id", f"f_{idx}"))
        pv = pivot_results.get(fid, {})
        photos = pv.get("matched_photos") or []

        card = np.full((ph, pw, 3), 22, dtype=np.uint8)
        if photos and Path(photos[0]["local_path"]).is_file():
            im = cv2.imread(photos[0]["local_path"], cv2.IMREAD_COLOR)
            if im is not None:
                rs = cv2.resize(im, (pw - 12, ph - 44), interpolation=cv2.INTER_AREA)
                card[36 : ph - 8, 6 : pw - 6] = rs
        else:
            cv2.putText(card, "NO_MATCH (0 verified)", (55, ph // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (110, 120, 140), 1, cv2.LINE_AA)
            cv2.putText(card, "360/Balad/Divar=0", (72, ph // 2 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (90, 100, 115), 1, cv2.LINE_AA)

        cv2.rectangle(card, (0, 0), (pw, 30), (10, 14, 20), -1)
        lbl = f"#{idx+1} n={pv.get('n_verified_outdoor_photos', 0)} inl={pv.get('best_geom_inliers', 0)} sim={pv.get('best_visual_sim', 0.0):.2f}"
        cv2.putText(card, lbl[:44], (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 180), 1, cv2.LINE_AA)
        cards.append(card)

    while len(cards) < 10:
        cards.append(np.full((ph, pw, 3), 22, dtype=np.uint8))

    sheet = np.vstack([np.hstack(cards[:cols]), np.hstack(cards[cols:10])])
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), sheet)
    return out_p
