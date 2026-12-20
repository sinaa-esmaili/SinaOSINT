"""Stage 4 Local Micro-Zone Resection Engine (100% global core module).

Zooms into <=500 m around Top-K citywide clusters with ZERO spatial deduplication
and ZERO slope floor, evaluating every alley on fine multi-epoch directional
construction divergence, strict non-saturating left-curb canopy, bilateral
setback/mouth geometry, and optional regional construction-listing matches.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import Point

from sina_osint.core.bare_earth_terrain import (
    _compute_bilateral_canyon_duckdb,
    _norm_name,
    _sample_road_dem,
    local_utm_epsg,
)
from sina_osint.core.evidential_board import haversine_m
from sina_osint.core.multitemporal_change import (
    _shadow_free_structural_diff,
    fetch_multi_epoch_stack,
    rotate_patch_uphill,
)
from sina_osint.core.street_morphometry import compute_canopy_periodicity, compute_street_morphometry


def dedup_cluster_centers(
    top_df: pd.DataFrame,
    cluster_radius_m: float = 500.0,
    max_clusters: int = 3,
) -> list[dict[str, Any]]:
    """Select up to max_clusters spatially distinct centers separated by >= cluster_radius_m."""
    centers: list[dict[str, Any]] = []
    if top_df is None or top_df.empty:
        return centers
    for idx, row in top_df.iterrows():
        lat, lon = float(row["lat"]), float(row["lon"])
        if all(haversine_m(lat, lon, c["lat"], c["lon"]) >= cluster_radius_m for c in centers):
            centers.append(
                {
                    "cluster_id": len(centers) + 1,
                    "lat": lat,
                    "lon": lon,
                    "source_idx": int(idx),
                    "meta": row.to_dict(),
                }
            )
            if len(centers) >= max_clusters:
                break
    return centers


def _uphill_approach_point(lat: float, lon: float, az_deg: float, length_m: float) -> tuple[float, float]:
    """Point ~35 m before the uphill intersection mouth (or midpoint if short)."""
    if length_m <= 110.0:
        return lat, lon
    shift_m = max(15.0, min(95.0, 0.5 * length_m - 35.0))
    az_rad = math.radians(az_deg)
    n_lat = lat + (shift_m * math.cos(az_rad)) / 110574.0
    n_lon = lon + (shift_m * math.sin(az_rad)) / (111320.0 * max(0.2, math.cos(math.radians(lat))))
    return round(n_lat, 6), round(n_lon, 6)


def _attach_nearest_road_names(df: pd.DataFrame, named_roads_gdf: gpd.GeoDataFrame | None) -> list[str]:
    """Attach nearest non-empty road name from named_roads_gdf to each alley midpoint."""
    if df.empty or named_roads_gdf is None or named_roads_gdf.empty:
        return [_norm_name(x) for x in df.get("name", [""] * len(df))]

    nr = named_roads_gdf.copy()
    if nr.crs is None:
        nr = nr.set_crs("EPSG:4326")
    elif str(nr.crs) != "EPSG:4326":
        nr = nr.to_crs("EPSG:4326")

    name_col = "name" if "name" in nr.columns else ("name:fa" if "name:fa" in nr.columns else None)
    if name_col is None:
        return [_norm_name(x) for x in df.get("name", [""] * len(df))]

    nr = nr[nr[name_col].notna() & (nr[name_col].astype(str).str.strip() != "")].copy()
    if nr.empty:
        return [_norm_name(x) for x in df.get("name", [""] * len(df))]

    sindex = nr.sindex
    out_names: list[str] = []
    for _, row in df.iterrows():
        cur = _norm_name(row.get("name", ""))
        if cur:
            out_names.append(cur)
            continue
        la, lo = float(row["lat"]), float(row["lon"])
        pt = Point(lo, la)
        ddeg = 35.0 / 110574.0
        cands = list(sindex.intersection((lo - ddeg, la - ddeg, lo + ddeg, la + ddeg)))
        best_d = 35.0
        best_name = ""
        for ci in cands:
            geom = nr.geometry.iloc[ci]
            np_pt = geom.interpolate(geom.project(pt))
            d = haversine_m(la, lo, np_pt.y, np_pt.x)
            if d < best_d:
                best_d = d
                best_name = _norm_name(nr[name_col].iloc[ci])
        out_names.append(best_name)
    return out_names


def extract_micro_zone_alleys(
    cluster_centers: list[dict[str, Any]],
    consolidated_roads_gdf: gpd.GeoDataFrame,
    dem_tif: str | Path,
    buildings_parquet: str | Path | None = None,
    named_roads_gdf: gpd.GeoDataFrame | None = None,
    radius_m: float = 500.0,
) -> pd.DataFrame:
    """Extract EVERY residential alley within radius_m of any cluster center (zero dedup, zero slope floor)."""
    if not cluster_centers or consolidated_roads_gdf is None or consolidated_roads_gdf.empty:
        return pd.DataFrame()

    r = consolidated_roads_gdf.copy()
    if r.crs is None:
        r = r.set_crs("EPSG:4326")
    elif str(r.crs) != "EPSG:4326":
        r = r.to_crs("EPSG:4326")

    minx, miny, maxx, maxy = r.total_bounds
    utm_epsg = local_utm_epsg((minx + maxx) / 2.0, (miny + maxy) / 2.0)
    r_utm = r.to_crs(f"EPSG:{utm_epsg}")

    selected_rows: list[dict[str, Any]] = []
    seen_fids: set[str] = set()

    with rasterio.open(dem_tif) as src:
        for idx, row in r.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty or geom.geom_type != "LineString":
                continue
            mid = geom.interpolate(0.5, normalized=True)
            best_cid = None
            best_cdist = float("inf")
            for c in cluster_centers:
                d_mid = haversine_m(float(mid.y), float(mid.x), c["lat"], c["lon"])
                if d_mid <= radius_m and d_mid < best_cdist:
                    best_cdist = d_mid
                    best_cid = c["cluster_id"]
                elif d_mid <= radius_m + 200.0:
                    np_pt = geom.interpolate(geom.project(Point(c["lon"], c["lat"])))
                    d_geom = haversine_m(float(np_pt.y), float(np_pt.x), c["lat"], c["lon"])
                    if d_geom <= radius_m and d_geom < best_cdist:
                        best_cdist = d_geom
                        best_cid = c["cluster_id"]
            if best_cid is None:
                continue

            fid = str(row.get("feature_id", f"micro_{idx}"))
            if fid in seen_fids:
                continue
            seen_fids.add(fid)

            length_m = float(row["length_m"]) if "length_m" in row and pd.notna(row["length_m"]) else float(r_utm.loc[idx].geometry.length)
            dem_stats = _sample_road_dem(geom, length_m, src)
            if dem_stats is None:
                continue

            g = dem_stats["mean_grade_pct"]
            s_slope = math.exp(-((g - 5.5) ** 2) / (2.0 * 4.0 ** 2))
            selected_rows.append(
                {
                    "cluster_id": best_cid,
                    "cluster_dist_m": round(best_cdist, 1),
                    "feature_id": fid,
                    "name": _norm_name(row.get("name", "")),
                    "highway": str(row.get("highway", "residential")),
                    "n_merged": int(row.get("n_merged", 1)),
                    "length_m": round(length_m, 1),
                    "lat": round(dem_stats["lat"], 6),
                    "lon": round(dem_stats["lon"], 6),
                    "elev_m": round(dem_stats["elev_m"], 1),
                    "mean_grade_pct": round(g, 2),
                    "max90_grade_pct": round(dem_stats["max90_grade_pct"], 2),
                    "az_uphill_deg": round(dem_stats["az_uphill_deg"], 1),
                    "s_slope": round(s_slope, 4),
                }
            )

    if not selected_rows:
        return pd.DataFrame()

    df = pd.DataFrame(selected_rows)
    if buildings_parquet is not None and Path(buildings_parquet).is_file():
        bldg_asym, b_left, b_right = _compute_bilateral_canyon_duckdb(df, buildings_parquet)
        df["buildings_left"] = b_left
        df["buildings_right"] = b_right
        df["s_bldg_asym"] = np.round(bldg_asym, 4)
    else:
        df["buildings_left"] = 0
        df["buildings_right"] = 0
        df["s_bldg_asym"] = 0.0

    df = compute_street_morphometry(
        df,
        roads_gdf=r,
        buildings_parquet=buildings_parquet,
        target_canyon_width_m=15.0,
        canyon_sigma_m=6.0,
        target_junc_angle_deg=90.0,
    )
    # Distance from mid-alley to nearest uphill cross-street (40-110 m sweet spot)
    half_len = np.clip(df["length_m"].astype(float) * 0.5, 25.0, 140.0)
    df["s_mouth_dist"] = np.round(np.exp(-((half_len - 75.0) ** 2) / (2.0 * 35.0 ** 2)), 4)

    if named_roads_gdf is not None:
        df["name"] = _attach_nearest_road_names(df, named_roads_gdf)

    return df.reset_index(drop=True)


def _strict_green_exg(bgr: np.ndarray) -> float:
    """Non-saturating green tree-canopy fraction (excludes dark asphalt & warm walls)."""
    if bgr is None or bgr.size == 0:
        return 0.0
    f = bgr.astype(np.float32) / 255.0
    b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    exg = 2.0 * g - r - b
    mask = (exg > 0.14) & (g > r + 0.03) & (g > b + 0.02) & (g > 0.15)
    return float(np.clip(np.mean(mask) * 3.0, 0.0, 1.0))


def _static_construction_cue(roi_bgr: np.ndarray) -> float:
    """Detect bright concrete/soil/blue-hoarding active construction texture on upper-right approach."""
    if roi_bgr is None or roi_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    f = roi_bgr.astype(np.float32) / 255.0
    b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    bare_concrete = (hsv[:, :, 2] >= 155) & (hsv[:, :, 1] <= 55) & ((2.0 * g - r - b) < 0.04)
    blue_hoard = (b > r + 0.08) & (hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 65)
    return float(np.clip(np.mean(bare_concrete | blue_hoard) * 3.5, 0.0, 1.0))


def _strict_canopy_continuity(rot_bgr: np.ndarray) -> float:
    """Non-saturating row-wise green canopy continuity along the left-curb strip."""
    if rot_bgr is None or rot_bgr.size == 0:
        return 0.0
    h, w = rot_bgr.shape[:2]
    strip = rot_bgr[int(0.15 * h) : int(0.85 * h), int(0.20 * w) : int(0.48 * w)]
    if strip.size == 0:
        return 0.0
    f = strip.astype(np.float32) / 255.0
    b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    exg = 2.0 * g - r - b
    mask = (exg > 0.14) & (g > r + 0.03) & (g > b + 0.02) & (g > 0.15)
    row_frac = np.mean(mask, axis=1)
    return float(np.mean(row_frac > 0.08))


def _score_oriented_stack(epochs: dict[str, np.ndarray | None], az_deg: float) -> dict[str, float]:
    """Score a single travel orientation (az_deg) across all available satellite epochs."""
    latest = epochs.get("esri_2025")
    if latest is None or latest.size == 0:
        return {
            "strict_left_canopy": 0.0,
            "strict_right_canopy": 0.0,
            "canopy_asym": 0.0,
            "strict_canopy_cont": 0.0,
            "wb_right_change": 0.0,
            "wb_asym": 0.0,
            "bing_yandex_asym": 0.0,
            "right_multi_change": 0.0,
            "left_multi_change": 0.0,
            "right_vs_left_div": 0.0,
            "lower_right_stability": 0.5,
            "static_const_right": 0.0,
        }

    rot_l = rotate_patch_uphill(latest, az_deg)
    h, w = rot_l.shape[:2]
    y_top, y_mid, y_bot = int(0.10 * h), int(0.72 * h), int(0.95 * h)
    lx1, lx2 = int(0.18 * w), int(0.46 * w)
    rx1, rx2 = int(0.54 * w), int(0.85 * w)

    s_lc = _strict_green_exg(rot_l[y_top:y_bot, lx1:lx2])
    s_rc = _strict_green_exg(rot_l[y_top:y_bot, rx1:rx2])
    c_asym = float(np.clip(s_lc - 0.5 * s_rc, 0.0, 1.0))
    s_cc = _strict_canopy_continuity(rot_l)
    st_con = _static_construction_cue(rot_l[y_top:y_mid, rx1:rx2])

    wb_r_list: list[float] = []
    wb_l_list: list[float] = []
    xy_r_list: list[float] = []
    xy_l_list: list[float] = []
    lr_stabs: list[float] = []

    for k in ("wb_2021", "wb_2023", "wb_2024", "bing_19", "yandex_18"):
        ep = epochs.get(k)
        if ep is None or ep.size == 0:
            continue
        if ep.shape[:2] != (h, w):
            ep = cv2.resize(ep, (w, h), interpolation=cv2.INTER_LINEAR)
        rot_ep = rotate_patch_uphill(ep, az_deg)
        rc_s, _, _ = _shadow_free_structural_diff(rot_ep[y_top:y_mid, rx1:rx2], rot_l[y_top:y_mid, rx1:rx2])
        lc_s, _, _ = _shadow_free_structural_diff(rot_ep[y_top:y_mid, lx1:lx2], rot_l[y_top:y_mid, lx1:lx2])
        if k.startswith("wb_"):
            wb_r_list.append(rc_s)
            wb_l_list.append(lc_s)
            low_r, _, _ = _shadow_free_structural_diff(rot_ep[y_mid:y_bot, rx1:rx2], rot_l[y_mid:y_bot, rx1:rx2])
            lr_stabs.append(float(math.exp(-low_r / 45.0)))
        else:
            xy_r_list.append(rc_s)
            xy_l_list.append(lc_s)

    wb_r_max = max(wb_r_list) if wb_r_list else 0.0
    wb_l_max = max(wb_l_list) if wb_l_list else 0.0
    wb_right_norm = float(np.clip(wb_r_max / 70.0, 0.0, 1.0))
    wb_asym = float((wb_r_max - wb_l_max) / max(wb_r_max + wb_l_max, 1.0)) if wb_r_list else 0.0

    xy_r_max = max(xy_r_list) if xy_r_list else 0.0
    xy_l_max = max(xy_l_list) if xy_l_list else 0.0
    xy_asym = float((xy_r_max - xy_l_max) / max(xy_r_max + xy_l_max, 1.0)) if xy_r_list else 0.0
    lr_stab = float(np.mean(lr_stabs)) if lr_stabs else 0.5

    return {
        "strict_left_canopy": round(s_lc, 4),
        "strict_right_canopy": round(s_rc, 4),
        "canopy_asym": round(c_asym, 4),
        "strict_canopy_cont": round(s_cc, 4),
        "wb_right_change": round(wb_right_norm, 4),
        "wb_asym": round(wb_asym, 4),
        "bing_yandex_asym": round(xy_asym, 4),
        "right_multi_change": round(wb_right_norm, 4),
        "left_multi_change": round(float(np.clip(wb_l_max / 70.0, 0.0, 1.0)), 4),
        "right_vs_left_div": round(wb_asym, 4),
        "lower_right_stability": round(lr_stab, 4),
        "static_const_right": round(st_con, 4),
    }


def score_micro_zone_alleys(
    micro_df: pd.DataFrame,
    cache_dir: str | Path = Path("data/tile_cache"),
    listing_scores: dict[str, dict[str, Any]] | None = None,
    cluster_priors: dict[int, float] | None = None,
    epochs_fn: Callable[[float, float], dict[str, np.ndarray | None]] | None = None,
) -> pd.DataFrame:
    """Score every alley in the 500 m micro-zone on multi-epoch directional construction & canopy."""
    if micro_df is None or micro_df.empty:
        return pd.DataFrame()

    fetcher = epochs_fn or (lambda la, lo: fetch_multi_epoch_stack(la, lo, zoom=19, out_px=256, radius_m=65.0, cache_dir=cache_dir))
    rows: list[dict[str, Any]] = []

    for _, row in micro_df.iterrows():
        rec = row.to_dict()
        la, lo = float(rec["lat"]), float(rec["lon"])
        az = float(rec["az_uphill_deg"])
        ln = float(rec.get("length_m", 120.0))
        ala, alo = _uphill_approach_point(la, lo, az, ln)
        rec["app_lat"] = ala
        rec["app_lon"] = alo

        epochs = fetcher(ala, alo)
        best_az = az
        best_m = _score_oriented_stack(epochs, az)

        # For gentle alleys (< 2.5% grade), also test opposite orientation
        if float(rec.get("mean_grade_pct", 5.0)) < 2.5:
            opp_az = (az + 180.0) % 360.0
            opp_la, opp_lo = _uphill_approach_point(la, lo, opp_az, ln)
            opp_epochs = fetcher(opp_la, opp_lo) if (opp_la, opp_lo) != (ala, alo) else epochs
            opp_m = _score_oriented_stack(opp_epochs, opp_az)
            if (opp_m["wb_right_change"] + opp_m["strict_left_canopy"]) > (best_m["wb_right_change"] + best_m["strict_left_canopy"]):
                best_az = opp_az
                best_m = opp_m
                rec["app_lat"], rec["app_lon"] = opp_la, opp_lo

        rec["eval_az_deg"] = round(best_az, 1)
        rec.update(best_m)

        # Bilateral residential canyon gate (prevents 0-building park/highway edges from getting s_bldg_asym=1.0)
        b_l = int(rec.get("buildings_left", 2))
        b_r = int(rec.get("buildings_right", 2))
        if b_l >= 2 and b_r >= 2:
            bilat_factor = 1.0
        elif b_l >= 1 and b_r >= 1:
            bilat_factor = 0.55
        else:
            bilat_factor = 0.15
        s_bldg_asym_eff = float(rec.get("s_bldg_asym", 0.0)) * bilat_factor
        rec["s_bldg_asym_eff"] = round(s_bldg_asym_eff, 4)

        cid = int(rec.get("cluster_id", 1))
        c_prior = float(cluster_priors[cid]) if (cluster_priors and cid in cluster_priors) else (1.0 / (0.85 + 0.15 * cid))
        rec["s_cluster_prior"] = round(c_prior, 4)

        fid = str(rec.get("feature_id", ""))
        l_info = (listing_scores or {}).get(fid, {})
        l_score = float(l_info.get("listing_match_score", 0.0))
        rec["listing_match_score"] = round(l_score, 4)
        rec["listing_match_detail"] = str(l_info.get("detail", ""))

        wb_asym_norm = 0.5 * (best_m["wb_asym"] + 1.0)
        xy_asym_norm = 0.5 * (best_m["bing_yandex_asym"] + 1.0)
        s_micro = (
            0.18 * s_bldg_asym_eff
            + 0.18 * float(rec.get("s_morphometry", 0.0))
            + 0.18 * c_prior
            + 0.08 * float(rec.get("s_slope", 0.5))
            + 0.06 * float(rec.get("s_mouth_dist", 0.5))
            + 0.10 * best_m["strict_left_canopy"]
            + 0.06 * best_m["strict_canopy_cont"]
            + 0.06 * best_m["wb_right_change"]
            + 0.05 * wb_asym_norm
            + 0.05 * xy_asym_norm
            + 0.05 * best_m["static_const_right"]
            + 0.08 * l_score
        )
        rec["s_micro"] = round(float(s_micro / 1.13), 4)
        rows.append(rec)

    return pd.DataFrame(rows).sort_values("s_micro", ascending=False).reset_index(drop=True)


def build_pareto_rrf_finalist_pool(
    scored_df: pd.DataFrame,
    max_pool: int = 30,
    top_micro: int = 12,
    top_wb: int = 12,
    top_topo: int = 10,
    require_bilateral_canyon: bool = True,
    min_grade_pct: float = 2.0,
    max_canyon_width_m: float = 26.0,
) -> pd.DataFrame:
    """Zero-starvation RRF + Pareto Union finalist pool (N <= 30) before Stage 5."""
    if scored_df is None or scored_df.empty:
        return pd.DataFrame()

    df = scored_df.copy().reset_index(drop=True)
    if "feature_id" not in df.columns:
        df["feature_id"] = [f"f_{i}" for i in range(len(df))]

    if require_bilateral_canyon:
        mask = pd.Series(True, index=df.index)
        if "buildings_left" in df.columns and "buildings_right" in df.columns:
            bl = df["buildings_left"].astype(float)
            br = df["buildings_right"].astype(float)
            mask &= (bl >= 1) & (br >= 1) & ((bl + br) >= 3)
        if "canyon_width_m" in df.columns:
            mask &= df["canyon_width_m"].astype(float) <= max_canyon_width_m
        if "mean_grade_pct" in df.columns:
            mask &= df["mean_grade_pct"].astype(float) >= min_grade_pct
        if int(mask.sum()) >= min(max_pool, len(df)):
            df = df[mask].copy().reset_index(drop=True)

    # Rank 1: s_micro
    r_micro = df["s_micro"].astype(float).rank(ascending=False, method="min") if "s_micro" in df.columns else pd.Series(np.arange(1, len(df) + 1), index=df.index)
    # Rank 2: wb_right_change
    r_wb = df["wb_right_change"].astype(float).rank(ascending=False, method="min") if "wb_right_change" in df.columns else pd.Series(np.arange(1, len(df) + 1), index=df.index)
    # Rank 3: micro_topology / parcel concentration proxy
    if "s_micro_topology" in df.columns:
        topo_score = df["s_micro_topology"].astype(float)
    else:
        wb_asym = 0.5 * (df["wb_asym"].astype(float) + 1.0) if "wb_asym" in df.columns else 0.5
        st_con = df["static_const_right"].astype(float) if "static_const_right" in df.columns else 0.0
        topo_score = 0.5 * wb_asym + 0.5 * st_con
    r_topo = topo_score.rank(ascending=False, method="min")

    df["rrf_score"] = np.round(
        (1.0 / (60.0 + r_micro)) + (1.0 / (60.0 + r_wb)) + (1.0 / (60.0 + r_topo)),
        6,
    )

    idx_micro = list(r_micro.nsmallest(min(top_micro, len(df))).index)
    idx_wb = list(r_wb.nsmallest(min(top_wb, len(df))).index)
    idx_topo = list(r_topo.nsmallest(min(top_topo, len(df))).index)

    seen_fids: set[str] = set()
    union_idxs: list[int] = []
    # Interleave Pareto fronts so all three axes are represented before capping at max_pool
    for i in range(max(len(idx_micro), len(idx_wb), len(idx_topo))):
        for grp in (idx_micro, idx_wb, idx_topo):
            if i < len(grp):
                idx = grp[i]
                fid = str(df.at[idx, "feature_id"])
                if fid not in seen_fids:
                    seen_fids.add(fid)
                    union_idxs.append(idx)
                    if len(union_idxs) >= max_pool:
                        break
        if len(union_idxs) >= max_pool:
            break

    pool = df.loc[union_idxs].sort_values("rrf_score", ascending=False).head(max_pool).reset_index(drop=True)
    return pool
