"""1D Along-Track Spatial Barcode & Subsequence DTW Matcher (100% global core).

Samples every 5 meters along each candidate alley in the uphill direction to build a
6-channel 1D Spatial Barcode:
  (left_setback_m, right_setback_m, left_canopy_exg, right_canopy_exg,
   right_parcel_delta, left_parcel_delta)
and aligns the ordered street-facing video sequence via subsequence DTW / sliding
normalized correlation, returning seq_match_score and the exact 10 m sub-segment
coordinate (best_lat, best_lon).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import duckdb
import numpy as np
import pandas as pd
import pyproj
from scipy.spatial import cKDTree

from sina_osint.core.bare_earth_terrain import local_utm_epsg
from sina_osint.core.multitemporal_change import rotate_patch_uphill
from sina_osint.core.video_geometry import _sidewalk_cue_scores


def _meters_to_px(
    along_m: float,
    across_m: float,
    out_px: int = 256,
    radius_m: float = 65.0,
) -> tuple[int, int]:
    half = out_px * 0.5
    sc = half / max(radius_m, 1.0)
    px_x = int(round(half + across_m * sc))
    px_y = int(round(half - along_m * sc))
    return px_x, px_y


def _strip_exg(rot_bgr: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> float:
    h, w = rot_bgr.shape[:2]
    yy0, yy1 = max(0, min(h, y0)), max(0, min(h, y1))
    xx0, xx1 = max(0, min(w, x0)), max(0, min(w, x1))
    if yy1 <= yy0 or xx1 <= xx0:
        return 0.0
    sub = rot_bgr[yy0:yy1, xx0:xx1]
    f = sub.astype(np.float32) / 255.0
    b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    exg = 2.0 * g - r - b
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    mask = (exg > 0.11) & (g > r + 0.02) & (g > b + 0.01) & (hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 35)
    return float(np.clip(np.mean(mask) * 3.0, 0.0, 1.0))


def _strip_delta(rot_before: np.ndarray, rot_after: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> float:
    h, w = rot_after.shape[:2]
    yy0, yy1 = max(0, min(h, y0)), max(0, min(h, y1))
    xx0, xx1 = max(0, min(w, x0)), max(0, min(w, x1))
    if yy1 <= yy0 or xx1 <= xx0:
        return 0.0
    sb = rot_before[yy0:yy1, xx0:xx1]
    sa = rot_after[yy0:yy1, xx0:xx1]
    hb = cv2.cvtColor(sb, cv2.COLOR_BGR2HSV)
    ha = cv2.cvtColor(sa, cv2.COLOR_BGR2HSV)
    valid = (hb[:, :, 2] >= 65) & (ha[:, :, 2] >= 65)
    if np.sum(valid) < 8:
        return 0.0
    lb = cv2.cvtColor(sb, cv2.COLOR_BGR2LAB).astype(np.float32)
    la = cv2.cvtColor(sa, cv2.COLOR_BGR2LAB).astype(np.float32)
    diff = (np.abs(la[:, :, 1] - lb[:, :, 1]) + np.abs(la[:, :, 2] - lb[:, :, 2])) * 0.65 + np.abs(
        la[:, :, 0] - lb[:, :, 0]
    ) * 0.40
    return float(np.clip(np.percentile(diff[valid], 85) / 70.0, 0.0, 1.0))


def _query_building_xy(
    lat: float,
    lon: float,
    buildings_parquet: str | Path | None,
    utm_epsg: int,
    search_m: float = 95.0,
) -> tuple[np.ndarray, cKDTree | None]:
    if buildings_parquet is None or not Path(buildings_parquet).is_file():
        return np.empty((0, 2), dtype=np.float64), None
    dlat = search_m / 110574.0
    dlon = search_m / (111320.0 * max(0.2, math.cos(math.radians(lat))))
    bldg_p = str(Path(buildings_parquet).as_posix())
    con = duckdb.connect()
    try:
        con.execute("LOAD spatial;")
        rows = con.execute(
            f"""
            SELECT ST_X(ST_Centroid(geometry)) AS lon,
                   ST_Y(ST_Centroid(geometry)) AS lat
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
    if not rows:
        return np.empty((0, 2), dtype=np.float64), None
    arr = np.asarray(rows, dtype=np.float64)
    tf = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
    ux, uy = tf.transform(arr[:, 0], arr[:, 1])
    pts = np.column_stack([np.asarray(ux, dtype=np.float64), np.asarray(uy, dtype=np.float64)])
    return pts, cKDTree(pts)


def build_candidate_spatial_barcode(
    lat: float,
    lon: float,
    az_deg: float,
    length_m: float,
    epochs: dict[str, np.ndarray | None],
    buildings_parquet: str | Path | None = None,
    step_m: float = 5.0,
    radius_m: float = 65.0,
) -> dict[str, Any]:
    """Sample every 5 m along the candidate in the uphill direction -> (M, 6) barcode."""
    span_m = float(np.clip(length_m, 25.0, 120.0))
    half_span = 0.5 * span_m
    stations_m = np.arange(-half_span, half_span + 0.5 * step_m, step_m, dtype=np.float64)
    if stations_m.size < 4:
        stations_m = np.linspace(-half_span, half_span, 5, dtype=np.float64)

    az_rad = math.radians(az_deg)
    fx, fy = math.sin(az_rad), math.cos(az_rad)
    px_u, py_u = math.cos(az_rad), -math.sin(az_rad)

    utm_epsg = local_utm_epsg(lon, lat)
    tf_fwd = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
    tf_inv = pyproj.Transformer.from_crs(f"EPSG:{utm_epsg}", "EPSG:4326", always_xy=True)
    rx, ry = tf_fwd.transform(lon, lat)

    st_ux = rx + stations_m * fx
    st_uy = ry + stations_m * fy
    st_lon, st_lat = tf_inv.transform(st_ux, st_uy)
    station_lats = np.asarray(st_lat, dtype=np.float64)
    station_lons = np.asarray(st_lon, dtype=np.float64)

    bldg_pts, bldg_tree = _query_building_xy(lat, lon, buildings_parquet, utm_epsg, search_m=half_span + 35.0)

    latest = epochs.get("esri_2025")
    rot_latest = rotate_patch_uphill(latest, az_deg) if latest is not None and latest.size > 0 else None
    prior_rots: list[np.ndarray] = []
    if rot_latest is not None:
        h, w = rot_latest.shape[:2]
        wb_keys = [k for k in ("wb_2024", "wb_2023", "wb_2021") if epochs.get(k) is not None and epochs.get(k).size > 0]
        use_keys = wb_keys if wb_keys else [k for k in ("bing_19", "yandex_18") if epochs.get(k) is not None and epochs.get(k).size > 0]
        for k in use_keys:
            ep = epochs.get(k)
            if ep is not None and ep.size > 0:
                if ep.shape[:2] != (h, w):
                    ep = cv2.resize(ep, (w, h), interpolation=cv2.INTER_LINEAR)
                prior_rots.append(rotate_patch_uphill(ep, az_deg))

    M = len(stations_m)
    barcode = np.zeros((M, 6), dtype=np.float32)

    for i, s_m in enumerate(stations_m):
        # 1. Left & right building setbacks (m)
        l_sb, r_sb = 12.0, 12.0
        if bldg_tree is not None:
            sx, sy = float(st_ux[i]), float(st_uy[i])
            idxs = bldg_tree.query_ball_point([sx, sy], r=28.0)
            l_min, r_min = 24.0, 24.0
            for bi in idxs:
                dx = bldg_pts[bi, 0] - sx
                dy = bldg_pts[bi, 1] - sy
                along = dx * fx + dy * fy
                across = dx * px_u + dy * py_u
                if abs(along) <= 5.0:
                    if across < -2.0:
                        l_min = min(l_min, abs(across))
                    elif across > 2.0:
                        r_min = min(r_min, abs(across))
            l_sb, r_sb = l_min, r_min
        barcode[i, 0] = float(np.clip(l_sb / 24.0, 0.0, 1.0))
        barcode[i, 1] = float(np.clip(r_sb / 24.0, 0.0, 1.0))

        # 2. Left/right canopy ExG & right/left parcel delta in 10 m window around s_m
        if rot_latest is not None:
            h, w = rot_latest.shape[:2]
            _, y1 = _meters_to_px(s_m - 5.0, 0.0, out_px=w, radius_m=radius_m)
            _, y0 = _meters_to_px(s_m + 5.0, 0.0, out_px=w, radius_m=radius_m)
            lx0, _ = _meters_to_px(s_m, -14.0, out_px=w, radius_m=radius_m)
            lx1, _ = _meters_to_px(s_m, -4.0, out_px=w, radius_m=radius_m)
            rx0, _ = _meters_to_px(s_m, 4.0, out_px=w, radius_m=radius_m)
            rx1, _ = _meters_to_px(s_m, 14.0, out_px=w, radius_m=radius_m)
            barcode[i, 2] = _strip_exg(rot_latest, min(y0, y1), max(y0, y1), min(lx0, lx1), max(lx0, lx1))
            barcode[i, 3] = _strip_exg(rot_latest, min(y0, y1), max(y0, y1), min(rx0, rx1), max(rx0, rx1))

            if prior_rots:
                prx0, _ = _meters_to_px(s_m, 4.0, out_px=w, radius_m=radius_m)
                prx1, _ = _meters_to_px(s_m, 24.0, out_px=w, radius_m=radius_m)
                plx0, _ = _meters_to_px(s_m, -24.0, out_px=w, radius_m=radius_m)
                plx1, _ = _meters_to_px(s_m, -4.0, out_px=w, radius_m=radius_m)
                barcode[i, 4] = max(
                    _strip_delta(pr, rot_latest, min(y0, y1), max(y0, y1), min(prx0, prx1), max(prx0, prx1))
                    for pr in prior_rots
                )
                barcode[i, 5] = max(
                    _strip_delta(pr, rot_latest, min(y0, y1), max(y0, y1), min(plx0, plx1), max(plx0, plx1))
                    for pr in prior_rots
                )

    return {
        "barcode": barcode,
        "stations_m": stations_m,
        "station_lats": station_lats,
        "station_lons": station_lons,
    }


def extract_video_spatial_sequence(
    raw_frames: list[np.ndarray],
    enh_frames: list[np.ndarray],
) -> np.ndarray:
    """Extract ordered (T, 6) spatial cue sequence from surviving street-facing frames."""
    n = min(len(raw_frames), len(enh_frames))
    if n == 0:
        return np.zeros((0, 6), dtype=np.float32)

    seq: list[list[float]] = []
    for i in range(n):
        raw = raw_frames[i]
        enh = enh_frames[i]
        sc = _sidewalk_cue_scores(raw, enh)
        h, w = enh.shape[:2]
        gray = cv2.cvtColor(enh, cv2.COLOR_BGR2GRAY)
        # Left vs right facade/setback openness proxy (lower upper-corner edge density -> wider setback)
        l_open = 1.0 - float(np.clip(np.mean(cv2.Canny(gray[: int(0.6 * h), : int(0.4 * w)], 60, 150) > 0) * 4.0, 0.0, 1.0))
        r_open = 1.0 - float(np.clip(np.mean(cv2.Canny(gray[: int(0.6 * h), int(0.6 * w) :], 60, 150) > 0) * 4.0, 0.0, 1.0))
        seq.append(
            [
                l_open,
                r_open,
                float(sc["canopy_left"]),
                float(sc["canopy_right"]),
                float(sc["scaffold_right"]),
                float(sc["scaffold_left"]),
            ]
        )
    return np.asarray(seq, dtype=np.float32)


def _contrast_feature(vec6: np.ndarray) -> np.ndarray:
    """Project 6-ch (L_sb, R_sb, L_exg, R_exg, R_chg, L_chg) into signed directional contrast."""
    l_sb, r_sb, l_exg, r_exg, r_chg, l_chg = [float(x) for x in vec6[:6]]
    return np.array(
        [
            l_sb - r_sb,      # setback asymmetry
            l_exg - r_exg,    # canopy asymmetry (left > right => positive)
            r_chg - l_chg,    # construction asymmetry (right > left => positive)
            l_exg,            # left canopy strength
            r_chg,            # right construction strength
        ],
        dtype=np.float64,
    )


def _contrast_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Bounded directional contrast similarity in [0, 1] (separates true vs mirrored alleys)."""
    fa = _contrast_feature(a)
    fb = _contrast_feature(b)
    # Weighted L1 distance across signed asymmetry + directional magnitude
    weights = np.array([0.8, 1.8, 1.8, 1.0, 1.0], dtype=np.float64)
    l1 = float(np.sum(weights * np.abs(fa - fb)) / np.sum(weights))
    return float(np.clip(1.0 - 0.75 * l1, 0.0, 1.0))


def match_sequence_dtw(
    video_seq: np.ndarray,
    candidate_barcode: np.ndarray,
    station_lats: np.ndarray,
    station_lons: np.ndarray,
    stations_m: np.ndarray | None = None,
) -> dict[str, Any]:
    """Subsequence DTW alignment of ordered video sequence along a candidate's 5 m barcode."""
    if video_seq is None or video_seq.size == 0 or candidate_barcode is None or candidate_barcode.size == 0:
        lat0 = float(station_lats[len(station_lats) // 2]) if len(station_lats) > 0 else 0.0
        lon0 = float(station_lons[len(station_lons) // 2]) if len(station_lons) > 0 else 0.0
        return {
            "seq_match_score": 0.5,
            "best_offset_m": 0.0,
            "best_start_idx": 0,
            "best_end_idx": 0,
            "best_lat": round(lat0, 6),
            "best_lon": round(lon0, 6),
        }

    T = len(video_seq)
    M = len(candidate_barcode)
    # Normalize paired symmetric channels jointly so L-vs-R asymmetry is preserved!
    v_norm = video_seq.copy()
    c_norm = candidate_barcode.copy()
    for ch_a, ch_b in ((0, 1), (2, 3), (4, 5)):
        if ch_b < v_norm.shape[1]:
            vmax = max(float(np.max(v_norm[:, ch_a])), float(np.max(v_norm[:, ch_b])))
            if vmax > 1e-4:
                v_norm[:, ch_a] /= vmax
                v_norm[:, ch_b] /= vmax
        if ch_b < c_norm.shape[1]:
            cmax = max(float(np.max(c_norm[:, ch_a])), float(np.max(c_norm[:, ch_b])))
            if cmax > 1e-4:
                c_norm[:, ch_a] /= cmax
                c_norm[:, ch_b] /= cmax

    # Subsequence DTW: free start in [0..M-1], free end in [0..M-1]
    cost = np.zeros((T, M), dtype=np.float64)
    for t in range(T):
        for m in range(M):
            sim = _contrast_similarity(v_norm[t], c_norm[m])
            cost[t, m] = 1.0 - sim

    dp = np.full((T, M), np.inf, dtype=np.float64)
    start_col = np.zeros((T, M), dtype=np.int32)
    dp[0, :] = cost[0, :]
    start_col[0, :] = np.arange(M, dtype=np.int32)

    stay_penalty = 0.12
    for t in range(1, T):
        for m in range(M):
            # Penalize staying at the same 5 m station so multi-frame clips progress along the alley
            cands = [(dp[t - 1, m] + stay_penalty, start_col[t - 1, m])]
            if m - 1 >= 0:
                cands.append((dp[t - 1, m - 1], start_col[t - 1, m - 1]))
            if m - 2 >= 0:
                cands.append((dp[t - 1, m - 2] + 0.05, start_col[t - 1, m - 2]))
            best_prev, best_sc = min(cands, key=lambda x: x[0])
            dp[t, m] = cost[t, m] + best_prev
            start_col[t, m] = best_sc

    best_end = int(np.argmin(dp[T - 1, :]))
    best_start = int(start_col[T - 1, best_end])
    mean_cost = float(dp[T - 1, best_end] / max(T, 1))
    seq_score = float(np.clip(1.0 - mean_cost, 0.0, 1.0))

    # 10 m sub-segment midpoint (center of aligned station span)
    mid_idx = int(round(0.5 * (best_start + best_end)))
    mid_idx = max(0, min(M - 1, mid_idx))
    best_lat = round(float(station_lats[mid_idx]), 6)
    best_lon = round(float(station_lons[mid_idx]), 6)
    best_off = float(stations_m[mid_idx]) if stations_m is not None and len(stations_m) == M else float((mid_idx - M // 2) * 5.0)

    return {
        "seq_match_score": round(seq_score, 4),
        "best_offset_m": round(best_off, 1),
        "best_start_idx": best_start,
        "best_end_idx": best_end,
        "best_lat": best_lat,
        "best_lon": best_lon,
    }


def render_barcode_dtw_sheet(
    ranked_df: pd.DataFrame,
    barcode_results: dict[str, dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Render 02_V10_BARCODE_DTW_TOP10.png visualizing 6-channel barcodes & DTW sub-segments."""
    pw, ph = 340, 210
    cols = 5
    cards: list[np.ndarray] = []

    for idx, row in ranked_df.head(10).iterrows():
        fid = str(row.get("feature_id", f"f_{idx}"))
        br = barcode_results.get(fid, {})
        bc = br.get("barcode")
        card = np.full((ph, pw, 3), 18, dtype=np.uint8)

        cv2.rectangle(card, (0, 0), (pw, 30), (10, 14, 20), -1)
        s5 = float(row.get("stage5_score", 0.0))
        dtw_s = float(row.get("seq_match_score", 0.5))
        hdr = f"#{idx+1} s5={s5:.3f} dtw={dtw_s:.3f} off={row.get('best_offset_m', 0.0):+.0f}m"
        cv2.putText(card, hdr[:42], (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 180), 1, cv2.LINE_AA)

        if isinstance(bc, np.ndarray) and bc.size > 0:
            # Render 6-channel barcode heatmap (6 rows x M cols)
            bc_vis = np.clip(bc.T * 255.0, 0, 255).astype(np.uint8)
            bc_rs = cv2.resize(bc_vis, (pw - 24, 108), interpolation=cv2.INTER_NEAREST)
            bc_col = cv2.applyColorMap(bc_rs, cv2.COLORMAP_VIRIDIS)
            card[42:150, 12 : pw - 12] = bc_col

            M = bc.shape[0]
            s_i = int(br.get("best_start_idx", 0))
            e_i = int(br.get("best_end_idx", M - 1))
            x0 = 12 + int((s_i / max(M, 1)) * (pw - 24))
            x1 = 12 + int(((e_i + 1) / max(M, 1)) * (pw - 24))
            cv2.rectangle(card, (x0, 40), (max(x0 + 4, x1), 152), (0, 255, 255), 2)

        ch_lbl = "Ch: L_sb | R_sb | L_exg | R_exg | R_chg | L_chg"
        cv2.putText(card, ch_lbl, (10, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (190, 210, 225), 1, cv2.LINE_AA)
        meta_lbl = f"5A={row.get('llr_5a', 0.0):+.2f} 5B={row.get('llr_5b', 0.0):+.2f} 5C={row.get('llr_5c', 0.0):+.2f} 5E={row.get('llr_5e', 0.0):+.2f}"
        cv2.putText(card, meta_lbl, (10, 192), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (230, 230, 230), 1, cv2.LINE_AA)
        cards.append(card)

    while len(cards) < 10:
        cards.append(np.full((ph, pw, 3), 18, dtype=np.uint8))

    sheet = np.vstack([np.hstack(cards[:cols]), np.hstack(cards[cols:10])])
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), sheet)
    return out_p
