"""Global automated Mode B rooftop geometric resection bridge (100% global core module).

ZERO oracle / ground-truth reads. ZERO hardcoded city coordinates or filenames.
When `--mode auto` receives `rooftop_panoramic` view(s) with a tight, low-entropy
visual prior and local FABDEM terrain coverage, runs bounded horizon/DEM fitting
(using `run_urban_basin_dem_v2` whenever a local building-footprint parquet overlaps
the search bbox, or a lightweight numpy FABDEM skyline sweep otherwise).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sina_osint.core.camera_metrology import (
    detect_horizon_from_verticals,
    estimate_rooftop_parapet_azimuth_offset,
    score_polygon_orientation_alignment,
)
from sina_osint.core.evidential_board import haversine_m
from sina_osint.core.horizon_matcher import _check_local_fabdem_coverage, extract_sky_horizon_profile
from sina_osint.core.urban_basin_dem import load_merged_tall_buildings, run_urban_basin_dem_v2


def extract_multicue_sky_ridge(
    bgr: np.ndarray,
    background_mask: np.ndarray | None = None,
    n_bins: int = 64,
) -> dict[str, Any]:
    """Multi-cue LAB + vertical Sobel top-anchored sky-boundary ridge extractor.

    Replaces coarse global HSV thresholding by:
    1. Modeling sky color from the top 8% rows in perceptual CIE LAB space.
    2. Suppressing high-texture building/roof regions via gradient magnitude.
    3. Keeping only sky connected components anchored to the top border (`y <= 4`).
    4. Snapping each column's boundary locally (+/- 8 px) to the strongest vertical Sobel edge.
    5. Applying 1D median smoothing (`k=7`) to reject antennas/chimneys.
    """
    if bgr is None or bgr.size == 0:
        return {"ok": False, "reason": "empty_image", "method": "multicue_lab_sobel"}

    h, w = bgr.shape[:2]
    if min(h, w) < 48:
        return extract_sky_horizon_profile(bgr, background_mask=background_mask, n_bins=n_bins)

    scale = min(1.0, 640.0 / float(max(h, w)))
    sw = max(64, int(round(w * scale)))
    sh = max(48, int(round(h * scale)))
    work = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr

    mask = None
    if background_mask is not None and background_mask.shape[:2] == (h, w):
        mask = cv2.resize(background_mask, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0

    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB).astype(np.float32)
    top_h = max(4, int(round(sh * 0.08)))
    top_patch = lab[:top_h, :, :]
    sky_med = np.median(top_patch.reshape(-1, 3), axis=0)
    sky_mad = np.median(np.abs(top_patch.reshape(-1, 3) - sky_med), axis=0)
    # Per-channel robust scale (floored to handle uniform synthetic skies cleanly)
    sigma = np.maximum(sky_mad * 1.4826, np.array([18.0, 10.0, 12.0], dtype=np.float32))
    dist_lab = np.sqrt(np.sum(((lab - sky_med[None, None, :]) / (sigma[None, None, :] * 2.2)) ** 2, axis=2))

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gmag = cv2.GaussianBlur(np.hypot(gx, gy), (5, 5), 1.0)
    # Smooth sky cue: low LAB distance and low local texture/edge energy
    sky_raw = ((dist_lab <= 1.65) & (gmag <= 55.0) & (lab[:, :, 0] >= 75.0)).astype(np.uint8)
    if mask is not None:
        sky_raw = np.where(mask, sky_raw, 0).astype(np.uint8)

    # Keep only connected components anchored to the top border (y <= 4)
    k_clean = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    sky_raw = cv2.morphologyEx(sky_raw, cv2.MORPH_CLOSE, k_clean)
    n_labels, labels = cv2.connectedComponents(sky_raw, connectivity=4)
    top_labels = np.unique(labels[: min(5, sh), :])
    top_labels = top_labels[top_labels != 0]
    if top_labels.size == 0:
        return extract_sky_horizon_profile(bgr, background_mask=background_mask, n_bins=n_bins)

    sky_mask = np.isin(labels, top_labels)
    ridge_y = np.full(sw, np.nan, dtype=np.float32)
    gy_s = cv2.GaussianBlur(gy, (3, 3), 0.8)
    for x in range(sw):
        ys = np.where(sky_mask[:, x])[0]
        if ys.size < 4:
            continue
        y_base = int(ys[-1])
        if y_base >= sh - 2:
            continue
        lo_y = max(2, y_base - 8)
        hi_y = min(sh - 1, y_base + 8)
        col_g = gy_s[lo_y : hi_y + 1, x]
        if col_g.size > 0 and float(np.max(col_g)) >= 12.0:
            y_snap = lo_y + int(np.argmax(col_g))
        else:
            y_snap = y_base
        ridge_y[x] = float(y_snap) / float(sh)

    valid = np.isfinite(ridge_y)
    valid_frac = float(np.mean(valid))
    if valid_frac < 0.35:
        fb = extract_sky_horizon_profile(bgr, background_mask=background_mask, n_bins=n_bins)
        fb.setdefault("method", "hsv_fallback")
        return fb

    xs_valid = np.where(valid)[0]
    interp = np.interp(np.arange(sw), xs_valid, ridge_y[valid]).astype(np.float32)
    # 1D median filter (k=7) to reject rooftop antennas / chimneys
    pad = 3
    padded = np.pad(interp, pad, mode="edge")
    smoothed = np.array([float(np.median(padded[i : i + 7])) for i in range(sw)], dtype=np.float32)

    bins = np.linspace(0, sw - 1, max(16, int(n_bins))).astype(int)
    profile = smoothed[bins]
    roughness = float(np.mean(np.abs(np.diff(profile))))
    span = float(np.max(profile) - np.min(profile))
    mean_y = float(np.mean(profile))

    return {
        "ok": True,
        "valid_frac": round(valid_frac, 3),
        "mean_y_norm": round(mean_y, 4),
        "ridge_span_norm": round(span, 4),
        "ridge_roughness": round(roughness, 5),
        "profile_norm": [round(float(v), 4) for v in profile],
        "method": "multicue_lab_sobel",
    }


def _safe_parquet_path(p: str | Path) -> str:
    """Resolve a Parquet path and reject SQL-metacharacter injection filenames."""
    rp = Path(p).resolve()
    name = rp.name
    if "\x00" in name or ";" in name or "--" in name or "/*" in name or "*/" in name:
        raise ValueError(f"Unsafe parquet filename rejected: {name!r}")
    return rp.as_posix()


def _score_hits_with_parapet_vp(
    hits: list[dict[str, Any]],
    bldg_pq: Path | None,
    parapet_vp: dict[str, Any],
) -> list[dict[str, Any]]:
    """Re-rank DEM hits using building-polygon parapet vanishing-point alignment (mod 90 deg)."""
    if not hits or bldg_pq is None or not bool(parapet_vp.get("ok", False)):
        return hits
    conf = float(parapet_vp.get("confidence", 0.0))
    rel_az = float(parapet_vp.get("rel_parapet_az_deg", 0.0))
    if conf < 0.25:
        return hits
    try:
        import duckdb
        from shapely import wkt as shapely_wkt
    except Exception:
        return hits

    con = duckdb.connect()
    try:
        con.execute("LOAD spatial;")
        pq_s = _safe_parquet_path(bldg_pq)
        scored: list[dict[str, Any]] = []
        for h in hits[:20]:
            hc = dict(h)
            la, lo = float(hc["lat"]), float(hc["lon"])
            az = float(hc.get("az", 0.0))
            ori_score = 0.0
            ori_err = 22.5
            try:
                row = con.execute(
                    "SELECT ST_AsText(geometry) FROM read_parquet(?) "
                    "WHERE bbox.xmax >= ? AND bbox.xmin <= ? "
                    "AND bbox.ymax >= ? AND bbox.ymin <= ? LIMIT 1",
                    [pq_s, lo - 0.0012, lo + 0.0012, la - 0.0010, la + 0.0010],
                ).fetchone()
                if row and row[0]:
                    poly = shapely_wkt.loads(str(row[0]))
                    ali = score_polygon_orientation_alignment(la, lo, az, rel_az, poly)
                    ori_score = float(ali.get("orientation_score", 0.0))
                    ori_err = float(ali.get("orientation_error_deg", 22.5))
            except Exception:
                pass
            rms = float(hc.get("rms", 99.0))
            hc["orientation_score"] = round(ori_score, 4)
            hc["orientation_error_deg"] = round(ori_err, 2)
            hc["combined_rms"] = round(max(0.0, rms - 1.2 * ori_score * conf), 3)
            scored.append(hc)
        scored.sort(key=lambda x: float(x.get("combined_rms", x.get("rms", 99.0))))
        return scored + list(hits[20:])
    finally:
        con.close()


def _parse_bbox_str(bbox: str | None) -> tuple[float, float, float, float] | None:
    if not bbox:
        return None
    try:
        parts = [float(x.strip()) for x in bbox.split(",")]
        if len(parts) != 4:
            return None
        w, s, e, n = parts
        if not all(math.isfinite(v) for v in (w, s, e, n)) or w >= e or s >= n:
            return None
        return (w, s, e, n)
    except Exception:
        return None


def _discover_overlapping_buildings_parquet(
    bbox: tuple[float, float, float, float],
    search_dirs: tuple[Path, ...] = (Path("data"), Path("data/gba_lod1_cache")),
) -> Path | None:
    """Discover a local building-footprint Parquet whose bbox overlaps `bbox` (zero hardcoding)."""
    import duckdb

    w, s, e, n = bbox
    candidates: list[Path] = []
    for d in search_dirs:
        if d.is_dir():
            for p in sorted(d.glob("*.parquet")):
                nm = p.name.lower()
                if "exclusion" in nm or "road" in nm or "named_micro" in nm:
                    continue
                candidates.append(p)
    if not candidates:
        return None

    con = duckdb.connect()
    try:
        con.execute("LOAD spatial;")
        best_path: Path | None = None
        best_count = 0
        for p in candidates:
            try:
                pq_s = _safe_parquet_path(p)
                desc = con.execute("SELECT * FROM read_parquet(?) LIMIT 0", [pq_s]).description or []
                cols = {r[0] for r in desc}
                if "bbox" not in cols or "geometry" not in cols:
                    continue
                cnt_row = con.execute(
                    "SELECT COUNT(*) FROM read_parquet(?) "
                    "WHERE bbox.xmax >= ? AND bbox.xmin <= ? "
                    "AND bbox.ymax >= ? AND bbox.ymin <= ? LIMIT 1",
                    [pq_s, float(w), float(e), float(s), float(n)],
                ).fetchone()
                cnt = int(cnt_row[0]) if cnt_row else 0
                if cnt > best_count and cnt >= 200:
                    best_count = cnt
                    best_path = p
            except Exception:
                continue
        return best_path
    finally:
        con.close()


def _extract_skyline_peak_xs(profile_norm: list[float] | None, max_peaks: int = 6) -> list[float]:
    """Extract normalized x positions in [0, 1] of prominent skyline peaks rising above local baseline."""
    if not profile_norm or len(profile_norm) < 16:
        return []
    arr = np.asarray(profile_norm, dtype=np.float32)
    n = arr.size
    win = max(5, min(11, (n // 8) | 1))
    half = win // 2
    padded = np.pad(arr, half, mode="edge")
    baseline = np.array([float(np.median(padded[i : i + win])) for i in range(n)], dtype=np.float32)
    # Smaller y_norm means higher skyward protrusion (building tower / ridge peak)
    prom = baseline - arr
    std_p = float(np.std(prom))
    if std_p < 1e-4:
        return []
    thr = max(0.015, 1.1 * std_p)
    peaks: list[tuple[float, float]] = []
    for i in range(1, n - 1):
        if prom[i] >= thr and prom[i] >= prom[i - 1] and prom[i] >= prom[i + 1]:
            peaks.append((float(prom[i]), float(i) / float(n - 1)))
    peaks.sort(key=lambda t: t[0], reverse=True)
    selected: list[float] = []
    for _, x_n in peaks:
        if all(abs(x_n - sx) >= 0.05 for sx in selected):
            selected.append(x_n)
        if len(selected) >= max_peaks:
            break
    return selected


def _score_hits_with_tall_buildings_and_parapet(
    hits: list[dict[str, Any]],
    bldg_pq: Path | None,
    search_bbox: tuple[float, float, float, float],
    parapet_vp: dict[str, Any],
    profile_norm: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Re-rank DEM hits using parapet VP (mod 90 deg) and tall-building skyline bearing alignment."""
    if not hits:
        return hits

    # First apply parapet VP orientation scoring if available
    vp_ok = bool(parapet_vp.get("ok", False))
    vp_conf = float(parapet_vp.get("confidence", 0.0)) if vp_ok else 0.0
    rel_az = float(parapet_vp.get("rel_parapet_az_deg", 0.0)) if vp_ok else 0.0

    # Load tall buildings once if a footprint parquet is available
    tall_bldgs: list[dict[str, Any]] = []
    peak_xs = _extract_skyline_peak_xs(profile_norm, max_peaks=6)
    if bldg_pq is not None and bldg_pq.is_file() and peak_xs:
        try:
            tall_bldgs = load_merged_tall_buildings(
                search_bbox, bldg_pq, min_height_m=35.0, min_floors=10
            )
        except Exception:
            tall_bldgs = []

    con = None
    shapely_wkt = None
    if bldg_pq is not None and bldg_pq.is_file() and vp_ok and vp_conf >= 0.25:
        try:
            import duckdb
            from shapely import wkt as _swkt

            shapely_wkt = _swkt
            con = duckdb.connect()
            con.execute("LOAD spatial;")
        except Exception:
            con = None

    try:
        pq_s = _safe_parquet_path(bldg_pq) if (bldg_pq is not None and con is not None) else ""
        scored: list[dict[str, Any]] = []
        for h in hits[:25]:
            hc = dict(h)
            la, lo = float(hc["lat"]), float(hc["lon"])
            az = float(hc.get("az", 0.0))
            hfov = float(hc.get("hfov", 55.0))
            half_fov = max(15.0, hfov * 0.5)

            ori_score = 0.0
            ori_err = 22.5
            if con is not None and shapely_wkt is not None and pq_s:
                try:
                    row = con.execute(
                        "SELECT ST_AsText(geometry) FROM read_parquet(?) "
                        "WHERE bbox.xmax >= ? AND bbox.xmin <= ? "
                        "AND bbox.ymax >= ? AND bbox.ymin <= ? LIMIT 1",
                        [pq_s, lo - 0.0012, lo + 0.0012, la - 0.0010, la + 0.0010],
                    ).fetchone()
                    if row and row[0]:
                        poly = shapely_wkt.loads(str(row[0]))
                        ali = score_polygon_orientation_alignment(la, lo, az, rel_az, poly)
                        ori_score = float(ali.get("orientation_score", 0.0))
                        ori_err = float(ali.get("orientation_error_deg", 22.5))
                except Exception:
                    pass

            # Project tall buildings in forward frustum (0.25..12 km) onto normalized x in [0, 1]
            tall_score = 0.0
            n_tall_in_fov = 0
            if tall_bldgs and peak_xs:
                m_lat = 110950.0
                m_lon = max(10000.0, 111320.0 * math.cos(math.radians(la)))
                proj_xs: list[float] = []
                for b in tall_bldgs:
                    dx = (float(b["lon"]) - lo) * m_lon
                    dy = (float(b["lat"]) - la) * m_lat
                    dist = math.hypot(dx, dy)
                    if dist < 250.0 or dist > 12000.0:
                        continue
                    brg = math.degrees(math.atan2(dx, dy)) % 360.0
                    daz = ((brg - az + 180.0) % 360.0) - 180.0
                    if abs(daz) <= half_fov:
                        n_tall_in_fov += 1
                        x_n = 0.5 + 0.5 * (math.tan(math.radians(daz)) / max(1e-3, math.tan(math.radians(half_fov))))
                        if 0.0 <= x_n <= 1.0:
                            proj_xs.append(x_n)
                if proj_xs:
                    # Fraction of detected skyline peaks matched within 0.06 normalized width
                    matched = 0
                    for px in peak_xs:
                        if any(abs(px - bx) <= 0.06 for bx in proj_xs):
                            matched += 1
                    tall_score = float(matched) / float(len(peak_xs))

            rms = float(hc.get("rms", 99.0))
            hc["orientation_score"] = round(ori_score, 4)
            hc["orientation_error_deg"] = round(ori_err, 2)
            hc["tall_bldg_score"] = round(tall_score, 4)
            hc["n_tall_in_fov"] = int(n_tall_in_fov)
            hc["combined_rms"] = round(max(0.0, rms - 1.5 * ori_score * vp_conf - 2.0 * tall_score), 3)
            scored.append(hc)

        scored.sort(key=lambda x: float(x.get("combined_rms", x.get("rms", 99.0))))
        return scored + list(hits[25:])
    finally:
        if con is not None:
            con.close()


def _estimate_local_elev_range(
    dem_tif: str | Path,
    bbox: tuple[float, float, float, float],
    bldg_pq: Path | None = None,
) -> tuple[float, float]:
    """Compute a dynamic urban elevation band (m) from building centroids inside `bbox` (or DEM percentiles)."""
    import rasterio
    from rasterio.windows import from_bounds

    w, s, e, n = bbox
    with rasterio.open(dem_tif) as ds:
        b = ds.bounds
        cw, cs, ce, cn = max(b.left, w), max(b.bottom, s), min(b.right, e), min(b.top, n)
        if cw >= ce or cs >= cn:
            return (-430.0, 4000.0)

        # Prefer building-centroid DEM elevations so mountain peaks do not clip out the urban basin
        if bldg_pq is not None and bldg_pq.is_file():
            try:
                import duckdb

                con = duckdb.connect()
                try:
                    rows = con.execute(
                        "SELECT (bbox.xmin + bbox.xmax) * 0.5 AS lon, "
                        "(bbox.ymin + bbox.ymax) * 0.5 AS lat "
                        "FROM read_parquet(?) "
                        "WHERE bbox.xmax >= ? AND bbox.xmin <= ? "
                        "AND bbox.ymax >= ? AND bbox.ymin <= ? "
                        "USING SAMPLE 500",
                        [_safe_parquet_path(bldg_pq), float(cw), float(ce), float(cs), float(cn)],
                    ).fetchall()
                finally:
                    con.close()
                if len(rows) >= 20:
                    samples = list(ds.sample([(float(r[0]), float(r[1])) for r in rows]))
                    vals_b = np.array([float(v[0]) for v in samples if np.isfinite(v[0])], dtype=np.float32)
                    if ds.nodata is not None:
                        vals_b = vals_b[vals_b != ds.nodata]
                    if vals_b.size >= 20:
                        lo = max(-430.0, float(np.percentile(vals_b, 20)) - 15.0)
                        hi = float(np.percentile(vals_b, 95)) + 40.0
                        if hi <= lo + 20.0:
                            hi = lo + 250.0
                        return (round(lo, 1), round(hi, 1))
            except Exception:
                pass

        win = from_bounds(cw, cs, ce, cn, transform=ds.transform)
        arr = ds.read(1, window=win).astype(np.float32)
        if ds.nodata is not None:
            arr = np.where(arr == ds.nodata, np.nan, arr)
        vals = arr[np.isfinite(arr)]
        if vals.size < 50:
            return (-430.0, 4000.0)
        lo = float(np.percentile(vals, 5))
        hi = float(np.percentile(vals, 75))
        if hi <= lo + 20.0:
            hi = lo + 250.0
        return (round(lo, 1), round(hi, 1))


def _lightweight_fabdem_skyline_sweep(
    dem_tif: str | Path,
    profile_norm: list[float],
    bbox: tuple[float, float, float, float],
    max_candidates: int = 3,
) -> list[dict[str, Any]]:
    """Lightweight numpy FABDEM ridge-correlation sweep when no building parquet is cached."""
    import rasterio
    from rasterio.windows import from_bounds

    w, s, e, n = bbox
    prof = np.asarray(profile_norm, dtype=np.float32)
    if prof.size < 16:
        return []
    n_samples = 33
    xs = np.linspace(0, prof.size - 1, n_samples)
    target_y = np.interp(xs, np.arange(prof.size), prof) * 640.0
    target_c = target_y - float(np.mean(target_y))
    t_std = float(np.std(target_c))
    if t_std < 2.0:
        return []

    with rasterio.open(dem_tif) as ds:
        b = ds.bounds
        cw, cs, ce, cn = max(b.left, w), max(b.bottom, s), min(b.right, e), min(b.top, n)
        if cw >= ce or cs >= cn:
            return []
        dem = ds.read(1, window=from_bounds(cw, cs, ce, cn, transform=ds.transform)).astype(np.float32)
        if ds.nodata is not None:
            dem = np.where(dem == ds.nodata, np.nan, dem)
        dh, dw = dem.shape
        if min(dh, dw) < 16:
            return []
        res_lon = (ce - cw) / dw
        res_lat = (cn - cs) / dh

    # Coarse 7x7 grid over bbox, 12 cardinal/intercardinal azimuths, multi-HFOV
    lats = np.linspace(cs + 0.02, cn - 0.02, 7)
    lons = np.linspace(cw + 0.02, ce - 0.02, 7)
    dists = np.linspace(1500.0, 14000.0, 14, dtype=np.float32)
    curv = (dists**2) / (2.0 * 6371000.0 * 1.15)
    u_norm = np.linspace(-1.0, 1.0, n_samples, dtype=np.float32)
    m_lat = 110950.0

    def _eval_point_az_hfov(la: float, lo: float, az: float, hfov: float) -> float | None:
        m_lon = max(10000.0, 111320.0 * math.cos(math.radians(float(la))))
        r0 = int(np.clip((cn - la) / res_lat, 0, dh - 1))
        c0 = int(np.clip((lo - cw) / res_lon, 0, dw - 1))
        z0 = float(dem[r0, c0])
        if not math.isfinite(z0):
            return None
        z_obs = z0 + 18.0
        f_px = 320.0 / math.tan(math.radians(hfov * 0.5))
        rel_az = np.rad2deg(np.arctan(u_norm * (320.0 / f_px)))
        col_az = np.deg2rad(az + rel_az)
        la_r = la + np.cos(col_az)[:, None] * dists[None, :] / m_lat
        lo_r = lo + np.sin(col_az)[:, None] * dists[None, :] / m_lon
        rr = np.clip(((cn - la_r) / res_lat).astype(np.int32), 0, dh - 1)
        cc = np.clip(((lo_r - cw) / res_lon).astype(np.int32), 0, dw - 1)
        el_r = np.nan_to_num(dem[rr, cc], nan=z0) - curv[None, :]
        ang_max = np.max((el_r - z_obs) / dists[None, :], axis=1)
        y_dem = 320.0 - f_px * ang_max
        y_c = y_dem - float(np.mean(y_dem))
        rms = float(np.sqrt(np.mean((y_c - target_c) ** 2)))
        return rms if math.isfinite(rms) else None

    hits: list[dict[str, Any]] = []
    for hfov in (48.0, 58.0, 68.0):
        for la in lats:
            for lo in lons:
                for az in range(0, 360, 30):
                    rms = _eval_point_az_hfov(float(la), float(lo), float(az), hfov)
                    if rms is not None:
                        hits.append(
                            {
                                "lat": round(float(la), 6),
                                "lon": round(float(lo), 6),
                                "az": float(az),
                                "hfov": float(hfov),
                                "rms": round(rms, 3),
                                "engine": "fabdem_sweep",
                            }
                        )
    hits.sort(key=lambda x: x["rms"])

    # Stage 2: local 5x5 + 10-deg azimuth refinement around top-2 coarse seeds
    refined: list[dict[str, Any]] = list(hits[:6])
    for seed in hits[:2]:
        sla, slo, saz, shfov = float(seed["lat"]), float(seed["lon"]), float(seed["az"]), float(seed["hfov"])
        for dla in np.linspace(-0.02, 0.02, 5):
            for dlo in np.linspace(-0.025, 0.025, 5):
                nla = float(np.clip(sla + dla, cs + 0.005, cn - 0.005))
                nlo = float(np.clip(slo + dlo, cw + 0.005, ce - 0.005))
                for daz in (-15.0, -5.0, 5.0, 15.0):
                    rms = _eval_point_az_hfov(nla, nlo, (saz + daz) % 360.0, shfov)
                    if rms is not None:
                        refined.append(
                            {
                                "lat": round(nla, 6),
                                "lon": round(nlo, 6),
                                "az": round((saz + daz) % 360.0, 1),
                                "hfov": shfov,
                                "rms": round(rms, 3),
                                "engine": "fabdem_sweep_refined",
                            }
                        )
    refined.sort(key=lambda x: x["rms"])
    return refined[:max_candidates]


def run_auto_mode_b_rooftop_resection(
    valid_entries: list[dict[str, Any]],
    visual_prior: dict[str, Any] | None,
    out_dir: Path,
    bbox: str | None = None,
    top_k: int = 300,
    enable_network: bool = True,
) -> dict[str, Any]:
    """Run bounded global Mode B rooftop DEM resection when visual prior is tight."""
    del enable_network  # reserved for future online GBA LoD1 fetch
    out: dict[str, Any] = {
        "ok": False,
        "engine": "none",
        "selected_view": None,
        "metrology": {},
        "n_hits": 0,
        "candidates": [],
    }
    if not valid_entries:
        return out

    # Step A: pick the best rooftop view with clear vertical horizon & non-flat sky ridge
    best_view: dict[str, Any] | None = None
    best_score = -1.0
    best_hor_meta: dict[str, Any] = {}
    best_prof: dict[str, Any] = {}
    best_parapet_vp: dict[str, Any] = {"ok": False, "rel_parapet_az_deg": 0.0, "confidence": 0.0}

    for entry in valid_entries:
        p = Path(str(entry.get("source", "")))
        if not p.is_file():
            continue
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            continue
        hor_meta = detect_horizon_from_verticals(bgr)
        prof = extract_multicue_sky_ridge(bgr, n_bins=64)
        span = float(prof.get("ridge_span_norm", 0.0))
        rough = float(prof.get("ridge_roughness", 0.0))
        vf = float(prof.get("valid_frac", 0.0))
        sc = (vf * min(span, 0.35)) / (1.0 + 15.0 * rough)
        pvp = estimate_rooftop_parapet_azimuth_offset(bgr)
        if float(pvp.get("confidence", 0.0)) > float(best_parapet_vp.get("confidence", 0.0)) and pvp.get("ok"):
            best_parapet_vp = pvp
        if prof.get("ok") and sc > best_score:
            best_score = sc
            best_view = entry
            best_hor_meta = hor_meta
            best_prof = prof
        elif best_view is None:
            best_view = entry
            best_hor_meta = hor_meta
            best_prof = prof

    if best_view is None:
        return out

    out["selected_view"] = Path(str(best_view.get("source", ""))).name
    out["metrology"] = {
        "ok": bool(best_hor_meta.get("ok", False)),
        "horizon_y_px": best_hor_meta.get("horizon_y_px"),
        "pitch_deg": best_hor_meta.get("pitch_deg"),
        "top_k": int(top_k),
        "dem_runner": run_urban_basin_dem_v2.__name__,
        "ridge_ok": bool(best_prof.get("ok", False)),
        "ridge_method": best_prof.get("method", "unknown"),
        "ridge_span_norm": float(best_prof.get("ridge_span_norm", 0.0)),
        "parapet_vp": best_parapet_vp,
    }

    # Strict decoy guard: only run terrain resection when visual prior is low-entropy & tight
    vp_ok = bool((visual_prior or {}).get("ok", False))
    vp_high_ent = bool((visual_prior or {}).get("is_high_entropy", True))
    vp_disp = float((visual_prior or {}).get("spatial_dispersion_km", 9999.0))
    vp_clusters = (visual_prior or {}).get("clusters") or []
    if not (vp_ok and not vp_high_ent and vp_disp <= 50.0 and vp_clusters):
        out["reason"] = "skipped_high_entropy_or_no_prior"
        return out

    if not best_prof.get("ok") or float(best_prof.get("ridge_span_norm", 0.0)) < 0.04:
        out["reason"] = "flat_or_missing_sky_ridge"
        return out

    vp_lat, vp_lon = float(vp_clusters[0]["lat"]), float(vp_clusters[0]["lon"])
    dem_tif = _check_local_fabdem_coverage(vp_lat, vp_lon)
    if not dem_tif:
        out["reason"] = "no_local_fabdem_tile"
        return out

    user_bbox = _parse_bbox_str(bbox)
    half_lat = max(0.06, min(0.11, (vp_disp / 111.0) * 1.15))
    half_lon = half_lat * 1.2
    search_bbox = user_bbox or (vp_lon - half_lon, vp_lat - half_lat, vp_lon + half_lon, vp_lat + half_lat)
    basin_bbox = (
        search_bbox[0] - 0.04,
        search_bbox[1] - 0.04,
        search_bbox[2] + 0.04,
        search_bbox[3] + 0.04,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ridge_path = out_dir / "auto_mode_b_ridge.json"
    prof_vals = best_prof.get("profile_norm") or []
    xs_640 = np.linspace(0.0, 639.0, len(prof_vals))
    pts = [[round(float(x), 1), round(float(y) * 640.0, 1)] for x, y in zip(xs_640, prof_vals)]
    ridge_path.write_text(json.dumps({"points": pts, "source": out["selected_view"]}), encoding="utf-8")

    bldg_pq = _discover_overlapping_buildings_parquet(search_bbox)
    raw_hits: list[dict[str, Any]] = []
    if bldg_pq is not None:
        try:
            elev_lo, elev_hi = _estimate_local_elev_range(dem_tif, search_bbox, bldg_pq=bldg_pq)
            dem_res = run_urban_basin_dem_v2(
                dem_tif=dem_tif,
                ridge_path=ridge_path,
                buildings_parquet=bldg_pq,
                bbox=search_bbox,
                basin_bbox=basin_bbox,
                elev_range_m=(elev_lo, elev_hi),
                min_basin_buildings=500,
                min_local_buildings_300m=3,
                min_fg_buildings_300m=1,
                max_coarse_rms=8.5,
                min_y_std=1.5,
            )
            raw_hits = list(dem_res.get("hits") or [])
            out["engine"] = "urban_basin_dem_v2"
            out["buildings_parquet"] = bldg_pq.name
            out["elev_range_m"] = [elev_lo, elev_hi]
            out["elapsed_s"] = dem_res.get("elapsed_s")
        except Exception as exc:
            out["urban_basin_error"] = type(exc).__name__

    if not raw_hits:
        try:
            raw_hits = _lightweight_fabdem_skyline_sweep(dem_tif, prof_vals, search_bbox, max_candidates=15)
            out["engine"] = "fabdem_skyline_sweep"
        except Exception as exc:
            out["sweep_error"] = type(exc).__name__

    if not raw_hits:
        out["reason"] = "no_surviving_dem_hits"
        return out

    # Re-rank top DEM hits with parapet VP (mod 90 deg) and tall-building skyline bearing alignment
    raw_hits = _score_hits_with_tall_buildings_and_parapet(
        raw_hits, bldg_pq, search_bbox, best_parapet_vp, profile_norm=prof_vals
    )

    # Check spatial consensus across top-3 hits for honest ambiguity gating
    top_h = raw_hits[:5]
    top_rms = float(top_h[0].get("rms", 99.0))
    tight_consensus = False
    if len(top_h) >= 2:
        d01 = haversine_m(float(top_h[0]["lat"]), float(top_h[0]["lon"]), float(top_h[1]["lat"]), float(top_h[1]["lon"]))
        tight_consensus = d01 <= 1500.0
    confident = top_rms <= 3.5 and tight_consensus and out["engine"] == "urban_basin_dem_v2"

    cands: list[dict[str, Any]] = []
    for i, h in enumerate(top_h[:3]):
        rms = float(h.get("rms", 99.0))
        fit_q = max(0.0, min(1.0, 1.0 - rms / 8.0))
        sc = round(min(0.84, 0.32 + 0.48 * fit_q) if confident else min(0.55, 0.25 + 0.25 * fit_q), 4)
        cand: dict[str, Any] = {
            "lat": round(float(h["lat"]), 6),
            "lon": round(float(h["lon"]), 6),
            "label": f"Mode B DEM #{i+1} (rms={rms:.2f}px, az={float(h.get('az', 0.0)):.0f}deg)",
            "source": "mode_b_dem",
            "verified_kind": "landmark" if confident else "",
            "n_clues": 1,
            "score": sc,
            "raw_lr": round(2.0 + 6.0 * fit_q, 2) if confident else 1.4,
            "ambiguous": not confident,
            "rms_px": round(rms, 3),
            "az_deg": round(float(h.get("az", 0.0)), 2),
            "hfov_deg": round(float(h.get("hfov", 55.0)), 2),
            "why": f"{out['engine']}(rms={rms:.2f}px, tight={tight_consensus})",
        }
        if "orientation_score" in h:
            cand["orientation_score"] = h["orientation_score"]
            cand["orientation_error_deg"] = h["orientation_error_deg"]
        if "tall_bldg_score" in h:
            cand["tall_bldg_score"] = h["tall_bldg_score"]
            cand["n_tall_in_fov"] = h.get("n_tall_in_fov", 0)
            cand["combined_rms_px"] = h.get("combined_rms", rms)
        cands.append(cand)

    out["ok"] = True
    out["n_hits"] = len(raw_hits)
    out["best_rms_px"] = round(top_rms, 3)
    out["confident"] = confident
    out["candidates"] = cands
    return out
