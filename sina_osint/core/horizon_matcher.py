"""Global horizon / ridge profile extractor and FABDEM terrain-consistency verifier (100% global core).

Never hardcodes Tehran or any landmark coordinates. When a mountain/rural horizon
photo has zero regional prior (no city, bbox, or OCR-grounded anchor), returns
diagnostic ridge metrics and lets EvidentialBoard strictly emit ABSTAIN.
When a regional prior and local FABDEM tile are available, emits
`summary["terrain_consistent"]` which `auto_pipeline` consumes downstream to
veto terrain-inconsistent visual priors (`RT-17`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def extract_sky_horizon_profile(
    bgr: np.ndarray,
    background_mask: np.ndarray | None = None,
    n_bins: int = 128,
) -> dict[str, Any]:
    """Extract a normalized 1D sky-to-terrain horizon ridge profile in [0, 1]."""
    if bgr is None or bgr.size == 0:
        return {"ok": False, "reason": "empty_image"}

    h, w = bgr.shape[:2]
    scale = min(1.0, 640.0 / float(max(h, w)))
    sw = max(64, int(round(w * scale)))
    sh = max(48, int(round(h * scale)))
    work = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
    mask = None
    if background_mask is not None and background_mask.shape[:2] == (h, w):
        mask = cv2.resize(background_mask, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0

    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    # Bright/low-saturation sky candidate mask
    sky = ((hsv[:, :, 2] >= 120) & (hsv[:, :, 1] <= 105)) | (
        (hsv[:, :, 0] >= 88) & (hsv[:, :, 0] <= 132) & (hsv[:, :, 2] >= 100)
    )
    if mask is not None:
        sky = sky & mask

    # Find first sustained non-sky transition downward in each column
    ridge_y = np.full(sw, np.nan, dtype=np.float32)
    run_len = max(3, sh // 40)
    for x in range(sw):
        col = sky[:, x]
        if int(np.sum(col[: sh // 2])) < run_len:
            continue
        non_sky = np.where(~col)[0]
        for y in non_sky:
            if y < 2:
                continue
            if y + run_len <= sh and not np.any(col[y : y + run_len]):
                ridge_y[x] = float(y) / float(sh)
                break

    valid = np.isfinite(ridge_y)
    valid_frac = float(np.mean(valid))
    if valid_frac < 0.35:
        return {"ok": False, "valid_frac": round(valid_frac, 3), "reason": "insufficient_sky_ridge"}

    xs_valid = np.where(valid)[0]
    interp = np.interp(np.arange(sw), xs_valid, ridge_y[valid])
    bins = np.linspace(0, sw - 1, max(16, int(n_bins))).astype(int)
    profile = interp[bins]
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
    }


def _check_local_fabdem_coverage(lat: float, lon: float, fabdem_dir: Path = Path("data/fabdem")) -> str | None:
    """Return path to a local FABDEM GeoTIFF covering (lat, lon), or None."""
    if not fabdem_dir.is_dir():
        return None
    try:
        import rasterio
    except Exception:
        return None
    for tif in sorted(fabdem_dir.glob("*.tif")):
        try:
            with rasterio.open(tif) as ds:
                b = ds.bounds
                if b.left <= lon <= b.right and b.bottom <= lat <= b.top:
                    return str(tif)
        except Exception:
            continue
    return None


def _compute_local_dem_relief(tif_path: str, lat: float, lon: float, radius_deg: float = 0.08) -> dict[str, Any]:
    """Summarize elevation & terrain relief around a prior coordinate from local FABDEM."""
    try:
        import rasterio
        from rasterio.windows import from_bounds

        with rasterio.open(tif_path) as ds:
            b = ds.bounds
            w = max(b.left, lon - radius_deg)
            s = max(b.bottom, lat - radius_deg)
            e = min(b.right, lon + radius_deg)
            n = min(b.top, lat + radius_deg)
            if w >= e or s >= n:
                return {"ok": False}
            win = from_bounds(w, s, e, n, transform=ds.transform)
            arr = ds.read(1, window=win).astype(np.float32)
            nodata = ds.nodata
            if nodata is not None:
                arr = np.where(arr == nodata, np.nan, arr)
            valid = np.isfinite(arr)
            if int(np.sum(valid)) < 20:
                return {"ok": False}
            vals = arr[valid]
            return {
                "ok": True,
                "elev_min_m": round(float(np.min(vals)), 1),
                "elev_max_m": round(float(np.max(vals)), 1),
                "elev_relief_m": round(float(np.max(vals) - np.min(vals)), 1),
                "elev_median_m": round(float(np.median(vals)), 1),
            }
    except Exception:
        return {"ok": False}


def analyze_horizon_scene(
    img_path: str | Path,
    city: str | None = None,
    bbox: str | None = None,
    ocr_candidates: list[dict[str, Any]] | None = None,
    visual_prior: dict[str, Any] | None = None,
    enable_network: bool = True,
) -> dict[str, Any]:
    """Analyze sky/terrain horizon profile; stay strictly calibrated without regional prior."""
    p = Path(img_path)
    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR) if p.is_file() else None
    if bgr is None:
        return {"candidates": [], "summary": {"ok": False, "reason": "image_load_failed"}}

    prof = extract_sky_horizon_profile(bgr)
    vp_clusters = (visual_prior or {}).get("clusters") or []
    has_vp_prior = bool(
        vp_clusters
        and not bool((visual_prior or {}).get("is_high_entropy", True))
    )
    has_prior = bool(city or bbox or ocr_candidates or has_vp_prior)
    summary: dict[str, Any] = {
        "ok": bool(prof.get("ok", False)),
        "valid_frac": prof.get("valid_frac", 0.0),
        "mean_y_norm": prof.get("mean_y_norm", 0.0),
        "ridge_span_norm": prof.get("ridge_span_norm", 0.0),
        "ridge_roughness": prof.get("ridge_roughness", 0.0),
        "has_regional_prior": has_prior,
        "has_visual_prior": has_vp_prior,
        "unconstrained_global_horizon": not has_prior,
    }

    if not has_prior:
        # Honest calibration: a bare mountain ridge without city/bbox/OCR/visual-prior cannot
        # be uniquely resected globally without hallucinating.
        return {"candidates": [], "summary": summary}

    # Check local FABDEM coverage around top visual prior or bbox center
    anchor_lat, anchor_lon = None, None
    if bbox:
        try:
            parts = [float(x.strip()) for x in bbox.split(",")]
            if len(parts) == 4:
                summary["bounded_bbox"] = parts
                anchor_lon = 0.5 * (parts[0] + parts[2])
                anchor_lat = 0.5 * (parts[1] + parts[3])
        except Exception:
            pass
    if anchor_lat is None and ocr_candidates:
        anchor_lat = float(ocr_candidates[0]["lat"])
        anchor_lon = float(ocr_candidates[0]["lon"])
    if anchor_lat is None and has_vp_prior:
        anchor_lat = float(vp_clusters[0]["lat"])
        anchor_lon = float(vp_clusters[0]["lon"])

    if anchor_lat is not None and anchor_lon is not None:
        tif = _check_local_fabdem_coverage(anchor_lat, anchor_lon)
        if tif:
            relief = _compute_local_dem_relief(tif, anchor_lat, anchor_lon)
            summary["fabdem_local"] = relief
            if relief.get("ok"):
                # Verify terrain relief consistency with observed horizon ridge span
                obs_span = float(prof.get("ridge_span_norm", 0.0))
                relief_m = float(relief.get("elev_relief_m", 0.0))
                summary["terrain_consistent"] = (obs_span < 0.08) or (relief_m >= 120.0)

    return {"candidates": [], "summary": summary}
