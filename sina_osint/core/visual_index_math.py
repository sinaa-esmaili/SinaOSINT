"""Pure math, filtering, and spatial-dedup helpers for `visual_index` (100% global core module).

Zero network, zero ONNX, zero oracle / ground-truth reads.
"""

from __future__ import annotations

import math

import numpy as np

from sina_osint.core.evidential_board import haversine_m

_NON_PHOTO_EXTS: tuple[str, ...] = (".png", ".svg", ".gif", ".tif", ".tiff", ".pdf")

_SKIP_TITLE_TOKENS: tuple[str, ...] = (
    "iss061-e-", "iss0", "nasa", "earth from space", "view of earth", "satellite",
    "orbital", "landsat", "sentinel-", "astronaut", "engraving", "lithograph",
    "etching", "map", "flag", "logo", "coat of arms", "seal", "emblem", "diagram",
    "chart", "locator", "location", "plan ", "floorplan", "signature", "stamp",
    "coin", "banknote", "portrait", "headshot", "grave", "tombstone", "manuscript",
    "document", "poster", "ticket", "svg", "icon",
)


def is_clean_reference_source_id(source_id: str) -> bool:
    """Return False for non-photographic extensions, orbital/ISS imagery, maps, logos, or engravings."""
    sl = str(source_id or "").strip().lower()
    if not sl:
        return False
    if sl.endswith(_NON_PHOTO_EXTS):
        return False
    if any(tok in sl for tok in _SKIP_TITLE_TOKENS):
        return False
    return True


def _is_excluded_source_id(source_id: str, excluded: set[str]) -> bool:
    """Return True if `source_id` or its prefix before `|` matches any excluded entry."""
    if not excluded:
        return False
    raw = str(source_id or "").strip()
    if not raw:
        return False
    if raw in excluded or raw.lower() in excluded:
        return True
    prefix = raw.split("|", 1)[0].strip()
    if prefix and (prefix in excluded or prefix.lower() in excluded):
        return True
    return False


def _is_usable_photo_entry(title: str, mime: str, width: int, height: int) -> bool:
    tl = title.lower()
    ml = mime.lower()
    if ml not in ("image/jpeg", "image/webp"):
        return False
    if tl.endswith(_NON_PHOTO_EXTS):
        return False
    if any(tok in tl for tok in _SKIP_TITLE_TOKENS):
        return False
    if width > 0 and height > 0:
        if min(width, height) < 160:
            return False
        aspect = max(width, height) / max(1.0, float(min(width, height)))
        if aspect > 2.6:
            return False
    return True


def _l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, eps)


def _circular_lon_mean(lons_deg: np.ndarray, weights: np.ndarray | None = None) -> float:
    lons = np.asarray(lons_deg, dtype=np.float64).reshape(-1)
    if lons.size == 0:
        return 0.0
    if weights is None:
        w = np.ones(lons.size, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        w = np.ones(lons.size, dtype=np.float64)
        w_sum = float(lons.size)
    rad = np.radians(lons)
    sin_m = float(np.sum(w * np.sin(rad)) / w_sum)
    cos_m = float(np.sum(w * np.cos(rad)) / w_sum)
    if math.hypot(sin_m, cos_m) < 1e-12:
        return float(lons[0])
    return math.degrees(math.atan2(sin_m, cos_m))


def _is_near_duplicate_coord(
    plat: float,
    plon: float,
    grid_buckets: dict[tuple[int, int], list[tuple[float, float]]],
    min_dist_m: float = 5.0,
) -> bool:
    bi = int(round(plat / 0.0001))
    bj = int(round(plon / 0.0001))
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for ela, elo in grid_buckets.get((bi + di, bj + dj), ()):
                if haversine_m(plat, plon, ela, elo) <= min_dist_m:
                    return True
    return False


def _add_coord_bucket(
    plat: float,
    plon: float,
    grid_buckets: dict[tuple[int, int], list[tuple[float, float]]],
) -> None:
    bi = int(round(plat / 0.0001))
    bj = int(round(plon / 0.0001))
    grid_buckets.setdefault((bi, bj), []).append((plat, plon))


def compute_nonlocal_hubness(
    lats: np.ndarray,
    lons: np.ndarray,
    embeds: np.ndarray,
    k_neighbors: int = 10,
    min_far_km: float = 5.0,
) -> np.ndarray | None:
    """Compute non-local (> min_far_km) top-K mean cosine similarity per gallery item for CSLS hubness suppression."""
    n = int(embeds.shape[0])
    if n < 16:
        return None
    r_gal = np.zeros(n, dtype=np.float32)
    lat_rad = np.radians(lats.astype(np.float32))
    lon_rad = np.radians(lons.astype(np.float32))
    cos_lat = np.cos(lat_rad)
    xyz = np.column_stack(
        (cos_lat * np.cos(lon_rad), cos_lat * np.sin(lon_rad), np.sin(lat_rad))
    ).astype(np.float32, copy=False)
    cos_far = float(math.cos(min_far_km / 6371.0))
    kc = max(1, min(int(k_neighbors), max(1, n - 1)))
    chunk = 512
    for s0 in range(0, n, chunk):
        s1 = min(n, s0 + chunk)
        sims_blk = embeds[s0:s1] @ embeds.T
        dot_xyz = xyz[s0:s1] @ xyz.T
        sims_masked = np.where(dot_xyz < cos_far, sims_blk, -2.0)
        top_k_vals = np.partition(sims_masked, -kc, axis=1)[:, -kc:]
        valid_row = np.min(top_k_vals, axis=1) > -1.5
        r_gal[s0:s1] = np.where(valid_row, np.mean(top_k_vals, axis=1), 0.0)
    return r_gal


__all__ = [
    "_NON_PHOTO_EXTS",
    "_SKIP_TITLE_TOKENS",
    "is_clean_reference_source_id",
    "_is_excluded_source_id",
    "_is_usable_photo_entry",
    "_l2_normalize",
    "_circular_lon_mean",
    "_is_near_duplicate_coord",
    "_add_coord_bucket",
    "compute_nonlocal_hubness",
]
