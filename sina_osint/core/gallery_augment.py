"""Pluggable sparse-region GeoCLIP GPS gallery augmentation (100% global core module).

Enriches GeoCLIP's default 100K GPS gallery for under-represented regions using ONLY:
- Public general urban coordinate grids around major cities.
- Optional public OSM/Overpass notable landmarks (tourism/historic/square).

ZERO oracle / ground-truth reads. ZERO case-specific coordinates.
Stores overlay packs cleanly inside `data/models/geoclip/augmented_packs/` so the
base 100K gallery (`coordinates_100K.csv`, `gallery_embeds.npy`) stays untouched.
"""

from __future__ import annotations

import csv
import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

os.environ.setdefault("GEO_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

DEFAULT_GEOCLIP_DIR = Path("data/models/geoclip")
DEFAULT_AUGMENTED_PACKS_DIR = DEFAULT_GEOCLIP_DIR / "augmented_packs"

# Public general city-center coordinates and multi-scale urban footprint rings (meters).
# Each ring is (radius_m, spacing_m).
PRESET_REGIONS: dict[str, list[dict[str, Any]]] = {
    "iran": [
        {"name": "Tehran", "lat": 35.6892, "lon": 51.3890, "rings": [(8000.0, 500.0), (16000.0, 1000.0)]},
        {"name": "Isfahan", "lat": 32.6546, "lon": 51.6680, "rings": [(5000.0, 500.0), (10000.0, 1000.0)]},
        {"name": "Shiraz", "lat": 29.5918, "lon": 52.5837, "rings": [(5000.0, 500.0), (10000.0, 1000.0)]},
        {"name": "Mashhad", "lat": 36.2605, "lon": 59.6168, "rings": [(5000.0, 500.0), (10000.0, 1000.0)]},
        {"name": "Tabriz", "lat": 38.0962, "lon": 46.2738, "rings": [(6500.0, 750.0)]},
        {"name": "Karaj", "lat": 35.8400, "lon": 50.9391, "rings": [(6500.0, 750.0)]},
        {"name": "Yazd", "lat": 31.8974, "lon": 54.3569, "rings": [(6000.0, 750.0)]},
        {"name": "Qom", "lat": 34.6401, "lon": 50.8764, "rings": [(6000.0, 750.0)]},
        {"name": "Ahvaz", "lat": 31.3183, "lon": 48.6706, "rings": [(6000.0, 750.0)]},
        {"name": "Rasht", "lat": 37.2808, "lon": 49.5832, "rings": [(6000.0, 750.0)]},
    ],
}


def _l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, eps)


def _dedup_coords_grid(coords: np.ndarray, dedup_m: float = 200.0) -> np.ndarray:
    """Fast spatial bucket deduplication keeping first occurrence within ~dedup_m."""
    if coords.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    cell_lat = max(1e-5, float(dedup_m) / 110574.0)
    kept: list[tuple[float, float]] = []
    seen: set[tuple[int, int]] = set()
    for lat_v, lon_v in coords:
        la, lo = float(lat_v), float(lon_v)
        if not (math.isfinite(la) and math.isfinite(lo) and -90.0 <= la <= 90.0 and -180.0 <= lo <= 180.0):
            continue
        cos_la = max(0.05, abs(math.cos(math.radians(la))))
        cell_lon = max(1e-5, float(dedup_m) / (111320.0 * cos_la))
        key = (int(round(la / cell_lat)), int(round(lo / cell_lon)))
        if key in seen:
            continue
        seen.add(key)
        kept.append((la, lo))
    if not kept:
        return np.zeros((0, 2), dtype=np.float32)
    return np.asarray(kept, dtype=np.float32)


def generate_multiscale_urban_grid(
    cities: list[dict[str, Any]],
    dedup_m: float = 200.0,
) -> np.ndarray:
    """Generate multi-scale geodesic urban grid coordinates (N, 2) float32 [lat, lon]."""
    pts: list[np.ndarray] = []
    for city in cities:
        clat = float(city["lat"])
        clon = float(city["lon"])
        rings = city.get("rings") or [(6000.0, 750.0)]
        cos_lat = max(0.05, abs(math.cos(math.radians(clat))))
        m_per_deg_lat = 110574.0
        m_per_deg_lon = 111320.0 * cos_lat

        # Always include city center
        pts.append(np.asarray([[clat, clon]], dtype=np.float32))
        for radius_m, spacing_m in rings:
            r = max(100.0, float(radius_m))
            sp = max(100.0, float(spacing_m))
            offsets = np.arange(-r, r + sp * 0.5, sp, dtype=np.float64)
            dx, dy = np.meshgrid(offsets, offsets)
            dist = np.hypot(dx, dy)
            mask = dist <= r
            lats = clat + (dy[mask] / m_per_deg_lat)
            lons = clon + (dx[mask] / m_per_deg_lon)
            # Wrap longitudes safely into [-180, 180]
            lons = ((lons + 180.0) % 360.0) - 180.0
            lats = np.clip(lats, -89.9999, 89.9999)
            pts.append(np.stack([lats, lons], axis=1).astype(np.float32))

    if not pts:
        return np.zeros((0, 2), dtype=np.float32)
    raw = np.vstack(pts)
    return _dedup_coords_grid(raw, dedup_m=dedup_m)


def fetch_public_city_landmarks(
    cities: list[dict[str, Any]],
    radius_m: int = 8000,
    limit_per_city: int = 40,
    timeout: float = 12.0,
) -> list[tuple[float, float]]:
    """Query public Overpass mirrors for major notable POIs around city centers (offline-safe)."""
    from sina_osint.core.entity_grounder import _overpass_post_with_mirrors

    found: list[tuple[float, float]] = []
    rad = max(500, min(15000, int(radius_m)))
    lim = max(5, min(100, int(limit_per_city)))
    for city in cities:
        clat = float(city["lat"])
        clon = float(city["lon"])
        ql = (
            f"[out:json][timeout:12];("
            f'nwr["tourism"~"attraction|monument|museum|viewpoint|tower"](around:{rad},{clat:.4f},{clon:.4f});'
            f'nwr["historic"~"monument|mosque|palace|bridge|bazaar|castle"](around:{rad},{clat:.4f},{clon:.4f});'
            f'nwr["place"="square"]["name"](around:{rad},{clat:.4f},{clon:.4f});'
            f");out center {lim};"
        )
        try:
            data = _overpass_post_with_mirrors(ql, timeout=timeout)
            if not data:
                continue
            for el in data.get("elements", []):
                la = el.get("lat")
                lo = el.get("lon")
                if la is None or lo is None:
                    c = el.get("center") or {}
                    la, lo = c.get("lat"), c.get("lon")
                if la is None or lo is None:
                    continue
                laf, lof = float(la), float(lo)
                if math.isfinite(laf) and math.isfinite(lof) and -90.0 <= laf <= 90.0 and -180.0 <= lof <= 180.0:
                    found.append((laf, lof))
        except Exception:
            continue
    return found


def encode_coordinates_onnx(
    coords: np.ndarray,
    loc_model_path: Path,
    batch_size: int = 2048,
) -> np.ndarray:
    """Encode (N, 2) GPS coordinates via GeoCLIP `location_model.onnx` on CPU -> float16 (N, D)."""
    if coords.ndim != 2 or coords.shape[1] != 2 or coords.shape[0] == 0:
        raise ValueError(f"Expected non-empty (N, 2) coords, got shape {coords.shape}")
    if not loc_model_path.is_file():
        raise FileNotFoundError(f"Missing GeoCLIP location encoder: {loc_model_path}")

    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(loc_model_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    n = int(coords.shape[0])
    chunks: list[np.ndarray] = []
    for start in range(0, n, batch_size):
        batch = coords[start : start + batch_size].astype(np.float32)
        out = np.asarray(sess.run([out_name], {in_name: batch})[0], dtype=np.float32)
        out = _l2_normalize(out, axis=1)
        chunks.append(out.astype(np.float16))

    all_emb = np.vstack(chunks)
    del sess, chunks
    gc.collect()
    if all_emb.shape[0] != n:
        raise RuntimeError(f"Encoded row mismatch: expected {n}, got {all_emb.shape[0]}")
    if not bool(np.isfinite(all_emb).all()):
        raise RuntimeError("Non-finite embeddings produced by location encoder")
    return all_emb


def _write_coords_csv(csv_path: Path, coords: np.ndarray) -> None:
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["LAT", "LON"])
        for la, lo in coords:
            w.writerow([f"{float(la):.6f}", f"{float(lo):.6f}"])


def list_installed_packs(model_dir: str | Path = DEFAULT_GEOCLIP_DIR) -> list[dict[str, Any]]:
    """List installed GeoCLIP augmented gallery packs with row counts and metadata."""
    packs_dir = Path(model_dir) / "augmented_packs"
    if not packs_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for csv_p in sorted(packs_dir.glob("*_coords.csv")):
        name = csv_p.name[: -len("_coords.csv")]
        emb_p = packs_dir / f"{name}_embeds.npy"
        meta_p = packs_dir / f"{name}_meta.json"
        meta: dict[str, Any] = {}
        if meta_p.is_file():
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        is_synth = bool(
            meta.get(
                "synthetic_grid",
                meta.get("source") == "public_urban_grid" and int(meta.get("n_osm_raw", 0)) == 0,
            )
        )
        out.append(
            {
                "pack_name": name,
                "coords_path": str(csv_p),
                "embeds_path": str(emb_p),
                "ready": emb_p.is_file(),
                "n_pins": int(meta.get("n_pins", 0)),
                "preset": meta.get("preset"),
                "synthetic_grid": is_synth,
            }
        )
    return out


def augment_visual_gallery(
    pack_name: str,
    preset: str | None = "iran",
    cities: list[dict[str, Any]] | None = None,
    model_dir: str | Path = DEFAULT_GEOCLIP_DIR,
    include_osm_landmarks: bool = True,
    dedup_m: float = 200.0,
) -> dict[str, Any]:
    """Build and save a pluggable GeoCLIP GPS gallery overlay pack."""
    t0 = time.monotonic()
    clean_name = "".join(ch for ch in pack_name.strip() if ch.isalnum() or ch in ("_", "-"))
    if not clean_name:
        raise ValueError("Invalid pack_name")

    if cities is None:
        key = (preset or "").strip().lower()
        if key not in PRESET_REGIONS:
            raise ValueError(f"Unknown preset {preset!r}; available: {sorted(PRESET_REGIONS)}")
        city_list = PRESET_REGIONS[key]
    else:
        city_list = cities

    grid_coords = generate_multiscale_urban_grid(city_list, dedup_m=dedup_m)
    n_grid = int(grid_coords.shape[0])

    osm_pts: list[tuple[float, float]] = []
    if include_osm_landmarks:
        osm_pts = fetch_public_city_landmarks(city_list)
    n_osm_raw = len(osm_pts)

    if osm_pts:
        combined = np.vstack([grid_coords, np.asarray(osm_pts, dtype=np.float32)])
        coords = _dedup_coords_grid(combined, dedup_m=dedup_m)
    else:
        coords = grid_coords

    if coords.shape[0] == 0:
        raise RuntimeError("No valid coordinates generated for gallery pack")
    if not bool(np.isfinite(coords).all()):
        raise RuntimeError("Non-finite coordinates generated for gallery pack")

    md = Path(model_dir)
    loc_model = md / "location_model.onnx"
    embeds = encode_coordinates_onnx(coords, loc_model_path=loc_model)

    packs_dir = md / "augmented_packs"
    packs_dir.mkdir(parents=True, exist_ok=True)
    coords_path = packs_dir / f"{clean_name}_coords.csv"
    embeds_path = packs_dir / f"{clean_name}_embeds.npy"
    meta_path = packs_dir / f"{clean_name}_meta.json"

    _write_coords_csv(coords_path, coords)
    np.save(embeds_path, embeds)

    meta = {
        "pack_name": clean_name,
        "preset": preset,
        "cities": [str(c.get("name", "")) for c in city_list],
        "n_grid_pins": n_grid,
        "n_osm_raw": n_osm_raw,
        "n_pins": int(coords.shape[0]),
        "embed_dim": int(embeds.shape[1]),
        "dedup_m": float(dedup_m),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "source": "public_urban_grid+osm_landmarks" if n_osm_raw > 0 else "public_urban_grid",
        "synthetic_grid": bool(n_osm_raw == 0),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta
