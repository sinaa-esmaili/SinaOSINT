"""Stage 0 Zero-Prior City-Wide Terrain Pre-Gate (100% global core module).

Resolves any city name to its administrative bounding box via cached Nominatim/Overpass
queries and performs a vectorized bare-earth FABDEM gradient scan to discard flat
zones (< min_grade_pct) in < 3 seconds without any sub-region priors.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any

import certifi
import cv2
import numpy as np
import rasterio
from rasterio.windows import from_bounds as window_from_bounds
import requests
from shapely.geometry import box
from shapely.ops import unary_union

os.environ.setdefault("GEO_DEVICE", "cpu")
os.environ.setdefault("SSL_CERT_FILE", certifi.where())


def _slugify_city(city_name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", city_name.strip().lower()).strip("_")
    return slug or "city"


def _bbox_area_km2(bbox: tuple[float, float, float, float]) -> float:
    west, south, east, north = bbox
    mid_lat = 0.5 * (south + north)
    h_km = abs(north - south) * 110.574
    w_km = abs(east - west) * 111.320 * max(0.1, math.cos(math.radians(mid_lat)))
    return float(h_km * w_km)


def resolve_city_bbox(
    city_name: str,
    cache_dir: str | Path = Path("data/city_bounds"),
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Resolve a city name to an EPSG:4326 bounding box (west, south, east, north) with disk cache."""
    if not city_name or not city_name.strip():
        raise ValueError("city_name must be non-empty")

    slug = _slugify_city(city_name)
    cache_p = Path(cache_dir)
    cache_p.mkdir(parents=True, exist_ok=True)
    cache_file = cache_p / f"{slug}.json"

    if cache_file.is_file() and cache_file.stat().st_size > 10:
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and len(cached.get("bbox", [])) == 4:
                cached["bbox"] = tuple(float(x) for x in cached["bbox"])
                cached["source"] = f"cache:{cached.get('source', 'disk')}"
                return cached
        except Exception:
            pass

    headers = {"User-Agent": "SinaOSINT/3.2 (research; city-pregate)"}

    # 1. Primary: Nominatim administrative boundary search
    try:
        r = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={
                "q": city_name.strip(),
                "format": "jsonv2",
                "limit": 5,
                "addressdetails": 1,
            },
            headers=headers,
            timeout=timeout,
            verify=certifi.where(),
        )
        if r.status_code == 200:
            items = r.json()
            if isinstance(items, list) and items:
                preferred_types = {"administrative", "city", "municipality", "town", "boundary"}
                best = None
                for it in items:
                    cls = str(it.get("class", "")).lower()
                    typ = str(it.get("type", "")).lower()
                    addresstype = str(it.get("addresstype", "")).lower()
                    if cls == "boundary" or typ in preferred_types or addresstype in preferred_types:
                        best = it
                        break
                if best is None:
                    best = items[0]
                bb = best.get("boundingbox")
                if isinstance(bb, list) and len(bb) == 4:
                    south, north, west, east = [float(x) for x in bb]
                    bbox = (west, south, east, north)
                    res = {
                        "city": city_name.strip(),
                        "bbox": bbox,
                        "area_km2": round(_bbox_area_km2(bbox), 2),
                        "display_name": str(best.get("display_name", city_name.strip())),
                        "source": "nominatim",
                    }
                    cache_file.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
                    return res
    except Exception:
        pass

    # 2. Fallback: Overpass API administrative relation bounding box
    try:
        safe_name = re.sub(r'["\\]', "", city_name.strip())
        query = (
            f'[out:json][timeout:{int(timeout)}];'
            f'(relation["name:en"~"^{safe_name}$",i]["boundary"="administrative"];'
            f'relation["name"~"^{safe_name}$",i]["boundary"="administrative"];);'
            f'out bb 1;'
        )
        r = requests.post(
            "https://overpass-api.de/api/interpreter",
            data={"data": query},
            headers=headers,
            timeout=timeout + 2.0,
            verify=certifi.where(),
        )
        if r.status_code == 200:
            elems = r.json().get("elements") or []
            for el in elems:
                b = el.get("bounds")
                if isinstance(b, dict) and all(k in b for k in ("minlon", "minlat", "maxlon", "maxlat")):
                    bbox = (float(b["minlon"]), float(b["minlat"]), float(b["maxlon"]), float(b["maxlat"]))
                    tags = el.get("tags") or {}
                    res = {
                        "city": city_name.strip(),
                        "bbox": bbox,
                        "area_km2": round(_bbox_area_km2(bbox), 2),
                        "display_name": str(tags.get("name:en") or tags.get("name") or city_name.strip()),
                        "source": "overpass",
                    }
                    cache_file.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
                    return res
    except Exception:
        pass

    raise RuntimeError(
        f"Failed to resolve city bounding box for '{city_name}' via Nominatim/Overpass and no cache found at {cache_file}"
    )


def auto_pregate_sloped_zones(
    city_bbox: tuple[float, float, float, float],
    dem_path: str | Path,
    min_grade_pct: float = 3.0,
    tile_km: float = 1.5,
    buffer_km: float = 0.5,
    pctl_grade: float = 85.0,
) -> dict[str, Any]:
    """Vectorized FABDEM gradient scan over an entire city bbox, pruning flat tiles."""
    t0 = time.perf_counter()
    west, south, east, north = [float(x) for x in city_bbox]
    city_area_km2 = _bbox_area_km2((west, south, east, north))

    with rasterio.open(dem_path) as src:
        rb = src.bounds
        cw = max(west, rb.left)
        cs = max(south, rb.bottom)
        ce = min(east, rb.right)
        cn = min(north, rb.top)
        if cw >= ce or cs >= cn:
            raise ValueError(f"City bbox {city_bbox} does not intersect DEM bounds {tuple(rb)}")

        win = window_from_bounds(cw, cs, ce, cn, transform=src.transform)
        win = win.round_offsets().round_lengths()
        elev = src.read(1, window=win).astype(np.float32)
        win_tf = src.window_transform(win)
        nodata = src.nodata

    if nodata is not None:
        elev = np.where(elev == float(nodata), np.nan, elev)
    elev = np.where(np.abs(elev) > 1e5, np.nan, elev)

    h_px, w_px = elev.shape
    if h_px < 3 or w_px < 3:
        raise ValueError("DEM window too small for gradient computation")

    mid_lat = 0.5 * (cs + cn)
    res_x_deg = abs(float(win_tf.a))
    res_y_deg = abs(float(win_tf.e))
    dx_m = max(1.0, res_x_deg * 111320.0 * max(0.1, math.cos(math.radians(mid_lat))))
    dy_m = max(1.0, res_y_deg * 110574.0)

    dz_dy, dz_dx = np.gradient(elev, dy_m, dx_m)
    grade_pct = 100.0 * np.hypot(dz_dx, dz_dy)

    tile_lat_deg = float(tile_km) / 110.574
    tile_lon_deg = float(tile_km) / (111.320 * max(0.1, math.cos(math.radians(mid_lat))))

    nx = max(1, int(math.ceil((ce - cw) / tile_lon_deg)))
    ny = max(1, int(math.ceil((cn - cs) / tile_lat_deg)))

    tile_grades = np.zeros((ny, nx), dtype=np.float32)
    retained_mask = np.zeros((ny, nx), dtype=bool)
    tile_bounds: list[tuple[int, int, tuple[float, float, float, float]]] = []
    retained_polys = []

    for iy in range(ny):
        # Row 0 is top (north) for easy map rendering, or compute bounds directly
        lat0 = cs + iy * tile_lat_deg
        lat1 = min(cn, lat0 + tile_lat_deg)
        # Convert lat bounds to pixel rows (north is row 0)
        r0 = max(0, int(math.floor((cn - lat1) / res_y_deg)))
        r1 = min(h_px, int(math.ceil((cn - lat0) / res_y_deg)))
        for ix in range(nx):
            lon0 = cw + ix * tile_lon_deg
            lon1 = min(ce, lon0 + tile_lon_deg)
            c0 = max(0, int(math.floor((lon0 - cw) / res_x_deg)))
            c1 = min(w_px, int(math.ceil((lon1 - cw) / res_x_deg)))

            tile_bounds.append((iy, ix, (lon0, lat0, lon1, lat1)))
            patch = grade_pct[r0:r1, c0:c1]
            if patch.size == 0:
                continue
            valid = patch[np.isfinite(patch)]
            if valid.size < max(4, int(0.10 * patch.size)):
                continue
            tg = float(np.percentile(valid, pctl_grade))
            tile_grades[iy, ix] = tg
            if tg >= min_grade_pct:
                retained_mask[iy, ix] = True
                retained_polys.append(box(lon0, lat0, lon1, lat1))

    total_tiles = int(nx * ny)
    retained_tiles = int(np.sum(retained_mask))
    pruned_tiles = total_tiles - retained_tiles

    if retained_polys:
        buf_deg = float(buffer_km) / 111.0
        merged = unary_union(retained_polys).buffer(buf_deg)
        clipped = merged.intersection(box(cw, cs, ce, cn))
        ab = clipped.bounds
        active_bbox = (
            round(max(cw, ab[0]), 6),
            round(max(cs, ab[1]), 6),
            round(min(ce, ab[2]), 6),
            round(min(cn, ab[3]), 6),
        )
        active_geometry = clipped
    else:
        active_bbox = (cw, cs, ce, cn)
        active_geometry = box(cw, cs, ce, cn)

    tile_area_km2 = city_area_km2 / max(total_tiles, 1)
    retained_area_km2 = round(retained_tiles * tile_area_km2, 2)
    pruned_pct = round(100.0 * (pruned_tiles / max(total_tiles, 1)), 2)
    elapsed_s = round(time.perf_counter() - t0, 3)

    return {
        "city_bbox": (west, south, east, north),
        "active_bbox": active_bbox,
        "active_geometry": active_geometry,
        "total_tiles": total_tiles,
        "retained_tiles": retained_tiles,
        "pruned_tiles": pruned_tiles,
        "nx": nx,
        "ny": ny,
        "city_area_km2": round(city_area_km2, 2),
        "retained_area_km2": retained_area_km2,
        "pruned_pct": pruned_pct,
        "min_grade_pct": float(min_grade_pct),
        "tile_km": float(tile_km),
        "buffer_km": float(buffer_km),
        "pctl_grade": float(pctl_grade),
        "elapsed_s": elapsed_s,
        "tile_grades": tile_grades,
        "retained_mask": retained_mask,
        "tile_bounds": tile_bounds,
    }


def render_city_pregate_map(
    pregate_result: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Render Stage 0 city-wide DEM pre-gate map showing pruned vs retained sloped tiles."""
    grades = np.asarray(pregate_result["tile_grades"], dtype=np.float32)
    mask = np.asarray(pregate_result["retained_mask"], dtype=bool)
    ny, nx = grades.shape

    cell_px = max(12, min(32, int(720 // max(nx, ny, 1))))
    map_w = max(240, nx * cell_px)
    map_h = max(180, ny * cell_px)
    header_h = 64

    canvas = np.full((map_h + header_h, map_w, 3), 24, dtype=np.uint8)

    # Flip vertically so row ny-1 (north) is at top of image
    g_max = max(float(np.max(grades)) if grades.size else 10.0, 6.0)
    for iy in range(ny):
        py0 = header_h + (ny - 1 - iy) * cell_px
        py1 = py0 + cell_px
        for ix in range(nx):
            px0 = ix * cell_px
            px1 = px0 + cell_px
            g_val = float(grades[iy, ix])
            if mask[iy, ix]:
                norm = int(np.clip(255.0 * (g_val / g_max), 45, 255))
                # Green-amber-red heat for retained sloped tiles
                color = (35, min(230, 120 + norm // 2), norm)
                cv2.rectangle(canvas, (px0, py0), (px1 - 1, py1 - 1), color, -1)
                cv2.rectangle(canvas, (px0, py0), (px1 - 1, py1 - 1), (0, 255, 180), 1)
            else:
                # Dimmed gray for pruned flat tiles
                shade = int(np.clip(38 + g_val * 6.0, 38, 72))
                cv2.rectangle(canvas, (px0, py0), (px1 - 1, py1 - 1), (shade, shade, shade), -1)
                cv2.rectangle(canvas, (px0, py0), (px1 - 1, py1 - 1), (50, 50, 55), 1)

    cv2.rectangle(canvas, (0, 0), (map_w, header_h), (12, 16, 22), -1)
    t1 = (
        f"Stage 0 Zero-Prior City Pre-Gate | Pruned: {pregate_result['pruned_pct']:.1f}% "
        f"({pregate_result['pruned_tiles']}/{pregate_result['total_tiles']} tiles)"
    )
    t2 = (
        f"City: {pregate_result['city_area_km2']} km2 -> Retained: {pregate_result['retained_area_km2']} km2 "
        f"| grade>={pregate_result['min_grade_pct']}% | {pregate_result['elapsed_s']}s"
    )
    cv2.putText(canvas, t1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 180), 1, cv2.LINE_AA)
    cv2.putText(canvas, t2, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 220, 230), 1, cv2.LINE_AA)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), canvas)
    return out_p
