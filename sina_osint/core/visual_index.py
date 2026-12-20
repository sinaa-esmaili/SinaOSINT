"""Pluggable Vision-to-Vision geotagged reference index (100% global core module).

Builds and queries compact `.npz` reference packs containing real public geotagged
photo embeddings encoded with GeoCLIP `vision_model_int8.onnx` (CPU-only).

Zero oracle / ground-truth reads. Zero raw images kept on disk (< 5 MB per pack).
All reference photos are fetched strictly from public Wikimedia Commons API queries
by city name (e.g. Tehran, Isfahan, Shiraz, Mashhad, Qom, Amol, Rasht, Tabriz, Yazd, Karaj).
"""

from __future__ import annotations

import gc
import io
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from sina_osint.core.evidential_board import haversine_m
from sina_osint.core.visual_index_math import (
    _NON_PHOTO_EXTS,
    _SKIP_TITLE_TOKENS,
    _add_coord_bucket,
    _circular_lon_mean,
    _is_excluded_source_id,
    _is_near_duplicate_coord,
    _is_usable_photo_entry,
    _l2_normalize,
    compute_nonlocal_hubness,
    is_clean_reference_source_id,
)

os.environ.setdefault("GEO_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

DEFAULT_GEOCLIP_DIR = Path("data/models/geoclip")
DEFAULT_VISUAL_INDICES_DIR = DEFAULT_GEOCLIP_DIR / "visual_indices"
WIKIMEDIA_API_URL = "https://commons.wikimedia.org/w/api.php"

# Public city-center coordinates for optional preset resolution (Nominatim fallback for any other city).
DEFAULT_CITY_CENTERS: dict[str, tuple[float, float]] = {
    # All 31 Iranian provincial capitals
    "tehran": (35.6892, 51.3890),
    "isfahan": (32.6546, 51.6680),
    "shiraz": (29.5918, 52.5837),
    "mashhad": (36.2605, 59.6168),
    "qom": (34.6401, 50.8764),
    "tabriz": (38.0962, 46.2738),
    "yazd": (31.8974, 54.3569),
    "karaj": (35.8400, 50.9391),
    "ahvaz": (31.3183, 48.6706),
    "kerman": (30.2839, 57.0834),
    "kermanshah": (34.3142, 47.0650),
    "urmia": (37.5527, 45.0761),
    "zahedan": (29.4963, 60.8629),
    "bandar abbas": (27.1832, 56.2666),
    "sanandaj": (35.3219, 46.9862),
    "hamadan": (34.7983, 48.5146),
    "arak": (34.0917, 49.6892),
    "sari": (36.5633, 53.0601),
    "gorgan": (36.8427, 54.4439),
    "qazvin": (36.2797, 50.0049),
    "zanjan": (36.6736, 48.4787),
    "ardabil": (38.2498, 48.2933),
    "bushehr": (28.9234, 50.8203),
    "khorramabad": (33.4878, 48.3558),
    "birjand": (32.8663, 59.2211),
    "bojnurd": (37.4747, 57.3290),
    "semnan": (35.5769, 53.3920),
    "yasuj": (30.6684, 51.5880),
    "ilam": (33.6374, 46.4227),
    "shahrekord": (32.3256, 50.8644),
    "rasht": (37.2808, 49.5832),
    # Major regional cities & notable historical/rural towns and villages
    "amol": (36.4696, 52.3507),
    "kashan": (33.9850, 51.4100),
    "lahijan": (37.2071, 50.0036),
    "ramsar": (36.9248, 50.6481),
    "kish": (26.5325, 53.9868),
    "qeshm": (26.9581, 56.2719),
    "masouleh": (37.1553, 48.9896),
    "abyaneh": (33.5844, 51.5924),
    "kandovan": (37.7945, 46.2485),
    "dezful": (32.3811, 48.4058),
    "abadan": (30.3392, 48.3043),
    "nishapur": (36.2133, 58.7958),
    "babol": (36.5387, 52.6765),
    "bandar-e anzali": (37.4727, 49.4622),
    "chabahar": (25.2919, 60.6430),
    "bam": (29.1060, 58.3570),
    "shushtar": (32.0455, 48.8567),
    "meybod": (32.2501, 54.0166),
    "nain": (32.8601, 53.0875),
    "maragheh": (37.3919, 46.2392),
    "borujerd": (33.8973, 48.7516),
    "malayer": (34.2969, 48.8235),
    "shahroud": (36.4182, 54.9763),
    "damghan": (36.1683, 54.3480),
    "sabzevar": (36.2126, 57.6819),
    "gonbad-e kavus": (37.2500, 55.1672),
    "palangan": (35.0695, 46.6056),
    "meymand": (30.2244, 55.3750),
}

IRAN_PROVINCIAL_CAPITALS: tuple[str, ...] = (
    "Tehran", "Isfahan", "Shiraz", "Mashhad", "Qom", "Tabriz", "Yazd", "Karaj",
    "Ahvaz", "Kerman", "Kermanshah", "Urmia", "Zahedan", "Bandar Abbas",
    "Sanandaj", "Hamadan", "Arak", "Sari", "Gorgan", "Qazvin", "Zanjan",
    "Ardabil", "Bushehr", "Khorramabad", "Birjand", "Bojnurd", "Semnan",
    "Yasuj", "Ilam", "Shahrekord", "Rasht",
)

IRAN_REGIONAL_AND_RURAL: tuple[str, ...] = (
    "Amol", "Kashan", "Lahijan", "Ramsar", "Kish", "Qeshm", "Masouleh",
    "Abyaneh", "Kandovan", "Dezful", "Abadan", "Nishapur", "Babol",
    "Bandar-e Anzali", "Chabahar", "Bam", "Shushtar", "Meybod", "Nain",
    "Maragheh", "Borujerd", "Malayer", "Shahroud", "Damghan", "Sabzevar",
    "Gonbad-e Kavus", "Palangan", "Meymand",
)

VISUAL_INDEX_PRESETS: dict[str, dict[str, Any]] = {
    "iran-top10": {
        "cities": [
            "Tehran", "Isfahan", "Shiraz", "Mashhad", "Qom",
            "Amol", "Rasht", "Tabriz", "Yazd", "Karaj",
        ],
        "categories": [],
        "bounds": (44.0, 25.0, 63.5, 40.0),
    },
    "iran-all-provinces": {
        "cities": list(IRAN_PROVINCIAL_CAPITALS) + list(IRAN_REGIONAL_AND_RURAL),
        "categories": [
            "Villages in Iran",
            "Towns in Iran",
            "Cities in Iran",
            "Historical villages in Iran",
            "Landmarks in Iran",
        ],
        "bounds": (44.0, 25.0, 63.5, 40.0),
    },
}


def register_visual_index_preset(
    name: str,
    cities: list[str],
    categories: list[str] | None = None,
    bounds: tuple[float, float, float, float] | None = None,
) -> None:
    """Register a custom country/regional preset for `build_visual_index`."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Preset name cannot be empty")
    VISUAL_INDEX_PRESETS[key] = {
        "cities": [c.strip() for c in cities if c and c.strip()],
        "categories": [c.strip() for c in (categories or []) if c and c.strip()],
        "bounds": bounds,
    }


def get_visual_index_preset(name: str) -> dict[str, Any] | None:
    """Return a copy of a registered visual index preset, or None if unknown."""
    key = name.strip().lower()
    p = VISUAL_INDEX_PRESETS.get(key)
    if p is None:
        return None
    return {
        "cities": list(p.get("cities", [])),
        "categories": list(p.get("categories", [])),
        "bounds": p.get("bounds"),
    }

# Singleton cache keyed by resolved indices directory
_INDEX_CACHE: dict[str, "VisualReferenceIndex"] = {}


def resolve_city_center(city_name: str) -> tuple[float, float] | None:
    """Resolve a city name to (lat, lon) via preset table or Nominatim fallback."""
    key = city_name.strip().lower()
    if key in DEFAULT_CITY_CENTERS:
        return DEFAULT_CITY_CENTERS[key]
    try:
        from sina_osint.core.entity_grounder import _nominatim_search

        hits = _nominatim_search(city_name, limit=1)
        if hits:
            return (float(hits[0]["lat"]), float(hits[0]["lon"]))
    except Exception:
        pass
    return None


def fetch_wikimedia_city_geophotos(
    city_name: str,
    lat: float,
    lon: float,
    limit: int = 60,
    radius_m: int = 10000,
    max_dist_km: float = 35.0,
    max_per_cell: int = 4,
    thumb_width: int = 256,
    timeout: float = 15.0,
) -> list[dict[str, Any]]:
    """Fetch diverse public geotagged Wikimedia Commons photo metadata for a city."""
    from sina_osint.core.auto_pipeline import http_get_with_retry

    lim = max(1, min(200, int(limit)))
    rad = max(500, min(10000, int(radius_m)))
    collected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    cell_counts: dict[tuple[int, int], int] = {}

    def _consume_pages(pages: list[dict[str, Any]]) -> None:
        for pg in pages:
            if len(collected) >= lim:
                return
            title = str(pg.get("title", "")).strip()
            page_id = str(pg.get("pageid", title))
            if not title or page_id in seen_ids:
                continue
            coords = pg.get("coordinates") or []
            if not coords:
                continue
            try:
                plat = float(coords[0]["lat"])
                plon = float(coords[0]["lon"])
            except Exception:
                continue
            if not (math.isfinite(plat) and math.isfinite(plon) and -90.0 <= plat <= 90.0 and -180.0 <= plon <= 180.0):
                continue
            if haversine_m(lat, lon, plat, plon) / 1000.0 > max_dist_km:
                continue
            infos = pg.get("imageinfo") or []
            if not infos:
                continue
            ii = infos[0]
            mime = str(ii.get("mime", ""))
            w = int(ii.get("width", 0) or 0)
            h = int(ii.get("height", 0) or 0)
            if not _is_usable_photo_entry(title, mime, w, h):
                continue
            thumb_url = str(ii.get("thumburl") or ii.get("url") or "").strip()
            if not thumb_url.startswith("http"):
                continue
            # Spatial diversity cap (~50 m cell)
            cell_key = (int(round(plat / 0.00045)), int(round(plon / 0.00055)))
            if cell_counts.get(cell_key, 0) >= max_per_cell:
                continue
            seen_ids.add(page_id)
            cell_counts[cell_key] = cell_counts.get(cell_key, 0) + 1
            collected.append(
                {
                    "lat": plat,
                    "lon": plon,
                    "city_label": city_name,
                    "source_id": f"wm:{page_id}|{title}",
                    "pageid": page_id,
                    "title": title,
                    "thumburl": thumb_url,
                }
            )

    # Pass 1: Wikimedia Commons geosearch around city center (exact radius <= 10 km)
    offsets = [(0.0, 0.0)]
    if lim > 35:
        # Multi-center tiling slightly expands urban coverage while staying inside the city
        offsets.extend([(0.035, 0.0), (-0.035, 0.0), (0.0, 0.045), (0.0, -0.045)])
    if lim > 50:
        offsets.extend([(0.035, 0.045), (0.035, -0.045), (-0.035, 0.045), (-0.035, -0.045)])

    for dlat, dlon in offsets:
        if len(collected) >= lim:
            break
        params = {
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "generator": "geosearch",
            "ggsnamespace": "6",
            "ggscoord": f"{lat + dlat:.5f}|{lon + dlon:.5f}",
            "ggsradius": str(rad),
            "ggslimit": str(min(50, max(20, lim))),
            "prop": "coordinates|imageinfo",
            "coprop": "type|name",
            "iiprop": "url|mime|size",
            "iiurlwidth": str(int(thumb_width)),
        }
        try:
            resp = http_get_with_retry(WIKIMEDIA_API_URL, params=params, timeout=timeout, max_retries=2)
            if resp.status_code == 200:
                data = resp.json()
                pages = (data.get("query") or {}).get("pages") or []
                _consume_pages(pages)
        except Exception:
            continue

    # Pass 2: Fallback text search for geotagged photos if geosearch was sparse
    if len(collected) < lim:
        params_s = {
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "generator": "search",
            "gsrnamespace": "6",
            "gsrsearch": f"hascoordinates {city_name}",
            "gsrlimit": str(min(50, lim - len(collected) + 15)),
            "prop": "coordinates|imageinfo",
            "iiprop": "url|mime|size",
            "iiurlwidth": str(int(thumb_width)),
        }
        try:
            resp = http_get_with_retry(WIKIMEDIA_API_URL, params=params_s, timeout=timeout, max_retries=2)
            if resp.status_code == 200:
                data = resp.json()
                pages = (data.get("query") or {}).get("pages") or []
                _consume_pages(pages)
        except Exception:
            pass

    return collected[:lim]


def fetch_wikimedia_category_geophotos(
    category_name: str,
    limit: int = 120,
    max_per_cell: int = 3,
    thumb_width: int = 256,
    timeout: float = 15.0,
    bounds: tuple[float, float, float, float] | None = None,
) -> list[dict[str, Any]]:
    """Fetch public geotagged Wikimedia Commons photos from a category (cities, towns, villages)."""
    from sina_osint.core.auto_pipeline import http_get_with_retry

    clean_cat = category_name.strip().removeprefix("Category:").strip()
    if not clean_cat:
        return []

    lim = max(1, min(300, int(limit)))
    collected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    cell_counts: dict[tuple[int, int], int] = {}

    def _consume_pages(pages: list[dict[str, Any]]) -> None:
        for pg in pages:
            if len(collected) >= lim:
                return
            title = str(pg.get("title", "")).strip()
            page_id = str(pg.get("pageid", title))
            if not title or page_id in seen_ids:
                continue
            coords = pg.get("coordinates") or []
            if not coords:
                continue
            try:
                plat = float(coords[0]["lat"])
                plon = float(coords[0]["lon"])
            except Exception:
                continue
            if not (math.isfinite(plat) and math.isfinite(plon) and -90.0 <= plat <= 90.0 and -180.0 <= plon <= 180.0):
                continue
            if bounds is not None:
                w, s, e, n = bounds
                if not (w <= plon <= e and s <= plat <= n):
                    continue
            infos = pg.get("imageinfo") or []
            if not infos:
                continue
            ii = infos[0]
            mime = str(ii.get("mime", ""))
            iw = int(ii.get("width", 0) or 0)
            ih = int(ii.get("height", 0) or 0)
            if not _is_usable_photo_entry(title, mime, iw, ih):
                continue
            thumb_url = str(ii.get("thumburl") or ii.get("url") or "").strip()
            if not thumb_url.startswith("http"):
                continue
            cell_key = (int(round(plat / 0.00045)), int(round(plon / 0.00055)))
            if cell_counts.get(cell_key, 0) >= max_per_cell:
                continue
            seen_ids.add(page_id)
            cell_counts[cell_key] = cell_counts.get(cell_key, 0) + 1
            collected.append(
                {
                    "lat": plat,
                    "lon": plon,
                    "city_label": clean_cat,
                    "source_id": f"wm:{page_id}|{title}",
                    "pageid": page_id,
                    "title": title,
                    "thumburl": thumb_url,
                }
            )

    # Pass 1: paginated search within category for files with coordinates
    offset = 0
    while len(collected) < lim and offset < lim * 3:
        batch = min(50, max(20, lim - len(collected) + 10))
        params = {
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "generator": "search",
            "gsrnamespace": "6",
            "gsrsearch": f'incategory:"{clean_cat}" hascoordinates',
            "gsrlimit": str(batch),
            "gsroffset": str(offset),
            "prop": "coordinates|imageinfo",
            "coprop": "type|name",
            "iiprop": "url|mime|size",
            "iiurlwidth": str(int(thumb_width)),
        }
        try:
            resp = http_get_with_retry(WIKIMEDIA_API_URL, params=params, timeout=timeout, max_retries=2)
            if resp.status_code != 200:
                break
            data = resp.json()
            pages = (data.get("query") or {}).get("pages") or []
            if not pages:
                break
            _consume_pages(pages)
            cont = data.get("continue") or {}
            if "gsroffset" not in cont:
                break
            offset = int(cont["gsroffset"])
        except Exception:
            break

    # Pass 2: fallback categorymembers if search returned sparse results
    if len(collected) < lim:
        params_cm = {
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "generator": "categorymembers",
            "gcmtitle": f"Category:{clean_cat}",
            "gcmtype": "file",
            "gcmnamespace": "6",
            "gcmlimit": str(min(50, max(20, lim - len(collected) + 10))),
            "prop": "coordinates|imageinfo",
            "coprop": "type|name",
            "iiprop": "url|mime|size",
            "iiurlwidth": str(int(thumb_width)),
        }
        try:
            resp = http_get_with_retry(WIKIMEDIA_API_URL, params=params_cm, timeout=timeout, max_retries=2)
            if resp.status_code == 200:
                data = resp.json()
                pages = (data.get("query") or {}).get("pages") or []
                _consume_pages(pages)
        except Exception:
            pass

    return collected[:lim]


def _save_build_checkpoint(
    ckpt_prefix: Path,
    lats: list[float],
    lons: list[float],
    embeds: list[np.ndarray],
    city_labels: list[str],
    source_ids: list[str],
    done_cities: list[str],
    done_categories: list[str],
    city_counts: dict[str, int],
    category_counts: dict[str, int],
) -> None:
    ckpt_prefix.parent.mkdir(parents=True, exist_ok=True)
    if embeds:
        np.savez_compressed(
            ckpt_prefix.with_suffix(".npz"),
            lat=np.asarray(lats, dtype=np.float32),
            lon=np.asarray(lons, dtype=np.float32),
            embed=np.vstack(embeds).astype(np.float16),
            city_label=np.asarray(city_labels, dtype=str),
            source_id=np.asarray(source_ids, dtype=str),
        )
    state = {
        "done_cities": done_cities,
        "done_categories": done_categories,
        "city_counts": city_counts,
        "category_counts": category_counts,
        "n_items": len(embeds),
    }
    ckpt_prefix.with_suffix(".state.json").write_text(
        json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def build_visual_index(
    cities: list[str] | None = None,
    pack_name: str = "iran_v2v_v1",
    per_city: int = 60,
    out_dir: str | Path = DEFAULT_VISUAL_INDICES_DIR,
    model_dir: str | Path = DEFAULT_GEOCLIP_DIR,
    polite_delay_s: float = 0.08,
    radius_m: int = 10000,
    verbose: bool = True,
    preset: str | None = None,
    categories: list[str] | None = None,
    per_category: int = 120,
    checkpoint_path: str | Path | None = None,
    resume: bool = False,
    bounds: tuple[float, float, float, float] | None = None,
    exclude_source_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Build a compact `.npz` Vision-to-Vision reference index from Wikimedia Commons thumbnails."""
    from concurrent.futures import ThreadPoolExecutor
    import certifi
    import requests
    import sina_osint
    from sina_osint.core.visual_prior import get_visual_prior_engine

    t0 = time.monotonic()
    clean_name = "".join(ch for ch in pack_name.strip() if ch.isalnum() or ch in ("_", "-"))
    if not clean_name:
        raise ValueError("Invalid pack_name")

    resolved_cities = [c.strip() for c in (cities or []) if c and c.strip()]
    resolved_categories = [c.strip() for c in (categories or []) if c and c.strip()]
    resolved_bounds = bounds
    if preset:
        pinfo = get_visual_index_preset(preset)
        if pinfo is None:
            raise ValueError(f"Unknown visual index preset '{preset}'. Available: {sorted(VISUAL_INDEX_PRESETS)}")
        seen_c = {c.lower() for c in resolved_cities}
        for c in pinfo["cities"]:
            if c.lower() not in seen_c:
                resolved_cities.append(c)
                seen_c.add(c.lower())
        seen_cat = {c.lower() for c in resolved_categories}
        for cat in pinfo["categories"]:
            if cat.lower() not in seen_cat:
                resolved_categories.append(cat)
                seen_cat.add(cat.lower())
        if resolved_bounds is None:
            resolved_bounds = pinfo.get("bounds")

    engine = get_visual_prior_engine(model_dir=model_dir, enable_synthetic_grid=False)
    if not engine.is_available():
        raise RuntimeError(f"GeoCLIP vision model unavailable in {model_dir}")

    lats: list[float] = []
    lons: list[float] = []
    embeds: list[np.ndarray] = []
    city_labels: list[str] = []
    source_ids: list[str] = []
    excluded_ids: set[str] = {
        s.strip() for s in (exclude_source_ids or set()) if str(s or "").strip()
    }
    excluded_ids.update({s.lower() for s in list(excluded_ids)})
    seen_source_ids: set[str] = set(excluded_ids)
    coord_buckets: dict[tuple[int, int], list[tuple[float, float]]] = {}
    city_counts: dict[str, int] = {}
    category_counts: dict[str, int] = {}
    done_cities: list[str] = []
    done_categories: list[str] = []

    ckpt_prefix = Path(checkpoint_path) if checkpoint_path else None
    if resume and ckpt_prefix is not None:
        st_p = ckpt_prefix.with_suffix(".state.json")
        npz_p = ckpt_prefix.with_suffix(".npz")
        if st_p.is_file() and npz_p.is_file():
            try:
                st = json.loads(st_p.read_text(encoding="utf-8"))
                done_cities = list(st.get("done_cities") or [])
                done_categories = list(st.get("done_categories") or [])
                city_counts = dict(st.get("city_counts") or {})
                category_counts = dict(st.get("category_counts") or {})
                with np.load(npz_p, allow_pickle=False) as z:
                    lat_a = np.asarray(z["lat"], dtype=np.float32).reshape(-1)
                    lon_a = np.asarray(z["lon"], dtype=np.float32).reshape(-1)
                    emb_a = np.asarray(z["embed"], dtype=np.float16)
                    cl_a = np.asarray(z["city_label"], dtype=str).reshape(-1)
                    sid_a = np.asarray(z["source_id"], dtype=str).reshape(-1)
                    for i in range(lat_a.shape[0]):
                        sid = str(sid_a[i])
                        la, lo = float(lat_a[i]), float(lon_a[i])
                        lats.append(la)
                        lons.append(lo)
                        embeds.append(emb_a[i])
                        city_labels.append(str(cl_a[i]))
                        source_ids.append(sid)
                        seen_source_ids.add(sid)
                        _add_coord_bucket(la, lo, coord_buckets)
                if verbose:
                    print(
                        f"[visual-index] Resumed checkpoint: items={len(embeds)}, "
                        f"done_cities={len(done_cities)}, done_categories={len(done_categories)}",
                        flush=True,
                    )
            except Exception as exc:
                if verbose:
                    print(f"[visual-index] Warning: could not resume checkpoint ({type(exc).__name__})", flush=True)

    done_cities_set = {c.lower() for c in done_cities}
    done_cats_set = {c.lower() for c in done_categories}

    session = requests.Session()
    session.headers.update(
        {"User-Agent": f"SinaOSINT/{sina_osint.__version__} (+https://github.com/sina-osint/sina-osint; research geolocation)"}
    )

    def _download_thumb(ent: dict[str, Any]) -> tuple[dict[str, Any], bytes | None]:
        for attempt in range(3):
            try:
                r = session.get(ent["thumburl"], timeout=12.0, verify=certifi.where())
                if r.status_code == 200 and r.content:
                    return ent, r.content
                if r.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                return ent, None
            except Exception:
                if attempt < 2:
                    time.sleep(0.6 * (attempt + 1))
                    continue
                return ent, None
        return ent, None

    def _encode_batch(entries: list[dict[str, Any]]) -> int:
        # Filter duplicates before downloading
        filtered: list[dict[str, Any]] = []
        for ent in entries:
            sid = str(ent.get("source_id", ""))
            la, lo = float(ent["lat"]), float(ent["lon"])
            if not sid or sid in seen_source_ids or _is_excluded_source_id(sid, excluded_ids):
                continue
            if _is_near_duplicate_coord(la, lo, coord_buckets, min_dist_m=5.0):
                continue
            filtered.append(ent)
        if not filtered:
            return 0

        ok_n = 0
        pending_ents: list[dict[str, Any]] = []
        pending_imgs: list[Image.Image] = []

        def _flush_pending() -> int:
            nonlocal pending_ents, pending_imgs
            if not pending_imgs:
                return 0
            flushed = 0
            if hasattr(engine, "encode_images_batch"):
                embs = engine.encode_images_batch(pending_imgs, batch_size=len(pending_imgs))
            else:
                embs = [engine.encode_image(im) for im in pending_imgs]
            for ent_p, emb in zip(pending_ents, embs):
                if emb is None or not bool(np.isfinite(emb).all()):
                    continue
                sid_p = str(ent_p["source_id"])
                la_p, lo_p = float(ent_p["lat"]), float(ent_p["lon"])
                if (
                    sid_p in seen_source_ids
                    or _is_excluded_source_id(sid_p, excluded_ids)
                    or _is_near_duplicate_coord(la_p, lo_p, coord_buckets, min_dist_m=5.0)
                ):
                    continue
                emb_n = _l2_normalize(np.asarray(emb, dtype=np.float32).reshape(-1), axis=0)
                lats.append(la_p)
                lons.append(lo_p)
                embeds.append(emb_n.astype(np.float16))
                city_labels.append(str(ent_p["city_label"]))
                source_ids.append(sid_p)
                seen_source_ids.add(sid_p)
                _add_coord_bucket(la_p, lo_p, coord_buckets)
                flushed += 1
            pending_ents = []
            pending_imgs = []
            return flushed

        # Bounded concurrency=2 thumbnail prefetch + batched CPU ONNX encode (chunk=8)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for ent, content in pool.map(_download_thumb, filtered):
                if not content:
                    continue
                try:
                    sid = str(ent["source_id"])
                    la, lo = float(ent["lat"]), float(ent["lon"])
                    if sid in seen_source_ids or _is_near_duplicate_coord(la, lo, coord_buckets, min_dist_m=5.0):
                        continue
                    with Image.open(io.BytesIO(content)) as im:
                        im_rgb = ImageOps.exif_transpose(im).convert("RGB")
                    pending_ents.append(ent)
                    pending_imgs.append(im_rgb)
                    if len(pending_imgs) >= 8:
                        ok_n += _flush_pending()
                except Exception:
                    continue
        ok_n += _flush_pending()
        return ok_n

    for raw_city in resolved_cities:
        cname = raw_city.strip()
        if not cname or cname.lower() in done_cities_set:
            continue
        tc = time.monotonic()
        center = resolve_city_center(cname)
        if center is None:
            if verbose:
                print(f"[visual-index] Skipping {cname}: could not resolve center", flush=True)
            city_counts[cname] = 0
            done_cities.append(cname)
            done_cities_set.add(cname.lower())
            continue
        clat, clon = center
        entries = fetch_wikimedia_city_geophotos(
            cname, clat, clon, limit=per_city, radius_m=radius_m
        )
        ok_city = _encode_batch(entries)
        city_counts[cname] = ok_city
        done_cities.append(cname)
        done_cities_set.add(cname.lower())
        if verbose:
            print(
                f"[visual-index] city={cname}: fetched={len(entries)}, encoded={ok_city}, total={len(embeds)} ({time.monotonic() - tc:.1f}s)",
                flush=True,
            )
        if ckpt_prefix is not None:
            _save_build_checkpoint(
                ckpt_prefix, lats, lons, embeds, city_labels, source_ids,
                done_cities, done_categories, city_counts, category_counts,
            )
        if polite_delay_s > 0:
            time.sleep(polite_delay_s)
        gc.collect()

    for raw_cat in resolved_categories:
        cat_name = raw_cat.strip()
        if not cat_name or cat_name.lower() in done_cats_set:
            continue
        tc = time.monotonic()
        entries = fetch_wikimedia_category_geophotos(
            cat_name, limit=per_category, bounds=resolved_bounds
        )
        ok_cat = _encode_batch(entries)
        category_counts[cat_name] = ok_cat
        done_categories.append(cat_name)
        done_cats_set.add(cat_name.lower())
        if verbose:
            print(
                f"[visual-index] category={cat_name}: fetched={len(entries)}, encoded={ok_cat}, total={len(embeds)} ({time.monotonic() - tc:.1f}s)",
                flush=True,
            )
        if ckpt_prefix is not None:
            _save_build_checkpoint(
                ckpt_prefix, lats, lons, embeds, city_labels, source_ids,
                done_cities, done_categories, city_counts, category_counts,
            )
        if polite_delay_s > 0:
            time.sleep(polite_delay_s)
        gc.collect()

    session.close()

    if not embeds:
        raise RuntimeError("No reference thumbnails encoded; visual index not written")

    emb_mat = np.vstack(embeds).astype(np.float16)
    lat_arr = np.asarray(lats, dtype=np.float32)
    lon_arr = np.asarray(lons, dtype=np.float32)
    city_arr = np.asarray(city_labels, dtype=str)
    src_arr = np.asarray(source_ids, dtype=str)

    provinces_covered = sorted(
        {p for p in IRAN_PROVINCIAL_CAPITALS if city_counts.get(p, 0) > 0}
    )

    out_path = Path(out_dir) / f"{clean_name}.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "pack_name": clean_name,
        "preset": preset or "custom",
        "n_items": int(emb_mat.shape[0]),
        "embed_dim": int(emb_mat.shape[1]),
        "n_cities": len([k for k, v in city_counts.items() if v > 0]),
        "n_provinces_covered": len(provinces_covered),
        "provinces_covered": provinces_covered,
        "cities": city_counts,
        "categories": category_counts,
        "source": "wikimedia_commons_geosearch_and_categories",
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    np.savez_compressed(
        out_path,
        lat=lat_arr,
        lon=lon_arr,
        embed=emb_mat,
        city_label=city_arr,
        source_id=src_arr,
        meta_json=np.asarray(json.dumps(meta, ensure_ascii=False)),
    )
    meta["path"] = str(out_path)
    meta["size_mb"] = round(out_path.stat().st_size / (1024 * 1024), 3)
    # Invalidate singleton cache for this directory so subsequent queries see the new pack
    _INDEX_CACHE.pop(str(Path(out_dir).resolve()), None)
    return meta


def list_visual_indices(indices_dir: str | Path = DEFAULT_VISUAL_INDICES_DIR) -> list[dict[str, Any]]:
    """List installed `.npz` Vision-to-Vision reference packs."""
    d = Path(indices_dir)
    if not d.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for npz_p in sorted(d.glob("*.npz")):
        info: dict[str, Any] = {
            "pack_name": npz_p.stem,
            "path": str(npz_p),
            "size_mb": round(npz_p.stat().st_size / (1024 * 1024), 3),
            "ready": False,
            "n_items": 0,
            "embed_dim": 0,
        }
        try:
            with np.load(npz_p, allow_pickle=False) as z:
                if "lat" in z and "lon" in z and "embed" in z:
                    info["n_items"] = int(z["embed"].shape[0])
                    info["embed_dim"] = int(z["embed"].shape[1]) if z["embed"].ndim == 2 else 0
                    info["ready"] = info["n_items"] > 0 and info["embed_dim"] > 0
                if "meta_json" in z:
                    m = json.loads(str(z["meta_json"].item()))
                    if isinstance(m, dict):
                        info["cities"] = m.get("cities", {})
        except Exception as exc:
            info["error"] = type(exc).__name__
        out.append(info)
    return out


class VisualReferenceIndex:
    """In-memory Vision-to-Vision cosine similarity index over compact `.npz` packs."""

    def __init__(self, indices_dir: str | Path = DEFAULT_VISUAL_INDICES_DIR) -> None:
        self.indices_dir = Path(indices_dir)
        self._loaded = False
        self._packs: list[str] = []
        self._lats: np.ndarray | None = None
        self._lons: np.ndarray | None = None
        self._embeds: np.ndarray | None = None
        self._city_labels: np.ndarray | None = None
        self._source_ids: np.ndarray | None = None
        self._r_gal: np.ndarray | None = None

    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return self._embeds is not None and self._embeds.shape[0] > 0
        self._loaded = True
        if not self.indices_dir.is_dir():
            return False

        lat_parts: list[np.ndarray] = []
        lon_parts: list[np.ndarray] = []
        emb_parts: list[np.ndarray] = []
        city_parts: list[np.ndarray] = []
        src_parts: list[np.ndarray] = []
        expected_dim = 0

        seen_sids: set[str] = set()
        coord_buckets: dict[tuple[int, int], list[tuple[float, float]]] = {}
        for npz_p in sorted(self.indices_dir.glob("*.npz")):
            try:
                with np.load(npz_p, allow_pickle=False) as z:
                    if not all(k in z for k in ("lat", "lon", "embed")):
                        continue
                    lat = np.asarray(z["lat"], dtype=np.float32).reshape(-1)
                    lon = np.asarray(z["lon"], dtype=np.float32).reshape(-1)
                    emb = np.asarray(z["embed"], dtype=np.float32)
                    if emb.ndim != 2 or lat.shape[0] != emb.shape[0] or lon.shape[0] != emb.shape[0] or emb.shape[0] == 0:
                        continue
                    norms = np.linalg.norm(emb, axis=1)
                    valid = (
                        np.isfinite(lat)
                        & np.isfinite(lon)
                        & (np.abs(lat) <= 90.0)
                        & (np.abs(lon) <= 180.0)
                        & np.isfinite(emb).all(axis=1)
                        & np.isfinite(norms)
                        & (norms > 1e-6)
                    )
                    if not np.any(valid):
                        continue
                    if expected_dim == 0:
                        expected_dim = int(emb.shape[1])
                    elif emb.shape[1] != expected_dim:
                        continue
                    sid_raw = (
                        np.asarray(z["source_id"], dtype=str).reshape(-1)
                        if "source_id" in z and z["source_id"].shape[0] == valid.shape[0]
                        else np.array([f"{npz_p.stem}:{i}" for i in range(valid.shape[0])], dtype=str)
                    )
                    # Deduplicate across multiple packs by BOTH source_id and <= 5.0 m spatial proximity
                    keep_mask = np.zeros(valid.shape[0], dtype=bool)
                    for i in range(valid.shape[0]):
                        if not valid[i]:
                            continue
                        s_i = str(sid_raw[i])
                        if s_i and s_i in seen_sids:
                            continue
                        la_i, lo_i = float(lat[i]), float(lon[i])
                        if _is_near_duplicate_coord(la_i, lo_i, coord_buckets, min_dist_m=5.0):
                            continue
                        keep_mask[i] = True
                        if s_i:
                            seen_sids.add(s_i)
                        _add_coord_bucket(la_i, lo_i, coord_buckets)
                    if not np.any(keep_mask):
                        continue
                    lat = lat[keep_mask]
                    lon = lon[keep_mask]
                    emb = _l2_normalize(emb[keep_mask], axis=1)
                    cl = (
                        np.asarray(z["city_label"], dtype=str).reshape(-1)[keep_mask]
                        if "city_label" in z and z["city_label"].shape[0] == keep_mask.shape[0]
                        else np.full(lat.shape[0], "", dtype=str)
                    )
                    sid = sid_raw[keep_mask]
                    lat_parts.append(lat)
                    lon_parts.append(lon)
                    emb_parts.append(emb.astype(np.float32))
                    city_parts.append(cl)
                    src_parts.append(sid)
                    self._packs.append(npz_p.stem)
            except Exception:
                continue

        if not emb_parts:
            return False
        self._lats = np.concatenate(lat_parts)
        self._lons = np.concatenate(lon_parts)
        self._embeds = np.vstack(emb_parts)
        self._city_labels = np.concatenate(city_parts)
        self._source_ids = np.concatenate(src_parts)
        self._r_gal = None
        return True

    @staticmethod
    def _compute_nonlocal_hubness(
        lats: np.ndarray,
        lons: np.ndarray,
        embeds: np.ndarray,
        k_neighbors: int = 10,
        min_far_km: float = 5.0,
    ) -> np.ndarray | None:
        """Compute non-local (> min_far_km) top-K mean cosine similarity per gallery item for CSLS hubness suppression."""
        return compute_nonlocal_hubness(lats, lons, embeds, k_neighbors=k_neighbors, min_far_km=min_far_km)

    def query_embedding(
        self,
        img_emb: np.ndarray,
        top_k: int = 20,
        cluster_radius_km: float = 1.0,
        min_single_sim: float = 0.82,
        min_single_margin: float = 0.10,
        min_cluster_sim: float = 0.76,
        min_cluster_margin: float = 0.09,
    ) -> dict[str, Any]:
        """Query the Vision-to-Vision reference index with an L2-normalized image embedding."""
        empty = {
            "ok": False,
            "n_indexed": 0,
            "packs": [],
            "top1_sim": 0.0,
            "runner_up_sim": 0.0,
            "v2v_margin": 0.0,
            "cluster_size": 0,
            "cluster_spread_m": 9999.0,
            "confident": False,
            "clusters": [],
            "top_matches": [],
        }
        if not self._ensure_loaded() or self._embeds is None or self._lats is None or self._lons is None:
            return empty

        raw = np.asarray(img_emb, dtype=np.float32).reshape(-1)
        if raw.size != self._embeds.shape[1] or not bool(np.isfinite(raw).all()):
            empty["n_indexed"] = int(self._embeds.shape[0])
            empty["packs"] = list(self._packs)
            return empty
        if float(np.linalg.norm(raw)) < 1e-12:
            empty["n_indexed"] = int(self._embeds.shape[0])
            empty["packs"] = list(self._packs)
            return empty

        emb = _l2_normalize(raw, axis=0)
        raw_sims = self._embeds @ emb
        if not bool(np.isfinite(raw_sims).all()):
            raw_sims = np.where(np.isfinite(raw_sims), raw_sims, -1.0)

        n = int(raw_sims.shape[0])
        # Thresholded non-local CSLS hubness suppression (RTO-02a):
        # Penalizes degenerate blank/solid/noise/gradient hub queries & gallery hubs whose
        # non-local (> 5 km) top-10 mean cosine exceeds tau=0.73, while leaving sharp real
        # landmarks (r_q, r_gal <= 0.73) completely unpenalized.
        # Compute gallery hubness lazily only when query non-local baseline exceeds 0.60.
        sims = raw_sims
        if n >= 16:
            top1_raw = int(np.argmax(raw_sims))
            la_r = np.radians(self._lats.astype(np.float32))
            lo_r = np.radians(self._lons.astype(np.float32))
            la0_r = float(la_r[top1_raw])
            lo0_r = float(lo_r[top1_raw])
            dlat_q = la_r - la0_r
            dlon_q = lo_r - lo0_r
            a_q = np.sin(dlat_q * 0.5) ** 2 + math.cos(la0_r) * np.cos(la_r) * (np.sin(dlon_q * 0.5) ** 2)
            dkm_q = 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a_q, 0.0, 1.0)))
            far_q = raw_sims[dkm_q > 5.0]
            if far_q.size >= 10:
                tau = 0.73
                r_q = float(np.mean(np.partition(far_q, -10)[-10:]))
                if r_q > 0.60:
                    if self._r_gal is None:
                        self._r_gal = self._compute_nonlocal_hubness(self._lats, self._lons, self._embeds)
                    q_pen = max(0.0, r_q - tau)
                    g_pen = np.maximum(0.0, self._r_gal - tau) if self._r_gal is not None else 0.0
                    if q_pen > 0.0 or (isinstance(g_pen, np.ndarray) and bool(np.any(g_pen > 0.0))):
                        sims = raw_sims - (q_pen + g_pen)

        k = min(max(1, int(top_k)), n)
        top_idx = np.argpartition(sims, -k)[-k:]
        top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]

        # Greedy spatial clustering (<= cluster_radius_km)
        used = np.zeros(k, dtype=bool)
        clusters: list[dict[str, Any]] = []
        for i in range(k):
            if used[i]:
                continue
            gi = int(top_idx[i])
            la0, lo0 = float(self._lats[gi]), float(self._lons[gi])
            members = [i]
            used[i] = True
            for j in range(i + 1, k):
                if used[j]:
                    continue
                gj = int(top_idx[j])
                d_km = haversine_m(la0, lo0, float(self._lats[gj]), float(self._lons[gj])) / 1000.0
                if d_km <= cluster_radius_km:
                    members.append(j)
                    used[j] = True
            m_gidx = np.asarray([int(top_idx[m]) for m in members], dtype=np.int32)
            m_sims = sims[m_gidx]
            w = np.maximum(1e-4, np.exp((m_sims - float(np.max(m_sims))) * 20.0))
            w_sum = float(np.sum(w))
            c_lat = float(np.sum(self._lats[m_gidx] * w) / w_sum)
            c_lon = _circular_lon_mean(self._lons[m_gidx], w)
            if m_gidx.size >= 2:
                spread_m = float(
                    max(
                        haversine_m(c_lat, c_lon, float(self._lats[g]), float(self._lons[g]))
                        for g in m_gidx
                    )
                )
            else:
                spread_m = 250.0
            clusters.append(
                {
                    "lat": round(c_lat, 6),
                    "lon": round(c_lon, 6),
                    "sim": round(float(m_sims[0]), 4),
                    "city_label": str(self._city_labels[gi]) if self._city_labels is not None else "",
                    "source_id": str(self._source_ids[gi]) if self._source_ids is not None else "",
                    "n_members": int(m_gidx.size),
                    "spread_m": round(max(50.0, spread_m), 1),
                }
            )

        clusters.sort(key=lambda c: (float(c["sim"]), int(c["n_members"])), reverse=True)
        top1_sim = float(clusters[0]["sim"]) if clusters else 0.0
        cluster2_sim = float(clusters[1]["sim"]) if len(clusters) >= 2 else 0.0
        # Full-gallery runner-up check outside winning cluster radius (RTC-03):
        # prevents single-cluster top_k saturation from fabricating runner_up_sim=0.0.
        full_runner_up = 0.0
        if clusters:
            la_r = np.radians(self._lats.astype(np.float32))
            lo_r = np.radians(self._lons.astype(np.float32))
            cw_la = math.radians(float(clusters[0]["lat"]))
            cw_lo = math.radians(float(clusters[0]["lon"]))
            dlat_w = la_r - cw_la
            dlon_w = lo_r - cw_lo
            a_w = np.sin(dlat_w * 0.5) ** 2 + math.cos(cw_la) * np.cos(la_r) * (np.sin(dlon_w * 0.5) ** 2)
            d_win_km = 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a_w, 0.0, 1.0)))
            seed_gi = int(top_idx[0])
            cs_la = float(la_r[seed_gi])
            cs_lo = float(lo_r[seed_gi])
            dlat_s = la_r - cs_la
            dlon_s = lo_r - cs_lo
            a_s = np.sin(dlat_s * 0.5) ** 2 + math.cos(cs_la) * np.cos(la_r) * (np.sin(dlon_s * 0.5) ** 2)
            d_seed_km = 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a_s, 0.0, 1.0)))
            outside = (d_win_km > float(cluster_radius_km)) & (d_seed_km > float(cluster_radius_km))
            if bool(np.any(outside)):
                full_runner_up = float(np.max(sims[outside]))
        runner_up_sim = max(0.0, cluster2_sim, full_runner_up)
        v2v_margin = round(top1_sim - runner_up_sim, 4)
        cl_size = int(clusters[0]["n_members"]) if clusters else 0
        cl_spread = float(clusters[0]["spread_m"]) if clusters else 9999.0

        confident = bool(
            (top1_sim >= min_single_sim and v2v_margin >= min_single_margin)
            or (
                top1_sim >= min_cluster_sim
                and cl_size >= 2
                and cl_spread <= cluster_radius_km * 1000.0
                and v2v_margin >= min_cluster_margin
            )
        )

        top_matches = [
            {
                "lat": round(float(self._lats[int(idx)]), 6),
                "lon": round(float(self._lons[int(idx)]), 6),
                "sim": round(float(sims[int(idx)]), 4),
                "city_label": str(self._city_labels[int(idx)]) if self._city_labels is not None else "",
                "source_id": str(self._source_ids[int(idx)]) if self._source_ids is not None else "",
            }
            for idx in top_idx[:5]
        ]

        return {
            "ok": True,
            "n_indexed": n,
            "packs": list(self._packs),
            "top1_sim": round(top1_sim, 4),
            "runner_up_sim": round(runner_up_sim, 4),
            "v2v_margin": v2v_margin,
            "cluster_size": cl_size,
            "cluster_spread_m": round(cl_spread, 1),
            "confident": confident,
            "clusters": clusters[:5],
            "top_matches": top_matches,
        }


def get_visual_reference_index(
    indices_dir: str | Path = DEFAULT_VISUAL_INDICES_DIR,
) -> VisualReferenceIndex:
    key = str(Path(indices_dir).resolve())
    if key not in _INDEX_CACHE:
        _INDEX_CACHE[key] = VisualReferenceIndex(indices_dir=indices_dir)
    return _INDEX_CACHE[key]


def query_visual_reference_index(
    img_emb: np.ndarray,
    indices_dir: str | Path = DEFAULT_VISUAL_INDICES_DIR,
    **kwargs: Any,
) -> dict[str, Any]:
    return get_visual_reference_index(indices_dir=indices_dir).query_embedding(img_emb, **kwargs)
