"""Isolated Wikimedia Commons blind benchmark harvester for Iran (case_04..case_09).

STRICT TWO-WORLD ISOLATION:
- Lives strictly inside benchmark/ (NEVER imported by sina_osint/).
- Strips 100% of EXIF/XMP/IPTC/GPS metadata by re-encoding raw RGB pixel arrays.
- Writes ONLY opaque blind filenames: cases/case_04/input.jpg ... cases/case_09/input.jpg.
- Writes ground-truth coordinates ONLY into %USERPROFILE%/.sina_osint_gt.dat via oracle.py.
- NEVER prints raw GT lat/lon, city names, landmark names, or Wikimedia titles to stdout.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import certifi
import cv2
import numpy as np
from PIL import Image
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.oracle import GT_PATH, _load_gt_from, _save_gt_to

os.environ.setdefault("SSL_CERT_FILE", certifi.where())

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {
    "User-Agent": "SinaOSINT-BlindBenchmark/5.2 (research evaluation; contact: local-audit)",
}

# Search specs: list of (lat, lon, radius_m, search_keywords) kept strictly inside benchmark/.
CASE_SPECS: list[dict[str, Any]] = [
    {
        "case_id": "case_04",
        "category": "street_persian_signage",
        "unsolvable": False,
        "coords": [
            (35.6892, 51.3890, 5000),  # Tehran central street/bazaar/storefronts
            (35.7219, 51.3940, 4000),  # Tehran Valiasr/Karimkhan
            (32.6546, 51.6680, 4000),  # Isfahan central street
        ],
        "include_terms": ["street", "shop", "sign", "store", "bazaar", "avenue", "boulevard", "khiaban", "square", "valiasr", "enghelab"],
        "exclude_terms": ["map", "logo", "flag", "diagram", "coat", "stamp", "coin", "portrait", "plaque", "poster", "document", "book", "menu", "indoor", "museum", "painting", "chart"],
        "max_dim": 1400,
    },
    {
        "case_id": "case_05",
        "category": "urban_landmark_non_tehran",
        "unsolvable": False,
        "coords": [
            (32.6577, 51.6775, 4000),  # Isfahan major square/bridge/skyline
            (29.6103, 52.5311, 4000),  # Shiraz urban landmark
            (38.0792, 46.2887, 4000),  # Tabriz urban square/landmark
            (36.2880, 59.6157, 4000),  # Mashhad urban skyline/landmark
        ],
        "include_terms": ["square", "bridge", "tower", "skyline", "view", "panorama", "park", "street", "city", "mosque", "bazaar", "palace", "citadel", "gate"],
        "exclude_terms": ["map", "logo", "diagram", "portrait", "coin", "stamp", "document", "painting", "chart", "close", "detail", "inscription", "tile", "carpet", "ceiling"],
        "max_dim": 1400,
    },
    {
        "case_id": "case_06",
        "category": "mountain_rural_horizon",
        "unsolvable": False,
        "coords": [
            (35.9519, 52.1096, 10000),  # Alborz / Damavand / Haraz highway
            (30.3500, 51.5000, 10000),  # Zagros mountain / rural valley
            (36.1200, 51.3500, 10000),  # Chalus / Dizin mountain road
            (32.5500, 51.2000, 10000),  # Rural plateau / hills
        ],
        "include_terms": ["mountain", "mount", "ridge", "valley", "road", "highway", "landscape", "view", "horizon", "damavand", "alborz", "zagros", "peak", "hill", "desert", "plain"],
        "exclude_terms": ["map", "logo", "diagram", "portrait", "flower", "insect", "bird", "plant", "mushroom", "rock close", "fossil", "indoor", "museum"],
        "max_dim": 1400,
    },
    {
        "case_id": "case_07",
        "category": "hard_urban_residential",
        "unsolvable": False,
        "coords": [
            (35.7350, 51.4300, 4000),
            (35.6750, 51.4100, 4000),
            (32.6400, 51.6850, 4000),
            (29.6250, 52.5450, 4000),
        ],
        "include_terms": ["alley", "kuche", "street", "house", "building", "apartment", "residential", "rooftop", "neighborhood", "district", "lane"],
        "exclude_terms": ["map", "logo", "diagram", "portrait", "coin", "stamp", "document", "painting", "azadi", "milad", "naqsh", "persepolis", "si-o-se", "shah"],
        "max_dim": 1400,
    },
    {
        "case_id": "case_08",
        "category": "degraded_occluded_stress",
        "unsolvable": False,
        "degrade": True,
        "coords": [
            (35.7000, 51.4000, 5000),
            (32.6540, 51.6680, 4000),
            (38.0750, 46.2920, 4000),
        ],
        "include_terms": ["street", "avenue", "square", "bridge", "building", "view", "facade", "intersection", "boulevard"],
        "exclude_terms": ["map", "logo", "diagram", "portrait", "document", "painting", "chart", "indoor"],
        "max_dim": 1280,
    },
    {
        "case_id": "case_09",
        "category": "unsolvable_decoy",
        "unsolvable": True,
        "coords": [
            (35.7100, 51.4200, 5000),
            (32.6500, 51.6700, 5000),
            (29.6200, 52.5300, 5000),
        ],
        "include_terms": ["tree", "trees", "leaf", "leaves", "flower", "grass", "wall", "brick", "cat", "pigeon", "park bench", "bush", "bark", "stone"],
        "exclude_terms": ["map", "logo", "diagram", "sign", "street", "square", "bridge", "mosque", "tower", "palace", "panorama", "skyline", "mountain"],
        "max_dim": 1200,
    },
]


def _get_json_retry(url: str, params: dict[str, Any], retries: int = 3) -> dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(
                url,
                params=params,
                headers=HEADERS,
                timeout=12,
                verify=certifi.where(),
            )
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.0 * attempt)
                continue
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            last_exc = exc
            time.sleep(1.0 * attempt)
    raise RuntimeError(f"Wikimedia API request failed: {last_exc}")


def _download_bytes_retry(url: str, retries: int = 3) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, headers=HEADERS, timeout=15, verify=certifi.where())
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.0 * attempt)
                continue
            r.raise_for_status()
            return r.content
        except Exception as exc:
            last_exc = exc
            time.sleep(1.0 * attempt)
    raise RuntimeError(f"Image download failed: {last_exc}")


def _query_geosearch_candidates(lat: float, lon: float, radius_m: int) -> list[dict[str, Any]]:
    params = {
        "action": "query",
        "format": "json",
        "generator": "geosearch",
        "ggscoord": f"{lat}|{lon}",
        "ggsradius": min(10000, max(500, int(radius_m))),
        "ggsnamespace": 6,  # File:
        "ggslimit": 50,
        "prop": "imageinfo|coordinates",
        "iiprop": "url|mime|size|extmetadata",
        "iiurlwidth": 960,
    }
    data = _get_json_retry(COMMONS_API, params)
    pages = list((data.get("query") or {}).get("pages", {}).values())
    out: list[dict[str, Any]] = []
    for p in pages:
        ii_list = p.get("imageinfo") or []
        coords = p.get("coordinates") or []
        if not ii_list or not coords:
            continue
        ii = ii_list[0]
        mime = str(ii.get("mime", "")).lower()
        if mime not in ("image/jpeg", "image/jpg"):
            continue
        w = int(ii.get("width", 0))
        h = int(ii.get("height", 0))
        if min(w, h) < 480:
            continue
        # Prefer smaller thumbnail URL, fallback to original URL
        dl_url = ii.get("thumburl") or ii.get("url")
        orig_url = ii.get("url")
        if not dl_url:
            continue
        ext = ii.get("extmetadata") or {}
        desc = str((ext.get("ImageDescription") or {}).get("value", "")).lower()
        lic = str((ext.get("LicenseShortName") or {}).get("value", "")).lower()
        if not any(k in lic for k in ("cc", "public domain", "pd", "gfdl", "mit", "bsd")):
            continue
        title = str(p.get("title", "")).lower()
        c0 = coords[0]
        out.append(
            {
                "pageid": int(p.get("pageid", 0)),
                "text": f"{title} {desc}",
                "lat": float(c0["lat"]),
                "lon": float(c0["lon"]),
                "w": w,
                "h": h,
                "url": str(dl_url),
                "orig_url": str(orig_url) if orig_url else str(dl_url),
            }
        )
    return out


def _score_candidate(cand: dict[str, Any], include_terms: list[str], exclude_terms: list[str]) -> int:
    txt = cand["text"]
    if any(ex in txt for ex in exclude_terms):
        return -100
    score = 0
    for term in include_terms:
        if term in txt:
            score += 2
    if cand["w"] >= cand["h"]:
        score += 1
    return score


def _sanitize_rgb(raw_bytes: bytes, max_dim: int = 1280) -> np.ndarray:
    with Image.open(io.BytesIO(raw_bytes)) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            rgb = rgb.resize((max(64, int(round(w * scale))), max(64, int(round(h * scale)))), Image.Resampling.LANCZOS)
        return np.array(rgb, dtype=np.uint8, copy=True)


def _apply_degradation(rgb: np.ndarray) -> np.ndarray:
    """Apply realistic motion blur + synthetic foreground occlusion mask for case_08."""
    arr = rgb.copy()
    h, w = arr.shape[:2]
    # 1. Slight horizontal motion blur kernel
    ksize = 13
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0 / float(ksize)
    arr = cv2.filter2D(arr, -1, kernel)
    # 2. Synthetic dark-neutral foreground occlusion block (~28% lower-left/center)
    x0 = int(w * 0.06)
    x1 = int(w * 0.44)
    y0 = int(h * 0.42)
    y1 = h
    arr[y0:y1, x0:x1] = (38, 40, 44)
    return arr


def _make_synthetic_decoy_rgb() -> np.ndarray:
    """Fallback featureless close-up wall/texture decoy only if Wikimedia returns zero matches."""
    rng = np.random.default_rng(5209)
    base = np.full((640, 960, 3), (186, 182, 174), dtype=np.float32)
    noise = rng.normal(0.0, 5.5, size=base.shape).astype(np.float32)
    arr = np.clip(base + noise, 0, 255).astype(np.uint8)
    arr = cv2.GaussianBlur(arr, (9, 9), 2.2)
    return arr


def harvest_suite(force: bool = False) -> None:
    gt = _load_gt_from(GT_PATH)
    used_pageids: set[int] = set()
    used_coords: list[tuple[float, float]] = []

    print("case_id | category | status | size | exif_empty | notes", flush=True)
    print("-" * 74, flush=True)

    for spec in CASE_SPECS:
        cid = spec["case_id"]
        out_dir = REPO_ROOT / "cases" / cid
        out_path = out_dir / "input.jpg"
        out_dir.mkdir(parents=True, exist_ok=True)

        if not force and out_path.is_file() and cid in gt:
            with Image.open(out_path) as im:
                w, h = im.size
                exif_empty = len(im.getexif()) == 0
            print(f"{cid} | {spec['category']} | CACHED | {w}x{h} | {exif_empty} | skipped", flush=True)
            continue

        chosen: dict[str, Any] | None = None
        candidates: list[tuple[int, dict[str, Any]]] = []

        for lat, lon, rad in spec["coords"]:
            try:
                batch = _query_geosearch_candidates(lat, lon, rad)
                for c in batch:
                    if c["pageid"] in used_pageids:
                        continue
                    # Avoid duplicate spots within ~200 m of already picked cases
                    if any(abs(c["lat"] - uc[0]) < 0.002 and abs(c["lon"] - uc[1]) < 0.002 for uc in used_coords):
                        continue
                    sc = _score_candidate(c, spec["include_terms"], spec["exclude_terms"])
                    if sc >= 0:
                        candidates.append((sc, c))
                if len(candidates) >= 12:
                    break
                time.sleep(0.25)
            except Exception as exc:
                print(f"  [warn] {cid} geosearch error: {type(exc).__name__}", flush=True)
                continue

        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            top_pool = candidates[: min(8, len(candidates))]
            best_sc = top_pool[0][0]
            tied = [c for s, c in top_pool if s >= best_sc - 1]
            random.Random(5200 + int(cid.split("_")[1])).shuffle(tied)
            for cand in tied:
                for u_key in ("url", "orig_url"):
                    try:
                        raw = _download_bytes_retry(cand[u_key], retries=1)
                        rgb = _sanitize_rgb(raw, max_dim=int(spec["max_dim"]))
                        chosen = cand
                        break
                    except Exception as exc:
                        print(f"  [warn] {cid} {u_key} error: {exc}", flush=True)
                if chosen is not None:
                    break
                time.sleep(1.5)

        if chosen is None:
            if spec["unsolvable"]:
                rgb = _make_synthetic_decoy_rgb()
                chosen = {"pageid": -9, "lat": 35.71, "lon": 51.42}
                notes = "synthetic_wall_decoy"
            else:
                print(f"{cid} | {spec['category']} | FAILED | 0x0 | N/A | no_wikimedia_match", flush=True)
                continue
        else:
            notes = "wikimedia_commons"
            used_pageids.add(chosen["pageid"])
            used_coords.append((chosen["lat"], chosen["lon"]))

        jpeg_q = 92
        if spec.get("degrade"):
            rgb = _apply_degradation(rgb)
            jpeg_q = 20
            notes = "wikimedia_degraded_q20_blur_occ"

        # Clean pixel-only re-encode -> 100% EXIF/XMP/IPTC/GPS stripped
        Image.fromarray(rgb, mode="RGB").save(out_path, format="JPEG", quality=jpeg_q, exif=b"")

        # Verify zero EXIF
        with Image.open(out_path) as check_im:
            cw, ch = check_im.size
            exif_empty = len(check_im.getexif()) == 0
        assert exif_empty, f"EXIF strip failed for {cid}!"

        gt[cid] = {
            "lat": float(chosen["lat"]),
            "lon": float(chosen["lon"]),
            "category": spec["category"],
            "unsolvable": bool(spec["unsolvable"]),
        }
        _save_gt_to(gt, GT_PATH)
        print(f"{cid} | {spec['category']} | OK | {cw}x{ch} | {exif_empty} | {notes}", flush=True)


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    harvest_suite(force=force_flag)
