"""Isolated Wikimedia Commons blind benchmark harvester for SinaOSINT v5.3.0 (case_10..case_18).

STRICT TWO-WORLD ISOLATION:
- Lives strictly inside benchmark/ (NEVER imported by sina_osint/).
- Strips 100% of EXIF/XMP/IPTC/GPS metadata by re-encoding raw RGB pixel arrays with exif=b"".
- Writes ONLY opaque blind filenames: cases/case_10/input.jpg ... cases/case_18/input.jpg.
- Writes ground-truth coordinates ONLY into %USERPROFILE%/.sina_osint_gt.dat via oracle.py.
- NEVER prints raw GT lat/lon, city names, landmark names, OCR text, or Wikimedia titles to stdout.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

import certifi
import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.fetch_iran_blind_suite import (
    _download_bytes_retry,
    _query_geosearch_candidates,
    _sanitize_rgb,
    _score_candidate,
)
from benchmark.oracle import GT_PATH, _load_gt_from, _save_gt_to

os.environ.setdefault("GEO_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

ARABIC_MODEL_DIR = REPO_ROOT / "data" / "models" / "paddleocr_arabic"

V53_CASE_SPECS: list[dict[str, Any]] = [
    # --- 6 GLOBAL (NON-IRAN) CASES ---
    {
        "case_id": "case_10",
        "category": "global_europe_street_latin_ocr",
        "unsolvable": False,
        "require_latin_ocr": True,
        "coords": [
            (48.8566, 2.3522, 4000),   # Paris
            (51.5074, -0.1278, 4000),  # London
            (52.5200, 13.4050, 4000),  # Berlin
            (41.9028, 12.4964, 4000),  # Rome
        ],
        "include_terms": ["street", "rue", "strasse", "straße", "via", "shop", "cafe", "store", "sign", "avenue", "boulevard", "square", "plaza", "corner", "facade"],
        "exclude_terms": ["map", "logo", "flag", "diagram", "coat", "stamp", "coin", "portrait", "plaque", "poster", "document", "book", "menu", "indoor", "museum", "painting", "chart", "metro map"],
        "max_dim": 1400,
    },
    {
        "case_id": "case_11",
        "category": "global_east_asia_urban",
        "unsolvable": False,
        "coords": [
            (35.6762, 139.6503, 5000),  # Tokyo
            (35.6595, 139.7004, 3000),  # Shibuya
            (37.5665, 126.9780, 5000),  # Seoul
            (34.6937, 135.5023, 4000),  # Osaka
        ],
        "include_terms": ["street", "crossing", "station", "district", "avenue", "alley", "neon", "shop", "building", "view", "skyline", "shinjuku", "shibuya", "myeongdong", "dotonbori"],
        "exclude_terms": ["map", "logo", "diagram", "portrait", "food", "ramen", "sushi", "cat", "indoor", "museum", "poster", "ticket", "coin", "stamp"],
        "max_dim": 1400,
    },
    {
        "case_id": "case_12",
        "category": "global_north_america_skyline",
        "unsolvable": False,
        "coords": [
            (40.7580, -73.9855, 4000),  # New York Midtown
            (41.8827, -87.6233, 4000),  # Chicago Loop
            (37.7749, -122.4194, 4000), # San Francisco
            (43.6532, -79.3832, 4000),  # Toronto
        ],
        "include_terms": ["skyline", "tower", "bridge", "downtown", "panorama", "view", "empire", "manhattan", "harbor", "bay", "river", "avenue", "square", "cityscape"],
        "exclude_terms": ["map", "logo", "diagram", "portrait", "indoor", "museum", "painting", "chart", "poster", "subway map"],
        "max_dim": 1400,
    },
    {
        "case_id": "case_13",
        "category": "global_mountain_coastal_horizon",
        "unsolvable": False,
        "coords": [
            (46.5405, 7.9821, 10000),   # Swiss Alps
            (60.3913, 5.3221, 10000),   # Norway fjord/mountain
            (36.8841, 30.7056, 10000),  # Turkey coast/mountains
            (45.9766, 7.6585, 10000),   # Alps ridge
        ],
        "include_terms": ["mountain", "alp", "fjord", "coast", "cliff", "valley", "peak", "ridge", "horizon", "landscape", "panorama", "view", "sea", "lake", "glacier"],
        "exclude_terms": ["map", "logo", "diagram", "portrait", "flower", "insect", "bird", "plant", "indoor", "museum", "food", "train inside"],
        "max_dim": 1400,
    },
    {
        "case_id": "case_14",
        "category": "global_degraded_occluded_stress",
        "unsolvable": False,
        "degrade": True,
        "jpeg_q": 18,
        "coords": [
            (48.8584, 2.2945, 3000),    # Paris
            (51.5007, -0.1246, 3000),   # London
            (41.0082, 28.9784, 4000),   # Istanbul
            (40.7128, -74.0060, 3000),  # NYC
        ],
        "include_terms": ["street", "square", "bridge", "tower", "avenue", "building", "view", "skyline", "facade", "intersection", "mosque", "cathedral"],
        "exclude_terms": ["map", "logo", "diagram", "portrait", "document", "painting", "chart", "indoor", "museum"],
        "max_dim": 1280,
    },
    {
        "case_id": "case_15",
        "category": "global_unsolvable_decoy",
        "unsolvable": True,
        "coords": [
            (47.3769, 8.5417, 6000),
            (52.3676, 4.9041, 6000),
            (40.7829, -73.9654, 4000),
        ],
        "include_terms": ["bark", "leaf", "leaves", "grass", "moss", "pebble", "brick wall", "stone wall", "soil", "branch", "bush", "forest floor", "texture", "wall"],
        "exclude_terms": ["map", "logo", "diagram", "sign", "street", "square", "bridge", "tower", "skyline", "panorama", "mountain", "building", "palace", "cathedral"],
        "max_dim": 1200,
    },
    # --- 3 NEW HARD SINGLE-PHOTO IRAN CASES ---
    {
        "case_id": "case_16",
        "category": "iran_hard_street_persian_ocr",
        "unsolvable": False,
        "require_persian_ocr": True,
        "coords": [
            (35.6997, 51.3380, 5000),  # West/Central Tehran
            (35.7100, 51.4100, 5000),  # Central Tehran storefronts
            (32.6546, 51.6680, 5000),  # Isfahan central street
            (29.6103, 52.5311, 5000),  # Shiraz central street
            (38.0792, 46.2887, 5000),  # Tabriz central street
            (36.2880, 59.6157, 5000),  # Mashhad central street
        ],
        "include_terms": ["shop", "store", "sign", "street", "bazaar", "avenue", "boulevard", "pharmacy", "bank", "restaurant", "cafe", "hotel", "metro", "station", "entrance", "square", "building", "plaza", "mall"],
        "exclude_terms": ["map", "logo", "flag", "diagram", "coat", "stamp", "coin", "portrait", "document", "book", "menu", "indoor", "museum", "painting", "chart", "flower", "tree"],
        "max_dim": 1400,
    },
    {
        "case_id": "case_17",
        "category": "iran_hard_non_tehran_landmark",
        "unsolvable": False,
        "coords": [
            (32.6577, 51.6775, 4000),  # Isfahan
            (29.6103, 52.5311, 4000),  # Shiraz
            (38.0792, 46.2887, 4000),  # Tabriz
            (36.2880, 59.6157, 4000),  # Mashhad
        ],
        "include_terms": ["bridge", "square", "mosque", "palace", "citadel", "gate", "tower", "bazaar", "garden", "panorama", "view", "skyline", "minaret", "dome"],
        "exclude_terms": ["map", "logo", "diagram", "portrait", "coin", "stamp", "document", "painting", "chart", "tile", "carpet", "ceiling", "close"],
        "max_dim": 1400,
    },
    {
        "case_id": "case_18",
        "category": "iran_hard_rural_mountain_or_rooftop",
        "unsolvable": False,
        "coords": [
            (36.2000, 51.3000, 10000),  # Chalus / Alborz road
            (33.9850, 51.4100, 10000),  # Kashan / Abyaneh / rural hills
            (31.8974, 54.3569, 8000),   # Yazd rooftops / windcatchers
            (38.2498, 48.2933, 10000),  # Ardabil / Sabalan rural
        ],
        "include_terms": ["rooftop", "roof", "village", "mountain", "road", "highway", "valley", "ridge", "desert", "hill", "windcatcher", "panorama", "view", "landscape", "alley"],
        "exclude_terms": ["map", "logo", "diagram", "portrait", "flower", "insect", "bird", "plant", "indoor", "museum", "coin", "stamp", "carpet"],
        "max_dim": 1400,
    },
]


_LATIN_RE = re.compile(r"[A-Za-z]{3,}")
_PERSIAN_RE = re.compile(r"[\u0600-\u06FF]{3,}")


def _check_latin_ocr(rgb: np.ndarray, eng_def: Any) -> bool:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    res, _ = eng_def(bgr)
    good = 0
    for item in (res or []):
        if len(item) < 3:
            continue
        txt, sc = str(item[1]).strip(), float(item[2])
        if sc < 0.70:
            continue
        if _LATIN_RE.search(txt) and len(set(txt.lower())) >= 3:
            good += 1
            if good >= 2:
                return True
    return False


def _check_persian_ocr(rgb: np.ndarray, eng_ar: Any) -> bool:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    res, _ = eng_ar(bgr)
    for item in (res or []):
        if len(item) < 3:
            continue
        txt, sc = str(item[1]).strip(), float(item[2])
        if sc < 0.65:
            continue
        persian_chars = [ch for ch in txt if "\u0600" <= ch <= "\u06ff"]
        if len(persian_chars) >= 4 and len(set(persian_chars)) >= 3 and _PERSIAN_RE.search(txt):
            return True
    return False


def _apply_degradation_v53(rgb: np.ndarray) -> np.ndarray:
    """Apply horizontal motion blur + synthetic dark foreground occlusion (~25%)."""
    arr = rgb.copy()
    h, w = arr.shape[:2]
    ksize = 13
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0 / float(ksize)
    arr = cv2.filter2D(arr, -1, kernel)
    # ~25% flat dark foreground occlusion block (lower-right/center)
    x0 = int(w * 0.52)
    x1 = int(w * 0.96)
    y0 = int(h * 0.43)
    y1 = h
    arr[y0:y1, x0:x1] = (34, 36, 40)
    return arr


def _make_synthetic_decoy_rgb() -> np.ndarray:
    rng = np.random.default_rng(5315)
    base = np.full((640, 960, 3), (122, 134, 118), dtype=np.float32)
    noise = rng.normal(0.0, 6.0, size=base.shape).astype(np.float32)
    arr = np.clip(base + noise, 0, 255).astype(np.uint8)
    arr = cv2.GaussianBlur(arr, (9, 9), 2.4)
    return arr


EXTRA_CASE_SPECS: list[dict[str, Any]] = [
    {
        "case_id": "case_19",
        "category": "extra_night_lowlight_urban",
        "unsolvable": False,
        "coords": [
            (48.8566, 2.3522, 4000),
            (51.5074, -0.1278, 4000),
            (35.6762, 139.6503, 5000),
            (41.0082, 28.9784, 5000),
        ],
        "include_terms": ["night", "evening", "sunset", "illuminated", "lights", "neon", "street", "bridge", "tower", "square"],
        "exclude_terms": ["map", "logo", "diagram", "portrait", "indoor", "museum", "painting", "chart", "fireworks close"],
        "max_dim": 1400,
    },
    {
        "case_id": "case_20",
        "category": "extra_cyrillic_or_arabic_non_iran",
        "unsolvable": False,
        "coords": [
            (44.8125, 20.4612, 4000),  # Belgrade
            (42.6977, 23.3219, 4000),  # Sofia
            (30.0444, 31.2357, 4000),  # Cairo
            (31.9454, 35.9284, 4000),  # Amman
        ],
        "include_terms": ["street", "shop", "sign", "square", "avenue", "boulevard", "bazaar", "facade", "station", "building"],
        "exclude_terms": ["map", "logo", "diagram", "portrait", "indoor", "museum", "coin", "stamp", "chart", "flag"],
        "max_dim": 1400,
    },
    {
        "case_id": "case_21",
        "category": "extra_bridge_waterfront_landmark",
        "unsolvable": False,
        "coords": [
            (37.8199, -122.4783, 5000), # Golden Gate
            (51.5055, -0.0754, 4000),   # Tower Bridge
            (41.0454, 29.0342, 5000),   # Bosphorus Bridge
            (47.4979, 19.0402, 4000),   # Danube Budapest
        ],
        "include_terms": ["bridge", "river", "waterfront", "harbor", "bay", "channel", "strait", "panorama", "view", "skyline"],
        "exclude_terms": ["map", "logo", "diagram", "portrait", "indoor", "museum", "painting", "chart", "coin"],
        "max_dim": 1400,
    },
]


def harvest_v53_suite(force: bool = False, extra: bool = False) -> None:
    gt = _load_gt_from(GT_PATH)
    used_pageids: set[int] = set()
    used_coords: list[tuple[float, float]] = []
    for k, v in gt.items():
        if isinstance(v, dict) and "lat" in v and "lon" in v:
            used_coords.append((float(v["lat"]), float(v["lon"])))

    eng_def = None
    eng_ar = None
    specs = list(EXTRA_CASE_SPECS) if extra else list(V53_CASE_SPECS)

    print("case_id | category | status | size | exif_empty | notes", flush=True)
    print("-" * 78, flush=True)

    for spec in specs:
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

        if spec.get("require_latin_ocr") and eng_def is None:
            from rapidocr_onnxruntime import RapidOCR
            eng_def = RapidOCR()
        if spec.get("require_persian_ocr") and eng_ar is None:
            from rapidocr_onnxruntime import RapidOCR
            ar_rec = ARABIC_MODEL_DIR / "rec.onnx"
            ar_dict = ARABIC_MODEL_DIR / "dict.txt"
            eng_ar = RapidOCR(rec_model_path=str(ar_rec), rec_keys_path=str(ar_dict))

        candidates: list[tuple[int, dict[str, Any]]] = []
        for lat, lon, rad in spec["coords"]:
            try:
                batch = _query_geosearch_candidates(lat, lon, rad)
                for c in batch:
                    if c["pageid"] in used_pageids:
                        continue
                    if any(abs(c["lat"] - uc[0]) < 0.002 and abs(c["lon"] - uc[1]) < 0.002 for uc in used_coords):
                        continue
                    sc = _score_candidate(c, spec["include_terms"], spec["exclude_terms"])
                    if sc >= 0:
                        candidates.append((sc, c))
                if len(candidates) >= (40 if (spec.get("require_latin_ocr") or spec.get("require_persian_ocr")) else 18):
                    break
                time.sleep(0.25)
            except Exception as exc:
                print(f"  [warn] {cid} geosearch error: {type(exc).__name__}", flush=True)
                continue

        chosen: dict[str, Any] | None = None
        chosen_rgb: np.ndarray | None = None
        notes = "wikimedia_commons"

        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            pool_cap = 28 if (spec.get("require_latin_ocr") or spec.get("require_persian_ocr")) else 10
            pool = [c for _, c in candidates[: min(pool_cap, len(candidates))]]
            # Slight deterministic shuffle inside top slice for variety while keeping high relevance
            if not (spec.get("require_latin_ocr") or spec.get("require_persian_ocr")):
                random.Random(5300 + int(cid.split("_")[1])).shuffle(pool)

            max_tries = pool_cap if (spec.get("require_latin_ocr") or spec.get("require_persian_ocr")) else 6
            for cand in pool[:max_tries]:
                raw = None
                rgb = None
                for u_key in ("url", "orig_url"):
                    try:
                        raw = _download_bytes_retry(cand[u_key], retries=1)
                        rgb = _sanitize_rgb(raw, max_dim=int(spec["max_dim"]))
                        break
                    except Exception:
                        continue
                if rgb is None:
                    continue

                if spec.get("require_latin_ocr"):
                    if not _check_latin_ocr(rgb, eng_def):
                        continue
                    notes = "wikimedia_verified_latin_ocr"
                elif spec.get("require_persian_ocr"):
                    if not _check_persian_ocr(rgb, eng_ar):
                        continue
                    notes = "wikimedia_verified_persian_ocr"

                chosen = cand
                chosen_rgb = rgb
                break

        if chosen is None or chosen_rgb is None:
            if spec["unsolvable"]:
                chosen_rgb = _make_synthetic_decoy_rgb()
                chosen = {"pageid": -15, "lat": 47.3769, "lon": 8.5417}
                notes = "synthetic_foliage_decoy"
            else:
                print(f"{cid} | {spec['category']} | FAILED | 0x0 | N/A | no_matching_candidate", flush=True)
                continue
        else:
            used_pageids.add(chosen["pageid"])
            used_coords.append((chosen["lat"], chosen["lon"]))

        jpeg_q = int(spec.get("jpeg_q", 92))
        if spec.get("degrade"):
            chosen_rgb = _apply_degradation_v53(chosen_rgb)
            notes = f"wikimedia_degraded_q{jpeg_q}_blur_occ"

        # Clean pixel-only re-encode -> 100% EXIF/XMP/IPTC/GPS stripped
        Image.fromarray(chosen_rgb, mode="RGB").save(out_path, format="JPEG", quality=jpeg_q, exif=b"")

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
        gc.collect()


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    extra_flag = "--extra" in sys.argv
    harvest_v53_suite(force=force_flag, extra=extra_flag)
