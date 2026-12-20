"""Runtime Self-Diagnostic & Adaptive Recovery Engine for SinaOSINT v5.3.0.

100% global core module:
- ZERO oracle / ground-truth reads or imports.
- ZERO hardcoded city coordinates.
- Detects pipeline failure signatures and runs bounded automatic recovery passes
  without hallucinating or violating decoy ABSTAIN calibration.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sina_osint.core.evidential_board import haversine_m

# Overpass mirror failover pool (global, no API keys required)
OVERPASS_MIRRORS: list[str] = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]

# Standard failure signatures
SIG_ZERO_OCR_TOKENS = "ZERO_OCR_TOKENS"
SIG_LOW_SNR_BLUR = "LOW_SNR_BLUR"
SIG_OVERPASS_TIMEOUT_OR_EMPTY = "OVERPASS_TIMEOUT_OR_EMPTY"
SIG_HIGH_VISUAL_ENTROPY = "HIGH_VISUAL_ENTROPY"
SIG_HIGH_CROSS_MODAL_CONFLICT = "HIGH_CROSS_MODAL_CONFLICT"


def diagnose_pipeline_state(
    scene_type: str,
    ocr_items: list[dict[str, Any]],
    degradation: dict[str, Any],
    visual_prior: dict[str, Any] | None,
    entity_diag: dict[str, Any] | None,
    ocr_candidates: list[dict[str, Any]],
    conflict_km_thresh: float = 100.0,
    visual_v2v: dict[str, Any] | None = None,
) -> list[str]:
    """Identify structured failure signatures from the current pipeline state."""
    flags: list[str] = []

    if not ocr_items and scene_type != "low_signal_unsolvable":
        flags.append(SIG_ZERO_OCR_TOKENS)

    if bool(degradation.get("heavy_blur")) or (
        bool(degradation.get("moderate_blur")) and float(degradation.get("max_blockiness", 1.0)) >= 1.30
    ):
        flags.append(SIG_LOW_SNR_BLUR)

    if entity_diag:
        n_q = int(entity_diag.get("n_queries", 0))
        n_hits = int(entity_diag.get("n_raw_hits", 0))
        errs = entity_diag.get("errors") or []
        if errs or (n_q > 0 and n_hits == 0):
            flags.append(SIG_OVERPASS_TIMEOUT_OR_EMPTY)

    if visual_prior and visual_prior.get("ok"):
        if bool(visual_prior.get("is_high_entropy", False)):
            flags.append(SIG_HIGH_VISUAL_ENTROPY)

    # Cross-modal conflict check: Top-1 OCR cluster vs Top-1 Visual Prior cluster
    vp_clusters = (visual_prior or {}).get("clusters") or []
    if vp_clusters and ocr_candidates:
        non_ambig_ocr = [c for c in ocr_candidates if not c.get("ambiguous", False)]
        if non_ambig_ocr:
            vp0 = vp_clusters[0]
            oc0 = non_ambig_ocr[0]
            d_km = haversine_m(
                float(vp0["lat"]),
                float(vp0["lon"]),
                float(oc0["lat"]),
                float(oc0["lon"]),
            ) / 1000.0
            if d_km > float(conflict_km_thresh):
                flags.append(SIG_HIGH_CROSS_MODAL_CONFLICT)

    # Cross-modal conflict check: confident V2V vs Top-1 OCR cluster (RTC-07)
    if (
        SIG_HIGH_CROSS_MODAL_CONFLICT not in flags
        and visual_v2v
        and visual_v2v.get("ok")
        and bool(visual_v2v.get("confident", False))
        and (visual_v2v.get("clusters") or [])
        and ocr_candidates
    ):
        non_ambig_ocr = [c for c in ocr_candidates if not c.get("ambiguous", False)]
        if non_ambig_ocr:
            vc0 = visual_v2v["clusters"][0]
            oc0 = non_ambig_ocr[0]
            d_km_v2v = haversine_m(
                float(vc0["lat"]),
                float(vc0["lon"]),
                float(oc0["lat"]),
                float(oc0["lon"]),
            ) / 1000.0
            if d_km_v2v > float(conflict_km_thresh):
                flags.append(SIG_HIGH_CROSS_MODAL_CONFLICT)

    return flags


def _tiled_ocr_recovery(
    img_path: Path,
    background_mask: np.ndarray | None = None,
    min_score: float = 0.62,
) -> list[dict[str, Any]]:
    """Run bounded 2x2 tiled + center-band OCR with CLAHE + bilateral denoising."""
    from sina_osint.core.scene_router import (
        DEFAULT_ARABIC_OCR_DIR,
        _fix_rtl_if_reversed,
        _is_meaningful_ocr_token,
        apply_background_mask,
    )
    from sina_osint.core.video_forensics_ocr import normalize_persian_arabic, to_ascii_digits

    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        return []
    if background_mask is not None and background_mask.shape[:2] == bgr.shape[:2]:
        bgr = apply_background_mask(bgr, background_mask)

    h, w = bgr.shape[:2]
    if min(h, w) < 120:
        return []

    # Build 2x2 overlapping tiles + center signage band
    ox, oy = int(w * 0.08), int(h * 0.08)
    crops = [
        ("tile_tl", bgr[0 : min(h, h // 2 + oy), 0 : min(w, w // 2 + ox)]),
        ("tile_tr", bgr[0 : min(h, h // 2 + oy), max(0, w // 2 - ox) : w]),
        ("tile_bl", bgr[max(0, h // 2 - oy) : h, 0 : min(w, w // 2 + ox)]),
        ("tile_br", bgr[max(0, h // 2 - oy) : h, max(0, w // 2 - ox) : w]),
        ("center_band", bgr[int(h * 0.25) : int(h * 0.78), int(w * 0.12) : int(w * 0.88)]),
    ]

    try:
        from rapidocr_onnxruntime import RapidOCR
    except Exception:
        return []

    eng_def = RapidOCR()
    eng_ar = None
    ar_rec = DEFAULT_ARABIC_OCR_DIR / "rec.onnx"
    ar_dict = DEFAULT_ARABIC_OCR_DIR / "dict.txt"
    if ar_rec.is_file() and ar_dict.is_file():
        try:
            eng_ar = RapidOCR(rec_model_path=str(ar_rec), rec_keys_path=str(ar_dict))
        except Exception:
            eng_ar = None

    found: list[dict[str, Any]] = []
    seen: set[str] = set()

    for tag, crop in crops:
        if crop.size == 0 or min(crop.shape[:2]) < 40:
            continue
        # Light bilateral denoise + CLAHE luminance boost
        den = cv2.bilateralFilter(crop, d=5, sigmaColor=24, sigmaSpace=24)
        lab = cv2.cvtColor(den, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_enh = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(l_ch)
        enh = cv2.cvtColor(cv2.merge([l_enh, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

        for eng_name, eng in (("rapidocr_tile", eng_def), ("paddleocr_arabic_tile", eng_ar)):
            if eng is None:
                continue
            try:
                res, _ = eng(enh)
            except Exception:
                continue
            for item in (res or []):
                if len(item) < 3:
                    continue
                raw_txt, sc = str(item[1]).strip(), float(item[2])
                if not raw_txt or sc < min_score:
                    continue
                raw_txt = _fix_rtl_if_reversed(raw_txt, eng_name)
                norm = to_ascii_digits(normalize_persian_arabic(raw_txt))
                if not _is_meaningful_ocr_token(norm):
                    continue
                # Reject very short Latin noise from foliage/windows
                if len(norm) < 3:
                    continue
                key = norm.lower()
                if key in seen:
                    continue
                seen.add(key)
                found.append(
                    {
                        "text": raw_txt,
                        "normalized": norm,
                        "score": round(sc, 4),
                        "engine": f"{eng_name}:{tag}",
                    }
                )
    return found


def _upscaled_signband_ocr_recovery(
    img_path: Path,
    background_mask: np.ndarray | None = None,
    min_score: float = 0.68,
    max_dim: int = 2400,
) -> list[dict[str, Any]]:
    """Run a bounded 2x bicubic-upscaled OCR pass on the middle signage band with CLAHE + unsharp."""
    from sina_osint.core.entity_grounder import _is_junk_ocr_query
    from sina_osint.core.scene_router import (
        DEFAULT_ARABIC_OCR_DIR,
        _fix_rtl_if_reversed,
        _is_meaningful_ocr_token,
        apply_background_mask,
    )
    from sina_osint.core.video_forensics_ocr import normalize_persian_arabic, to_ascii_digits

    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        return []
    if background_mask is not None and background_mask.shape[:2] == bgr.shape[:2]:
        bgr = apply_background_mask(bgr, background_mask)

    h, w = bgr.shape[:2]
    if min(h, w) < 100:
        return []

    band = bgr[int(h * 0.18) : int(h * 0.82), int(w * 0.05) : int(w * 0.95)]
    bh, bw = band.shape[:2]
    if min(bh, bw) < 40:
        return []

    scale = min(2.0, float(max_dim) / float(max(bh, bw)))
    if scale > 1.05:
        up = cv2.resize(band, (int(round(bw * scale)), int(round(bh * scale))), interpolation=cv2.INTER_CUBIC)
    else:
        up = band.copy()

    # LAB CLAHE + gentle unsharp mask for distant shop/street signs
    lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_enh = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8)).apply(l_ch)
    enh = cv2.cvtColor(cv2.merge([l_enh, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(enh, (0, 0), sigmaX=1.0)
    enh = cv2.addWeighted(enh, 1.35, blur, -0.35, 0.0)

    try:
        from rapidocr_onnxruntime import RapidOCR
    except Exception:
        return []

    eng_def = RapidOCR()
    eng_ar = None
    ar_rec = DEFAULT_ARABIC_OCR_DIR / "rec.onnx"
    ar_dict = DEFAULT_ARABIC_OCR_DIR / "dict.txt"
    if ar_rec.is_file() and ar_dict.is_file():
        try:
            eng_ar = RapidOCR(rec_model_path=str(ar_rec), rec_keys_path=str(ar_dict))
        except Exception:
            eng_ar = None

    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for eng_name, eng in (("rapidocr_2x", eng_def), ("paddleocr_arabic_2x", eng_ar)):
        if eng is None:
            continue
        try:
            res, _ = eng(enh)
        except Exception:
            continue
        for item in (res or []):
            if len(item) < 3:
                continue
            raw_txt, sc = str(item[1]).strip(), float(item[2])
            if not raw_txt or sc < min_score:
                continue
            raw_txt = _fix_rtl_if_reversed(raw_txt, eng_name)
            norm = to_ascii_digits(normalize_persian_arabic(raw_txt))
            if len(norm) < 3 or not _is_meaningful_ocr_token(norm) or _is_junk_ocr_query(norm):
                continue
            key = norm.lower()
            if key in seen:
                continue
            seen.add(key)
            found.append(
                {
                    "text": raw_txt,
                    "normalized": norm,
                    "score": round(sc, 4),
                    "engine": f"{eng_name}:signband",
                }
            )
    return found


def detect_blue_plaque_regions(
    bgr: np.ndarray,
    max_regions: int = 4,
) -> list[tuple[int, int, int, int]]:
    """Detect candidate blue/dark street-name plaque boxes (x, y, w, h) via HSV masking."""
    if bgr is None or bgr.size == 0:
        return []
    h, w = bgr.shape[:2]
    if min(h, w) < 60:
        return []
    img_area = float(h * w)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        np.array([95, 55, 25], dtype=np.uint8),
        np.array([138, 255, 220], dtype=np.uint8),
    )
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5))
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: list[tuple[float, tuple[int, int, int, int]]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = float(bw * bh)
        if area < max(400.0, 0.0015 * img_area) or area > 0.35 * img_area:
            continue
        aspect = float(bw) / max(1.0, float(bh))
        if aspect < 1.15 or aspect > 7.5:
            continue
        fill = float(cv2.contourArea(cnt)) / max(1.0, area)
        if fill < 0.40:
            continue
        pad_x = max(4, int(bw * 0.06))
        pad_y = max(4, int(bh * 0.08))
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = min(w, x + bw + pad_x)
        y1 = min(h, y + bh + pad_y)
        boxes.append((area * fill, (x0, y0, x1 - x0, y1 - y0)))

    boxes.sort(key=lambda kv: kv[0], reverse=True)
    return [b for _, b in boxes[: max(1, int(max_regions))]]


def enhance_blue_plaque_crop(crop: np.ndarray, invert: bool = True) -> np.ndarray:
    """Enhance white-on-blue street plaques via bicubic upscale + optional inversion + CLAHE."""
    if crop is None or crop.size == 0:
        return np.zeros((0, 0, 3), dtype=np.uint8)
    ch, cw = crop.shape[:2]
    target_w = 480.0
    if cw < target_w:
        scale = min(4.0, target_w / max(1.0, float(cw)))
        up = cv2.resize(crop, (int(round(cw * scale)), int(round(ch * scale))), interpolation=cv2.INTER_CUBIC)
    else:
        up = crop.copy()
    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY) if up.ndim == 3 else up
    if invert:
        gray = 255 - gray
    enh = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    return cv2.cvtColor(enh, cv2.COLOR_GRAY2BGR)


def _blue_plaque_ocr_recovery(
    img_path: Path,
    background_mask: np.ndarray | None = None,
    min_score: float = 0.62,
) -> list[dict[str, Any]]:
    """Run targeted OCR on HSV-masked blue street plaques using color-inverted CLAHE."""
    from sina_osint.core.entity_grounder import _is_junk_ocr_query
    from sina_osint.core.scene_router import (
        DEFAULT_ARABIC_OCR_DIR,
        _fix_rtl_if_reversed,
        _is_meaningful_ocr_token,
        apply_background_mask,
    )
    from sina_osint.core.video_forensics_ocr import normalize_persian_arabic, to_ascii_digits

    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        return []
    if background_mask is not None and background_mask.shape[:2] == bgr.shape[:2]:
        bgr = apply_background_mask(bgr, background_mask)

    boxes = detect_blue_plaque_regions(bgr, max_regions=4)
    if not boxes:
        return []

    try:
        from rapidocr_onnxruntime import RapidOCR
    except Exception:
        return []

    eng_def = RapidOCR()
    eng_ar = None
    ar_rec = DEFAULT_ARABIC_OCR_DIR / "rec.onnx"
    ar_dict = DEFAULT_ARABIC_OCR_DIR / "dict.txt"
    if ar_rec.is_file() and ar_dict.is_file():
        try:
            eng_ar = RapidOCR(rec_model_path=str(ar_rec), rec_keys_path=str(ar_dict))
        except Exception:
            eng_ar = None

    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, (x, y, bw, bh) in enumerate(boxes):
        crop = bgr[y : y + bh, x : x + bw]
        if crop.size == 0 or min(crop.shape[:2]) < 16:
            continue
        for inv_flag, tag in ((True, "inv"), (False, "clahe")):
            enh = enhance_blue_plaque_crop(crop, invert=inv_flag)
            for eng_name, eng in (("rapidocr_plaque", eng_def), ("paddleocr_arabic_plaque", eng_ar)):
                if eng is None:
                    continue
                try:
                    res, _ = eng(enh)
                except Exception:
                    continue
                for item in (res or []):
                    if len(item) < 3:
                        continue
                    raw_txt, sc = str(item[1]).strip(), float(item[2])
                    if not raw_txt or sc < min_score:
                        continue
                    raw_txt = _fix_rtl_if_reversed(raw_txt, eng_name)
                    norm = to_ascii_digits(normalize_persian_arabic(raw_txt))
                    if len(norm) < 3 or not _is_meaningful_ocr_token(norm) or _is_junk_ocr_query(norm):
                        continue
                    key = norm.lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    found.append(
                        {
                            "text": raw_txt,
                            "normalized": norm,
                            "score": round(sc, 4),
                            "engine": f"{eng_name}:{tag}_{idx}",
                        }
                    )
    return found


def _make_multicrop_variants(bgr: np.ndarray, mode: str = "entropy") -> list[np.ndarray]:
    """Generate bounded crop variants for multi-crop visual prior consensus."""
    h, w = bgr.shape[:2]
    if min(h, w) < 96:
        return [bgr]
    variants: list[np.ndarray] = []
    if mode == "blur":
        # Stronger unsharp restoration + center 75% crop
        blurred = cv2.GaussianBlur(bgr, (0, 0), sigmaX=1.8)
        sharp = cv2.addWeighted(bgr, 2.25, blurred, -1.25, 0.0)
        variants.append(sharp)
        my, mx = int(h * 0.125), int(w * 0.125)
        variants.append(sharp[my : h - my, mx : w - mx])
    else:
        # Left, center, right 70% crops
        cw = int(w * 0.70)
        ch = int(h * 0.75)
        y0 = max(0, (h - ch) // 2)
        variants.append(bgr[y0 : y0 + ch, 0:cw])
        variants.append(bgr[y0 : y0 + ch, (w - cw) // 2 : (w - cw) // 2 + cw])
        variants.append(bgr[y0 : y0 + ch, w - cw : w])
    return [v for v in variants if v.size > 0 and min(v.shape[:2]) >= 48]


def _visual_prior_multicrop_recovery(
    img_path: Path,
    mode: str = "entropy",
    background_mask: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Run multi-crop GeoCLIP consensus check on CPU (bounded to <= 3 crops)."""
    from sina_osint.core.visual_prior import predict_visual_prior_ensemble

    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        return None
    if background_mask is not None and background_mask.shape[:2] == bgr.shape[:2]:
        from sina_osint.core.scene_router import apply_background_mask
        bgr = apply_background_mask(bgr, background_mask)
    crops = _make_multicrop_variants(bgr, mode=mode)
    if not crops:
        return None
    return predict_visual_prior_ensemble(crops, top_k=5, cluster_radius_km=50.0)


def _format_bbox_around(lat: float, lon: float, half_deg: float = 0.35) -> str:
    """Format a valid west,south,east,north bbox around (lat, lon) without antimeridian inversion."""
    lon_w = ((float(lon) + 180.0) % 360.0) - 180.0
    lat_c = max(-90.0, min(90.0, float(lat)))
    hd = max(0.01, float(half_deg))
    s = max(-90.0, lat_c - hd)
    n = min(90.0, lat_c + hd)
    if lon_w - hd < -180.0:
        w = -180.0
        e = min(180.0, lon_w + hd)
    elif lon_w + hd > 180.0:
        w = max(-180.0, lon_w - hd)
        e = 180.0
    else:
        w = lon_w - hd
        e = lon_w + hd
    if w >= e:
        w, e = max(-180.0, lon_w - 0.1), min(180.0, lon_w + 0.1)
    return f"{w:.4f},{s:.4f},{e:.4f},{n:.4f}"


def run_adaptive_recovery(
    img_path: Path,
    scene_type: str,
    flags: list[str],
    ocr_items: list[dict[str, Any]],
    visual_prior: dict[str, Any] | None,
    ocr_candidates: list[dict[str, Any]],
    background_mask: np.ndarray | None = None,
    city: str | None = None,
    bbox: str | None = None,
    enable_network: bool = True,
    enable_visual_prior: bool = True,
    run_ocr: bool = True,
) -> dict[str, Any]:
    """Execute bounded automatic recovery passes triggered by diagnostic flags."""
    recovery_actions: list[str] = []
    recovered = False
    new_ocr_items = list(ocr_items)
    new_visual_prior = visual_prior
    new_ocr_candidates = list(ocr_candidates)
    conflict_penalty = False

    # 1. ZERO_OCR_TOKENS -> 2x2 tiled CLAHE OCR (skip low_signal_unsolvable / pure mountain horizons)
    if (
        run_ocr
        and SIG_ZERO_OCR_TOKENS in flags
        and scene_type in ("street_level", "rooftop_panoramic", "selfie_with_background")
    ):
        tiled = _tiled_ocr_recovery(img_path, background_mask=background_mask, min_score=0.62)
        recovery_actions.append(f"tiled_ocr_clahe(found={len(tiled)})")
        if tiled:
            new_ocr_items = tiled
            recovered = True
            if enable_network:
                try:
                    from sina_osint.core.entity_grounder import ground_ocr_entities

                    eff_bbox = bbox
                    step1a_vp_bbox = False
                    vp_c = (new_visual_prior or {}).get("clusters") or []
                    if not eff_bbox and vp_c and not (new_visual_prior or {}).get("is_high_entropy", True):
                        eff_bbox = _format_bbox_around(float(vp_c[0]["lat"]), float(vp_c[0]["lon"]), half_deg=0.45)
                        step1a_vp_bbox = True
                    g_out = ground_ocr_entities(new_ocr_items, city=city, bbox=eff_bbox, max_queries=5)
                    if g_out.get("candidates"):
                        new_ocr_candidates = [dict(c) for c in g_out["candidates"]]
                        if step1a_vp_bbox:
                            for c in new_ocr_candidates:
                                c["vp_derived_bbox"] = True
                        recovery_actions.append(f"ground_tiled_ocr(clusters={len(new_ocr_candidates)})")
                except Exception as exc:
                    recovery_actions.append(f"ground_tiled_ocr_err({type(exc).__name__})")

    # 1b. Bounded 2x upscaled signage-band OCR recovery on street_level scenes with zero/weak hits
    if run_ocr and scene_type == "street_level":
        from sina_osint.core.entity_grounder import is_generic_query

        has_strong_non_generic = any(
            not is_generic_query(str(it.get("normalized", ""))) and float(it.get("score", 0.0)) >= 0.72
            for it in new_ocr_items
        )
        if not has_strong_non_generic:
            up_items = _upscaled_signband_ocr_recovery(
                img_path,
                background_mask=background_mask,
                min_score=0.68,
            )
            recovery_actions.append(f"upscaled_2x_signband_ocr(found={len(up_items)})")
            if up_items:
                seen_norm = {str(it.get("normalized", "")).strip().lower() for it in new_ocr_items}
                added_any = False
                for uit in up_items:
                    k = str(uit.get("normalized", "")).strip().lower()
                    if k and k not in seen_norm:
                        seen_norm.add(k)
                        new_ocr_items.append(uit)
                        added_any = True
                if added_any:
                    recovered = True
                    if enable_network:
                        try:
                            from sina_osint.core.entity_grounder import ground_ocr_entities

                            eff_bbox = bbox
                            step1b_vp_bbox = False
                            vp_c = (new_visual_prior or {}).get("clusters") or []
                            if not eff_bbox and vp_c and not (new_visual_prior or {}).get("is_high_entropy", True):
                                eff_bbox = _format_bbox_around(float(vp_c[0]["lat"]), float(vp_c[0]["lon"]), half_deg=0.45)
                                step1b_vp_bbox = True
                            g_out = ground_ocr_entities(new_ocr_items, city=city, bbox=eff_bbox, max_queries=5)
                            if g_out.get("candidates"):
                                merged = list(new_ocr_candidates)
                                for rc in g_out["candidates"]:
                                    dup = any(
                                        haversine_m(float(rc["lat"]), float(rc["lon"]), float(ec["lat"]), float(ec["lon"])) <= 150.0
                                        for ec in merged
                                    )
                                    if not dup:
                                        rc_copy = dict(rc)
                                        if step1b_vp_bbox:
                                            rc_copy["vp_derived_bbox"] = True
                                        merged.append(rc_copy)
                                merged.sort(
                                    key=lambda x: (not x.get("ambiguous", False), float(x.get("score", 0.0))),
                                    reverse=True,
                                )
                                new_ocr_candidates = merged
                                recovery_actions.append(f"ground_2x_ocr(clusters={len(g_out['candidates'])})")
                        except Exception as exc:
                            recovery_actions.append(f"ground_2x_ocr_err({type(exc).__name__})")

        # 1c. Blue/dark street-plaque contrast pass (white-on-blue Persian street signs)
        _street_prefixes = ("خیابان", "بلوار", "میدان", "کوچه", "بزرگراه", "چهارراه")
        has_street_prefix = any(
            any(pref in str(it.get("normalized", "")) for pref in _street_prefixes)
            for it in new_ocr_items
        )
        if not has_strong_non_generic or not has_street_prefix:
            plaque_items = _blue_plaque_ocr_recovery(
                img_path,
                background_mask=background_mask,
                min_score=0.62,
            )
            recovery_actions.append(f"blue_plaque_ocr(found={len(plaque_items)})")
            if plaque_items:
                seen_norm = {str(it.get("normalized", "")).strip().lower() for it in new_ocr_items}
                added_plaque = False
                for pit in plaque_items:
                    k = str(pit.get("normalized", "")).strip().lower()
                    if k and k not in seen_norm:
                        seen_norm.add(k)
                        new_ocr_items.append(pit)
                        added_plaque = True
                if added_plaque:
                    recovered = True
                    if enable_network:
                        try:
                            from sina_osint.core.entity_grounder import ground_ocr_entities

                            eff_bbox = bbox
                            step1c_vp_bbox = False
                            vp_c = (new_visual_prior or {}).get("clusters") or []
                            if not eff_bbox and vp_c and not (new_visual_prior or {}).get("is_high_entropy", True):
                                eff_bbox = _format_bbox_around(float(vp_c[0]["lat"]), float(vp_c[0]["lon"]), half_deg=0.45)
                                step1c_vp_bbox = True
                            g_out = ground_ocr_entities(new_ocr_items, city=city, bbox=eff_bbox, max_queries=5)
                            if g_out.get("candidates"):
                                merged = list(new_ocr_candidates)
                                for rc in g_out["candidates"]:
                                    dup = any(
                                        haversine_m(float(rc["lat"]), float(rc["lon"]), float(ec["lat"]), float(ec["lon"])) <= 150.0
                                        for ec in merged
                                    )
                                    if not dup:
                                        rc_copy = dict(rc)
                                        if step1c_vp_bbox:
                                            rc_copy["vp_derived_bbox"] = True
                                        merged.append(rc_copy)
                                merged.sort(
                                    key=lambda x: (not x.get("ambiguous", False), float(x.get("score", 0.0))),
                                    reverse=True,
                                )
                                new_ocr_candidates = merged
                                recovery_actions.append(f"ground_plaque_ocr(clusters={len(g_out['candidates'])})")
                        except Exception as exc:
                            recovery_actions.append(f"ground_plaque_ocr_err({type(exc).__name__})")

    # 2. LOW_SNR_BLUR -> unsharp + center-crop visual prior ensemble
    if enable_visual_prior and SIG_LOW_SNR_BLUR in flags and scene_type != "low_signal_unsolvable":
        ens = _visual_prior_multicrop_recovery(img_path, mode="blur", background_mask=background_mask)
        if ens and ens.get("ok"):
            recovery_actions.append("multicrop_visual_prior_blur_restore")
            old_conf = float((new_visual_prior or {}).get("confidence", 0.0))
            if float(ens.get("confidence", 0.0)) > old_conf:
                new_visual_prior = ens
                recovered = True

    # 3. HIGH_VISUAL_ENTROPY -> 3-view TTA + left/center/right 70% crop consensus check
    if (
        enable_visual_prior
        and SIG_HIGH_VISUAL_ENTROPY in flags
        and SIG_LOW_SNR_BLUR not in flags
        and scene_type != "low_signal_unsolvable"
    ):
        ens = _visual_prior_multicrop_recovery(img_path, mode="entropy", background_mask=background_mask)
        if ens and ens.get("ok"):
            recovery_actions.append(
                f"multicrop_visual_prior_entropy(disp_km={ens.get('spatial_dispersion_km', 9999)})"
            )
            old_disp = float((new_visual_prior or {}).get("spatial_dispersion_km", 99999.0))
            new_disp = float(ens.get("spatial_dispersion_km", 99999.0))
            if new_disp < old_disp * 0.80 and not bool(ens.get("is_high_entropy", True)):
                new_visual_prior = ens
                recovered = True
        # If still dispersed > 5 km on a borderline image, try 3-view TTA (full, center 85%, hflip)
        if float((new_visual_prior or {}).get("spatial_dispersion_km", 99999.0)) > 5.0:
            try:
                from sina_osint.core.visual_prior import predict_visual_prior_tta

                tta = predict_visual_prior_tta(img_path, top_k=5, background_mask=background_mask)
                if tta and tta.get("ok"):
                    recovery_actions.append(
                        f"tta_3view(disp_km={tta.get('spatial_dispersion_km', 9999)})"
                    )
                    old_disp = float((new_visual_prior or {}).get("spatial_dispersion_km", 99999.0))
                    new_disp = float(tta.get("spatial_dispersion_km", 99999.0))
                    if new_disp < old_disp * 0.70 and not bool(tta.get("is_high_entropy", True)):
                        new_visual_prior = tta
                        recovered = True
            except Exception:
                pass

    # 4. OVERPASS_TIMEOUT_OR_EMPTY -> mirror failover / bounded Nominatim retry
    if enable_network and SIG_OVERPASS_TIMEOUT_OR_EMPTY in flags and new_ocr_items:
        try:
            from sina_osint.core.entity_grounder import ground_ocr_entities_overpass

            vp_c = (new_visual_prior or {}).get("clusters") or []
            eff_bbox = bbox
            step4_vp_bbox = False
            if not eff_bbox and vp_c and not (new_visual_prior or {}).get("is_high_entropy", True):
                eff_bbox = _format_bbox_around(float(vp_c[0]["lat"]), float(vp_c[0]["lon"]), half_deg=0.45)
                step4_vp_bbox = True
            if not eff_bbox and new_ocr_candidates:
                oc0 = new_ocr_candidates[0]
                eff_bbox = _format_bbox_around(float(oc0["lat"]), float(oc0["lon"]), half_deg=0.35)
            if not eff_bbox:
                recovery_actions.append("overpass_skipped(no_bbox)")
            else:
                ov_out = ground_ocr_entities_overpass(
                    new_ocr_items,
                    bbox=eff_bbox,
                    mirrors=OVERPASS_MIRRORS,
                    max_queries=3,
                )
                n_q = int(ov_out.get("n_queries", 0))
                if n_q == 0:
                    recovery_actions.append("overpass_skipped(no_valid_queries)")
                else:
                    recovery_actions.append(
                        f"overpass_mirror_failover(hits={len(ov_out.get('candidates', []))}, queries={n_q})"
                    )
                if ov_out.get("candidates"):
                    ov_cands = [dict(c) for c in ov_out["candidates"]]
                    if step4_vp_bbox:
                        for c in ov_cands:
                            c["vp_derived_bbox"] = True
                    new_ocr_candidates.extend(ov_cands)
                    recovered = True
        except Exception as exc:
            recovery_actions.append(f"overpass_mirror_err({type(exc).__name__})")

    # 5. HIGH_CROSS_MODAL_CONFLICT -> re-query entity_grounder (merge, never overwrite Step 4)
    if enable_network and SIG_HIGH_CROSS_MODAL_CONFLICT in flags and new_ocr_items:
        vp_c = (new_visual_prior or {}).get("clusters") or []
        vp_low_ent = bool(vp_c) and not bool((new_visual_prior or {}).get("is_high_entropy", True))
        req_bbox = (
            _format_bbox_around(float(vp_c[0]["lat"]), float(vp_c[0]["lon"]), half_deg=0.35)
            if vp_low_ent
            else bbox
        )
        req_city = None if vp_low_ent else city
        if req_bbox or req_city or not vp_low_ent:
            try:
                from sina_osint.core.entity_grounder import ground_ocr_entities

                re_out = ground_ocr_entities(new_ocr_items, city=req_city, bbox=req_bbox, max_queries=5)
                re_cands = [dict(c) for c in re_out.get("candidates", []) if not c.get("ambiguous", False)]
                if vp_low_ent:
                    # Tag VP-bounded recovery candidates so they cannot receive circular cross-modal agreement boost (RTC-08)
                    for rc in re_cands:
                        rc["vp_derived_bbox"] = True
                recovery_actions.append(f"cross_modal_bbox_requery(hits={len(re_cands)})")
                if re_cands:
                    # Merge with existing candidates (deduplicating within 150 m) instead of overwriting
                    had_distant_ocr = any(
                        (not ec.get("ambiguous", False))
                        and all(
                            haversine_m(float(rc["lat"]), float(rc["lon"]), float(ec["lat"]), float(ec["lon"])) / 1000.0 > 100.0
                            for rc in re_cands
                        )
                        for ec in new_ocr_candidates
                    )
                    merged = list(new_ocr_candidates)
                    for rc in re_cands:
                        dup = any(
                            haversine_m(float(rc["lat"]), float(rc["lon"]), float(ec["lat"]), float(ec["lon"])) <= 150.0
                            for ec in merged
                        )
                        if not dup:
                            merged.append(rc)
                    merged.sort(key=lambda x: (not x.get("ambiguous", False), float(x.get("score", 0.0))), reverse=True)
                    new_ocr_candidates = merged
                    if vp_low_ent and had_distant_ocr:
                        conflict_penalty = True
                    recovered = True
                else:
                    conflict_penalty = True
            except Exception as exc:
                recovery_actions.append(f"cross_modal_requery_err({type(exc).__name__})")
                conflict_penalty = True
        else:
            conflict_penalty = True

    return {
        "flags": flags,
        "recovery_actions": recovery_actions,
        "recovered": recovered,
        "conflict_penalty": conflict_penalty,
        "ocr_items": new_ocr_items,
        "visual_prior": new_visual_prior,
        "ocr_candidates": new_ocr_candidates,
    }
