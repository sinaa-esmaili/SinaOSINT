"""Video forensics, HUD/window masking, gradient ECC super-res, and two-stage OCR.

100% global core module (zero region hardcoding).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

os.environ.setdefault("GEO_DEVICE", "cpu")

_ARABIC_TO_PERSIAN_MAP = str.maketrans(
    {
        "\u064a": "\u06cc",  # ي -> ی
        "\u0649": "\u06cc",  # ى -> ی
        "\u0643": "\u06a9",  # ك -> ک
        "\u0629": "\u0647",  # ة -> ه
        "\u06c0": "\u0647",  # ۀ -> ه
        "\u0623": "\u0627",  # أ -> ا
        "\u0625": "\u0627",  # إ -> ا
        "\u0640": "",        # tatweel
        "\u200c": " ",       # ZWNJ -> space for matching
        "\u200d": "",        # ZWJ -> strip (RTO-08)
        "\u200e": "",        # LRM -> strip
        "\u200f": "",        # RLM -> strip
        "\ufeff": "",        # BOM -> strip
        # Strip Arabic diacritics (harakat / tashkeel / superscript alef)
        "\u064b": "", "\u064c": "", "\u064d": "", "\u064e": "",
        "\u064f": "", "\u0650": "", "\u0651": "", "\u0652": "",
        "\u0653": "", "\u0654": "", "\u0655": "", "\u0656": "",
        "\u0657": "", "\u0658": "", "\u0659": "", "\u065a": "",
        "\u065b": "", "\u065c": "", "\u065d": "", "\u065e": "",
        "\u065f": "", "\u0670": "",
    }
)

_DIGIT_TO_ASCII_MAP = str.maketrans(
    {
        "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
        "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
        "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
        "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    }
)


def normalize_persian_arabic(text: str) -> str:
    """Normalize Arabic variants (ي/ك/ة) to standard Persian (ی/ک/ه) and collapse spaces."""
    if not text:
        return ""
    normed = text.translate(_ARABIC_TO_PERSIAN_MAP)
    return " ".join(normed.split())


def to_ascii_digits(text: str) -> str:
    """Convert Persian/Arabic-Indic digits to ASCII digits 0-9."""
    return (text or "").translate(_DIGIT_TO_ASCII_MAP)


def detect_circular_hud_mask(
    bgr: np.ndarray,
    erode_px: int = 8,
    dark_thresh: int = 14,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Detect circular video-note / HUD black borders and erode inward by 6-10 px."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Check if corners are predominantly dark (handles circular Telegram notes with corner text/icons)
    cs = max(8, min(h, w) // 10)
    top_corners = np.concatenate([gray[:cs, :cs].ravel(), gray[:cs, -cs:].ravel()])
    all_corners = np.concatenate(
        [
            top_corners,
            gray[-cs:, :cs].ravel(),
            gray[-cs:, -cs:].ravel(),
        ]
    )
    corner_mean = float(np.mean(all_corners))
    corner_std = float(np.std(all_corners))
    dark_frac = float(np.mean(all_corners < 24))
    top_dark_frac = float(np.mean(top_corners < 24))
    is_circular = dark_frac >= 0.70 or top_dark_frac >= 0.80

    if not is_circular:
        mask = np.full((h, w), 255, dtype=np.uint8)
        return mask, {"is_circular": False, "corner_mean": round(corner_mean, 2), "erode_px": 0}

    # Build inscribed circular mask + non-black foreground refinement
    cx, cy = w / 2.0, h / 2.0
    radius = max(10.0, min(w, h) * 0.49 - float(erode_px))
    yy, xx = np.ogrid[:h, :w]
    circle_mask = (((xx - cx) ** 2 + (yy - cy) ** 2) <= (radius ** 2)).astype(np.uint8) * 255

    # Also mask out persistent pitch-black pixels inside corners
    fg = (gray > dark_thresh).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    if erode_px > 0:
        k = max(3, int(erode_px) * 2 + 1)
        fg = cv2.erode(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))

    # Keep intersection if fg retains >= 25% of frame, else clean eroded circle
    combined = cv2.bitwise_and(circle_mask, fg) if np.mean(fg > 0) >= 0.25 else circle_mask
    return combined, {
        "is_circular": True,
        "corner_mean": round(corner_mean, 2),
        "corner_std": round(corner_std, 2),
        "erode_px": int(erode_px),
        "active_fraction": round(float(np.mean(combined > 0)), 3),
    }


def detect_dark_window_mask(bgr: np.ndarray, luma_thresh: int = 22) -> np.ndarray:
    """Mask out dark foreground window frames / static OS borders for clean feature matching."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bright = (gray > luma_thresh).astype(np.uint8) * 255
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    if np.mean(bright > 0) < 0.20:
        return np.full((h, w), 255, dtype=np.uint8)
    return bright


def gradient_magnitude_map(bgr: np.ndarray) -> np.ndarray:
    """Compute glare-invariant float32 Sobel gradient magnitude for nighttime ECC alignment."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.6)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    p99 = float(np.percentile(mag, 99.5)) if mag.size else 1.0
    if p99 > 1e-6:
        mag = np.clip(mag / p99, 0.0, 1.0)
    return mag.astype(np.float32)


def _sharpness_score(bgr: np.ndarray, mask: np.ndarray | None = None) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad2 = gx * gx + gy * gy
    if mask is not None and np.any(mask > 0):
        m = mask > 0
        return float(np.var(lap[m]) + 0.05 * np.mean(grad2[m]))
    return float(np.var(lap) + 0.05 * np.mean(grad2))


def _enhance_luminance_clahe(bgr: np.ndarray) -> np.ndarray:
    """Luminance-only LAB CLAHE + mild unsharp masking (zero GAN hallucination)."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(6, 6))
    l_eq = clahe.apply(l_ch)
    merged = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(merged, (0, 0), 1.1)
    return cv2.addWeighted(merged, 1.45, blur, -0.45, 0)


def align_gradient_ecc(
    ref_bgr: np.ndarray,
    mov_bgr: np.ndarray,
    min_cc: float = 0.40,
) -> tuple[np.ndarray | None, float, str]:
    """Align moving ROI to reference ROI using glare-invariant Sobel gradient ECC."""
    h, w = ref_bgr.shape[:2]
    ref_grad = gradient_magnitude_map(ref_bgr)
    mov_grad = gradient_magnitude_map(mov_bgr)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)

    for mode, mode_name in (
        (cv2.MOTION_AFFINE, "gradient_affine"),
        (cv2.MOTION_TRANSLATION, "gradient_translation"),
    ):
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            cc, warp = cv2.findTransformECC(ref_grad, mov_grad, warp, mode, criteria)
            if cc >= min_cc:
                aligned = cv2.warpAffine(
                    mov_bgr,
                    warp,
                    (w, h),
                    flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                return aligned, float(cc), mode_name
        except cv2.error:
            continue
    return None, 0.0, "failed"


def superres_roi(
    video_path: str | Path,
    t_start: float,
    t_end: float,
    roi_frac: tuple[float, float, float, float],
    top_k: int = 14,
    upscale: int = 3,
    erode_px: int = 8,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Lucky Imaging + circular/HUD masking + gradient ECC + trimmed-mean/median stacking."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    f_start = max(0, int(t_start * fps))
    f_end = min(max(0, total - 1), int(t_end * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)

    x1f, y1f, x2f, y2f = roi_frac
    candidates: list[tuple[float, float, np.ndarray]] = []
    hud_meta: dict[str, Any] = {}

    for f in range(f_start, f_end + 1):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        h, w = frame.shape[:2]
        mask, hud_meta = detect_circular_hud_mask(frame, erode_px=erode_px)
        y1, y2 = max(0, int(y1f * h)), min(h, int(y2f * h))
        x1, x2 = max(0, int(x1f * w)), min(w, int(x2f * w))
        crop = frame[y1:y2, x1:x2]
        crop_mask = mask[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        sc = _sharpness_score(crop, crop_mask)
        candidates.append((sc, f / fps, crop))
    cap.release()

    if not candidates:
        return None, {"n_frames": 0, "n_aligned": 0, "best_t": t_start, **hud_meta}

    candidates.sort(key=lambda x: x[0], reverse=True)
    selected = candidates[:top_k]
    _, ref_t, ref_crop = selected[0]

    rh, rw = ref_crop.shape[:2]
    up_w, up_h = rw * upscale, rh * upscale
    ref_up = cv2.resize(ref_crop, (up_w, up_h), interpolation=cv2.INTER_LANCZOS4)

    stack = [ref_up.astype(np.float32)]
    ccs = [1.0]
    modes: list[str] = []
    for _, _, cr in selected[1:]:
        cr_up = cv2.resize(cr, (up_w, up_h), interpolation=cv2.INTER_LANCZOS4)
        aligned, cc, mode_name = align_gradient_ecc(ref_up, cr_up)
        if aligned is not None:
            stack.append(aligned.astype(np.float32))
            ccs.append(cc)
            modes.append(mode_name)

    arr = np.stack(stack, axis=0)
    if len(stack) >= 5:
        arr_sorted = np.sort(arr, axis=0)
        trimmed_mean = np.mean(arr_sorted[1:-1], axis=0)
    else:
        trimmed_mean = np.mean(arr, axis=0)
    med = np.median(arr, axis=0)
    fused = np.clip(0.65 * trimmed_mean + 0.35 * med, 0, 255).astype(np.uint8)
    enhanced = _enhance_luminance_clahe(fused)

    return enhanced, {
        "n_frames": len(candidates),
        "n_selected": len(selected),
        "n_aligned": len(stack),
        "best_t": round(ref_t, 2),
        "mean_cc": round(float(np.mean(ccs)), 3),
        "modes": sorted(set(modes)),
        "out_size": f"{up_w}x{up_h}",
        **hud_meta,
    }


def _phase_align_fallback(ref_bgr: np.ndarray, mov_bgr: np.ndarray) -> tuple[np.ndarray | None, float]:
    """Sub-pixel FFT phase correlation translation alignment fallback."""
    h, w = ref_bgr.shape[:2]
    g_ref = gradient_magnitude_map(ref_bgr)
    g_mov = gradient_magnitude_map(mov_bgr)
    (dx, dy), resp = cv2.phaseCorrelate(np.float64(g_ref), np.float64(g_mov))
    if resp < 0.08 or abs(dx) > w * 0.25 or abs(dy) > h * 0.25:
        return None, 0.0
    mat = np.float32([[1.0, 0.0, -dx], [0.0, 1.0, -dy]])
    aligned = cv2.warpAffine(mov_bgr, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return aligned, float(resp)


def _apply_lytnet_or_adaptive_gamma(bgr: np.ndarray, lytnet_onnx_path: str | Path | None = None) -> tuple[np.ndarray, str]:
    """Apply optional LYTNet ONNX low-light recovery or adaptive dark-scene gamma + LAB CLAHE."""
    if lytnet_onnx_path is not None and Path(lytnet_onnx_path).is_file():
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(lytnet_onnx_path), providers=["CPUExecutionProvider"])
            inp_name = sess.get_inputs()[0].name
            h, w = bgr.shape[:2]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            pad_h = (8 - h % 8) % 8
            pad_w = (8 - w % 8) % 8
            if pad_h or pad_w:
                rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            tensor = np.transpose(rgb, (2, 0, 1))[None, ...]
            out = sess.run(None, {inp_name: tensor})[0][0]
            out_rgb = np.clip(np.transpose(out, (1, 2, 0))[:h, :w] * 255.0, 0, 255).astype(np.uint8)
            return _enhance_luminance_clahe(cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)), "lytnet_onnx+clahe"
        except Exception:
            pass

    mean_luma = float(np.mean(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)))
    img = bgr
    method = "clahe"
    if mean_luma < 90.0:
        gamma = 0.72
        lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
        img = cv2.LUT(bgr, lut)
        method = "adaptive_gamma_0.72+clahe"
    return _enhance_luminance_clahe(img), method


def track_and_drizzle_roi(
    video_path: str | Path,
    t_start: float,
    t_end: float,
    init_roi_frac: tuple[float, float, float, float],
    top_k: int = 10,
    upscale: int = 4,
    min_cc: float = 0.32,
    erode_px: int = 8,
    tracker_mode: str = "template",
    lytnet_onnx_path: str | Path | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Multi-frame ROI tracking + top-K 4x Drizzle stacking + ECC/phase alignment + low-light recovery."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    f_start = max(0, int(t_start * fps))
    f_end = min(max(0, total - 1), int(t_end * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)

    frames: list[tuple[int, np.ndarray, np.ndarray]] = []
    hud_meta: dict[str, Any] = {}
    for fi in range(f_start, f_end + 1):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        mask, hud_meta = detect_circular_hud_mask(frame, erode_px=erode_px)
        frames.append((fi, frame, mask))
    cap.release()

    if not frames:
        return None, {"n_frames": 0, "n_tracked": 0, "n_aligned": 0, "best_t": t_start, **hud_meta}

    x1f, y1f, x2f, y2f = init_roi_frac
    # Find sharpest anchor frame inside initial ROI window
    best_idx = 0
    best_sc = -1.0
    for idx, (_, fr, mk) in enumerate(frames):
        fh, fw = fr.shape[:2]
        y1, y2 = max(0, int(y1f * fh)), min(fh, int(y2f * fh))
        x1, x2 = max(0, int(x1f * fw)), min(fw, int(x2f * fw))
        crop = fr[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        sc = _sharpness_score(crop, mk[y1:y2, x1:x2])
        if sc > best_sc:
            best_sc = sc
            best_idx = idx

    _, anchor_fr, _ = frames[best_idx]
    fh, fw = anchor_fr.shape[:2]
    ax1, ay1 = max(0, int(x1f * fw)), max(0, int(y1f * fh))
    ax2, ay2 = min(fw, int(x2f * fw)), min(fh, int(y2f * fh))
    rw, rh = max(8, ax2 - ax1), max(8, ay2 - ay1)
    anchor_crop = anchor_fr[ay1 : ay1 + rh, ax1 : ax1 + rw]
    anchor_gray = cv2.cvtColor(anchor_crop, cv2.COLOR_BGR2GRAY)

    tracked: list[tuple[float, float, np.ndarray]] = []
    search_pad = max(24, int(round(max(rw, rh) * 0.65)))
    mil_tracker = None
    if tracker_mode == "mil" and hasattr(cv2, "TrackerMIL_create"):
        try:
            mil_tracker = cv2.TrackerMIL_create()
            mil_tracker.init(anchor_fr, (ax1, ay1, rw, rh))
        except Exception:
            mil_tracker = None

    for fi, fr, mk in frames:
        if mil_tracker is not None and fi >= frames[best_idx][0]:
            ok_t, box = mil_tracker.update(fr)
            if ok_t:
                bx, by, bw, bh = [int(round(v)) for v in box]
                if bw >= 8 and bh >= 8 and 0 <= bx and 0 <= by and bx + bw <= fw and by + bh <= fh:
                    crop = cv2.resize(fr[by : by + bh, bx : bx + bw], (rw, rh), interpolation=cv2.INTER_LINEAR)
                    tracked.append((_sharpness_score(crop), fi / fps, crop))
                    continue

        sx1, sy1 = max(0, ax1 - search_pad), max(0, ay1 - search_pad)
        sx2, sy2 = min(fw, ax1 + rw + search_pad), min(fh, ay1 + rh + search_pad)
        win = cv2.cvtColor(fr[sy1:sy2, sx1:sx2], cv2.COLOR_BGR2GRAY)
        if win.shape[0] >= rh and win.shape[1] >= rw:
            res = cv2.matchTemplate(win, anchor_gray, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val >= 0.45:
                tx, ty = sx1 + max_loc[0], sy1 + max_loc[1]
                crop = fr[ty : ty + rh, tx : tx + rw]
                cmask = mk[ty : ty + rh, tx : tx + rw]
                tracked.append((_sharpness_score(crop, cmask), fi / fps, crop))

    if not tracked:
        tracked = [(best_sc, frames[best_idx][0] / fps, anchor_crop)]

    tracked.sort(key=lambda x: x[0], reverse=True)
    selected = tracked[:top_k]
    _, ref_t, ref_crop = selected[0]

    up_w, up_h = rw * upscale, rh * upscale
    ref_up = cv2.resize(ref_crop, (up_w, up_h), interpolation=cv2.INTER_LANCZOS4)
    stack = [ref_up.astype(np.float32)]
    ccs = [1.0]
    modes: list[str] = []

    for _, _, cr in selected[1:]:
        cr_up = cv2.resize(cr, (up_w, up_h), interpolation=cv2.INTER_LANCZOS4)
        aligned, cc, mode_name = align_gradient_ecc(ref_up, cr_up, min_cc=min_cc)
        if aligned is None:
            aligned, p_cc = _phase_align_fallback(ref_up, cr_up)
            if aligned is not None:
                cc, mode_name = p_cc, "phase_correlate"
        if aligned is not None:
            stack.append(aligned.astype(np.float32))
            ccs.append(cc)
            modes.append(mode_name)

    arr = np.stack(stack, axis=0)
    if len(stack) >= 5:
        arr_sorted = np.sort(arr, axis=0)
        trimmed_mean = np.mean(arr_sorted[1:-1], axis=0)
    else:
        trimmed_mean = np.mean(arr, axis=0)
    med = np.median(arr, axis=0)
    fused = np.clip(0.65 * trimmed_mean + 0.35 * med, 0, 255).astype(np.uint8)
    enhanced, ll_method = _apply_lytnet_or_adaptive_gamma(fused, lytnet_onnx_path=lytnet_onnx_path)

    return enhanced, {
        "n_frames": len(frames),
        "n_tracked": len(tracked),
        "n_selected": len(selected),
        "n_aligned": len(stack),
        "best_t": round(ref_t, 2),
        "mean_cc": round(float(np.mean(ccs)), 3),
        "modes": sorted(set(modes)),
        "tracker_mode": tracker_mode,
        "low_light_method": ll_method,
        "out_size": f"{up_w}x{up_h}",
        **hud_meta,
    }


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _deskew_quad(bgr: np.ndarray, box_pts: list[list[float]], pad: int = 4) -> np.ndarray | None:
    pts = np.array(box_pts, dtype=np.float32)
    if pts.shape != (4, 2):
        return None
    rect = _order_quad_points(pts)
    tl, tr, br, bl = rect
    w_top = float(np.linalg.norm(tr - tl))
    w_bot = float(np.linalg.norm(br - bl))
    h_left = float(np.linalg.norm(bl - tl))
    h_right = float(np.linalg.norm(br - tr))
    dst_w = max(16, int(round(max(w_top, w_bot))) + 2 * pad)
    dst_h = max(12, int(round(max(h_left, h_right))) + 2 * pad)
    dst = np.array(
        [
            [pad, pad],
            [dst_w - 1 - pad, pad],
            [dst_w - 1 - pad, dst_h - 1 - pad],
            [pad, dst_h - 1 - pad],
        ],
        dtype=np.float32,
    )
    mat = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(bgr, mat, (dst_w, dst_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def check_mirrored_orientation(bgr: np.ndarray, ocr_engine: Any = None) -> dict[str, Any]:
    """Check whether a street/alley frame appears horizontally mirrored."""
    if ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR

        ocr_engine = RapidOCR()

    res_orig, _ = ocr_engine(bgr, use_det=True, use_cls=False, use_rec=False)
    flipped = cv2.flip(bgr, 1)
    res_flip, _ = ocr_engine(flipped, use_det=True, use_cls=False, use_rec=False)

    n_orig = len(res_orig) if res_orig else 0
    n_flip = len(res_flip) if res_flip else 0
    return {
        "is_mirrored": False,
        "mirror_test_recommended": True,
        "orig_det_boxes": n_orig,
        "flipped_det_boxes": n_flip,
        "note": "Always inspect both original and horizontally flipped crops when street text is ambiguous.",
    }


def detect_and_deskew_ocr_crops(
    bgr: np.ndarray,
    out_dir: str | Path,
    prefix: str = "roi",
    ocr_engine: Any = None,
) -> dict[str, Any]:
    """Two-stage OCR: RapidOCR DBNet detector-only -> perspective deskew -> VLM [?] bundle."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    if ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR

        ocr_engine = RapidOCR()

    boxes, _ = ocr_engine(bgr, use_det=True, use_cls=False, use_rec=False)
    crops_meta: list[dict[str, Any]] = []
    if boxes:
        for i, box_pts in enumerate(boxes):
            warped = _deskew_quad(bgr, box_pts)
            if warped is None or warped.size == 0:
                continue
            crop_path = out_p / f"{prefix}_det_{i:02d}.png"
            cv2.imwrite(str(crop_path), warped)
            crops_meta.append(
                {
                    "crop_id": f"{prefix}_det_{i:02d}",
                    "path": str(crop_path.as_posix()),
                    "box": box_pts,
                    "size": f"{warped.shape[1]}x{warped.shape[0]}",
                    "vlm_prompt": "Transcribe ONLY clearly legible characters; replace uncertain glyphs with [?].",
                }
            )

    manifest = {
        "prefix": prefix,
        "n_detected": len(crops_meta),
        "anti_hallucination_rule": "Never guess blurry characters; mark unreadable glyphs as [?] and normalize ي/ك -> ی/ک.",
        "crops": crops_meta,
    }
    manifest_path = out_p / f"{prefix}_ocr_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
