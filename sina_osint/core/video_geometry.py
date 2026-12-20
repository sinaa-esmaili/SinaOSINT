"""CPU-only Low-Light Enhancement & Video-Derived Canyon/Slope Geometry (100% global core).

Provides:
- Deterministic low-light keyframe enhancement (optional ONNX Zero-DCE/SCI/LYTNet
  with automatic pure-OpenCV Multi-Scale Retinex + LAB CLAHE + bilateral denoise fallback).
- Data-driven canyon & slope cues from video keyframes:
  - Road slope/pitch prior + explicit uncertainty band from vertical building edges & VP offset
  - Sidewalk cue vector: left-vs-right tree canopy, left-vs-right scaffolding/construction,
    and streetlamp warmth (Na-vapor vs LED).
- Side-by-side raw vs enhanced comparison contact sheet renderer.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

os.environ.setdefault("GEO_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")


def _load_bgr(frame_or_path: np.ndarray | str | Path) -> np.ndarray | None:
    if isinstance(frame_or_path, np.ndarray):
        return frame_or_path
    p = Path(frame_or_path)
    if not p.is_file():
        return None
    return cv2.imread(str(p), cv2.IMREAD_COLOR)


def _try_onnx_lowlight(bgr: np.ndarray, model_dir: Path) -> tuple[np.ndarray, str] | None:
    for fname in ("zero_dce.onnx", "sci.onnx", "lytnet.onnx"):
        mp = model_dir / fname
        if not mp.is_file():
            continue
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(mp), sess_options=opts, providers=["CPUExecutionProvider"])
            inp = sess.get_inputs()[0]
            h, w = bgr.shape[:2]
            rs = cv2.resize(bgr, (512, 512), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(rs, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            tensor = np.transpose(rgb, (2, 0, 1))[None, ...]
            out = sess.run(None, {inp.name: tensor})[0]
            out_img = np.squeeze(out)
            if out_img.ndim == 3 and out_img.shape[0] == 3:
                out_img = np.transpose(out_img, (1, 2, 0))
            out_u8 = np.clip(out_img * 255.0, 0, 255).astype(np.uint8)
            out_bgr = cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)
            return cv2.resize(out_bgr, (w, h), interpolation=cv2.INTER_CUBIC), f"onnx:{fname}"
        except Exception:
            continue
    return None


def enhance_low_light_frame(
    bgr: np.ndarray,
    model_dir: str | Path = Path("data/models"),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Enhance a dark video keyframe on CPU without hallucinating text or edges."""
    if bgr is None or bgr.size == 0:
        raise ValueError("Input frame is empty")

    hsv_before = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mean_v_before = float(np.mean(hsv_before[:, :, 2]))

    onnx_res = _try_onnx_lowlight(bgr, Path(model_dir))
    if onnx_res is not None:
        enh, backend = onnx_res
    else:
        backend = "retinex_clahe_bilateral"
        # Conservative Multi-Scale Retinex on luminance (preserves color & avoids text ringing)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_ch = lab[:, :, 0].astype(np.float32) + 1.0
        log_l = np.log(l_ch)
        msr = np.zeros_like(log_l)
        for sigma in (15.0, 50.0, 120.0):
            blur = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=sigma, sigmaY=sigma) + 1.0
            msr += (log_l - np.log(blur)) / 3.0

        # Normalize MSR conservatively and blend with adaptive gamma-lifted L
        msr_norm = cv2.normalize(msr, None, 0.0, 255.0, cv2.NORM_MINMAX)
        gamma = 0.62 if mean_v_before < 85.0 else (0.78 if mean_v_before < 125.0 else 0.92)
        l_gamma = 255.0 * np.power(np.clip(lab[:, :, 0].astype(np.float32) / 255.0, 0.0, 1.0), gamma)
        l_blend = np.clip(0.72 * l_gamma + 0.28 * msr_norm, 0, 255).astype(np.uint8)

        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(l_blend)
        enh_raw = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        # Mild edge-preserving bilateral denoise to suppress low-light sensor grain
        enh = cv2.bilateralFilter(enh_raw, d=5, sigmaColor=35, sigmaSpace=35)

    hsv_after = cv2.cvtColor(enh, cv2.COLOR_BGR2HSV)
    mean_v_after = float(np.mean(hsv_after[:, :, 2]))
    gain_ratio = round(mean_v_after / max(mean_v_before, 1.0), 3)

    return enh, {
        "backend": backend,
        "mean_v_before": round(mean_v_before, 2),
        "mean_v_after": round(mean_v_after, 2),
        "gain_ratio": gain_ratio,
    }


def _estimate_frame_slope_and_roll(enh_bgr: np.ndarray) -> tuple[float, float, float]:
    """Estimate vertical building-edge roll (deg), VP vertical offset, and implied grade (%)."""
    h, w = enh_bgr.shape[:2]
    gray = cv2.cvtColor(enh_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 55, 145)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=32, minLineLength=max(20, h // 10), maxLineGap=6)

    vert_tilts: list[float] = []
    left_slopes: list[tuple[float, float]] = []
    right_slopes: list[tuple[float, float]] = []

    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            dx = float(x2 - x1)
            dy = float(y2 - y1)
            if math.hypot(dx, dy) < 18.0:
                continue
            ang = math.degrees(math.atan2(dy, dx))
            # Near-vertical lines (building edges / poles)
            dev_from_vert = ((ang - 90.0 + 90.0) % 180.0) - 90.0
            if abs(dev_from_vert) <= 20.0:
                vert_tilts.append(dev_from_vert)
            # Converging perspective lines on left vs right halves
            elif 12.0 <= abs(ang) <= 55.0:
                xm = 0.5 * (x1 + x2)
                ym = 0.5 * (y1 + y2)
                m = dy / (dx if abs(dx) > 1e-4 else 1e-4)
                if xm < 0.45 * w and ((ang < 0 and y2 < y1) or (ang > 0 and y2 > y1)):
                    left_slopes.append((m, ym - m * xm))
                elif xm > 0.55 * w and ((ang > 0 and y2 < y1) or (ang < 0 and y2 > y1)):
                    right_slopes.append((m, ym - m * xm))

    roll_deg = float(np.median(vert_tilts)) if vert_tilts else 0.0

    # Estimate VP y-position from left/right converging lines
    vp_y_frac = 0.46
    if left_slopes and right_slopes:
        vp_ys: list[float] = []
        for m1, b1 in left_slopes[:8]:
            for m2, b2 in right_slopes[:8]:
                if abs(m1 - m2) < 0.15:
                    continue
                x_int = (b2 - b1) / (m1 - m2)
                y_int = m1 * x_int + b1
                if 0.15 * h <= y_int <= 0.75 * h and 0.1 * w <= x_int <= 0.9 * w:
                    vp_ys.append(y_int / float(h))
        if vp_ys:
            vp_y_frac = float(np.median(vp_ys))

    # Map elevated vanishing point (vp_y_frac < 0.50 -> uphill road rising toward horizon) to grade %
    # Neutral eye-level horizon ~0.50; uphill road shifts VP upward toward ~0.38-0.46
    uphill_offset = max(0.0, 0.50 - vp_y_frac)
    est_grade = float(np.clip(4.0 + uphill_offset * 38.0, 2.5, 11.0))
    support = len(vert_tilts) + min(len(left_slopes), len(right_slopes))
    return roll_deg, est_grade, float(support)


def _sidewalk_cue_scores(raw_bgr: np.ndarray, enh_bgr: np.ndarray) -> dict[str, float]:
    """Extract left-vs-right tree canopy, construction hoarding/scaffolding, and lamp warmth."""
    h, w = enh_bgr.shape[:2]
    # Left and right sidewalk/curb corridors (exclude bottom hood/dash and top sky)
    y0, y1 = int(0.18 * h), int(0.78 * h)
    left_roi = enh_bgr[y0:y1, int(0.02 * w) : int(0.38 * w)]
    right_roi = enh_bgr[y0:y1, int(0.62 * w) : int(0.98 * w)]

    def _canopy_frac(roi: np.ndarray) -> float:
        if roi.size == 0:
            return 0.0
        f = roi.astype(np.float32) / 255.0
        b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
        exg = 2.0 * g - r - b
        # In dark low-light enhanced frames, foliage has ExG > 0.04 and G > R
        return float(np.clip(np.mean((exg > 0.04) & (g > r + 0.01)) * 4.0, 0.0, 1.0))

    def _scaffold_frac(roi: np.ndarray) -> float:
        if roi.size == 0:
            return 0.0
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        f = roi.astype(np.float32) / 255.0
        b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
        exg = 2.0 * g - r - b
        not_foliage = ~((exg > 0.03) & (g > r))
        # Blue/white construction hoarding + bright sandy/concrete construction rubble
        blue_hoard = (b > r + 0.05) & (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 55)
        rubble_concrete = (hsv[:, :, 2] >= 145) & (hsv[:, :, 1] <= 60) & not_foliage
        return float(np.clip(np.mean(blue_hoard) * 5.0 + np.mean(rubble_concrete) * 1.2, 0.0, 1.0))

    c_l = _canopy_frac(left_roi)
    c_r = _canopy_frac(right_roi)
    s_l = _scaffold_frac(left_roi)
    s_r = _scaffold_frac(right_roi)

    # Streetlamp warmth on raw frame (bright light sources V >= 220)
    raw_hsv = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2HSV)
    bright = raw_hsv[:, :, 2] >= 220
    warm_ratio = 0.5
    if np.sum(bright) >= 15:
        rf = raw_bgr.astype(np.float32)
        rb, rr = rf[:, :, 0][bright], rf[:, :, 2][bright]
        warm_px = rr > (rb + 18.0)
        warm_ratio = float(np.mean(warm_px))

    return {
        "canopy_left": c_l,
        "canopy_right": c_r,
        "scaffold_left": s_l,
        "scaffold_right": s_r,
        "warm_lamp_ratio": warm_ratio,
    }


def _active_frame_mask(bgr: np.ndarray) -> np.ndarray:
    """Return boolean mask of active non-black pixels (excluding circular video-note borders)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    active = hsv[:, :, 2] > 12
    black_frac = 1.0 - float(np.mean(active))
    if black_frac >= 0.08:
        # Erode circular border rim so the sharp black-to-image edge never inflates Laplacian variance
        kernel = np.ones((11, 11), np.uint8)
        eroded = cv2.erode(active.astype(np.uint8), kernel, iterations=1)
        if np.sum(eroded) >= 64:
            return eroded.astype(bool)
    return active if np.sum(active) >= 64 else np.ones(bgr.shape[:2], dtype=bool)


def _detect_face_area_frac(
    bgr: np.ndarray,
    active_area: int,
    model_dir: Path,
) -> float:
    """Detect frontal faces on CPU using YuNet ONNX (if present) or Haar cascade."""
    h, w = bgr.shape[:2]
    denom = float(max(active_area, 1))

    yunet_p = model_dir / "face_detection_yunet_2023mar.onnx"
    if yunet_p.is_file() and hasattr(cv2, "FaceDetectorYN"):
        try:
            det = cv2.FaceDetectorYN.create(str(yunet_p), "", (w, h), 0.60, 0.30, 5000)
            det.setInputSize((w, h))
            _, faces = det.detect(bgr)
            if faces is not None and len(faces) > 0:
                area = sum(max(0.0, float(f[2])) * max(0.0, float(f[3])) for f in faces)
                return float(area / denom)
            return 0.0
        except Exception:
            pass

    if hasattr(cv2, "CascadeClassifier"):
        haar_candidates = [model_dir / "haarcascade_frontalface_default.xml"]
        if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
            haar_candidates.insert(0, Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
        for hp in haar_candidates:
            if hp.is_file():
                clf = cv2.CascadeClassifier(str(hp))
                if not clf.empty():
                    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                    faces = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
                    area = sum(float(fw * fh) for (_, _, fw, fh) in faces) if len(faces) > 0 else 0.0
                    return float(area / denom)
    return 0.0


def filter_street_facing_keyframes(
    frames: list[np.ndarray | str | Path],
    min_laplacian_var: float = 35.0,
    max_flare_frac: float = 0.35,
    max_face_area_frac: float = 0.05,
    max_skin_frac: float = 0.18,
    model_dir: str | Path = Path("data/models"),
) -> dict[str, Any]:
    """Oracle-free QA gate: reject blurry, blown-flare, and close-up selfie/face frames."""
    accepted_frames: list[np.ndarray] = []
    accepted_indices: list[int] = []
    rejected: list[dict[str, Any]] = []
    loaded_all: list[tuple[int, np.ndarray, float]] = []

    m_dir = Path(model_dir)
    for idx, item in enumerate(frames):
        bgr = _load_bgr(item)
        if bgr is None or bgr.size == 0:
            rejected.append({"index": idx, "reason": "unreadable_frame", "metrics": {}})
            continue

        active_mask = _active_frame_mask(bgr)
        active_area = int(np.sum(active_mask))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        # Mild 3x3 Gaussian suppresses JPEG ringing / sensor grain so true motion blur is measured accurately
        gray_smooth = cv2.GaussianBlur(gray, (3, 3), 0.8)
        lap_map = cv2.Laplacian(gray_smooth, cv2.CV_64F)
        lap_var = float(np.var(lap_map[active_mask])) if active_area > 0 else 0.0

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        flare_frac = float(np.mean(hsv[:, :, 2][active_mask] > 245)) if active_area > 0 else 1.0

        edges = cv2.Canny(gray_smooth, 60, 150)
        edge_density = float(np.mean(edges[active_mask] > 0)) if active_area > 0 else 0.0

        hh, ww = bgr.shape[:2]
        cy0, cy1 = int(0.20 * hh), int(0.80 * hh)
        cx0, cx1 = int(0.28 * ww), int(0.72 * ww)
        center_roi = bgr[cy0:cy1, cx0:cx1]
        center_active = active_mask[cy0:cy1, cx0:cx1]
        if np.any(center_active):
            ycrcb = cv2.cvtColor(center_roi, cv2.COLOR_BGR2YCrCb)
            skin_mask = (
                (ycrcb[:, :, 0] >= 55)
                & (ycrcb[:, :, 1] >= 133) & (ycrcb[:, :, 1] <= 173)
                & (ycrcb[:, :, 2] >= 77) & (ycrcb[:, :, 2] <= 127)
            )
            skin_frac = float(np.mean(skin_mask[center_active]))
        else:
            skin_frac = 0.0

        face_area_frac = _detect_face_area_frac(bgr, active_area, m_dir)
        loaded_all.append((idx, bgr, lap_var))

        reasons: list[str] = []
        if lap_var < min_laplacian_var:
            reasons.append(f"motion_blur(lap={lap_var:.1f}<{min_laplacian_var})")
        if flare_frac > max_flare_frac:
            reasons.append(f"blown_flare(flare={flare_frac:.2f}>{max_flare_frac})")
        if face_area_frac > max_face_area_frac:
            reasons.append(f"selfie_face(face={face_area_frac:.2f}>{max_face_area_frac})")
        # Warm sodium streetlamps can shift asphalt into YCrCb skin range; require either low
        # architectural edge density or extreme skin coverage when no face box was triggered.
        if (skin_frac > max_skin_frac and edge_density < 0.045) or skin_frac > 0.72:
            reasons.append(f"selfie_skin(skin={skin_frac:.2f}>{max_skin_frac})")

        metrics = {
            "lap_var": round(lap_var, 2),
            "flare_frac": round(flare_frac, 4),
            "face_area_frac": round(face_area_frac, 4),
            "skin_frac": round(skin_frac, 4),
        }
        if reasons:
            rejected.append({"index": idx, "reason": "; ".join(reasons), "metrics": metrics})
        else:
            accepted_frames.append(bgr)
            accepted_indices.append(idx)

    qa_fallback = False
    if not accepted_frames and loaded_all:
        qa_fallback = True
        best_idx, best_bgr, _ = max(loaded_all, key=lambda t: t[2])
        accepted_frames = [best_bgr]
        accepted_indices = [best_idx]

    return {
        "accepted_frames": accepted_frames,
        "accepted_indices": accepted_indices,
        "rejected": rejected,
        "n_input": len(frames),
        "n_accepted": len(accepted_frames),
        "n_rejected": len(rejected),
        "qa_fallback": qa_fallback,
    }


def extract_video_geometry_cues(
    frames: list[np.ndarray | str | Path],
    model_dir: str | Path = Path("data/models"),
) -> dict[str, Any]:
    """Extract low-light-enhanced slope prior + sidewalk cue vector from street-facing keyframes."""
    filt = filter_street_facing_keyframes(frames, model_dir=model_dir)
    surviving = filt["accepted_frames"]

    raw_list: list[np.ndarray] = []
    enh_list: list[np.ndarray] = []
    enh_metas: list[dict[str, Any]] = []

    rolls: list[float] = []
    grades: list[float] = []
    supports: list[float] = []
    c_lefts: list[float] = []
    c_rights: list[float] = []
    s_lefts: list[float] = []
    s_rights: list[float] = []
    warms: list[float] = []
    corridor_weights: list[float] = []

    for bgr in surviving:
        enh, meta = enhance_low_light_frame(bgr, model_dir=model_dir)
        raw_list.append(bgr)
        enh_list.append(enh)
        enh_metas.append(meta)

        roll, grade, sup = _estimate_frame_slope_and_roll(enh)
        rolls.append(roll)
        grades.append(grade)
        supports.append(sup)

        sc = _sidewalk_cue_scores(bgr, enh)
        c_lefts.append(sc["canopy_left"])
        c_rights.append(sc["canopy_right"])
        s_lefts.append(sc["scaffold_left"])
        s_rights.append(sc["scaffold_right"])
        warms.append(sc["warm_lamp_ratio"])
        corridor_weights.append(1.0 + min(float(sup), 12.0))

    if not raw_list:
        return {
            "n_frames": 0,
            "est_grade_pct": 5.5,
            "grade_sigma_pct": 4.0,
            "roll_deg": 0.0,
            "canopy_left_score": 0.0,
            "canopy_right_score": 0.0,
            "expected_canopy_side": "balanced",
            "scaffold_left_score": 0.0,
            "scaffold_right_score": 0.0,
            "expected_construction_side": "unknown",
            "warm_lamp_ratio": 0.5,
            "lamp_warmth": "mixed",
            "enh_backend": "none",
            "raw_frames": [],
            "enh_frames": [],
            "accepted_indices": [],
            "filter_report": filt,
        }

    mean_sup = float(np.mean(supports))
    est_grade = round(float(np.median(grades)), 2) if mean_sup >= 3.0 else 5.5
    grade_sigma = round(3.5 if mean_sup >= 8.0 else 4.2, 2)

    cw = np.asarray(corridor_weights, dtype=np.float64)
    cw_sum = float(np.sum(cw)) if np.sum(cw) > 0 else 1.0
    cl = round(float(np.sum(np.asarray(c_lefts) * cw) / cw_sum), 4)
    cr = round(float(np.sum(np.asarray(c_rights) * cw) / cw_sum), 4)
    if cl > cr + 0.012:
        canopy_side = "left"
    elif cr > cl + 0.012:
        canopy_side = "right"
    else:
        canopy_side = "balanced"

    sl = round(float(np.sum(np.asarray(s_lefts) * cw) / cw_sum), 4)
    sr = round(float(np.sum(np.asarray(s_rights) * cw) / cw_sum), 4)
    if sr > sl + 0.015:
        const_side = "right"
    elif sl > sr + 0.015:
        const_side = "left"
    else:
        const_side = "unknown"

    warm = round(float(np.mean(warms)), 3)
    lamp_warmth = "na_vapor_warm" if warm >= 0.58 else ("led_cool" if warm <= 0.35 else "mixed")

    return {
        "n_frames": len(raw_list),
        "est_grade_pct": est_grade,
        "grade_sigma_pct": grade_sigma,
        "roll_deg": round(float(np.median(rolls)), 2),
        "canopy_left_score": cl,
        "canopy_right_score": cr,
        "expected_canopy_side": canopy_side,
        "scaffold_left_score": sl,
        "scaffold_right_score": sr,
        "expected_construction_side": const_side,
        "warm_lamp_ratio": warm,
        "lamp_warmth": lamp_warmth,
        "enh_backend": enh_metas[0]["backend"],
        "mean_gain_ratio": round(float(np.mean([m["gain_ratio"] for m in enh_metas])), 3),
        "raw_frames": raw_list,
        "enh_frames": enh_list,
        "accepted_indices": filt["accepted_indices"],
        "filter_report": {k: v for k, v in filt.items() if k != "accepted_frames"},
    }


def render_street_keyframes_sheet(
    all_frames: list[np.ndarray | str | Path],
    filter_report: dict[str, Any],
    cues: dict[str, Any],
    out_path: str | Path,
    max_tiles: int = 12,
) -> Path:
    """Render 01_V10_STREET_KEYFRAMES.png showing accepted street frames and rejected selfie/blur frames."""
    pw, ph = 300, 200
    cols = 4
    rej_map = {int(r["index"]): str(r["reason"]) for r in filter_report.get("rejected", [])}
    acc_set = set(int(i) for i in filter_report.get("accepted_indices", []))

    tiles: list[np.ndarray] = []
    # Prioritize showing accepted frames first, then rejected samples
    ordered_idxs = list(filter_report.get("accepted_indices", [])) + [
        int(r["index"]) for r in filter_report.get("rejected", [])
    ]
    seen: set[int] = set()
    for idx in ordered_idxs:
        if idx in seen or idx >= len(all_frames):
            continue
        seen.add(idx)
        bgr = _load_bgr(all_frames[idx])
        if bgr is None:
            continue
        if idx in acc_set:
            bgr, _ = enhance_low_light_frame(bgr)
            tag = f"PASS #{idx+1} (street)"
            color = (0, 255, 160)
        else:
            short_r = rej_map.get(idx, "rejected").split("(")[0]
            tag = f"DROP #{idx+1}: {short_r}"
            color = (80, 90, 255)

        h, w = bgr.shape[:2]
        sc = min(pw / w, (ph - 26) / h)
        nw, nh = max(1, int(w * sc)), max(1, int(h * sc))
        rs = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        card = np.full((ph, pw, 3), 16, dtype=np.uint8)
        ox, oy = (pw - nw) // 2, 26 + ((ph - 26 - nh) // 2)
        card[oy : oy + nh, ox : ox + nw] = rs
        cv2.rectangle(card, (0, 0), (pw, 24), (10, 14, 20), -1)
        cv2.putText(card, tag[:36], (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
        tiles.append(card)
        if len(tiles) >= max_tiles:
            break

    while len(tiles) < cols or len(tiles) % cols != 0:
        tiles.append(np.full((ph, pw, 3), 16, dtype=np.uint8))

    rows_img = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    grid = np.vstack(rows_img)
    banner = np.full((52, grid.shape[1], 3), 14, dtype=np.uint8)
    t1 = (
        f"V10 Street-Facing Keyframe QA Gate | input={filter_report.get('n_input', 0)} "
        f"accepted={filter_report.get('n_accepted', 0)} rejected={filter_report.get('n_rejected', 0)} "
        f"| grade={cues.get('est_grade_pct')}%+/-{cues.get('grade_sigma_pct')}%"
    )
    t2 = (
        f"Surviving Cues: canopy={cues.get('expected_canopy_side')} "
        f"(L={cues.get('canopy_left_score')}, R={cues.get('canopy_right_score')}) "
        f"| const={cues.get('expected_construction_side')} | lamps={cues.get('lamp_warmth')}"
    )
    cv2.putText(banner, t1, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 255, 180), 1, cv2.LINE_AA)
    cv2.putText(banner, t2, (10, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (215, 225, 235), 1, cv2.LINE_AA)

    out_img = np.vstack([banner, grid])
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), out_img)
    return out_p


def render_lowlight_comparison(
    raw_frames: list[np.ndarray],
    enh_frames: list[np.ndarray],
    cues: dict[str, Any],
    out_path: str | Path,
    max_pairs: int = 4,
) -> Path:
    """Save side-by-side raw vs low-light-enhanced keyframes with cue summary banner."""
    pairs = min(max_pairs, len(raw_frames), len(enh_frames))
    pw, ph = 360, 216
    header_h = 54

    def _fit(im: np.ndarray, label: str) -> np.ndarray:
        h, w = im.shape[:2]
        sc = min(pw / w, ph / h)
        nw, nh = max(1, int(w * sc)), max(1, int(h * sc))
        rs = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
        box_im = np.zeros((ph, pw, 3), dtype=np.uint8)
        ox, oy = (pw - nw) // 2, (ph - nh) // 2
        box_im[oy : oy + nh, ox : ox + nw] = rs
        cv2.rectangle(box_im, (0, 0), (pw, 22), (0, 0, 0), -1)
        cv2.putText(box_im, label, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 180), 1, cv2.LINE_AA)
        return box_im

    rows_img = []
    for i in range(pairs):
        r_p = _fit(raw_frames[i], f"Keyframe {i+1} RAW")
        e_p = _fit(enh_frames[i], f"Keyframe {i+1} ENH ({cues.get('enh_backend', 'cv')})")
        rows_img.append(np.hstack([r_p, e_p]))

    if not rows_img:
        rows_img.append(np.zeros((ph, pw * 2, 3), dtype=np.uint8))

    grid = np.vstack(rows_img)
    banner = np.full((header_h, grid.shape[1], 3), 14, dtype=np.uint8)
    t1 = (
        f"V9 Low-Light Enhancement & Video Geometry | grade={cues.get('est_grade_pct')}%+/-{cues.get('grade_sigma_pct')}% "
        f"| roll={cues.get('roll_deg')}deg | gain={cues.get('mean_gain_ratio')}x"
    )
    t2 = (
        f"Sidewalk Cues: canopy={cues.get('expected_canopy_side')} (L={cues.get('canopy_left_score')}, R={cues.get('canopy_right_score')}) "
        f"| const={cues.get('expected_construction_side')} | lamps={cues.get('lamp_warmth')}"
    )
    cv2.putText(banner, t1, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 255, 180), 1, cv2.LINE_AA)
    cv2.putText(banner, t2, (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (215, 225, 235), 1, cv2.LINE_AA)

    out_img = np.vstack([banner, grid])
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), out_img)
    return out_p
