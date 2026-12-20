"""Video Multi-Frame Super-Resolution Pivot Engine (CPU-only).

Uses OpenCV ECC (MOTION_AFFINE with MOTION_TRANSLATION fallback) alignment,
trimmed-mean + median stacking, LAB CLAHE, and multi-scale unsharp masking
to recover legible text/plates/plaques from shaky low-light mobile video.
"""

import os
import cv2
import numpy as np

os.environ["GEO_DEVICE"] = "cpu"


def _sharpness_score(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad = float(np.mean(gx * gx + gy * gy))
    return lap + 0.05 * grad


def _enhance_multiscale(bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(6, 6))
    l2 = clahe.apply(l)
    merged = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)
    blur1 = cv2.GaussianBlur(merged, (0, 0), 1.0)
    sharp1 = cv2.addWeighted(merged, 1.55, blur1, -0.55, 0)
    blur2 = cv2.GaussianBlur(sharp1, (0, 0), 2.4)
    sharp2 = cv2.addWeighted(sharp1, 1.35, blur2, -0.35, 0)
    return sharp2


def _align_to_ref(ref_gray: np.ndarray, mov_gray: np.ndarray, mov_bgr: np.ndarray,
                  min_cc: float = 0.50):
    h, w = ref_gray.shape[:2]
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)

    # Try affine ECC first
    warp_aff = np.eye(2, 3, dtype=np.float32)
    try:
        cc, warp_aff = cv2.findTransformECC(
            ref_gray, mov_gray, warp_aff, cv2.MOTION_AFFINE, criteria
        )
        if cc >= min_cc:
            aligned = cv2.warpAffine(
                mov_bgr, warp_aff, (w, h),
                flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            return aligned, float(cc), "affine"
    except cv2.error:
        pass

    # Fallback to translation ECC
    warp_tr = np.eye(2, 3, dtype=np.float32)
    try:
        cc, warp_tr = cv2.findTransformECC(
            ref_gray, mov_gray, warp_tr, cv2.MOTION_TRANSLATION, criteria
        )
        if cc >= min_cc:
            aligned = cv2.warpAffine(
                mov_bgr, warp_tr, (w, h),
                flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            return aligned, float(cc), "translation"
    except cv2.error:
        pass

    return None, 0.0, "failed"


def superres_roi(
    video_path: str,
    t_start: float,
    t_end: float,
    roi_frac: tuple,
    top_k: int = 14,
    upscale: int = 3,
):
    """Extract, rank, ECC-align, stack, and enhance an ROI window from a video."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    f_start = max(0, int(t_start * fps))
    f_end = min(total - 1, int(t_end * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)

    x1f, y1f, x2f, y2f = roi_frac
    candidates = []
    for f in range(f_start, f_end + 1):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        h, w = frame.shape[:2]
        crop = frame[int(y1f * h):int(y2f * h), int(x1f * w):int(x2f * w)]
        if crop.size == 0:
            continue
        sc = _sharpness_score(crop)
        candidates.append((sc, f / fps, crop))
    cap.release()

    if not candidates:
        return None, {"n_frames": 0, "n_aligned": 0, "best_t": t_start}

    candidates.sort(key=lambda x: x[0], reverse=True)
    selected = candidates[:top_k]
    ref_sc, ref_t, ref_crop = selected[0]

    rh, rw = ref_crop.shape[:2]
    up_w, up_h = rw * upscale, rh * upscale
    ref_up = cv2.resize(ref_crop, (up_w, up_h), interpolation=cv2.INTER_LANCZOS4)
    ref_gray = cv2.cvtColor(ref_up, cv2.COLOR_BGR2GRAY).astype(np.float32)

    stack = [ref_up.astype(np.float32)]
    ccs = [1.0]
    for _, _, cr in selected[1:]:
        cr_up = cv2.resize(cr, (up_w, up_h), interpolation=cv2.INTER_LANCZOS4)
        mov_gray = cv2.cvtColor(cr_up, cv2.COLOR_BGR2GRAY).astype(np.float32)
        aligned, cc, _ = _align_to_ref(ref_gray, mov_gray, cr_up)
        if aligned is not None:
            stack.append(aligned.astype(np.float32))
            ccs.append(cc)

    arr = np.stack(stack, axis=0)
    if len(stack) >= 5:
        arr_sorted = np.sort(arr, axis=0)
        trimmed_mean = np.mean(arr_sorted[1:-1], axis=0)
    else:
        trimmed_mean = np.mean(arr, axis=0)
    med = np.median(arr, axis=0)
    fused = np.clip(0.65 * trimmed_mean + 0.35 * med, 0, 255).astype(np.uint8)
    enhanced = _enhance_multiscale(fused)

    meta = {
        "n_frames": len(candidates),
        "n_selected": len(selected),
        "n_aligned": len(stack),
        "best_t": round(ref_t, 2),
        "mean_cc": round(float(np.mean(ccs)), 3),
        "out_size": f"{up_w}x{up_h}",
    }
    return enhanced, meta


def _fit_panel(img: np.ndarray, pw: int = 384, ph: int = 256, label: str = "") -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(pw / w, ph / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    canvas = np.zeros((ph, pw, 3), dtype=np.uint8)
    ox, oy = (pw - nw) // 2, (ph - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    if label:
        cv2.rectangle(canvas, (0, 0), (pw, 22), (0, 0, 0), -1)
        cv2.putText(canvas, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 180), 1, cv2.LINE_AA)
    return canvas


def run_multi_roi_superres(
    video_v1: str = "",
    video_v2: str | None = None,
    out_dir: str = "out/superres_work",
    out_sheet: str = "out/00_SUPERRES_PIVOTS.png",
):
    if not video_v1:
        raise ValueError("video_v1 path must be provided")
    v2 = video_v2 or video_v1
    os.makedirs(out_dir, exist_ok=True)
    specs = [
        ("a_scaffolding_v1", "Scaffold V1", video_v1, 46.5, 51.0, (0.62, 0.12, 0.96, 0.48), 14, 3),
        ("a_scaffolding_v2", "Scaffold V2", v2, 0.0, 10.5, (0.58, 0.08, 0.98, 0.46), 16, 3),
        ("b_yellow_van", "Yellow Van V1", video_v1, 39.5, 45.5, (0.12, 0.22, 0.45, 0.56), 14, 4),
        ("c_gate_plaque", "Gate Plaque V1", video_v1, 15.5, 20.5, (0.66, 0.24, 0.88, 0.56), 14, 4),
        ("d_l90_plate", "L90 Plate V1", video_v1, 20.5, 28.5, (0.16, 0.44, 0.58, 0.80), 14, 4),
    ]

    panels = []
    results = {}
    for key, title, vp, ts, te, roi, tk, up in specs:
        img, meta = superres_roi(vp, ts, te, roi, top_k=tk, upscale=up)
        results[key] = meta
        if img is None:
            panels.append(_fit_panel(np.zeros((256, 384, 3), dtype=np.uint8), label=f"{title} [NONE]"))
            continue
        out_p = os.path.join(out_dir, f"sr_{key}.png")
        cv2.imwrite(out_p, img)
        lbl = f"{title} t={meta['best_t']}s k={meta['n_aligned']}/{meta['n_selected']} cc={meta['mean_cc']}"
        print(f"{key}: {lbl} -> {out_p} ({meta['out_size']})")
        panels.append(_fit_panel(img, 384, 256, lbl))

    # 6th panel: zoomed tight crop of L90 plate center from sr_d_l90_plate
    plate_path = os.path.join(out_dir, "sr_d_l90_plate.png")
    if os.path.exists(plate_path):
        pl = cv2.imread(plate_path)
        ph, pw = pl.shape[:2]
        zoom = pl[int(0.45 * ph):int(0.95 * ph), int(0.35 * pw):int(0.95 * pw)]
        panels.append(_fit_panel(zoom, 384, 256, "L90 Plate Zoom"))
    else:
        panels.append(_fit_panel(np.zeros((256, 384, 3), dtype=np.uint8), label="Zoom"))

    grid = np.vstack([
        np.hstack([panels[0], panels[1]]),
        np.hstack([panels[2], panels[3]]),
        np.hstack([panels[4], panels[5]]),
    ])
    cv2.imwrite(out_sheet, grid)
    print(f"Saved {out_sheet} ({grid.shape[1]}x{grid.shape[0]})")
    return results


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m sina_osint.engines.video_superres_pivot <video_v1> [video_v2] [out_dir] [out_sheet]")
    run_multi_roi_superres(
        video_v1=sys.argv[1],
        video_v2=sys.argv[2] if len(sys.argv) > 2 else None,
        out_dir=sys.argv[3] if len(sys.argv) > 3 else "out/superres_work",
        out_sheet=sys.argv[4] if len(sys.argv) > 4 else "out/00_SUPERRES_PIVOTS.png",
    )
