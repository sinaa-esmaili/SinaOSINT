"""Unified general-purpose scene router: selfie masking, blur/JPEG QA, OCR, & cue weighting.

100% global core module (zero region hardcoding). CPU-only, designed for
Windows 11 / 16 GB RAM without GPU dependencies.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sina_osint.core.camera_metrology import detect_horizon_from_verticals
from sina_osint.core.outdoor_classifier import classify_outdoor_exterior
from sina_osint.core.video_forensics_ocr import normalize_persian_arabic, to_ascii_digits

os.environ.setdefault("GEO_DEVICE", "cpu")

DEFAULT_SELFIE_MODEL = Path("data/models/selfie_segmentation.onnx")
DEFAULT_ARABIC_OCR_DIR = Path("data/models/paddleocr_arabic")
DEFAULT_CLIP_SCENE_DIR = Path("data/models/clip_scene")
DEFAULT_YUNET_MODEL = Path("data/models/face_detection_yunet_2023mar.onnx")
DEFAULT_HAAR_MODEL = Path("data/models/haarcascade_frontalface_default.xml")
_FACE_DETECTOR_CACHE: dict[str, Any] = {}

SCENE_CLASSES: tuple[str, ...] = (
    "street_level",
    "mountain_rural_horizon",
    "rooftop_panoramic",
    "selfie_with_background",
    "low_signal_unsolvable",
)

SCENE_PROMPTS: dict[str, list[str]] = {
    "street_level": [
        "a street level photo of an urban road with buildings, storefronts, and signs",
        "a city sidewalk, alley, vehicles, and shop facades",
        "a town square, avenue, or pedestrian street viewed from ground level",
        "an iconic city landmark, monument, historic bridge, or archway",
    ],
    "mountain_rural_horizon": [
        "a wide photo of mountains, hills, valley, or rural landscape with sky horizon",
        "a coastal cliff, fjord, lake, or mountain road in nature",
        "a distant natural terrain ridge and open sky",
    ],
    "rooftop_panoramic": [
        "an elevated rooftop panoramic view overlooking a city skyline and buildings",
        "an aerial cityscape view from a high balcony or tower",
        "a wide skyline panorama showing skyscrapers and urban rooftops",
    ],
    "selfie_with_background": [
        "a close-up selfie or portrait of a person with an outdoor background",
        "a foreground person partially blocking a street or landscape",
    ],
    "low_signal_unsolvable": [
        "a close-up photo of generic green leaves, tree bark, grass, or bush foliage",
        "a plain featureless brick wall, stone texture, or empty sky with no buildings",
        "a macro photo of flowers, rocks, ground texture, or an unidentifiable wall",
    ],
}

_SELFIE_SESSION_CACHE: dict[str, Any] = {}
_CLIP_SCENE_CACHE: dict[str, Any] = {}


def _clip_preprocess_bgr(bgr: np.ndarray, size: int = 224) -> np.ndarray:
    from PIL import Image

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb, mode="RGB")
    w, h = im.size
    if w < h:
        new_w = size
        new_h = max(size, int(round(h * size / float(w))))
    else:
        new_h = size
        new_w = max(size, int(round(w * size / float(h))))
    im = im.resize((new_w, new_h), Image.Resampling.BICUBIC)
    left = max(0, (new_w - size) // 2)
    top = max(0, (new_h - size) // 2)
    im = im.crop((left, top, left + size, top + size))
    arr = np.asarray(im, dtype=np.float32) / 255.0
    mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)


def _get_clip_scene_bundle(model_dir: str | Path = DEFAULT_CLIP_SCENE_DIR) -> dict[str, Any] | None:
    md = Path(model_dir)
    key = str(md.resolve())
    if key in _CLIP_SCENE_CACHE:
        return _CLIP_SCENE_CACHE[key]
    model_p = md / "model_int8.onnx"
    tok_p = md / "tokenizer.json"
    emb_p = md / "scene_text_embeds.npy"
    if not model_p.is_file() or not tok_p.is_file():
        return None
    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(model_p), sess_options=opts, providers=["CPUExecutionProvider"])
        text_embeds = np.load(emb_p, allow_pickle=False) if emb_p.is_file() else None
        if text_embeds is None:
            text_embeds = _compute_and_save_scene_text_embeds(sess, tok_p, emb_p)
        bundle = {"sess": sess, "text_embeds": text_embeds}
        _CLIP_SCENE_CACHE[key] = bundle
        return bundle
    except Exception:
        return None


def _compute_and_save_scene_text_embeds(sess: Any, tok_path: Path, out_path: Path) -> np.ndarray:
    """Compute and cache L2-normalized CLIP text embeddings averaged per scene class."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))
    tok.enable_truncation(max_length=77)
    dummy_img = np.zeros((1, 3, 224, 224), dtype=np.float32)

    class_vecs: list[np.ndarray] = []
    for cls in SCENE_CLASSES:
        prompts = SCENE_PROMPTS[cls]
        encs = tok.encode_batch(prompts)
        max_len = max(len(e.ids) for e in encs)
        pad_id = 0
        ids = np.full((len(encs), max_len), pad_id, dtype=np.int64)
        mask = np.zeros((len(encs), max_len), dtype=np.int64)
        for i, e in enumerate(encs):
            ids[i, : len(e.ids)] = e.ids
            mask[i, : len(e.attention_mask)] = e.attention_mask
        outs = sess.run(
            ["text_embeds"],
            {"input_ids": ids, "pixel_values": dummy_img, "attention_mask": mask},
        )[0]
        te = np.asarray(outs, dtype=np.float32)
        te = te / np.maximum(np.linalg.norm(te, axis=1, keepdims=True), 1e-8)
        avg = np.mean(te, axis=0)
        avg = avg / max(1e-8, float(np.linalg.norm(avg)))
        class_vecs.append(avg)

    mat = np.vstack(class_vecs).astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, mat)
    return mat


def classify_scene_zeroshot(
    bgr: np.ndarray,
    model_dir: str | Path = DEFAULT_CLIP_SCENE_DIR,
) -> dict[str, Any]:
    """Classify scene type zero-shot using CLIP ViT-B/32 ONNX (offline fallback if missing)."""
    if bgr is None or bgr.size == 0:
        return {"ok": False, "backend": "offline_fallback", "probs": {}, "top_class": None}
    bundle = _get_clip_scene_bundle(model_dir=model_dir)
    if bundle is None:
        return {"ok": False, "backend": "offline_fallback", "probs": {}, "top_class": None}
    try:
        sess = bundle["sess"]
        text_embeds = bundle["text_embeds"]
        pix = _clip_preprocess_bgr(bgr, size=224)
        dummy_ids = np.zeros((1, 2), dtype=np.int64)
        dummy_mask = np.ones((1, 2), dtype=np.int64)
        ie = np.asarray(
            sess.run(
                ["image_embeds"],
                {"input_ids": dummy_ids, "pixel_values": pix, "attention_mask": dummy_mask},
            )[0],
            dtype=np.float32,
        ).reshape(-1)
        ie = ie / max(1e-8, float(np.linalg.norm(ie)))
        sims = text_embeds @ ie
        logits = (sims - float(np.max(sims))) * 22.0
        exps = np.exp(np.clip(logits, -40.0, 0.0))
        probs_arr = exps / max(1e-12, float(np.sum(exps)))
        probs = {cls: round(float(probs_arr[i]), 4) for i, cls in enumerate(SCENE_CLASSES)}
        top_class = SCENE_CLASSES[int(np.argmax(probs_arr))]
        return {
            "ok": True,
            "backend": "clip_vitb32_onnx",
            "top_class": top_class,
            "top_prob": probs[top_class],
            "probs": probs,
        }
    except Exception as exc:
        return {"ok": False, "backend": f"error:{type(exc).__name__}", "probs": {}, "top_class": None}


def _load_bgr(image_or_path: str | Path | np.ndarray) -> np.ndarray | None:
    if isinstance(image_or_path, np.ndarray):
        return image_or_path if image_or_path.size > 0 else None
    p = Path(image_or_path)
    if not p.is_file():
        return None
    return cv2.imread(str(p), cv2.IMREAD_COLOR)


def assess_image_quality(bgr: np.ndarray) -> dict[str, Any]:
    """Score blur, sharpness, and 8x8 JPEG blockiness for adaptive cue weighting."""
    if bgr is None or bgr.size == 0:
        return {
            "width": 0,
            "height": 0,
            "laplacian_var": 0.0,
            "tenengrad_energy": 0.0,
            "jpeg_blockiness": 1.0,
            "blur_level": "heavy_blur",
            "adaptive_canny": (20, 60),
            "fine_texture_weight": 0.2,
            "is_low_res": True,
        }

    h, w = bgr.shape[:2]
    is_low_res = min(h, w) < 320 or (h * w) < (480 * 320)

    # Evaluate sharpness on a normalized scale (max dim 960) so resolution doesn't skew blur
    scale = min(1.0, 960.0 / float(max(h, w)))
    work = cv2.resize(bgr, (max(32, int(round(w * scale))), max(32, int(round(h * scale)))), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32)

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy))

    # 8x8 JPEG blockiness ratio (boundary abs diff vs interior abs diff)
    blockiness = 1.0
    if gray.shape[0] >= 24 and gray.shape[1] >= 24:
        dh = np.abs(np.diff(gray_f, axis=1))
        dv = np.abs(np.diff(gray_f, axis=0))
        bh_idx = np.arange(7, dh.shape[1], 8)
        bv_idx = np.arange(7, dv.shape[0], 8)
        ih_mask = np.ones(dh.shape[1], dtype=bool)
        iv_mask = np.ones(dv.shape[0], dtype=bool)
        ih_mask[bh_idx] = False
        iv_mask[bv_idx] = False
        b_mean = 0.5 * (float(np.mean(dh[:, bh_idx])) + float(np.mean(dv[bv_idx, :])))
        i_mean = 0.5 * (float(np.mean(dh[:, ih_mask])) + float(np.mean(dv[iv_mask, :])))
        blockiness = b_mean / max(1e-3, i_mean)

    if blockiness >= 1.25:
        # Measure blur on a lightly deblocked grayscale frame so 8x8 JPEG block edges
        # do not disguise heavy motion blur as "sharp".
        deblocked_gray = cv2.bilateralFilter(gray, d=5, sigmaColor=28, sigmaSpace=28)
        lap_var_eff = float(cv2.Laplacian(deblocked_gray, cv2.CV_64F).var())
    else:
        lap_var_eff = lap_var

    if lap_var_eff < 60.0 or tenengrad < 180.0:
        blur_level = "heavy_blur"
        adaptive_canny = (20, 60)
        fine_texture_weight = 0.25
    elif lap_var_eff < 180.0 or tenengrad < 650.0:
        blur_level = "moderate_blur"
        adaptive_canny = (35, 100)
        fine_texture_weight = 0.60
    else:
        blur_level = "sharp"
        adaptive_canny = (55, 155)
        fine_texture_weight = 1.0

    if blockiness >= 1.35:
        fine_texture_weight = round(max(0.15, fine_texture_weight * 0.75), 3)

    return {
        "width": int(w),
        "height": int(h),
        "laplacian_var": round(lap_var_eff, 2),
        "tenengrad_energy": round(tenengrad, 2),
        "jpeg_blockiness": round(blockiness, 3),
        "blur_level": blur_level,
        "adaptive_canny": adaptive_canny,
        "fine_texture_weight": float(fine_texture_weight),
        "is_low_res": bool(is_low_res),
    }


def restore_blurred_image(bgr: np.ndarray, quality: dict[str, Any]) -> np.ndarray:
    """Apply bilateral JPEG deblocking (when blocky) then bounded unsharp restoration."""
    if bgr is None or bgr.size == 0:
        return bgr
    work = bgr
    if float(quality.get("jpeg_blockiness", 1.0)) >= 1.25:
        work = cv2.bilateralFilter(work, d=5, sigmaColor=30, sigmaSpace=30)
    blur_level = quality.get("blur_level", "sharp")
    if blur_level == "sharp":
        return work
    sigma = 1.2 if blur_level == "moderate_blur" else 1.8
    amount = 0.85 if blur_level == "moderate_blur" else 1.25
    blurred = cv2.GaussianBlur(work, (0, 0), sigmaX=sigma)
    return cv2.addWeighted(work, 1.0 + amount, blurred, -amount, 0.0)


def _get_selfie_session(model_path: Path) -> Any:
    key = str(model_path.resolve())
    if key in _SELFIE_SESSION_CACHE:
        return _SELFIE_SESSION_CACHE[key]
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
    _SELFIE_SESSION_CACHE[key] = sess
    return sess


def _opencv_person_fallback(bgr: np.ndarray) -> np.ndarray:
    """Lightweight CPU fallback foreground-person mask (skin tone + central lower blob)."""
    h, w = bgr.shape[:2]
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    skin = cv2.inRange(ycrcb, np.array([40, 133, 77], dtype=np.uint8), np.array([255, 173, 127], dtype=np.uint8))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    # Require skin mass inside central/upper selfie region before expanding torso mask
    yy, xx = np.mgrid[0:h, 0:w]
    center_zone = (xx >= w * 0.15) & (xx <= w * 0.85) & (yy >= h * 0.10) & (yy <= h * 0.85)
    skin_frac = float(np.mean((skin > 0) & center_zone))
    if skin_frac < 0.04:
        return np.zeros((h, w), dtype=np.uint8)
    # Use GrabCut initialized from skin-centered bounding box on downscaled image
    ds = 256.0 / float(max(h, w))
    sw, sh = max(32, int(round(w * ds))), max(32, int(round(h * ds)))
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    ys, xs = np.where(cv2.resize(skin, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0)
    if len(xs) < 20:
        return np.zeros((h, w), dtype=np.uint8)
    x0 = max(0, int(np.percentile(xs, 10)) - sw // 8)
    x1 = min(sw - 1, int(np.percentile(xs, 90)) + sw // 8)
    y0 = max(0, int(np.percentile(ys, 5)) - sh // 12)
    y1 = sh - 1
    rect = (x0, y0, max(16, x1 - x0), max(16, y1 - y0))
    gc_mask = np.zeros((sh, sw), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, gc_mask, rect, bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
        fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except Exception:
        fg = cv2.resize(skin, (sw, sh), interpolation=cv2.INTER_NEAREST)
    return cv2.resize(fg, (w, h), interpolation=cv2.INTER_NEAREST)


def detect_synthetic_or_foreground_occlusion(
    bgr: np.ndarray,
    std_thresh: float = 2.2,
    min_area_frac: float = 0.06,
    max_luma_for_block: float = 95.0,
) -> np.ndarray:
    """Detect large flat/low-entropy synthetic dark occlusion blocks (non-person foreground masks)."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv2.blur(gray, (15, 15))
    sq_mean = cv2.blur(gray * gray, (15, 15))
    local_std = np.sqrt(np.maximum(0.0, sq_mean - mean * mean))
    # Dark flat blocks (ignore bright flat blue sky, white walls, and textured natural shadows)
    flat_dark = ((local_std < float(std_thresh)) & (mean <= float(max_luma_for_block))).astype(np.uint8) * 255
    flat_dark = cv2.morphologyEx(flat_dark, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    flat_dark = cv2.morphologyEx(flat_dark, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))

    out = np.zeros((h, w), dtype=np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(flat_dark, connectivity=8)
    min_px = int(float(h * w) * float(min_area_frac))
    for lbl in range(1, n_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area >= min_px and area <= int(0.80 * h * w):
            comp_mask = labels == lbl
            # Reject natural shadow/water/terrain gradients that have higher global variance
            if float(np.std(gray[comp_mask])) <= 3.5:
                out[comp_mask] = 255
    return out


def _detect_confirmed_face(
    bgr: np.ndarray,
    yunet_path: Path = DEFAULT_YUNET_MODEL,
    haar_path: Path = DEFAULT_HAAR_MODEL,
    min_area_frac: float = 0.008,
) -> tuple[bool, list[tuple[int, int, int, int]]]:
    """Detect foreground human faces via YuNet ONNX (primary) or Haar cascade (fallback)."""
    if bgr is None or bgr.size == 0:
        return False, []
    h, w = bgr.shape[:2]
    min_area = float(h * w) * float(min_area_frac)
    boxes: list[tuple[int, int, int, int]] = []

    if yunet_path.is_file() and hasattr(cv2, "FaceDetectorYN"):
        try:
            scale = min(1.0, 640.0 / float(max(h, w)))
            sw = max(64, int(round(w * scale)))
            sh = max(64, int(round(h * scale)))
            small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
            det = cv2.FaceDetectorYN.create(str(yunet_path), "", (sw, sh), 0.65, 0.3, 100)
            _, faces = det.detect(small)
            if faces is not None:
                inv = 1.0 / max(1e-6, scale)
                for f in faces:
                    fx, fy, fw, fh = float(f[0]) * inv, float(f[1]) * inv, float(f[2]) * inv, float(f[3]) * inv
                    if fw * fh >= min_area:
                        boxes.append((max(0, int(fx)), max(0, int(fy)), int(fw), int(fh)))
            return bool(boxes), boxes
        except Exception:
            boxes = []

    if haar_path.is_file():
        try:
            key = str(haar_path.resolve())
            clf = _FACE_DETECTOR_CACHE.get(key)
            if clf is None:
                clf = cv2.CascadeClassifier(str(haar_path))
                _FACE_DETECTOR_CACHE[key] = clf
            if clf is not None and not clf.empty():
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                faces = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(36, 36))
                for fx, fy, fw, fh in faces:
                    if float(fw * fh) >= min_area:
                        boxes.append((int(fx), int(fy), int(fw), int(fh)))
                return bool(boxes), boxes
        except Exception:
            pass

    return False, []


def _face_overlaps_mask(
    face_boxes: list[tuple[int, int, int, int]],
    mask: np.ndarray,
    min_overlap_frac: float = 0.25,
) -> bool:
    if not face_boxes or mask is None or mask.size == 0:
        return False
    h, w = mask.shape[:2]
    for fx, fy, fw, fh in face_boxes:
        x0, y0 = max(0, fx), max(0, fy)
        x1, y1 = min(w, fx + max(1, fw)), min(h, fy + max(1, fh))
        if x1 <= x0 or y1 <= y0:
            continue
        roi = mask[y0:y1, x0:x1]
        if float(np.mean(roi > 0)) >= min_overlap_frac:
            return True
    return False


def detect_and_mask_foreground_person(
    bgr: np.ndarray,
    model_path: str | Path = DEFAULT_SELFIE_MODEL,
    prob_thresh: float = 0.5,
) -> dict[str, Any]:
    """Detect foreground person/selfie (face-confirmed) or synthetic block occlusion."""
    h, w = bgr.shape[:2]
    mp = Path(model_path)
    backend = "opencv_fallback"
    person_mask: np.ndarray | None = None

    if mp.is_file():
        try:
            sess = _get_selfie_session(mp)
            inp = sess.get_inputs()[0]
            shape = inp.shape
            if len(shape) == 4 and (shape[1] == 3 or shape[-1] != 3):
                mh = int(shape[2]) if isinstance(shape[2], int) else 256
                mw = int(shape[3]) if isinstance(shape[3], int) else 256
                nchw = True
            else:
                mh = int(shape[1]) if isinstance(shape[1], int) else 256
                mw = int(shape[2]) if isinstance(shape[2], int) else 256
                nchw = False
            rgb = cv2.cvtColor(cv2.resize(bgr, (mw, mh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            x = np.transpose(rgb, (2, 0, 1))[None, ...] if nchw else rgb[None, ...]
            alpha = np.asarray(sess.run(None, {inp.name: x})[0], dtype=np.float32).squeeze()
            if alpha.ndim == 3:
                alpha = alpha[0] if alpha.shape[0] == 1 else alpha[:, :, 0]
            alpha_full = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
            person_mask = (alpha_full >= float(prob_thresh)).astype(np.uint8) * 255
            backend = "onnx_mediapipe"
        except Exception:
            person_mask = None

    if person_mask is None:
        has_face, face_boxes = _detect_confirmed_face(bgr)
        if not has_face:
            person_mask = np.zeros((h, w), dtype=np.uint8)
            backend = "opencv_fallback_no_face"
        else:
            cand_mask = _opencv_person_fallback(bgr)
            if _face_overlaps_mask(face_boxes, cand_mask, min_overlap_frac=0.20):
                person_mask = cand_mask
                backend = "opencv_fallback_face_confirmed"
            else:
                person_mask = np.zeros((h, w), dtype=np.uint8)
                backend = "opencv_fallback_no_face_overlap"

    # Light morphological smoothing
    if np.any(person_mask > 0):
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        person_mask = cv2.morphologyEx(person_mask, cv2.MORPH_CLOSE, k)
        person_mask = cv2.morphologyEx(person_mask, cv2.MORPH_OPEN, k)

    # Require face confirmation (in addition to skin-tone mass) so beige brick facades,
    # sandstone buildings, and sunlit bridges are never masked out as selfies (RT-12).
    if backend == "onnx_mediapipe" and person_mask is not None and np.any(person_mask > 0):
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        skin = cv2.inRange(
            ycrcb,
            np.array([40, 133, 77], dtype=np.uint8),
            np.array([255, 173, 127], dtype=np.uint8),
        )
        pm_bool = person_mask > 0
        skin_in_mask = float(np.mean(skin[pm_bool] > 0))
        has_face, face_boxes = _detect_confirmed_face(bgr)
        if skin_in_mask < 0.045:
            person_mask = np.zeros((h, w), dtype=np.uint8)
            backend = "onnx_mediapipe_suppressed_no_skin"
        elif not has_face or not _face_overlaps_mask(face_boxes, person_mask, min_overlap_frac=0.20):
            person_mask = np.zeros((h, w), dtype=np.uint8)
            backend = "onnx_mediapipe_suppressed_no_face"

    # Also detect flat/low-entropy synthetic foreground occlusion blocks
    synth_occ = detect_synthetic_or_foreground_occlusion(bgr)
    if np.any(synth_occ > 0):
        person_mask = cv2.bitwise_or(person_mask, synth_occ)
        backend = f"{backend}+synthetic_occ"

    background_mask = cv2.bitwise_not(person_mask)
    occlusion_fraction = float(np.mean(person_mask > 0))
    is_selfie = 0.18 <= occlusion_fraction <= 0.85

    return {
        "person_mask": person_mask,
        "background_mask": background_mask,
        "occlusion_fraction": round(occlusion_fraction, 4),
        "is_selfie_occluded": bool(is_selfie),
        "backend": backend,
    }


def apply_background_mask(bgr: np.ndarray, background_mask: np.ndarray, fill_value: int = 127) -> np.ndarray:
    """Replace occluded foreground pixels with neutral gray so extractors see background only."""
    out = bgr.copy()
    if background_mask is not None and background_mask.shape[:2] == bgr.shape[:2]:
        out[background_mask == 0] = fill_value
    return out


def _fix_rtl_if_reversed(text: str, engine_name: str) -> str:
    """Fix visual LTR-ordered pure Arabic/Persian tokens emitted by PaddleOCR Arabic ONNX."""
    if not engine_name.startswith("paddleocr_arabic"):
        return text
    has_rtl = any("\u0600" <= ch <= "\u06ff" for ch in text)
    has_lat = any("a" <= ch.lower() <= "z" for ch in text)
    has_dig = any(ch.isdigit() for ch in text)
    if has_rtl and not has_lat and not has_dig:
        # Reverse word-by-word and overall so 'ریبکریما' -> 'امیرکبیر'
        return text[::-1]
    return text


def _is_meaningful_ocr_token(norm_text: str) -> bool:
    """Reject texture/foliage OCR hallucinations such as 'XXX', '|||', 'X区区', or single chars."""
    cleaned = "".join(ch for ch in norm_text if ch.isalnum())
    if len(cleaned) < 2:
        return False
    # Reject strings dominated by a single repeated character (e.g. 'XXX', 'III', '0000')
    if len(set(cleaned.lower())) == 1:
        return False
    # Reject pure punctuation/symbols or short repeated bigrams
    if len(cleaned) <= 3 and cleaned.upper() in {"XXX", "III", "VVV", "WWW", "NNN", "OOO", "LLL"}:
        return False
    # Reject short mixed Latin + CJK/Arabic hallucinations (e.g. 'X区区', 'K岛山')
    has_lat = any("a" <= ch.lower() <= "z" for ch in cleaned)
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in cleaned)
    has_rtl = any("\u0600" <= ch <= "\u06ff" for ch in cleaned)
    if len(cleaned) <= 4 and has_lat and (has_cjk or has_rtl):
        return False
    # Reject short CJK tokens with repeated characters (e.g. '区区', 'X区区') while preserving 2-char names like '神田'
    if len(cleaned) <= 3 and has_cjk and len(set(cleaned)) < len(cleaned):
        return False
    return True


def _apply_clahe_enhance(bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_enh, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def extract_multiscript_signage(
    bgr: np.ndarray,
    background_mask: np.ndarray | None = None,
    arabic_model_dir: str | Path = DEFAULT_ARABIC_OCR_DIR,
    min_score: float = 0.50,
) -> dict[str, Any]:
    """Run CPU-light multi-script OCR (Latin + Arabic/Persian ONNX rec model) with noise filtering."""
    masked = apply_background_mask(bgr, background_mask) if background_mask is not None else bgr
    texts: list[dict[str, Any]] = []
    seen: set[str] = set()
    engines_used: list[str] = []

    def _collect(res: Any, engine_name: str) -> None:
        if not res:
            return
        for item in res:
            if len(item) < 3:
                continue
            box, raw_txt, sc = item[0], str(item[1]).strip(), float(item[2])
            if not raw_txt or sc < min_score:
                continue
            raw_txt = _fix_rtl_if_reversed(raw_txt, engine_name)
            norm = to_ascii_digits(normalize_persian_arabic(raw_txt))
            if not _is_meaningful_ocr_token(norm):
                continue
            if norm.lower() in seen:
                continue
            seen.add(norm.lower())
            texts.append(
                {
                    "text": raw_txt,
                    "normalized": norm,
                    "score": round(sc, 4),
                    "engine": engine_name,
                    "box": box,
                }
            )

    try:
        from rapidocr_onnxruntime import RapidOCR

        eng_def = RapidOCR()
        res_def, _ = eng_def(masked)
        engines_used.append("rapidocr_default")
        _collect(res_def, "rapidocr_default")

        ar_dir = Path(arabic_model_dir)
        ar_rec = ar_dir / "rec.onnx"
        ar_dict = ar_dir / "dict.txt"
        eng_ar = None
        if ar_rec.is_file() and ar_dict.is_file():
            eng_ar = RapidOCR(rec_model_path=str(ar_rec), rec_keys_path=str(ar_dict))
            res_ar, _ = eng_ar(masked)
            engines_used.append("paddleocr_arabic_onnx")
            _collect(res_ar, "paddleocr_arabic_onnx")

        # CLAHE second pass when full-frame yields zero meaningful hits (stricter threshold to cut noise)
        if not texts and masked.size > 0:
            clahe_min = max(0.68, min_score)
            enh = _apply_clahe_enhance(masked)
            res_def2, _ = eng_def(enh)
            for item in (res_def2 or []):
                if len(item) >= 3 and float(item[2]) >= clahe_min:
                    _collect([item], "rapidocr_default_clahe")
            if eng_ar is not None:
                res_ar2, _ = eng_ar(enh)
                for item in (res_ar2 or []):
                    if len(item) >= 3 and float(item[2]) >= clahe_min:
                        _collect([item], "paddleocr_arabic_clahe")
    except Exception as exc:
        return {"ok": False, "error": str(exc), "engines": engines_used, "items": texts}

    return {"ok": True, "engines": engines_used, "items": texts}


def _classify_single_image(
    img_input: str | Path | np.ndarray,
    run_ocr: bool = False,
    selfie_model_path: str | Path = DEFAULT_SELFIE_MODEL,
    arabic_model_dir: str | Path = DEFAULT_ARABIC_OCR_DIR,
) -> dict[str, Any]:
    bgr = _load_bgr(img_input)
    name = str(img_input) if isinstance(img_input, (str, Path)) else "<ndarray>"
    if bgr is None:
        return {
            "source": name,
            "ok": False,
            "scene_type": "low_signal_unsolvable",
            "recommended_extractors": [],
            "cue_weights": {"skyline": 0.0, "building_facade": 0.0, "fine_texture": 0.0, "ocr": 0.0},
            "quality": assess_image_quality(np.empty((0, 0, 3), dtype=np.uint8)),
            "selfie": {"occlusion_fraction": 0.0, "is_selfie_occluded": False, "backend": "none"},
            "signage": None,
        }

    quality = assess_image_quality(bgr)
    selfie = detect_and_mask_foreground_person(bgr, model_path=selfie_model_path)
    bg_mask = selfie["background_mask"]
    work_bgr = restore_blurred_image(bgr, quality)
    masked_bgr = apply_background_mask(work_bgr, bg_mask)

    outdoor = classify_outdoor_exterior(masked_bgr)
    hor = detect_horizon_from_verticals(masked_bgr)

    # Unoccluded upper-third sky / horizon ratio
    h, w = bgr.shape[:2]
    upper_bg = bg_mask[: max(1, h // 3), :] > 0
    if np.any(upper_bg):
        hsv_u = cv2.cvtColor(work_bgr[: max(1, h // 3), :], cv2.COLOR_BGR2HSV)
        sky_u = (hsv_u[:, :, 2] >= 135) & (hsv_u[:, :, 1] <= 95)
        sky_frac = float(np.mean(sky_u[upper_bg]))
    else:
        sky_frac = 0.0

    # Texture/edge density strictly on unoccluded background
    gray_bg = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    c_lo, c_hi = quality["adaptive_canny"]
    edges = cv2.Canny(gray_bg, c_lo, c_hi)
    bg_bool = bg_mask > 0
    bg_edge_density = float(np.mean(edges[bg_bool] > 0)) if np.any(bg_bool) else 0.0

    unsolvable_cv = (
        (not outdoor.get("is_outdoor_exterior", False) and sky_frac < 0.08 and bg_edge_density < 0.015)
        or (selfie["occlusion_fraction"] >= 0.85)
        or (quality["laplacian_var"] < 8.0 and bg_edge_density < 0.008)
    )

    clip_scene = classify_scene_zeroshot(masked_bgr, model_dir=DEFAULT_CLIP_SCENE_DIR)
    clip_probs = clip_scene.get("probs") or {}
    clip_ok = bool(clip_scene.get("ok", False))
    clip_decoy_p = float(clip_probs.get("low_signal_unsolvable", 0.0))
    clip_street_p = float(clip_probs.get("street_level", 0.0))
    clip_mtn_p = float(clip_probs.get("mountain_rural_horizon", 0.0))
    clip_roof_p = float(clip_probs.get("rooftop_panoramic", 0.0))
    clip_selfie_p = float(clip_probs.get("selfie_with_background", 0.0))

    unsolvable = unsolvable_cv or (
        clip_ok
        and not selfie["is_selfie_occluded"]
        and (
            (clip_decoy_p >= 0.50 and clip_street_p < 0.25 and clip_roof_p < 0.25)
            or (
                clip_scene.get("top_class") == "low_signal_unsolvable"
                and clip_decoy_p >= 0.25
                and sky_frac < 0.15
                and not hor.get("ok", False)
            )
        )
    )

    n_ix = int(hor.get("n_intersections", 0))
    elif_mountain = sky_frac >= 0.25 and (not hor.get("ok", False) or n_ix < 120)
    if unsolvable:
        scene_type = "low_signal_unsolvable"
        extractors: list[str] = []
        cue_weights = {"skyline": 0.0, "building_facade": 0.0, "fine_texture": 0.0, "ocr": 0.0}
    elif selfie["is_selfie_occluded"] or (clip_ok and clip_selfie_p >= 0.55 and selfie["occlusion_fraction"] >= 0.12):
        scene_type = "selfie_with_background"
        extractors = ["background_mask", "skyline_dem", "landmark_bearing", "multiscript_ocr"]
        bg_factor = max(0.25, 1.0 - selfie["occlusion_fraction"])
        cue_weights = {
            "skyline": round(min(1.0, bg_factor + 0.25), 3),
            "building_facade": round(bg_factor, 3),
            "fine_texture": round(quality["fine_texture_weight"] * bg_factor, 3),
            "ocr": round(0.7 * bg_factor, 3),
        }
    elif clip_ok:
        # Fuse CLIP zero-shot probabilities with gentle CV geometry priors
        s_street = clip_street_p + (0.08 if sky_frac < 0.28 else 0.0)
        s_mtn = clip_mtn_p + (0.10 if elif_mountain else 0.0)
        s_roof = clip_roof_p + (0.08 if (sky_frac >= 0.26 and hor.get("ok", False) and n_ix >= 120) else 0.0)
        best_geo = max(
            [("street_level", s_street), ("mountain_rural_horizon", s_mtn), ("rooftop_panoramic", s_roof)],
            key=lambda kv: kv[1],
        )[0]
        scene_type = best_geo
        if scene_type == "mountain_rural_horizon":
            extractors = ["skyline_dem", "horizon_ridge_profile", "sun_shadow"]
            cue_weights = {
                "skyline": 1.0,
                "building_facade": 0.15,
                "fine_texture": quality["fine_texture_weight"],
                "ocr": 0.15,
            }
        elif scene_type == "rooftop_panoramic":
            extractors = ["landmark_ring", "skyline_dem", "multitemporal_cone", "shadow_tallness"]
            cue_weights = {
                "skyline": 1.0,
                "building_facade": 0.85,
                "fine_texture": quality["fine_texture_weight"],
                "ocr": 0.25,
            }
        else:
            extractors = ["multiscript_ocr", "street_morphometry", "osm_topology", "facade_match"]
            cue_weights = {
                "skyline": 0.35,
                "building_facade": 1.0,
                "fine_texture": quality["fine_texture_weight"],
                "ocr": 1.0 if quality["blur_level"] != "heavy_blur" else 0.45,
            }
    elif elif_mountain:
        scene_type = "mountain_rural_horizon"
        extractors = ["skyline_dem", "horizon_ridge_profile", "sun_shadow"]
        cue_weights = {
            "skyline": 1.0,
            "building_facade": 0.15,
            "fine_texture": quality["fine_texture_weight"],
            "ocr": 0.15,
        }
    elif sky_frac >= 0.26 and hor.get("ok", False) and n_ix >= 120 and hor.get("horizon_y_px", h * 0.5) >= h * 0.34:
        scene_type = "rooftop_panoramic"
        extractors = ["landmark_ring", "skyline_dem", "multitemporal_cone", "shadow_tallness"]
        cue_weights = {
            "skyline": 1.0,
            "building_facade": 0.85,
            "fine_texture": quality["fine_texture_weight"],
            "ocr": 0.25,
        }
    else:
        scene_type = "street_level"
        extractors = ["multiscript_ocr", "street_morphometry", "osm_topology", "facade_match"]
        cue_weights = {
            "skyline": 0.35,
            "building_facade": 1.0,
            "fine_texture": quality["fine_texture_weight"],
            "ocr": 1.0 if quality["blur_level"] != "heavy_blur" else 0.45,
        }

    signage = None
    if run_ocr and not unsolvable:
        signage = extract_multiscript_signage(work_bgr, background_mask=bg_mask, arabic_model_dir=arabic_model_dir)

    return {
        "source": name,
        "ok": True,
        "scene_type": scene_type,
        "clip_scene": clip_scene,
        "is_outdoor_exterior": bool(outdoor.get("is_outdoor_exterior", False)),
        "sky_frac_bg": round(sky_frac, 4),
        "bg_edge_density": round(bg_edge_density, 4),
        "horizon": hor,
        "quality": quality,
        "selfie": {
            "occlusion_fraction": selfie["occlusion_fraction"],
            "is_selfie_occluded": selfie["is_selfie_occluded"],
            "backend": selfie["backend"],
        },
        "background_mask": bg_mask,
        "recommended_extractors": extractors,
        "cue_weights": cue_weights,
        "signage": signage,
    }


def route_scene(
    images: str | Path | np.ndarray | list[str | Path | np.ndarray],
    run_ocr: bool = False,
    selfie_model_path: str | Path = DEFAULT_SELFIE_MODEL,
    arabic_model_dir: str | Path = DEFAULT_ARABIC_OCR_DIR,
) -> dict[str, Any]:
    """Inspect single image, directory, or list of images and route to optimal extractors."""
    items_in: list[str | Path | np.ndarray] = []
    if isinstance(images, (str, Path)):
        p = Path(images)
        if p.is_dir():
            exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
            items_in = sorted([f for f in p.iterdir() if f.is_file() and f.suffix.lower() in exts])
        else:
            items_in = [p]
    elif isinstance(images, np.ndarray):
        items_in = [images]
    else:
        items_in = list(images)

    results = [
        _classify_single_image(
            im,
            run_ocr=run_ocr,
            selfie_model_path=selfie_model_path,
            arabic_model_dir=arabic_model_dir,
        )
        for im in items_in
    ]

    if not results:
        return {
            "n_images": 0,
            "primary_scene_type": "low_signal_unsolvable",
            "recommended_extractors": [],
            "results": [],
        }

    # Majority/weighted vote across solvable images (RT-24), falling back to unsolvable
    solvable_types = [r["scene_type"] for r in results if r["scene_type"] != "low_signal_unsolvable"]
    if solvable_types:
        counts: dict[str, float] = {}
        for r in results:
            st = r["scene_type"]
            if st == "low_signal_unsolvable":
                continue
            w = 1.0 - 0.3 * float((r.get("selfie") or {}).get("occlusion_fraction", 0.0))
            counts[st] = counts.get(st, 0.0) + max(0.3, w)
        primary = max(counts.items(), key=lambda kv: kv[1])[0]
    else:
        primary = "low_signal_unsolvable"

    all_ext: list[str] = []
    for r in results:
        for e in r["recommended_extractors"]:
            if e not in all_ext:
                all_ext.append(e)

    return {
        "n_images": len(results),
        "primary_scene_type": primary,
        "recommended_extractors": all_ext,
        "any_selfie_occluded": any(r["selfie"]["is_selfie_occluded"] for r in results),
        "any_heavy_blur": any(r["quality"]["blur_level"] == "heavy_blur" for r in results),
        "results": results,
    }
