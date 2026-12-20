"""Unit tests for sina_osint.core.video_forensics_ocr."""

import cv2
import numpy as np

from sina_osint.core.video_forensics_ocr import (
    align_gradient_ecc,
    detect_circular_hud_mask,
    detect_dark_window_mask,
    normalize_persian_arabic,
    to_ascii_digits,
)


def test_persian_arabic_unicode_normalization() -> None:
    raw = "خيابان كاشاني\u200c — پلاك ۱۲۳"
    norm = normalize_persian_arabic(raw)
    assert "ي" not in norm and "ك" not in norm
    assert "خیابان کاشانی" in norm
    assert to_ascii_digits(norm).endswith("123")


def test_circular_hud_mask_and_erosion() -> None:
    img = np.zeros((240, 240, 3), dtype=np.uint8)
    cv2.circle(img, (120, 120), 115, (140, 140, 140), -1)

    mask, meta = detect_circular_hud_mask(img, erode_px=8)
    assert meta["is_circular"] is True
    assert meta["erode_px"] == 8
    # Corner must be masked out (0)
    assert mask[5, 5] == 0
    # Center must be active (255)
    assert mask[120, 120] == 255
    # Near-edge (within 4px of circle boundary) must be eroded out
    assert mask[120, 8] == 0


def test_circular_hud_mask_with_bright_corner_watermark() -> None:
    img = np.zeros((240, 240, 3), dtype=np.uint8)
    cv2.circle(img, (120, 120), 115, (140, 140, 140), -1)
    # Add bright white Telegram corner watermark in bottom-right
    cv2.putText(img, "TELEGRAM", (165, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    mask, meta = detect_circular_hud_mask(img, erode_px=8)
    assert meta["is_circular"] is True
    assert mask[5, 5] == 0
    assert mask[232, 232] == 0


def test_dark_window_mask() -> None:
    img = np.full((160, 160, 3), 5, dtype=np.uint8)
    img[30:130, 30:130] = (150, 160, 170)
    mask = detect_dark_window_mask(img)
    assert mask[10, 10] == 0
    assert mask[80, 80] == 255


def test_gradient_ecc_alignment_with_glare() -> None:
    ref = np.full((120, 160, 3), 30, dtype=np.uint8)
    cv2.rectangle(ref, (30, 30), (130, 90), (200, 200, 200), 2)
    cv2.putText(ref, "110", (50, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (220, 220, 220), 2)

    # Shift by (dx=3, dy=-2) and add synthetic headlight glare blob
    mat = np.float32([[1, 0, 3], [0, 1, -2]])
    mov = cv2.warpAffine(ref, mat, (160, 120), borderMode=cv2.BORDER_REPLICATE)
    cv2.circle(mov, (15, 15), 10, (255, 255, 255), -1)

    aligned, cc, mode = align_gradient_ecc(ref, mov, min_cc=0.35)
    assert aligned is not None
    assert cc >= 0.35
    assert "gradient_" in mode


def test_track_and_drizzle_roi_moving_dark_target(tmp_path) -> None:
    from sina_osint.core.video_forensics_ocr import track_and_drizzle_roi

    vid_path = tmp_path / "moving_dark.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(vid_path), fourcc, 10.0, (240, 240))
    for i in range(15):
        fr = np.full((240, 240, 3), 22, dtype=np.uint8)
        cv2.circle(fr, (120, 120), 112, (38, 40, 44), -1)
        ox = 80 + i * 2
        oy = 95 + (i % 3)
        cv2.rectangle(fr, (ox, oy), (ox + 56, oy + 28), (165, 165, 175), -1)
        cv2.putText(fr, "44", (ox + 12, oy + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (25, 25, 25), 2)
        vw.write(fr)
    vw.release()

    out, meta = track_and_drizzle_roi(
        vid_path, t_start=0.0, t_end=1.4, init_roi_frac=(0.30, 0.35, 0.62, 0.56), top_k=10, upscale=4
    )
    assert out is not None
    assert meta["n_tracked"] >= 10
    assert meta["n_aligned"] >= 5
    assert "adaptive_gamma" in meta["low_light_method"] or "clahe" in meta["low_light_method"]
