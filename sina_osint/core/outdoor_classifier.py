"""CPU-only outdoor-exterior vs indoor-room & stock-graphic classifier.

100% global core module (zero region hardcoding). Rejects indoor living rooms,
kitchens, bathrooms, and white-background stock/toy-house graphics before
real-estate or street-view images enter contact sheets or QA gates.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _load_bgr(image_or_path: str | Path | np.ndarray) -> np.ndarray | None:
    if isinstance(image_or_path, np.ndarray):
        return image_or_path
    p = Path(image_or_path)
    if not p.is_file():
        return None
    return cv2.imread(str(p), cv2.IMREAD_COLOR)


def classify_outdoor_exterior(image_or_path: str | Path | np.ndarray) -> dict[str, Any]:
    """Classify whether an image is a genuine outdoor building/street exterior.

    Returns:
        dict with keys: is_outdoor_exterior, is_stock_or_graphic, is_indoor_room,
        score, reasons, metrics.
    """
    bgr = _load_bgr(image_or_path)
    if bgr is None or bgr.size == 0:
        return {
            "is_outdoor_exterior": False,
            "is_stock_or_graphic": True,
            "is_indoor_room": False,
            "score": 0.0,
            "reasons": ["unreadable_or_empty_image"],
            "metrics": {},
        }

    rs = cv2.resize(bgr, (256, 192), interpolation=cv2.INTER_AREA)
    h, w = rs.shape[:2]
    hsv = cv2.cvtColor(rs, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(rs, cv2.COLOR_BGR2GRAY)
    b_ch, g_ch, r_ch = [rs[:, :, i].astype(np.float32) for i in range(3)]
    v_ch = hsv[:, :, 2].astype(np.float32)
    s_ch = hsv[:, :, 1].astype(np.float32)

    # 1. Stock-icon / toy-house / studio cutout detector
    bw = max(8, int(round(w * 0.10)))
    bh = max(8, int(round(h * 0.10)))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bh, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True

    near_white = (v_ch >= 200) & (s_ch <= 35)
    border_white_frac = float(np.mean(near_white[border_mask]))
    global_white_frac = float(np.mean(near_white))

    q_h = (hsv[:, :, 0] // 16).astype(np.int32)
    q_s = (hsv[:, :, 1] // 64).astype(np.int32)
    q_v = (hsv[:, :, 2] // 64).astype(np.int32)
    bins = q_h * 16 + q_s * 4 + q_v
    counts = np.bincount(bins.ravel())
    top4_frac = float(np.sort(counts)[-4:].sum() / bins.size)

    edges = cv2.Canny(gray, 60, 150)
    edge_density = float(np.mean(edges > 0))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    is_stock = (
        border_white_frac >= 0.25
        or (global_white_frac >= 0.30 and edge_density < 0.050)
        or (top4_frac >= 0.72 and edge_density < 0.035)
        or lap_var < 20.0
    )

    # Pillarboxed / letterboxed mobile screenshot OR top/bottom white UI status/nav bar check
    lr_black_frac = float(np.mean((v_ch[:, :20] < 20.0) & (v_ch[:, -20:] < 20.0)))
    tb_black_frac = float(np.mean((v_ch[:24, :] < 20.0) & (v_ch[-24:, :] < 20.0)))
    top_bar_slice = slice(0, max(6, int(round(h * 0.06))))
    bot_bar_slice = slice(min(h - 6, int(round(h * 0.92))), h)
    top_bar_white = float(np.mean((v_ch[top_bar_slice, :] >= 210.0) & (s_ch[top_bar_slice, :] <= 38.0)))
    bot_bar_white = float(np.mean((v_ch[bot_bar_slice, :] >= 210.0) & (s_ch[bot_bar_slice, :] <= 38.0)))
    top_bar_dark = float(np.mean(v_ch[top_bar_slice, :] <= 28.0))
    bot_bar_dark = float(np.mean(v_ch[bot_bar_slice, :] <= 28.0))
    is_screenshot = (
        (lr_black_frac >= 0.15 and float(np.mean(v_ch[:, 40:-40])) >= 65.0)
        or (tb_black_frac >= 0.40)
        or (top_bar_white >= 0.58 and bot_bar_white >= 0.58)
        or (top_bar_white >= 0.68 and float(np.mean(edges[top_bar_slice, :] > 0)) <= 0.14)
        or (bot_bar_white >= 0.68 and float(np.mean(edges[bot_bar_slice, :] > 0)) <= 0.14)
        or (top_bar_dark >= 0.72 and bot_bar_dark >= 0.72 and float(np.mean(v_ch[20:-20, :])) >= 70.0)
    )

    # 2. Indoor living room / kitchen / pool / bathroom detector
    top_slice = slice(0, int(h * 0.24))
    bot_slice = slice(int(h * 0.65), h)
    bot_pool_slice = slice(int(h * 0.50), h)

    # True vivid blue sky in top 24% (excludes cool-white ceilings & TV screens)
    top_sky_mask = (b_ch[top_slice] > r_ch[top_slice] + 25.0) & (s_ch[top_slice] >= 55.0) & (v_ch[top_slice] >= 120.0)
    blue_sky_frac = float(np.mean(top_sky_mask))
    # Top-left and top-right corner sky presence (framed indoor starry ceilings lack open corner sky)
    top_l_sky = float(
        np.mean((b_ch[top_slice, :32] > r_ch[top_slice, :32] + 20.0) & (s_ch[top_slice, :32] >= 45.0))
    )
    top_r_sky = float(
        np.mean((b_ch[top_slice, -32:] > r_ch[top_slice, -32:] + 20.0) & (s_ch[top_slice, -32:] >= 45.0))
    )
    top_corner_sky_max = max(top_l_sky, top_r_sky)

    # Strict green outdoor foliage (ExG = 2G - R - B, G > R+6 and G > B+4 to exclude turquoise pool water)
    exg = 2.0 * g_ch - r_ch - b_ch
    veg_frac = float(np.mean((exg > 22.0) & (g_ch > r_ch + 6.0) & (g_ch > b_ch + 4.0) & (g_ch > 45.0)))

    # Rectilinear architectural line support (distinguishes buildings/streets from pools & macro flora)
    hough_lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=24, minLineLength=22, maxLineGap=5)
    n_rect_lines = 0
    if hough_lines is not None:
        for x1, y1, x2, y2 in hough_lines.reshape(-1, 4):
            ang = abs(math.degrees(math.atan2(float(y2 - y1), float(x2 - x1))))
            if ang <= 12.0 or abs(ang - 90.0) <= 12.0 or abs(ang - 180.0) <= 12.0:
                n_rect_lines += 1

    # Indoor swimming pool water (cyan/blue in lower half without open corner sky or rectilinear facade mullions)
    pool_bot_frac = float(
        np.mean(
            (b_ch[bot_pool_slice] > r_ch[bot_pool_slice] + 15.0)
            & (g_ch[bot_pool_slice] > r_ch[bot_pool_slice] + 10.0)
            & (s_ch[bot_pool_slice] >= 40.0)
            & (v_ch[bot_pool_slice] >= 80.0)
        )
    )
    is_indoor_pool = (pool_bot_frac >= 0.10) and (veg_frac < 0.08) and (top_corner_sky_max < 0.15 or n_rect_lines < 25)

    # Macro flower / botanical close-up without sky or rectilinear architectural structure
    is_macro_nature = (blue_sky_frac < 0.02) and (veg_frac >= 0.08) and (n_rect_lines < 30)

    warm_cast_top = float(np.mean(r_ch[top_slice] - b_ch[top_slice]))
    warm_cast_global = float(np.mean(r_ch - b_ch))
    mean_v = float(np.mean(v_ch))
    bot_v = float(np.mean(v_ch[bot_slice]))
    bot_warm = float(np.mean(r_ch[bot_slice] - b_ch[bot_slice]))
    bot_edge_density = float(np.mean(edges[bot_slice] > 0))

    blk_stds = [float(np.std(gray[y : y + 16, x : x + 16])) for y in range(0, h, 16) for x in range(0, w, 16)]
    smooth_blk_frac = float(np.mean(np.array(blk_stds) < 8.0))

    glossy_floor = (bot_warm > 8.0) and (bot_edge_density < 0.065) and (bot_v > 95.0)
    # Daytime-lit scene without vivid top sky -> indoor unless heavy outdoor foliage + non-warm walls
    bright_no_sky_indoor = (bot_v >= 90.0) and (blue_sky_frac < 0.05) and (veg_frac < 0.06)
    # Living rooms / kitchens with dark/wood floors or cool LEDs: no top sky, low veg, smooth walls or warm cast
    windowed_indoor = (blue_sky_frac < 0.05) and (veg_frac < 0.04) and (
        (smooth_blk_frac >= 0.20 and bot_v >= 65.0)
        or (warm_cast_global > 6.0 and bot_v >= 65.0)
        or (bot_v >= 65.0 and mean_v >= 85.0)
    )
    tungsten_indoor = (warm_cast_top > 22.0) or (bot_warm > 26.0)
    warm_floor_cove_indoor = (
        (bot_warm >= 15.0)
        and (bot_v >= 95.0)
        and (veg_frac < 0.01)
        and (blue_sky_frac < 0.25)
        and (n_rect_lines < 60)
    )

    # Indoor window-sill view: smooth bright bottom sill + dark horizontal window-frame bar above it
    bot12_y = int(0.88 * h)
    bot12_edge = float(np.mean(edges[bot12_y:, :] > 0))
    bot12_v = float(np.mean(v_ch[bot12_y:, :]))
    bot12_s = float(np.mean(s_ch[bot12_y:, :]))
    frame_band_v = np.mean(v_ch[int(0.72 * h) : bot12_y, :], axis=1)
    has_dark_sill_bar = bool(frame_band_v.size > 0 and float(np.min(frame_band_v)) < 60.0)
    indoor_window_sill = (
        (bot12_edge < 0.028)
        and (bot12_v >= 95.0)
        and (bot12_s <= 70.0)
        and (veg_frac < 0.02)
        and has_dark_sill_bar
    )

    # Indoor room with neutral white ceiling + dark glossy/carpet floor (e.g. billiard/conference room)
    top14_slice = slice(0, max(8, int(round(h * 0.14))))
    top14_v = float(np.mean(v_ch[top14_slice, :]))
    top14_s = float(np.mean(s_ch[top14_slice, :]))
    indoor_dark_floor_ceiling = (
        (top14_v >= 145.0)
        and (top14_s <= 40.0)
        and (blue_sky_frac < 0.03)
        and (top_corner_sky_max < 0.04)
        and (bot_v < 75.0)
    )

    # Indoor bedroom/living-room with curtains, chandelier, ceiling & dark carpet/bed (bot_v >= 45)
    top14_slice = slice(0, max(8, int(round(h * 0.14))))
    top14_v = float(np.mean(v_ch[top14_slice, :]))
    top14_s = float(np.mean(s_ch[top14_slice, :]))
    indoor_ceiling_curtain_room = (
        (blue_sky_frac < 0.03)
        and (veg_frac < 0.025)
        and (
            (warm_cast_global > 6.0 and bot_v >= 45.0 and mean_v >= 85.0)
            or (top14_v >= 135.0 and top14_s <= 45.0 and bot_v >= 45.0 and top_corner_sky_max < 0.04)
        )
    )

    # 3D Architectural CGI render detector (smooth gradient sky + low sensor noise residual)
    gray_f = gray.astype(np.float32)
    noise_res = np.abs(gray_f - cv2.GaussianBlur(gray_f, (5, 5), 1.0))
    mid_mask = (gray >= 40) & (gray <= 220)
    p25_noise = float(np.percentile(noise_res[mid_mask], 25)) if np.any(mid_mask) else 0.0
    is_cgi_render = (
        (0.08 <= p25_noise <= 0.72)
        and (blue_sky_frac >= 0.25)
        and (smooth_blk_frac >= 0.30)
        and (veg_frac < 0.04)
    )

    is_indoor = (
        is_screenshot
        or is_indoor_pool
        or bright_no_sky_indoor
        or windowed_indoor
        or tungsten_indoor
        or warm_floor_cove_indoor
        or indoor_window_sill
        or indoor_dark_floor_ceiling
        or indoor_ceiling_curtain_room
        or (glossy_floor and blue_sky_frac < 0.05 and veg_frac < 0.04)
    )

    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    vert_ratio = float(np.mean(gx) / max(np.mean(gy) + 1e-6, 1.0))

    score = 0.40
    if blue_sky_frac >= 0.06:
        score += 0.25
    if veg_frac >= 0.03:
        score += 0.20
    if 0.70 <= vert_ratio <= 1.75 and edge_density >= 0.050:
        score += 0.15
    if bot_v < 80.0 and edge_density >= 0.050:  # outdoor night street / asphalt
        score += 0.15
    if is_stock or is_indoor or is_macro_nature or is_cgi_render:
        score = min(score, 0.25)
    score = float(np.clip(score, 0.0, 1.0))

    reasons: list[str] = []
    if is_stock:
        reasons.append(
            f"stock_or_graphic(border_white={border_white_frac:.2f}, top4={top4_frac:.2f}, edge={edge_density:.3f})"
        )
    if is_indoor:
        reasons.append(
            f"indoor_room(bsky={blue_sky_frac:.3f}, veg={veg_frac:.3f}, bot_v={bot_v:.1f}, warm_top={warm_cast_top:.1f})"
        )
    if is_macro_nature:
        reasons.append(
            f"macro_plant_or_nature(bsky={blue_sky_frac:.3f}, veg={veg_frac:.3f}, rect_lines={n_rect_lines})"
        )
    if is_cgi_render:
        reasons.append(
            f"cgi_render(p25_noise={p25_noise:.2f}, smooth_blk={smooth_blk_frac:.2f}, bsky={blue_sky_frac:.2f})"
        )
    if not reasons:
        reasons.append(f"outdoor_exterior(bsky={blue_sky_frac:.3f}, veg={veg_frac:.3f}, bot_v={bot_v:.1f}, edge={edge_density:.3f})")

    is_outdoor = (not is_stock) and (not is_indoor) and (not is_macro_nature) and (not is_cgi_render) and (score >= 0.50)
    return {
        "is_outdoor_exterior": bool(is_outdoor),
        "is_stock_or_graphic": bool(is_stock),
        "is_indoor_room": bool(is_indoor),
        "is_macro_nature": bool(is_macro_nature),
        "is_cgi_render": bool(is_cgi_render),
        "is_mobile_ui_screenshot": bool(is_screenshot),
        "score": round(score, 3),
        "reasons": reasons,
        "metrics": {
            "blue_sky_frac": round(blue_sky_frac, 4),
            "veg_frac": round(veg_frac, 4),
            "n_rect_lines": int(n_rect_lines),
            "top_corner_sky_max": round(top_corner_sky_max, 4),
            "pool_bot_frac": round(pool_bot_frac, 4),
            "mean_v": round(mean_v, 2),
            "bot_v": round(bot_v, 2),
            "warm_cast_top": round(warm_cast_top, 2),
            "warm_cast_global": round(warm_cast_global, 2),
            "border_white_frac": round(border_white_frac, 4),
            "edge_density": round(edge_density, 4),
            "lap_var": round(lap_var, 2),
            "p25_noise": round(p25_noise, 3),
            "smooth_blk_frac": round(smooth_blk_frac, 3),
            "top_bar_white": round(top_bar_white, 3),
            "bot_bar_white": round(bot_bar_white, 3),
            "glossy_floor": bool(glossy_floor),
        },
    }
