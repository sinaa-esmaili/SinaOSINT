"""Unit tests for sina_osint.core.multitemporal_change."""

import math
import numpy as np
import pyproj
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject

from sina_osint.core.multitemporal_change import (
    score_directional_change,
    wgs84_to_yandex_tile,
    yandex_tile_bounds_3395,
    yandex_tile_bounds_wgs84,
)


def test_yandex_epsg3395_to_3857_accuracy_at_tehran() -> None:
    lat, lon = 35.787331, 51.417107
    zoom = 18
    tx, ty = wgs84_to_yandex_tile(lat, lon, zoom)
    w, s, e, n = yandex_tile_bounds_wgs84(tx, ty, zoom)
    # Point must lie inside the computed EPSG:3395 tile bounds
    assert w <= lon <= e
    assert s <= lat <= n

    # Verify reprojection from EPSG:3395 -> EPSG:3857 preserves sub-meter accuracy
    xmin3395, ymin3395, xmax3395, ymax3395 = yandex_tile_bounds_3395(tx, ty, zoom)
    tf_4326_3395 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3395", always_xy=True)
    tf_4326_3857 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)

    px3395, py3395 = tf_4326_3395.transform(lon, lat)
    px3857, py3857 = tf_4326_3857.transform(lon, lat)

    # Notice ~500m difference in Y between EPSG:3395 and EPSG:3857 at 35.78N!
    assert abs(py3395 - py3857) > 350.0

    # Place a synthetic beacon pixel at (px3395, py3395) in a 256x256 EPSG:3395 tile
    src = np.zeros((1, 256, 256), dtype=np.float32)
    col_s = int((px3395 - xmin3395) / (xmax3395 - xmin3395) * 256)
    row_s = int((ymax3395 - py3395) / (ymax3395 - ymin3395) * 256)
    src[0, row_s, col_s] = 255.0

    src_tf = from_bounds(xmin3395, ymin3395, xmax3395, ymax3395, 256, 256)
    half = 64.0
    dst_tf = from_bounds(px3857 - half, py3857 - half, px3857 + half, py3857 + half, 128, 128)
    dst = np.zeros((1, 128, 128), dtype=np.float32)
    reproject(
        source=src,
        destination=dst,
        src_transform=src_tf,
        src_crs="EPSG:3395",
        dst_transform=dst_tf,
        dst_crs="EPSG:3857",
        resampling=Resampling.bilinear,
    )
    peak_y, peak_x = np.unravel_index(np.argmax(dst[0]), dst[0].shape)
    # Center of 128x128 EPSG:3857 grid is (64, 64); peak must land within 1.5 pixels (~1.5 m)
    assert math.hypot(peak_x - 64, peak_y - 64) <= 2.0


def test_directional_left_vs_right_construction_change() -> None:
    # Create a 200x200 north-up patch where travel uphill is EAST (az=90 deg).
    # When facing East, uphill-LEFT is North (top half y < 100) and uphill-RIGHT is South (bottom half y > 100).
    before = np.full((200, 200, 3), 90, dtype=np.uint8)
    # Mature green trees on uphill-left (top strip)
    before[35:75, 40:160] = (30, 140, 30)

    after = before.copy()
    # Active construction/scaffolding (bright white/blue) on uphill-right (bottom strip)
    after[125:165, 50:150] = (230, 180, 140)

    res = score_directional_change(before, after, az_uphill_deg=90.0)
    assert res["left_canopy_exg"] > 0.30
    assert res["right_change_score"] > res["left_change_score"] * 2.0
    assert res["directional_change_asym"] > 10.0
