"""Unit tests for sina_osint.core.outdoor_classifier and strict Divar neighborhood filtering."""

from __future__ import annotations

import cv2
import numpy as np

from sina_osint.adapters.ir_tehran.divar_balad_pivot import divar_neighborhood_photos, is_specific_neighborhood
from sina_osint.core.outdoor_classifier import classify_outdoor_exterior


def test_outdoor_classifier_rejects_stock_and_indoor_accepts_outdoor() -> None:
    # 1. White-background stock / toy-house graphic -> rejected
    stock = np.full((240, 320, 3), 245, dtype=np.uint8)
    cv2.rectangle(stock, (90, 70), (230, 190), (60, 80, 180), -1)
    r_stock = classify_outdoor_exterior(stock)
    assert r_stock["is_outdoor_exterior"] is False
    assert r_stock["is_stock_or_graphic"] is True

    # 2. Warm indoor living room (no sky, warm ceiling/floor) -> rejected
    indoor = np.full((240, 320, 3), (110, 155, 200), dtype=np.uint8)
    cv2.rectangle(indoor, (40, 120), (280, 190), (80, 110, 150), 2)
    r_in = classify_outdoor_exterior(indoor)
    assert r_in["is_outdoor_exterior"] is False
    assert r_in["is_indoor_room"] is True

    # 3. Outdoor building exterior (vivid blue sky + masonry edges + asphalt) -> accepted
    outdoor = np.zeros((240, 320, 3), dtype=np.uint8)
    outdoor[:80, :, :] = (230, 165, 80)  # vivid blue sky in BGR
    outdoor[80:165, :, :] = (135, 145, 155)
    for x in range(15, 300, 28):
        cv2.rectangle(outdoor, (x, 90), (x + 18, 155), (210, 205, 195), 2)
    outdoor[165:, :, :] = (45, 45, 50)
    cv2.line(outdoor, (0, 170), (320, 170), (210, 210, 210), 2)
    r_out = classify_outdoor_exterior(outdoor)
    assert r_out["is_outdoor_exterior"] is True


def test_divar_rejects_generic_tehran_query() -> None:
    assert is_specific_neighborhood("تهران") is False
    assert is_specific_neighborhood("") is False
    assert is_specific_neighborhood("سعادت آباد") is True
    assert divar_neighborhood_photos("تهران", max_photos=4) == []


def test_outdoor_classifier_rejects_starry_pool_and_macro_flower_accepts_glass_building() -> None:
    # 1. Indoor pool with starry blue ceiling (framed corners) + cyan water -> rejected
    pool = np.full((240, 320, 3), (120, 125, 130), dtype=np.uint8)
    pool[10:55, 55:265, :] = (210, 110, 30)  # starry blue ceiling panel, grey soffit corners
    pool[130:225, 50:270, :] = (210, 180, 40)  # cyan pool water
    r_pool = classify_outdoor_exterior(pool)
    assert r_pool["is_outdoor_exterior"] is False
    assert r_pool["is_indoor_room"] is True

    # 2. Macro flower/plant close-up (green foliage, curved petals, no sky, no rectilinear architecture) -> rejected
    macro = np.full((240, 320, 3), (35, 110, 40), dtype=np.uint8)
    cv2.circle(macro, (160, 120), 42, (235, 240, 245), -1)
    cv2.ellipse(macro, (110, 140), (35, 18), 30, 0, 360, (40, 145, 50), -1)
    cv2.ellipse(macro, (215, 105), (35, 18), -25, 0, 360, (40, 145, 50), -1)
    r_macro = classify_outdoor_exterior(macro)
    assert r_macro["is_outdoor_exterior"] is False
    assert r_macro["is_macro_nature"] is True

    # 3. Modern outdoor blue-sky glass facade (open corner sky + rectilinear mullions) -> accepted
    glass = np.zeros((240, 320, 3), dtype=np.uint8)
    glass[:75, :, :] = (225, 150, 50)  # open blue sky across top corners
    glass[75:, :, :] = (180, 155, 120)  # bluish glass facade
    for x in range(20, 310, 24):
        cv2.line(glass, (x, 75), (x, 235), (40, 45, 50), 2)
    for y in range(85, 235, 24):
        cv2.line(glass, (10, y), (310, y), (40, 45, 50), 2)
    r_glass = classify_outdoor_exterior(glass)
    assert r_glass["is_outdoor_exterior"] is True


def test_outdoor_classifier_rejects_blue_cove_led_hardwood_living_room() -> None:
    from sina_osint.adapters.ir_tehran.construction_listing_pivot import expand_tehran_neighborhood_slugs

    room = np.full((240, 320, 3), (200, 200, 200), dtype=np.uint8)
    room[15:45, 70:250, :] = (230, 140, 50)  # cool blue cove LED strip on ceiling
    room[160:, :, :] = (65, 95, 140)  # warm brown hardwood floor
    cv2.rectangle(room, (20, 55), (295, 158), (195, 195, 195), 2)
    r_room = classify_outdoor_exterior(room)
    assert r_room["is_outdoor_exterior"] is False
    assert r_room["is_indoor_room"] is True

    slugs = expand_tehran_neighborhood_slugs("جردن - پارک ملت")
    assert "جردن" in slugs and "پارک ملت" in slugs
