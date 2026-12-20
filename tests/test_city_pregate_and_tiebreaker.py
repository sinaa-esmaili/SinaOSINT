"""Unit tests for V9 Stage 0 city pre-gate, low-light video geometry, and Stage 5 tie-breaker."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_bounds

from sina_osint.core.city_pregate import auto_pregate_sloped_zones, render_city_pregate_map
from sina_osint.core.evidential_board import EvidentialBoard
from sina_osint.core.finalist_tiebreaker import (
    score_parcel_level_construction,
    score_sidewalk_canopy_asymmetry,
)
from sina_osint.core.outdoor_classifier import classify_outdoor_exterior
from sina_osint.core.qa_gate import audit_stage5_finalists
from sina_osint.core.video_geometry import enhance_low_light_frame, extract_video_geometry_cues


def _write_synthetic_city_dem(path: Path) -> tuple[float, float, float, float]:
    """Create a 0.12 x 0.12 deg DEM where west half is flat (0%) and east half is sloped (~8%)."""
    bbox = (51.00, 35.00, 51.12, 35.12)
    h, w = 240, 240
    dem = np.zeros((h, w), dtype=np.float32)
    # East half (col >= 120): linear ramp ~8% grade (~30m per pixel at ~35N -> ~2.4m/px)
    x_ramp = np.linspace(0.0, 280.0, w - 120, dtype=np.float32)
    dem[:, 120:] = x_ramp[None, :]
    tf = from_bounds(*bbox, w, h)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=tf,
    ) as dst:
        dst.write(dem, 1)
    return bbox


def test_city_pregate_prunes_flat_and_retains_sloped(tmp_path: Path) -> None:
    dem_path = tmp_path / "city_dem.tif"
    bbox = _write_synthetic_city_dem(dem_path)
    res = auto_pregate_sloped_zones(bbox, dem_path, min_grade_pct=3.0, tile_km=1.5, buffer_km=0.3)

    assert res["total_tiles"] > 4
    assert res["pruned_tiles"] > 0
    assert res["retained_tiles"] > 0
    assert res["pruned_pct"] > 30.0
    # Active bbox should start near the east sloped half (> 51.04)
    assert res["active_bbox"][0] > 51.03

    out_png = render_city_pregate_map(res, tmp_path / "pregate.png")
    assert out_png.is_file() and out_png.stat().st_size > 1000


def test_single_lot_construction_beats_uniform_roof_shift() -> None:
    h, w = 256, 256
    # Base gray urban patch
    before = np.full((h, w, 3), 135, dtype=np.uint8)

    # Alley A: single localized construction lot on upper-right (3-25 m -> x in ~136..178, y in ~50..120)
    after_lot = before.copy()
    after_lot[55:110, 140:175] = (230, 140, 60)  # bright blue hoarding / concrete

    # Alley B: uniform mild roof-brightness shift everywhere (no localized construction)
    after_uniform = np.clip(before.astype(np.int32) + 22, 0, 255).astype(np.uint8)

    m_lot = score_parcel_level_construction(
        35.78, 51.42, 0.0, {"esri_2025": after_lot, "wb_2024": before}, buildings_parquet=None
    )
    m_uni = score_parcel_level_construction(
        35.78, 51.42, 0.0, {"esri_2025": after_uniform, "wb_2024": before}, buildings_parquet=None
    )

    assert m_lot["max_single_lot_right_delta"] > m_uni["max_single_lot_right_delta"]
    assert m_lot["lot_concentration_ratio"] > m_uni["lot_concentration_ratio"]


def test_sidewalk_canopy_asymmetry_distinguishes_mirrored_alleys() -> None:
    h, w = 256, 256
    # Left-canopy alley (green trees at 3-10 m left -> x in 108..122 for radius_m=65)
    left_tree_img = np.full((h, w, 3), 110, dtype=np.uint8)
    left_tree_img[40:200, 108:122] = (30, 185, 45)  # BGR green

    # Mirrored right-canopy alley (green trees at 3-10 m right -> x in 134..148)
    right_tree_img = np.full((h, w, 3), 110, dtype=np.uint8)
    right_tree_img[40:200, 134:148] = (30, 185, 45)

    res_l = score_sidewalk_canopy_asymmetry({"esri_2025": left_tree_img}, 0.0, expected_canopy_side="left")
    res_r = score_sidewalk_canopy_asymmetry({"esri_2025": right_tree_img}, 0.0, expected_canopy_side="left")

    assert res_l["canopy_left_minus_right"] > 0.3
    assert res_r["canopy_left_minus_right"] < -0.3
    assert res_l["canopy_side_match"] > res_r["canopy_side_match"]


def test_outdoor_classifier_rejects_indoor_and_stock_render() -> None:
    # 1. White-border stock render / floorplan graphic
    stock = np.full((192, 256, 3), 245, dtype=np.uint8)
    cv2.rectangle(stock, (70, 50), (185, 140), (40, 90, 200), 2)
    res_stock = classify_outdoor_exterior(stock)
    assert res_stock["is_outdoor_exterior"] is False

    # 2. Warm indoor living room (wood floor + warm ceiling, no blue sky, no foliage)
    indoor = np.full((192, 256, 3), (170, 190, 205), dtype=np.uint8)
    indoor[125:, :] = (70, 105, 145)  # warm hardwood floor
    res_in = classify_outdoor_exterior(indoor)
    assert res_in["is_outdoor_exterior"] is False


def test_evidential_board_blocks_pinpoint_when_zero_street_verified() -> None:
    board = EvidentialBoard("test_v9")
    board.add_candidate("C1", level="road", lat=35.78, lon=51.42)
    board.add_candidate("C2", level="road", lat=35.79, lon=51.43)
    board.add_clue("dem", "dem_slope", "computed", "DEM slope match")
    board.record_evidence("dem", "C1", lr=20.0, why="strong slope + parcel match")
    board.record_evidence("dem", "C2", lr=1.0, why="neutral")

    # v5.0.0 calibration: zero landmark & zero street anchors -> MUST ABSTAIN
    verdict_zero = board.evaluate_decision(level="road")
    assert verdict_zero["n_street_verified"] == 0
    assert verdict_zero["n_landmark_verified"] == 0
    assert verdict_zero["decision"] == "ABSTAIN"

    # With a verified landmark anchor but 0 street-verified clues -> SHORTLIST (never PINPOINT)
    board.add_clue("lm", "landmark", "computed", "Tower bearing match")
    board.record_evidence("lm", "C1", lr=3.0, why="verified landmark bearing")
    verdict = board.evaluate_decision(level="road")
    assert verdict["n_street_verified"] == 0
    assert verdict["decision"] != "PINPOINT"
    assert verdict["decision"] == "SHORTLIST"


def test_lowlight_enhancer_and_stage5_qa_gate() -> None:
    dark = np.full((120, 160, 3), 22, dtype=np.uint8)
    cv2.line(dark, (30, 10), (30, 110), (90, 90, 90), 2)
    cv2.line(dark, (130, 10), (130, 110), (90, 90, 90), 2)
    enh, meta = enhance_low_light_frame(dark)
    assert meta["mean_v_after"] > meta["mean_v_before"]
    cues = extract_video_geometry_cues([dark])
    assert cues["n_frames"] == 1
    assert 2.5 <= cues["est_grade_pct"] <= 11.0

    df_ok = pd.DataFrame(
        {
            "feature_id": ["f1"],
            "n_right_parcels": [4],
            "n_left_parcels": [3],
            "canopy_left_edge": [0.42],
            "canopy_right_edge": [0.05],
        }
    )
    qa_pass = audit_stage5_finalists(df_ok, pivot_results={}, board_verdict={"decision": "SHORTLIST", "n_street_verified": 0, "confidence_tiers": {"Road": "Low"}})
    assert qa_pass.passed is True

    qa_fail = audit_stage5_finalists(df_ok, pivot_results={}, board_verdict={"decision": "PINPOINT", "n_street_verified": 0, "confidence_tiers": {"Road": "Low"}})
    assert qa_fail.passed is False
