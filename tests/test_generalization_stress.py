"""Generalization & calibration stress test suite for SinaOSINT v5.0.0.

Tests:
1. Selfie / foreground occlusion (45-60%) masking & graceful routing.
2. Heavy blur & JPEG compression adaptive relaxation and fine-texture down-weighting.
3. Unsolvable / low-signal scenes strictly emit ABSTAIN.
4. Spatial NMS Top-3 ranker contract (distinct coordinates, ordered, map links).
5. EvidentialBoard strict calibration gates (zero-anchor & high-dispersion ABSTAIN).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from sina_osint.core.camera_metrology import (
    estimate_rooftop_parapet_azimuth_offset,
    infer_hfov_from_vertical_span,
    score_bearing_decoupled_pair,
    score_multiview_geometry,
    score_opposite_urban_density,
    score_polygon_orientation_alignment,
    sweep_multi_hfov_landmark_ring,
)
from sina_osint.core.evidential_board import EvidentialBoard, haversine_m
from sina_osint.core.multitemporal_change import estimate_sector_shadow_tallness
from sina_osint.core.ranker import place_non_overlapping_labels, spatial_nms_top_k
from sina_osint.core.scene_router import (
    apply_background_mask,
    assess_image_quality,
    detect_and_mask_foreground_person,
    restore_blurred_image,
    route_scene,
)
from sina_osint.core.urban_basin_dem import score_park_skyline_sightline


def _make_outdoor_skyline_scene(h: int = 480, w: int = 640) -> np.ndarray:
    """Create a synthetic outdoor skyline scene with sky, mountains, and crisp buildings."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Blue sky gradient
    for y in range(int(h * 0.45)):
        t = y / max(1, int(h * 0.45))
        img[y, :] = (int(235 - 35 * t), int(185 - 20 * t), int(115 + 25 * t))
    # Lower urban ground
    img[int(h * 0.45) :, :] = (95, 100, 105)
    # Crisp buildings along horizon
    rng = np.random.default_rng(42)
    for x in range(10, w - 30, 38):
        bw = int(rng.integers(24, 34))
        bh = int(rng.integers(75, 175))
        y0 = int(h * 0.45) + 45 - bh
        col = (int(rng.integers(70, 170)), int(rng.integers(70, 170)), int(rng.integers(70, 170)))
        cv2.rectangle(img, (x, y0), (x + bw, h - 1), col, -1)
        cv2.rectangle(img, (x, y0), (x + bw, h - 1), (35, 35, 35), 1)
        for wy in range(y0 + 10, h - 20, 16):
            for wx in range(x + 4, x + bw - 6, 8):
                cv2.rectangle(img, (wx, wy), (wx + 4, wy + 7), (220, 220, 200), -1)
    return img


def _make_selfie_occluded_scene(base: np.ndarray) -> np.ndarray:
    """Overlay a skin-toned + torso foreground person covering ~48-55% of the frame."""
    h, w = base.shape[:2]
    out = base.copy()
    # Torso / shoulders covering lower ~55% center
    cv2.ellipse(out, (w // 2, int(h * 0.88)), (int(w * 0.46), int(h * 0.42)), 0, 0, 360, (45, 50, 95), -1)
    # Head (warm skin tone in BGR)
    cv2.ellipse(out, (w // 2, int(h * 0.36)), (int(w * 0.16), int(h * 0.21)), 0, 0, 360, (130, 162, 210), -1)
    return out


def test_selfie_foreground_occlusion_masking_and_routing() -> None:
    base = _make_outdoor_skyline_scene()
    selfie = _make_selfie_occluded_scene(base)

    # Test with OpenCV fallback directly (offline-safe) AND default route_scene
    res_fb = detect_and_mask_foreground_person(selfie, model_path=Path("nonexistent_model.onnx"))
    assert res_fb["person_mask"].shape == selfie.shape[:2]
    assert res_fb["background_mask"].shape == selfie.shape[:2]
    assert 0.18 <= res_fb["occlusion_fraction"] <= 0.85
    assert res_fb["is_selfie_occluded"] is True

    masked = apply_background_mask(selfie, res_fb["background_mask"])
    assert masked.shape == selfie.shape
    assert np.all(masked[res_fb["background_mask"] == 0] == 127)

    routing = route_scene(selfie, run_ocr=False)
    assert routing["n_images"] == 1
    assert routing["primary_scene_type"] in ("selfie_with_background", "rooftop_panoramic", "street_level", "low_signal_unsolvable")
    assert "cue_weights" in routing["results"][0]


def test_heavy_blur_and_jpeg_degradation_handling() -> None:
    sharp = _make_outdoor_skyline_scene()
    q_sharp = assess_image_quality(sharp)
    assert q_sharp["blur_level"] == "sharp"
    assert q_sharp["fine_texture_weight"] == 1.0

    # Heavy Gaussian blur + severe JPEG compression (Q=18)
    blurred = cv2.GaussianBlur(sharp, (31, 31), sigmaX=9.0)
    ok, enc = cv2.imencode(".jpg", blurred, [int(cv2.IMWRITE_JPEG_QUALITY), 18])
    assert ok
    degraded = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    q_deg = assess_image_quality(degraded)
    assert q_deg["blur_level"] == "heavy_blur"
    assert q_deg["fine_texture_weight"] <= 0.35
    assert q_deg["adaptive_canny"][0] < q_sharp["adaptive_canny"][0]

    restored = restore_blurred_image(degraded, q_deg)
    assert restored.shape == degraded.shape


def test_unsolvable_low_signal_scenes_strict_abstain() -> None:
    blank = np.full((360, 480, 3), 120, dtype=np.uint8)
    routing = route_scene(blank, run_ocr=False)
    assert routing["primary_scene_type"] == "low_signal_unsolvable"

    # Also verify EvidentialBoard strictly abstains when 0 landmark/street anchors exist
    board = EvidentialBoard("stress_unsolvable")
    for i in range(4):
        board.add_candidate(f"U{i}", level="area", lat=35.65 + i * 0.03, lon=51.30 + i * 0.04)
    board.add_clue("generic", "skyline_density", "observed", "Generic roofs, no landmark")
    for i in range(4):
        board.record_evidence("generic", f"U{i}", 1.1)
    dec = board.evaluate_decision(level="area", mc_radius_m=9500.0)
    assert dec["decision"] == "ABSTAIN"
    assert dec["verdict_class"] == "ABSTAIN"

    # Optional real check against case_03/04_extreme.jpg when present
    ext_p = Path("cases/case_03/04_extreme.jpg")
    if ext_p.is_file():
        r_ext = route_scene(ext_p, run_ocr=False)
        assert r_ext["n_images"] == 1
        assert r_ext["results"][0]["ok"] is True


def test_top3_spatial_nms_contract() -> None:
    # 5 candidates: 3 tightly clustered around A (within 60m), 1 at B (~300m away), 1 at C (~650m away)
    cands = [
        {"lat": 35.76500, "lon": 51.39000, "total_error": 0.20, "tag": "A1"},
        {"lat": 35.76515, "lon": 51.39010, "total_error": 0.25, "tag": "A2_dup"},
        {"lat": 35.76520, "lon": 51.39020, "total_error": 0.30, "tag": "A3_dup"},
        {"lat": 35.76770, "lon": 51.39050, "total_error": 0.55, "tag": "B1"},
        {"lat": 35.77080, "lon": 51.39100, "total_error": 0.90, "tag": "C1"},
    ]
    top3 = spatial_nms_top_k(cands, k=3, min_sep_m=150.0, score_key="total_error", higher_is_better=False)
    assert len(top3) == 3
    assert [h["rank"] for h in top3] == [1, 2, 3]
    assert top3[0]["posterior_prob"] >= top3[1]["posterior_prob"] >= top3[2]["posterior_prob"]
    assert abs(sum(h["posterior_prob"] for h in top3) - 1.0) < 1e-3
    assert top3[0]["evidence_score"] <= top3[1]["evidence_score"] <= top3[2]["evidence_score"]
    assert top3[0]["n_members"] == 3

    for i in range(3):
        assert "google_maps" in top3[i]["links"]
        assert "neshan" in top3[i]["links"]
        assert "balad" in top3[i]["links"]
        for j in range(i + 1, 3):
            d_m = haversine_m(top3[i]["lat"], top3[i]["lon"], top3[j]["lat"], top3[j]["lon"])
            assert d_m >= 150.0, f"NMS violation between Rank #{i+1} and #{j+1}: {d_m:.1f} m < 150 m"

    # Never fabricate duplicates when fewer than 3 distinct clusters exist
    only_cluster = cands[:3]
    top_one = spatial_nms_top_k(only_cluster, k=3, min_sep_m=150.0)
    assert len(top_one) == 1

    # Non-overlapping label placement keeps labels inside canvas and distinct
    pts = [(100, 100, "M1 rms=1.7"), (102, 101, "M2 rms=2.1"), (104, 103, "M3 rms=2.4")]
    placed = place_non_overlapping_labels(768, 512, pts, font_scale=0.5)
    assert len(placed) == 3
    for p in placed:
        x0, y0, x1, y1 = p["box"]
        assert 0 <= x0 < x1 <= 768 and 0 <= y0 < y1 <= 512

    # Marker & obstacle box avoidance (labels must avoid each other, markers, and arrows)
    obs = [(96, 68, 132, 104), (102, 101, 138, 130)]
    placed_obs = place_non_overlapping_labels(
        768, 512, pts, font_scale=0.45, pad_px=4, margin_px=10,
        marker_radius_px=10, obstacle_boxes=obs,
    )
    assert len(placed_obs) == 3
    def _box_hits(a: list[int] | tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 4) -> bool:
        return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])
    for i, p in enumerate(placed_obs):
        bx = p["box"]
        assert 10 <= bx[0] < bx[2] <= 758 and 10 <= bx[1] < bx[3] <= 502
        for j in range(i + 1, len(placed_obs)):
            assert not _box_hits(bx, tuple(placed_obs[j]["box"]), pad=4)
        for mx, my, _ in pts:
            assert not _box_hits(bx, (mx - 10, my - 10, mx + 10, my + 10), pad=4)
        for ob in obs:
            assert not _box_hits(bx, ob, pad=4)


def test_evidential_board_strict_calibration_contract() -> None:
    # 1. Zero landmark/street anchors MUST ABSTAIN even with huge share
    b1 = EvidentialBoard("cal_zero_anchors")
    b1.add_candidate("c1", level="area", lat=35.75, lon=51.42)
    b1.add_candidate("c2", level="area", lat=35.79, lon=51.44)
    b1.add_clue("sky", "skyline_bearing", "computed", "Non-unique park skyline")
    b1.record_evidence("sky", "c1", 20.0)
    b1.record_evidence("sky", "c2", 1.0)
    d1 = b1.evaluate_decision(level="area", mc_radius_m=9207.8)
    assert d1["n_landmark_verified"] == 0 and d1["n_street_verified"] == 0
    assert d1["decision"] == "ABSTAIN"
    assert d1["verdict_class"] == "ABSTAIN"

    # 2. High dispersion (> max_shortlist_radius_m) MUST ABSTAIN even with verified landmark
    b2 = EvidentialBoard("cal_high_disp")
    b2.add_candidate("c1", level="area", lat=35.75, lon=51.42)
    b2.add_clue("lm", "landmark", "computed", "Tower bearing")
    b2.record_evidence("lm", "c1", 5.0)
    d2 = b2.evaluate_decision(level="area", mc_radius_m=9207.8, max_shortlist_radius_m=1500.0)
    assert d2["decision"] == "ABSTAIN"
    assert d2["verdict_class"] == "ABSTAIN"

    # 3. Landmark verified + mc_radius <= 1500 m + no street verified -> SHORTLIST
    d3 = b2.evaluate_decision(level="area", mc_radius_m=240.0, max_shortlist_radius_m=1500.0)
    assert d3["decision"] == "SHORTLIST"
    assert d3["verdict_class"] == "SHORTLIST"

    # 4. Street verified + Road>=Medium + mc_radius <= 75 m -> PINPOINT (EXACT)
    b2.add_clue("sv", "street_view", "computed", "Verified facade match")
    b2.record_evidence("sv", "c1", 8.0)
    d4 = b2.evaluate_decision(level="area", mc_radius_m=42.0, max_pinpoint_radius_m=75.0)
    assert d4["decision"] == "PINPOINT"
    assert d4["verdict_class"] == "EXACT"


def test_multiview_debiased_scoring_and_shadow_park_helpers() -> None:
    # De-biased change bonus MUST never swamp strong geometry error
    good_geo = score_multiview_geometry(pair_error=0.4, dem_rms_px=2.0, local_nb_easy=True, debiased_change_score=0.0)
    bad_geo_rgb_spike = score_multiview_geometry(pair_error=1.6, dem_rms_px=3.5, local_nb_easy=False, debiased_change_score=1.0)
    assert good_geo["total_error"] < bad_geo_rgb_spike["total_error"]
    assert bad_geo_rgb_spike["change_bonus"] <= 0.85

    # Synthetic shadow patch: dark block ahead-left in cam_az=0 (north/up)
    patch = np.full((256, 256, 3), 185, dtype=np.uint8)
    patch[50:110, 75:120] = (30, 30, 30)  # dark cast shadow ahead-left
    sh = estimate_sector_shadow_tallness(patch, cam_az_deg=0.0, radius_m=65.0)
    assert sh["shadow_tallness_score"] > 0.3

    # Park + skyline sightline helper
    res_pk = score_park_skyline_sightline(
        lat=35.75,
        lon=51.42,
        az_deg=295.0,
        parks_latlon=[(35.753, 51.412)],
        towers_latlon=[(35.758, 51.398), (35.759, 51.396), (35.757, 51.400)],
    )
    assert res_pk["n_parks_in_cone"] == 1
    assert res_pk["n_towers_in_cone"] == 3
    assert res_pk["park_skyline_score"] > 0.5


def test_infer_hfov_and_multi_hfov_sweep() -> None:
    import math

    # Round-trip exact focal length -> HFOV inversion
    true_hfov = 67.5
    w, h = 2560.0, 1920.0
    f_px = (w * 0.5) / math.tan(math.radians(true_hfov * 0.5))
    dist_m, obj_h_m = 2500.0, 409.0
    v_base = 870.0
    cy = h * 0.5
    a_base = math.atan((cy - v_base) / f_px)
    v_top = cy - f_px * math.tan(a_base + obj_h_m / dist_m)
    inferred = infer_hfov_from_vertical_span(dist_m, obj_h_m, w, h, v_top, v_base, (50.0, 80.0))
    assert abs(inferred - true_hfov) < 0.05

    # Synthetic multi-HFOV sweep across 5 slices (fast CPU unit test)
    towers = [
        {"name": "T1", "lat": 35.752, "lon": 51.388, "height_m": 120.0},
        {"name": "T2", "lat": 35.754, "lon": 51.391, "height_m": 140.0},
    ]
    sw = sweep_multi_hfov_landmark_ring(
        primary_lat=35.7448,
        primary_lon=51.3753,
        primary_height_m=409.0,
        img_width_px=2560.0,
        img_height_px=1920.0,
        u_primary_px=1115.0,
        v_top_px=562.0,
        v_base_px=870.0,
        u_sec1_px=2300.0,
        u_sec2_px=2425.0,
        h_sec1_px=164.0,
        h_sec2_px=216.0,
        towers=towers,
        dem_slice_eval_fn=lambda la, lo, az, hf: {"rms": 1.5 + 0.3 * abs(hf - 68.0), "az": 15.0},
        hfov_grid_deg=(64.0, 66.0, 68.0, 70.0, 72.0),
        step_deg=30.0,
    )
    assert sw["n_slices"] == 5
    assert sw["hfov_band_lo"] <= sw["hfov_posterior_mean"] <= sw["hfov_band_hi"]
    assert abs(sum(s["posterior_weight"] for s in sw["slice_summaries"]) - 1.0) < 1e-3
    assert len(sw["ring_marginalized"]) >= 6


def test_bearing_decoupled_pair_tolerates_height_compression() -> None:
    import math

    # Observer at (35.75, 51.40) looking primary at brg=270 deg (West)
    lat0, lon0 = 35.75, 51.40
    m_lat, m_lon = 110950.0, 111320.0 * math.cos(math.radians(lat0))
    def _pt(az_deg: float, d_m: float) -> tuple[float, float]:
        r = math.radians(az_deg)
        return lat0 + d_m * math.cos(r) / m_lat, lon0 + d_m * math.sin(r) / m_lon

    # Exact-bearing pair (+25, +28 deg CW from 270 -> 295, 298) with 40%-compressed heights (48 m instead of 80 m)
    la1, lo1 = _pt(295.0, 1000.0)
    la2, lo2 = _pt(298.0, 1000.0)
    res_good = score_bearing_decoupled_pair(
        lat0, lon0, 270.0,
        np.array([lo1, lo2]), np.array([la1, la2]), np.array([48.0, 58.0]), ["A", "B"],
        rel_t1_deg=25.0, rel_t2_deg=28.0, app_lo=0.075, app_hi=0.105, ang_ratio_target=1.2,
    )
    # Wrong-bearing pair (+23, +31 deg -> sep=8 vs 3) with uncompressed heights (85, 102 m)
    lw1, lwo1 = _pt(293.0, 1000.0)
    lw2, lwo2 = _pt(301.0, 1000.0)
    res_bad = score_bearing_decoupled_pair(
        lat0, lon0, 270.0,
        np.array([lwo1, lwo2]), np.array([lw1, lw2]), np.array([85.0, 102.0]), ["W1", "W2"],
        rel_t1_deg=25.0, rel_t2_deg=28.0, app_lo=0.075, app_hi=0.105, ang_ratio_target=1.2,
    )
    assert res_good["bearing_error"] < res_bad["bearing_error"]
    assert res_good["pair_error"] < res_bad["pair_error"]


def test_parapet_vp_orientation_and_opposite_urban_density() -> None:
    import math
    from shapely.geometry import Polygon

    # Synthetic lower-frame converging parapet lines pointing toward VP near center
    img = np.full((480, 640, 3), 210, dtype=np.uint8)
    vp = (340, 220)
    for x0 in (40, 90, 150, 490, 550, 600):
        cv2.line(img, (x0, 475), vp, (25, 25, 25), 3)
    res_vp = estimate_rooftop_parapet_azimuth_offset(img, hfov_deg=68.0, bottom_frac=0.5)
    assert res_vp["n_lines"] >= 4
    assert res_vp["n_intersections"] >= 6

    # Axis-aligned square polygon (dominant axis = 0 mod 90)
    poly = Polygon([(51.4000, 35.7500), (51.4004, 35.7500), (51.4004, 35.7504), (51.4000, 35.7504)])
    aligned = score_polygon_orientation_alignment(35.7502, 51.4002, cam_az_deg=270.0, rel_parapet_az_deg=0.0, bldg_poly=poly)
    misaligned = score_polygon_orientation_alignment(35.7502, 51.4002, cam_az_deg=270.0, rel_parapet_az_deg=45.0, bldg_poly=poly)
    assert aligned["orientation_score"] > misaligned["orientation_score"]
    assert aligned["orientation_score"] > 0.9

    # Opposite urban density (cam looking North=0 -> opposite is South=180)
    m_lat = 110950.0
    lats_south = np.array([35.75 - (60.0 + i * 8.0) / m_lat for i in range(10)])
    lons_south = np.full(10, 51.40)
    urb = score_opposite_urban_density(35.75, 51.40, cam_az_deg=0.0, bldg_lons=lons_south, bldg_lats=lats_south)
    assert urb["n_opposite_buildings"] == 10
    assert urb["urban_density_score"] > 0.5
