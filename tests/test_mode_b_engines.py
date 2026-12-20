"""Unit tests for Mode B engines: camera_metrology and urban_basin_dem v2."""

from __future__ import annotations

from datetime import datetime, timezone
import numpy as np

from sina_osint.adapters.ir_tehran.wikimapia_exclusions import load_tehran_exclusions
from sina_osint.core.camera_metrology import (
    _project_points_7dof,
    compute_solar_bearing,
    dish_compass_presets,
    estimate_camera_floor_count,
    filter_azimuth_by_shadow,
    infer_camera_az_from_dish,
    resect_camera_7dof,
    solve_landmark_pair_resection,
)
from sina_osint.core.urban_basin_dem import (
    _az_in_range,
    _fit_horizon_tilt_offset,
    _partial_horizon_sample_xs,
    filter_excluded_viewpoints,
)


def test_dish_compass_and_solar_filter_at_tehran() -> None:
    presets = dish_compass_presets(35.75, 51.40)
    assert 174.0 <= presets["yahsat_52.5E"]["azimuth_deg"] <= 182.0
    assert 230.0 <= presets["hotbird_13.0E"]["azimuth_deg"] <= 238.0
    assert 235.0 <= presets["eutelsat_7.0E"]["azimuth_deg"] <= 243.0

    cam_az = infer_camera_az_from_dish(presets["yahsat_52.5E"]["azimuth_deg"], 90.0)
    assert 84.0 <= cam_az <= 92.0

    sol = compute_solar_bearing(35.75, 51.40, dt_utc=datetime(2026, 6, 21, 8, 30, tzinfo=timezone.utc))
    assert sol["tz_name"] == "Asia/Tehran"
    assert sol["sun_elevation_deg"] > 45.0
    chk = filter_azimuth_by_shadow(candidate_az_deg=180.0, sun_azimuth_deg=sol["sun_azimuth_deg"], observed_lit_side="left")
    assert "ok" in chk


def test_horizon_floor_count_and_7dof_resection_mc_radius() -> None:
    fl = estimate_camera_floor_count(horizon_frac_on_ref_building=0.6, ref_building_height_m=20.0, terrain_delta_m=2.0)
    assert fl["estimated_floor"] >= 3

    # Synthetic 3D control points & 2D projections
    true_p = np.array([535000.0, 3960000.0, 1620.0, 210.0, -3.0, 0.5, 800.0], dtype=np.float64)
    pts_xyz = np.array(
        [
            [534700.0, 3959200.0, 1600.0],
            [535100.0, 3959100.0, 1640.0],
            [534500.0, 3958900.0, 1590.0],
            [534900.0, 3958800.0, 1680.0],
            [534600.0, 3959300.0, 1615.0],
            [535050.0, 3959350.0, 1650.0],
        ],
        dtype=np.float64,
    )
    pts_uv = _project_points_7dof(true_p, pts_xyz, 1280.0, 720.0)
    init_p = np.array([535020.0, 3960020.0, 1625.0, 212.0, -2.5, 0.0, 780.0], dtype=np.float64)
    res = resect_camera_7dof(pts_xyz, pts_uv, init_p, 1280.0, 720.0, n_mc_trials=20)
    assert res.rms_px < 1.0
    assert res.robust_delta_chi2 <= 9.0
    assert res.mc_r95_m > 0.0


def test_urban_basin_v2_blocks_jajrud_sorkheh_and_military() -> None:
    excl = load_tehran_exclusions(bbox=(51.34, 35.64, 51.66, 35.85))
    cands = [
        {"lat": 35.679103, "lon": 51.608853, "name": "Jajrud leak"},
        {"lat": 35.712902, "lon": 51.585082, "name": "Sorkheh Hesar leak"},
        {"lat": 35.751324, "lon": 51.589364, "name": "Imam Hossein Univ leak"},
        {"lat": 35.781475, "lon": 51.507654, "name": "Lavizan military leak"},
        {"lat": 35.771456, "lon": 51.381727, "name": "Saadat Abad residential"},
    ]
    kept, removed = filter_excluded_viewpoints(cands, excl)
    assert len(removed) == 4
    assert len(kept) == 1
    assert kept[0]["name"] == "Saadat Abad residential"


def test_landmark_pair_resection_synthetic_recovery() -> None:
    import math

    # True camera at (535000, 3958000, 1450), looking heading=260 deg, pitch=2 deg, roll=0, hfov=66 deg
    img_w, img_h = 2560.0, 1920.0
    hfov_deg = 66.0
    f_px = (img_w * 0.5) / math.tan(math.radians(hfov_deg * 0.5))
    true_cam = np.array([535000.0, 3958000.0, 1450.0, 260.0, 2.0, 0.0, f_px], dtype=np.float64)

    lm_e, lm_n = 532000.0, 3957400.0
    lm_top_z, lm_ref_z = 1885.0, 1700.0
    sec_e, sec_n, sec_top_z = 531500.0, 3959100.0, 1540.0

    pts = np.array(
        [
            [lm_e, lm_n, lm_top_z],
            [lm_e, lm_n, lm_ref_z],
            [sec_e, sec_n, sec_top_z],
        ],
        dtype=np.float64,
    )
    uv = _project_points_7dof(true_cam, pts, img_w, img_h)

    sols = solve_landmark_pair_resection(
        lm_east_m=lm_e,
        lm_north_m=lm_n,
        lm_dh_m=lm_top_z - lm_ref_z,
        u_lm_px=float(uv[0, 0]),
        v_top_px=float(uv[0, 1]),
        v_ref_px=float(uv[1, 1]),
        sec_east_m=sec_e,
        sec_north_m=sec_n,
        u_sec_px=float(uv[2, 0]),
        img_w=img_w,
        img_h=img_h,
        hfov_deg=hfov_deg,
        pitch_deg=2.0,
    )
    assert len(sols) >= 1
    best = min(sols, key=lambda s: math.hypot(s["east_m"] - true_cam[0], s["north_m"] - true_cam[1]))
    pos_err_m = math.hypot(best["east_m"] - true_cam[0], best["north_m"] - true_cam[1])
    az_err_deg = abs((best["cam_az_deg"] - true_cam[3] + 180.0) % 360.0 - 180.0)
    assert pos_err_m < 5.0, f"Expected <5 m error, got {pos_err_m:.2f} m"
    assert az_err_deg < 0.5, f"Expected <0.5 deg error, got {az_err_deg:.2f} deg"


def test_partial_horizon_xs_and_az_wrap_range() -> None:
    rx = np.array([240.0, 320.0, 480.0, 610.0], dtype=np.float32)
    xs = _partial_horizon_sample_xs(rx, n_samples=33, width=640.0)
    assert float(xs[0]) >= 240.0
    assert float(xs[-1]) <= 610.0
    assert len(xs) == 33

    # Wrap-around North azimuth band (325 -> 65 deg)
    assert _az_in_range(350.0, (325.0, 65.0)) is True
    assert _az_in_range(15.0, (325.0, 65.0)) is True
    assert _az_in_range(180.0, (325.0, 65.0)) is False
    az_arr = np.array([0.0, 60.0, 120.0, 270.0, 330.0])
    mask = _az_in_range(az_arr, (325.0, 65.0))
    assert list(mask) == [True, True, False, False, True]


def test_detect_horizon_from_verticals_handles_hough_shapes() -> None:
    import cv2
    from sina_osint.core.camera_metrology import detect_horizon_from_verticals

    img = np.full((360, 640, 3), 220, dtype=np.uint8)
    for x1, y1, x2, y2 in [
        (40, 300, 280, 180),
        (60, 320, 290, 195),
        (600, 300, 360, 180),
        (580, 320, 350, 195),
        (100, 260, 260, 200),
        (540, 260, 380, 200),
    ]:
        cv2.line(img, (x1, y1), (x2, y2), (20, 20, 20), 2)
    res = detect_horizon_from_verticals(img, hfov_deg=60.0)
    assert "horizon_y_px" in res
    assert "pitch_deg" in res


def test_centered_ols_partial_horizon_zero_residual() -> None:
    u_norm = np.linspace(0.0, 0.9, 33, dtype=np.float32)  # partial right-side horizon (mean != 0)
    true_c0, true_c1 = 12.5, -6.0
    res_y = (true_c0 + true_c1 * u_norm)[None, :]
    c0, c1 = _fit_horizon_tilt_offset(res_y, u_norm, max_c1=15.0)
    assert abs(float(c0[0]) - true_c0) < 1e-4
    assert abs(float(c1[0]) - true_c1) < 1e-4
    rms = float(np.sqrt(np.mean((res_y - (c0[:, None] + c1[:, None] * u_norm[None, :])) ** 2)))
    assert rms < 1e-4


def test_evidential_board_blocks_pinpoint_on_radius_landmark_or_conflict() -> None:
    from sina_osint.core.evidential_board import EvidentialBoard

    board = EvidentialBoard("v401_pinpoint_gate")
    board.add_candidate("c1", level="road", lat=35.75, lon=51.40)
    board.add_candidate("c2", level="road", lat=35.78, lon=51.44)

    # Landmark & pose_resection alone MUST NOT count as street-verified!
    board.add_clue("lm", kind="landmark", status="computed", text="Primary tower bearing")
    board.add_clue("pr", kind="pose_resection", status="computed", text="7-DOF resection")
    board.record_evidence("lm", "c1", lr=8.0)
    board.record_evidence("pr", "c1", lr=8.0)
    board.record_evidence("lm", "c2", lr=1.0)

    dec_lm = board.evaluate_decision("road", mc_radius_m=30.0)
    assert dec_lm["n_landmark_verified"] == 2
    assert dec_lm["n_street_verified"] == 0
    assert dec_lm["decision"] == "SHORTLIST"

    # Add true street_view clue; still blocked when mc_radius_m > 75m
    board.add_clue("sv", kind="street_view", status="computed", text="Verified facade match")
    board.record_evidence("sv", "c1", lr=4.0)
    dec_rad = board.evaluate_decision("road", mc_radius_m=120.0)
    assert dec_rad["n_street_verified"] == 1
    assert dec_rad["decision"] == "SHORTLIST"
    assert "mc_radius_m=120.0" in dec_rad["cap_reason"]

    # Blocked when cross_modal_conflict=True even with small radius
    dec_conf = board.evaluate_decision("road", mc_radius_m=35.0, cross_modal_conflict=True)
    assert dec_conf["decision"] == "SHORTLIST"
    assert "cross_modal_conflict=True" in dec_conf["cap_reason"]

    # Allowed ONLY when street_verified>=1, mc_radius<=75m, and no cross-modal conflict
    dec_ok = board.evaluate_decision("road", mc_radius_m=35.0, cross_modal_conflict=False)
    assert dec_ok["decision"] == "PINPOINT"


def test_scan_primary_landmark_ring_rejects_decoy_via_horizon_and_construction() -> None:
    import math
    from sina_osint.core.camera_metrology import scan_primary_landmark_ring

    prim_lat, prim_lon = 35.7447, 51.3753
    m_lat, m_lon = 110950.0, 111320.0 * math.cos(math.radians(prim_lat))

    def place(ring_az_deg: float, d_m: float) -> tuple[float, float]:
        r = math.radians(ring_az_deg)
        return prim_lat + (d_m * math.cos(r)) / m_lat, prim_lon + (d_m * math.sin(r)) / m_lon

    # True camera is at ring_az=90 deg (East of Milad, looking West ~270 deg)
    # Place a matching twin-tower pair +30 & +33 deg clockwise from West (brg 300 & 303 from camera)
    cam_t_lat, cam_t_lon = place(90.0, 2400.0)
    t1_lat = cam_t_lat + (1100.0 * math.cos(math.radians(300.0))) / m_lat
    t1_lon = cam_t_lon + (1100.0 * math.sin(math.radians(300.0))) / m_lon
    t2_lat = cam_t_lat + (1120.0 * math.cos(math.radians(303.0))) / m_lat
    t2_lon = cam_t_lon + (1120.0 * math.sin(math.radians(303.0))) / m_lon

    # Decoy camera at ring_az=270 deg (West of Milad, looking East ~90 deg) with identical twin pair
    cam_d_lat, cam_d_lon = place(270.0, 2400.0)
    d1_lat = cam_d_lat + (1100.0 * math.cos(math.radians(120.0))) / m_lat
    d1_lon = cam_d_lon + (1100.0 * math.sin(math.radians(120.0))) / m_lon
    d2_lat = cam_d_lat + (1120.0 * math.cos(math.radians(123.0))) / m_lat
    d2_lon = cam_d_lon + (1120.0 * math.sin(math.radians(123.0))) / m_lon

    towers = [
        {"name": "True1", "lat": t1_lat, "lon": t1_lon, "height_m": 80.0},
        {"name": "True2", "lat": t2_lat, "lon": t2_lon, "height_m": 80.0},
        {"name": "Decoy1", "lat": d1_lat, "lon": d1_lon, "height_m": 80.0},
        {"name": "Decoy2", "lat": d2_lat, "lon": d2_lon, "height_m": 80.0},
    ]

    # Horizon RMS + forward construction cone disambiguate True (east, lon > prim_lon) vs Decoy (west)
    res = scan_primary_landmark_ring(
        primary_lat=prim_lat,
        primary_lon=prim_lon,
        dist_m=2400.0,
        step_deg=6.0,
        towers=towers,
        u_primary_offset_deg=0.0,
        expected_sec_rel_az_range=(20.0, 40.0),
        expected_pair_sep_deg=3.0,
        dem_eval_fn=lambda la, lo, az: 1.5 if lo > prim_lon else 6.0,
        construction_eval_fn=lambda la, lo, az: {"fwd_cone_change": 55.0, "fwd_cone_contrast": 18.0} if lo > prim_lon else {"fwd_cone_change": 15.0, "fwd_cone_contrast": -2.0},
        top_n_construction=10,
    )
    assert abs((res[0]["ring_az_deg"] - 90.0 + 180.0) % 360.0 - 180.0) <= 6.0
    assert res[0]["lon"] > prim_lon


def test_dish_compass_cardinal_sign_and_wrap() -> None:
    presets = dish_compass_presets(35.75, 51.40)
    yah_az = presets["yahsat_52.5E"]["azimuth_deg"]
    hb_az = presets["hotbird_13.0E"]["azimuth_deg"]

    # Looking away (0), right (+90), toward (180), left (-90)
    assert abs((infer_camera_az_from_dish(yah_az, 0.0) - yah_az + 180.0) % 360.0 - 180.0) < 0.05
    assert abs((infer_camera_az_from_dish(yah_az, 90.0) - (yah_az - 90.0) + 180.0) % 360.0 - 180.0) < 0.05
    assert abs((infer_camera_az_from_dish(yah_az, 180.0) - (yah_az + 180.0) + 180.0) % 360.0 - 180.0) < 0.05
    assert abs((infer_camera_az_from_dish(hb_az, -90.0) - (hb_az + 90.0) + 180.0) % 360.0 - 180.0) < 0.05


def test_gba_tile_key_and_skyscraper_angular_height_filter() -> None:
    import math
    from sina_osint.core.camera_metrology import scan_primary_landmark_ring
    from sina_osint.core.urban_basin_dem import _gba_tile_key

    assert _gba_tile_key(35.75, 51.40) == "e050_n40_e055_n35"

    prim_lat, prim_lon = 35.7447, 51.3753
    m_lat, m_lon = 110950.0, 111320.0 * math.cos(math.radians(prim_lat))

    def place(base_lat: float, base_lon: float, az_deg: float, d_m: float) -> tuple[float, float]:
        r = math.radians(az_deg)
        return base_lat + (d_m * math.cos(r)) / m_lat, base_lon + (d_m * math.sin(r)) / m_lon

    # True camera East of landmark (ring_az=90, looks W=270) sees twin 80m skyscrapers at 1600m (app=0.05 rad)
    cam_t_lat, cam_t_lon = place(prim_lat, prim_lon, 90.0, 2400.0)
    t1_lat, t1_lon = place(cam_t_lat, cam_t_lon, 300.0, 1600.0)
    t2_lat, t2_lon = place(cam_t_lat, cam_t_lon, 303.0, 1600.0)

    # Decoy camera West of landmark (ring_az=270, looks E=90) sees twin 28m low-rises at 1600m (app=0.0175 rad)
    cam_d_lat, cam_d_lon = place(prim_lat, prim_lon, 270.0, 2400.0)
    d1_lat, d1_lon = place(cam_d_lat, cam_d_lon, 120.0, 1600.0)
    d2_lat, d2_lon = place(cam_d_lat, cam_d_lon, 123.0, 1600.0)

    towers = [
        {"name": "TrueSky1", "lat": t1_lat, "lon": t1_lon, "height_m": 80.0},
        {"name": "TrueSky2", "lat": t2_lat, "lon": t2_lon, "height_m": 80.0},
        {"name": "DecoyLow1", "lat": d1_lat, "lon": d1_lon, "height_m": 28.0},
        {"name": "DecoyLow2", "lat": d2_lat, "lon": d2_lon, "height_m": 28.0},
    ]

    res = scan_primary_landmark_ring(
        primary_lat=prim_lat,
        primary_lon=prim_lon,
        dist_m=2400.0,
        step_deg=6.0,
        towers=towers,
        u_primary_offset_deg=0.0,
        expected_sec_rel_az_range=(22.0, 40.0),
        expected_pair_sep_deg=3.0,
        min_sec_height_m=55.0,
        expected_sec_ang_height_rad=(0.035, 0.075),
        expected_sec_ang_ratio=1.0,
    )
    assert res[0]["pair_names"] == ["TrueSky1", "TrueSky2"]
    assert abs((res[0]["ring_az_deg"] - 90.0 + 180.0) % 360.0 - 180.0) <= 6.0

    # Asymmetric height-ratio check: penalizes equal-height pair relative to taller-right pair
    res_asym = scan_primary_landmark_ring(
        primary_lat=prim_lat,
        primary_lon=prim_lon,
        dist_m=2400.0,
        step_deg=6.0,
        towers=towers,
        u_primary_offset_deg=0.0,
        expected_sec_rel_az_range=(22.0, 40.0),
        expected_pair_sep_deg=3.0,
        min_sec_height_m=55.0,
        expected_sec_ang_height_rad=(0.035, 0.075),
        expected_sec_ang_ratio=1.32,
    )
    assert res_asym[0]["pair_error"] > res[0]["pair_error"]


def test_road_and_vegetation_masked_construction_cone_rejects_street_cars() -> None:
    from shapely.geometry import LineString, Polygon
    from sina_osint.core.camera_metrology import score_forward_construction_cone
    from sina_osint.core.multitemporal_change import rasterize_road_and_parcel_masks

    # Create 256x256 synthetic before/after patches (radius_m=65m -> 1px ~ 0.5m)
    before = np.full((256, 256, 3), 120, dtype=np.uint8)
    after = before.copy()

    # Fake parked-car change directly on the road centerline (center x=128, ahead y=60..110)
    after[60:110, 122:134] = (20, 20, 240)
    # Fake green tree canopy change ahead-left (x=96..114, y=65..95)
    after[65:95, 96:114] = (30, 190, 30)

    # Road centerline running N-S through (lat, lon) with 5m buffer -> masks center x=118..138
    lat0, lon0 = 35.75, 51.40
    road = LineString([(lon0, lat0 - 0.001), (lon0, lat0 + 0.001)])
    masks = rasterize_road_and_parcel_masks(lat0, lon0, cam_az_deg=0.0, radius_m=65.0, out_px=256, roads_geoms=[road], road_buffer_m=6.0)

    res_masked = score_forward_construction_cone(
        before,
        after,
        cam_az_deg=0.0,
        radius_m=65.0,
        cone_min_m=5.0,
        cone_max_m=45.0,
        road_mask=masks["road_mask"],
        mask_vegetation=True,
    )
    assert res_masked["road_masked_px"] > 100
    assert res_masked["veg_masked_px"] > 100
    assert res_masked["fwd_cone_change"] < 5.0

    # Now add genuine bright concrete construction on an off-road parcel ahead-right (x=145..170, y=60..105)
    after_build = before.copy()
    mid_build = before.copy()
    mid_build[60:105, 145:170] = (180, 155, 175)
    after_build[60:105, 145:170] = (230, 190, 235)
    d_lon = 15.0 / (111320.0 * np.cos(np.radians(lat0)))
    d_lat = 25.0 / 110950.0
    parcel = Polygon([(lon0 + 0.5 * d_lon, lat0 + 0.3 * d_lat), (lon0 + 1.8 * d_lon, lat0 + 0.3 * d_lat), (lon0 + 1.8 * d_lon, lat0 + 1.5 * d_lat), (lon0 + 0.5 * d_lon, lat0 + 1.5 * d_lat)])
    masks_p = rasterize_road_and_parcel_masks(lat0, lon0, cam_az_deg=0.0, radius_m=65.0, out_px=256, roads_geoms=[road], bldg_geoms=[parcel], road_buffer_m=6.0)
    res_build = score_forward_construction_cone(
        before,
        after_build,
        cam_az_deg=0.0,
        radius_m=65.0,
        cone_min_m=5.0,
        cone_max_m=45.0,
        road_mask=masks_p["road_mask"],
        parcel_mask=masks_p["parcel_mask"],
        intermediate_bgrs=[mid_build],
    )
    assert res_build["fwd_cone_contrast"] > 10.0
    assert res_build["monotonic_score"] > 0.2
    assert res_build["parcel_construction_score"] > res_masked["parcel_construction_score"] + 15.0


def test_evaluate_local_tall_neighbor_and_stage_b2_grid_refinement() -> None:
    import math
    from sina_osint.core.camera_metrology import refine_rooftop_local_grid
    from sina_osint.core.urban_basin_dem import evaluate_local_tall_neighbor

    prim_lat, prim_lon = 35.7447, 51.3753
    m_lat, m_lon = 110950.0, 111320.0 * math.cos(math.radians(prim_lat))
    true_lat = prim_lat + 1800.0 / m_lat
    true_lon = prim_lon + 1600.0 / m_lon

    # Place a 35m tall neighbor 95m at bearing -25 deg from camera looking SW (221 deg)
    brg_prim = (math.degrees(math.atan2(-1600.0, -1800.0)) + 360.0) % 360.0
    nb_az = math.radians(brg_prim - 25.0)
    nb_lat = true_lat + (95.0 * math.cos(nb_az)) / m_lat
    nb_lon = true_lon + (95.0 * math.sin(nb_az)) / m_lon

    nb_hit = evaluate_local_tall_neighbor(
        true_lat,
        true_lon,
        brg_prim,
        rel_bearing_range_deg=(-40.0, -10.0),
        dist_range_m=(30.0, 200.0),
        min_height_m=25.0,
        bldg_lons=np.array([nb_lon]),
        bldg_lats=np.array([nb_lat]),
        bldg_heights=np.array([35.0]),
    )
    assert nb_hit["found"] is True
    assert nb_hit["max_height_m"] == 35.0

    # Stage B2 grid refinement should recover true_lat, true_lon within <= 25 m
    arc_az = (math.degrees(math.atan2(1600.0, 1800.0)) + 360.0) % 360.0
    arc_d = math.hypot(1600.0, 1800.0)
    out = refine_rooftop_local_grid(
        top_arcs=[{"ring_az_deg": arc_az + 1.5, "dist_m": arc_d + 40.0}],
        primary_lat=prim_lat,
        primary_lon=prim_lon,
        u_primary_offset_deg=0.0,
        score_fn=lambda la, lo, az, bp, dp: {"total_error": math.hypot((lo - true_lon) * m_lon, (la - true_lat) * m_lat)},
        d_sigma_m=100.0,
        arc_half_deg=4.0,
        grid_step_m=25.0,
        max_candidates=250,
    )
    best = out["candidates"][0]
    err_m = math.hypot((best["lon"] - true_lon) * m_lon, (best["lat"] - true_lat) * m_lat)
    assert err_m <= 25.0
