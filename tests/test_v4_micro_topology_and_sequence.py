"""Unit tests for SinaOSINT v4.0 (V10): Micro-Topology, 1D Barcode DTW, QA Gates & Oracle-Free Isolation."""

from __future__ import annotations

from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString

from sina_osint.core.finalist_tiebreaker import score_parcel_level_construction
from sina_osint.core.micro_resection import build_pareto_rrf_finalist_pool
from sina_osint.core.micro_topology_graph import _count_setback_recesses_from_profile, build_micro_topology_graph
from sina_osint.core.outdoor_classifier import classify_outdoor_exterior
from sina_osint.core.qa_gate import audit_stage5_finalists, check_and_neutralize_5d_collapse
from sina_osint.core.sequence_fingerprinter import (
    build_candidate_spatial_barcode,
    match_sequence_dtw,
)
from sina_osint.core.video_geometry import filter_street_facing_keyframes


def test_micro_topology_retains_5m_dead_end_and_counts_recesses() -> None:
    # Main east-west street + 7.5 m dead-end cul-de-sac + 6 m service nook
    roads = gpd.GeoDataFrame(
        [
            {"feature_id": "main_1", "name": "Main St", "highway": "residential", "geometry": LineString([(51.4000, 35.7800), (51.4015, 35.7800)])},
            {"feature_id": "dead_7m", "name": "Nook 7m", "highway": "service", "geometry": LineString([(51.4006, 35.7800), (51.4006, 35.780068)])},
            {"feature_id": "bend_1", "name": "Bend", "highway": "living_street", "geometry": LineString([(51.4015, 35.7800), (51.4018, 35.7800), (51.4018, 35.7804)])},
        ],
        crs="EPSG:4326",
    )
    topo = build_micro_topology_graph(roads, buildings_parquet=None, min_length_m=5.0)
    assert "dead_7m" in set(topo["feature_id"])
    row_dead = topo[topo["feature_id"] == "dead_7m"].iloc[0]
    assert bool(row_dead["is_dead_end"]) is True
    assert 5.0 <= float(row_dead["segment_length_m"]) <= 10.0

    # Setback recess profile: 8 m baseline with a 12 m indentation (>= 2.5 m deep, >= 4 m wide)
    prof = np.array([8.0, 8.0, 8.0, 12.0, 12.0, 12.0, 8.0, 8.0], dtype=np.float64)
    assert _count_setback_recesses_from_profile(prof, step_m=2.0) == 1


def test_1d_barcode_dtw_localizes_exact_10m_subsegment() -> None:
    h, w = 256, 256
    before = np.full((h, w, 3), 130, dtype=np.uint8)
    after = before.copy()
    # Left canopy trees across upper half + localized construction on right side around +20..+35 m
    after[20:140, 105:122] = (25, 190, 40)  # left curb ExG
    after[55:85, 145:175] = (230, 140, 55)  # localized right-side construction

    bc = build_candidate_spatial_barcode(
        35.7800,
        51.4200,
        az_deg=0.0,
        length_m=100.0,
        epochs={"esri_2025": after, "wb_2024": before},
        buildings_parquet=None,
        step_m=5.0,
        radius_m=65.0,
    )
    assert bc["barcode"].shape[1] == 6
    assert len(bc["station_lats"]) == len(bc["barcode"])

    # Ordered video sequence matching left canopy + right construction
    video_seq = np.array(
        [
            [0.5, 0.5, 0.8, 0.0, 0.1, 0.0],
            [0.5, 0.5, 0.9, 0.0, 0.9, 0.0],
            [0.5, 0.5, 0.8, 0.0, 0.8, 0.0],
        ],
        dtype=np.float32,
    )
    dtw = match_sequence_dtw(video_seq, bc["barcode"], bc["station_lats"], bc["station_lons"], bc["stations_m"])
    assert dtw["seq_match_score"] > 0.65
    # Localized right construction at y in [55..85] corresponds to +20..+37 m uphill
    assert dtw["best_offset_m"] > 0.0
    assert dtw["best_lat"] > 35.7800


def test_pareto_rrf_pool_prevents_starvation() -> None:
    rows = []
    for i in range(40):
        rows.append(
            {
                "feature_id": f"f_{i}",
                "s_micro": 0.90 - 0.01 * i,
                "wb_right_change": 0.99 if i == 35 else (0.70 - 0.01 * i),
                "s_micro_topology": 0.95 if i == 38 else 0.40,
            }
        )
    df = pd.DataFrame(rows)
    pool = build_pareto_rrf_finalist_pool(df, max_pool=30, top_micro=12, top_wb=12, top_topo=10)
    assert len(pool) <= 30
    fids = set(pool["feature_id"])
    # f_35 (top wb_right_change) and f_38 (top micro_topology) must NOT be starved
    assert "f_35" in fids
    assert "f_38" in fids


def test_filter_street_facing_keyframes_rejects_blur_flare_and_skin() -> None:
    # 1. Blurry uniform frame
    blur = np.full((180, 240, 3), 90, dtype=np.uint8)
    # 2. Blown flare frame
    flare = np.full((180, 240, 3), 252, dtype=np.uint8)
    # 3. Skin-tone close-up frame (low architectural edges)
    skin = np.full((180, 240, 3), (125, 155, 210), dtype=np.uint8)
    # 4. Crisp street-facing frame (buildings + road edges)
    street = np.full((180, 240, 3), 40, dtype=np.uint8)
    for x in range(15, 230, 22):
        cv2.rectangle(street, (x, 20), (x + 14, 120), (200, 200, 200), 2)
    cv2.line(street, (0, 140), (240, 140), (230, 230, 230), 2)

    res = filter_street_facing_keyframes([blur, flare, skin, street])
    assert res["n_input"] == 4
    assert res["n_accepted"] == 1
    assert res["accepted_indices"] == [3]
    assert res["n_rejected"] == 3


def test_hardened_outdoor_classifier_rejects_screenshot_bedroom_and_cgi() -> None:
    # 1. Mobile UI screenshot (white top status bar + white bottom Android nav bar)
    shot = np.zeros((240, 320, 3), dtype=np.uint8)
    shot[:18, :, :] = (245, 245, 245)
    shot[18:218, :, :] = (220, 160, 80)
    shot[218:, :, :] = (245, 245, 245)
    r_shot = classify_outdoor_exterior(shot)
    assert r_shot["is_outdoor_exterior"] is False
    assert r_shot["is_mobile_ui_screenshot"] is True

    # 2. Bedroom with neutral ceiling + warm walls/bed (bot_v ~55)
    bed = np.full((240, 320, 3), (120, 145, 185), dtype=np.uint8)
    bed[:36, :, :] = (195, 195, 195)
    bed[160:, :, :] = (45, 55, 70)
    r_bed = classify_outdoor_exterior(bed)
    assert r_bed["is_outdoor_exterior"] is False
    assert r_bed["is_indoor_room"] is True

    # 3. Real outdoor facade with blue sky + masonry edges still passes
    out = np.zeros((240, 320, 3), dtype=np.uint8)
    out[:80, :, :] = (230, 165, 80)
    out[80:165, :, :] = (135, 145, 155)
    for x in range(15, 300, 28):
        cv2.rectangle(out, (x, 90), (x + 18, 155), (210, 205, 195), 2)
    out[165:, :, :] = (45, 45, 50)
    assert classify_outdoor_exterior(out)["is_outdoor_exterior"] is True


def test_anti_collapse_5d_gate_neutralizes_unverified_and_collapsed_scores() -> None:
    df = pd.DataFrame(
        [
            {"feature_id": "a", "pre_stage5_rank": 1, "n_right_parcels": 2, "n_left_parcels": 2, "canopy_left_edge": 0.4, "canopy_right_edge": 0.1, "best_geom_inliers": 5, "best_inlier_ratio": 0.10, "llr_prior": 0.2, "llr_5a": 0.3, "llr_5b": 0.2, "llr_5c": 0.1, "llr_5d": 0.45, "llr_5e": 0.1, "stage5_total_llr": 1.35, "stage5_score": 0.794},
            {"feature_id": "b", "pre_stage5_rank": 2, "n_right_parcels": 2, "n_left_parcels": 2, "canopy_left_edge": 0.4, "canopy_right_edge": 0.1, "best_geom_inliers": 20, "best_inlier_ratio": 0.30, "llr_prior": 0.1, "llr_5a": 0.2, "llr_5b": 0.2, "llr_5c": 0.1, "llr_5d": 0.45, "llr_5e": 0.1, "stage5_total_llr": 1.15, "stage5_score": 0.759},
            {"feature_id": "c", "pre_stage5_rank": 3, "n_right_parcels": 2, "n_left_parcels": 2, "canopy_left_edge": 0.4, "canopy_right_edge": 0.1, "best_geom_inliers": 22, "best_inlier_ratio": 0.32, "llr_prior": 0.1, "llr_5a": 0.1, "llr_5b": 0.2, "llr_5c": 0.1, "llr_5d": 0.45, "llr_5e": 0.1, "stage5_total_llr": 1.05, "stage5_score": 0.740},
        ]
    )
    fixed, meta = check_and_neutralize_5d_collapse(df)
    assert meta["collapsed"] is True
    assert float(fixed["llr_5d"].abs().sum()) == 0.0
    qa = audit_stage5_finalists(fixed)
    assert qa.passed is True


def test_oracle_free_isolation_in_production_package() -> None:
    root = Path(__file__).resolve().parents[1] / "sina_osint"
    py_files = list(root.rglob("*.py"))
    assert len(py_files) > 5
    for p in py_files:
        txt = p.read_text(encoding="utf-8")
        assert "benchmark.oracle" not in txt, f"Oracle import leak in {p}"
        if p.name == "cli.py":
            # cli.py has an explicit `benchmark` subcommand; `solve()` before it must remain oracle-free
            pre_bench = txt.split("def benchmark(")[0]
            assert "oracle.py" not in pre_bench, "Oracle reference leak in cli.py solve path"
        else:
            assert "oracle.py" not in txt, f"Oracle reference leak in {p}"


def test_same_provider_parcel_construction_ignores_cross_provider_noise() -> None:
    h, w = 256, 256
    wb_before = np.full((h, w, 3), 130, dtype=np.uint8)
    esri_after = wb_before.copy()
    esri_after[55:110, 140:175] = (230, 140, 55)  # single localized lot on right
    # Noisy cross-provider bing_19 shifted globally by +55
    bing_noisy = np.clip(wb_before.astype(np.int32) + 55, 0, 255).astype(np.uint8)

    res = score_parcel_level_construction(
        35.78,
        51.42,
        0.0,
        {"esri_2025": esri_after, "wb_2024": wb_before, "bing_19": bing_noisy},
        buildings_parquet=None,
    )
    # Because wb_2024 is used instead of bing_19, neighborhood roof delta stays low and concentration > 2.0
    assert res["median_neighborhood_roof_delta"] < 15.0
    assert res["lot_concentration_ratio"] > 2.0


def test_dtw_contrast_separates_true_vs_mirrored_alley() -> None:
    # True alley: left canopy + right construction; Mirrored alley: right canopy + left construction
    M = 12
    true_bc = np.zeros((M, 6), dtype=np.float32)
    true_bc[:, 0] = 0.4
    true_bc[:, 1] = 0.6
    true_bc[:, 2] = 0.85  # left canopy
    true_bc[4:8, 4] = 0.90  # right construction

    mirrored_bc = np.zeros((M, 6), dtype=np.float32)
    mirrored_bc[:, 0] = 0.6
    mirrored_bc[:, 1] = 0.4
    mirrored_bc[:, 3] = 0.85  # right canopy
    mirrored_bc[4:8, 5] = 0.90  # left construction

    video_seq = np.array(
        [
            [0.4, 0.6, 0.85, 0.0, 0.1, 0.0],
            [0.4, 0.6, 0.85, 0.0, 0.9, 0.0],
            [0.4, 0.6, 0.85, 0.0, 0.8, 0.0],
        ],
        dtype=np.float32,
    )
    lats = np.linspace(35.780, 35.781, M)
    lons = np.full(M, 51.420)
    d_true = match_sequence_dtw(video_seq, true_bc, lats, lons)
    d_mir = match_sequence_dtw(video_seq, mirrored_bc, lats, lons)
    assert d_true["seq_match_score"] - d_mir["seq_match_score"] >= 0.15


def test_dtw_stay_penalty_forces_sequence_progression() -> None:
    M = 10
    bc = np.zeros((M, 6), dtype=np.float32)
    bc[:, 0] = 0.4
    bc[:, 1] = 0.6
    bc[:, 2] = np.linspace(0.2, 0.9, M)
    bc[:, 4] = np.linspace(0.1, 0.9, M)

    video_seq = np.stack(
        [
            np.array([0.4, 0.6, 0.25, 0.0, 0.15, 0.0], dtype=np.float32),
            np.array([0.4, 0.6, 0.50, 0.0, 0.45, 0.0], dtype=np.float32),
            np.array([0.4, 0.6, 0.75, 0.0, 0.75, 0.0], dtype=np.float32),
            np.array([0.4, 0.6, 0.90, 0.0, 0.90, 0.0], dtype=np.float32),
        ]
    )
    lats = np.linspace(35.780, 35.781, M)
    lons = np.full(M, 51.420)
    dtw = match_sequence_dtw(video_seq, bc, lats, lons)
    assert dtw["best_end_idx"] > dtw["best_start_idx"]


def test_pareto_rrf_pool_filters_non_bilateral_flat_and_wide_roads() -> None:
    rows = []
    # 5 invalid roads (0-building / flat 0.2% / wide 40m) with high s_micro
    for i in range(5):
        rows.append(
            {
                "feature_id": f"bad_{i}",
                "s_micro": 0.99,
                "wb_right_change": 0.99,
                "s_micro_topology": 0.99,
                "buildings_left": 0 if i < 2 else 2,
                "buildings_right": 1 if i < 2 else 2,
                "mean_grade_pct": 0.2 if i == 2 else 5.0,
                "canyon_width_m": 40.0 if i >= 3 else 15.0,
            }
        )
    # 10 valid bilateral sloped alleys
    for i in range(10):
        rows.append(
            {
                "feature_id": f"good_{i}",
                "s_micro": 0.65 - 0.01 * i,
                "wb_right_change": 0.80,
                "s_micro_topology": 0.70,
                "buildings_left": 3,
                "buildings_right": 3,
                "mean_grade_pct": 5.0,
                "canyon_width_m": 15.0,
            }
        )
    pool = build_pareto_rrf_finalist_pool(pd.DataFrame(rows), max_pool=10)
    fids = set(pool["feature_id"])
    assert len(pool) == 10
    assert all(f.startswith("good_") for f in fids)
