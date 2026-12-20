"""Unit tests for sina_osint.core.qa_gate and self-healing QA repair loop."""

from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from sina_osint.core.qa_gate import (
    audit_multitemporal_diff,
    audit_street_captures,
    audit_terrain_candidates,
    run_with_qa_repair,
)


def _make_valid_terrain_df() -> pd.DataFrame:
    rows = []
    # 15 candidates >= 250m apart, spanning [3.5%, 9.5%] with bilateral buildings >= 2
    for i in range(15):
        grade = 3.5 + (i * 0.4)
        rows.append(
            {
                "lat": 35.75 + i * 0.003,
                "lon": 51.40 + (i % 3) * 0.004,
                "mean_grade_pct": grade,
                "buildings_left": 3,
                "buildings_right": 4,
            }
        )
    return pd.DataFrame(rows)


def test_audit_terrain_candidates_catches_all_failures() -> None:
    df = _make_valid_terrain_df()
    assert audit_terrain_candidates(df, min_sep_m=150.0).passed is True

    # 1. Fail when 0% in [3.0, 6.0)
    df_steep = df.copy()
    df_steep["mean_grade_pct"] = 8.5
    rep_steep = audit_terrain_candidates(df_steep, min_sep_m=150.0)
    assert rep_steep.passed is False
    assert any(c.name == "moderate_grade_band_3_to_6pct>0" and not c.passed for c in rep_steep.checks)

    # 2. Fail when bilateral enclosure < 2
    df_open = df.copy()
    df_open.loc[0, "buildings_left"] = 1
    rep_open = audit_terrain_candidates(df_open, min_sep_m=150.0)
    assert rep_open.passed is False
    assert any(c.name == "bilateral_canyon_>=2_each_side" and not c.passed for c in rep_open.checks)

    # 3. Fail when duplicate < 150m
    df_dup = df.copy()
    df_dup.loc[1, "lat"] = df_dup.loc[0, "lat"] + 0.0001
    df_dup.loc[1, "lon"] = df_dup.loc[0, "lon"]
    rep_dup = audit_terrain_candidates(df_dup, min_sep_m=150.0)
    assert rep_dup.passed is False
    assert any(c.name == "spatial_dedup>=150m" and not c.passed for c in rep_dup.checks)


def test_audit_multitemporal_diff() -> None:
    df = pd.DataFrame(
        {
            "right_change_score": [12.0, 28.0, 44.0],
            "shadow_masked_frac": [0.15, 0.22, 0.18],
            "s2_ndbi_bsi_change": [0.1, 0.3, 0.6],
        }
    )
    assert audit_multitemporal_diff(df, {"esri_src_date": {"src_date": None}}).passed is False
    assert audit_multitemporal_diff(df, {"esri_src_date": {"src_date": "20251121"}}).passed is True


def test_audit_street_captures_anti_spinner_and_fallback(tmp_path: Path) -> None:
    # Synthetic uniform blue/purple loading gradient -> must FAIL anti_spinner_gate
    spinner = np.zeros((240, 320, 3), dtype=np.uint8)
    spinner[:, :, 0] = 200
    spinner[:, :, 2] = 120
    sp_path = tmp_path / "spinner.png"
    cv2.imwrite(str(sp_path), spinner)

    rep_spin = audit_street_captures(
        [
            {
                "ok": True,
                "crop_path": str(sp_path),
                "snapped_dist_m": 40.0,
                "recomputed_bearing_deg": 180.0,
                "loading_detected": False,
            }
        ],
        [],
    )
    assert rep_spin.passed is False
    assert any(c.name == "anti_spinner_gate" and not c.passed for c in rep_spin.checks)

    # Synthetic textured street image -> PASS
    street = np.full((240, 320, 3), 80, dtype=np.uint8)
    for x in range(20, 300, 30):
        cv2.rectangle(street, (x, 40), (x + 20, 200), (220, 210, 190), 2)
    cv2.line(street, (0, 180), (320, 180), (255, 255, 255), 3)
    st_path = tmp_path / "street.png"
    cv2.imwrite(str(st_path), street)

    rep_ok = audit_street_captures(
        [
            {
                "ok": True,
                "crop_path": str(st_path),
                "snapped_dist_m": 45.0,
                "recomputed_bearing_deg": 92.0,
                "loading_detected": False,
            }
        ],
        [],
    )
    assert rep_ok.passed is True

    # Missing 360 (0/N street views) MUST FAIL has_live_street_capture even with valid facade
    divar_path = tmp_path / "divar_01.jpg"
    # Create outdoor-like image (blue sky top + dark asphalt bottom + textured facade)
    outdoor = np.zeros((240, 320, 3), dtype=np.uint8)
    outdoor[:80, :, :] = (230, 170, 90)  # vivid blue sky in BGR
    outdoor[80:160, :, :] = (130, 140, 150)
    for x in range(20, 300, 30):
        cv2.rectangle(outdoor, (x, 85), (x + 20, 155), (210, 200, 190), 2)
    outdoor[160:, :, :] = (50, 50, 55)  # dark asphalt
    cv2.line(outdoor, (0, 165), (320, 165), (200, 200, 200), 2)
    cv2.imwrite(str(divar_path), outdoor)

    rep_403 = audit_street_captures(
        [{"ok": False, "source": "neshan_blocked_403", "crop_path": "", "loading_detected": False}],
        [{"local_path": str(divar_path), "neighborhood": "سعادت آباد"}],
    )
    assert rep_403.passed is False
    assert any(c.name == "has_live_street_capture" and not c.passed for c in rep_403.checks)

    # Generic "تهران" facade MUST FAIL facade_neighborhood_specific
    rep_gen = audit_street_captures(
        [{"ok": True, "crop_path": str(st_path), "snapped_dist_m": 30.0, "recomputed_bearing_deg": 90.0, "loading_detected": False}],
        [{"local_path": str(divar_path), "neighborhood": "تهران"}],
    )
    assert rep_gen.passed is False
    assert any(c.name == "facade_neighborhood_specific" and not c.passed for c in rep_gen.checks)

    # Indoor warm living-room facade MUST FAIL facade_outdoor_exterior_gate
    indoor_path = tmp_path / "indoor_living.jpg"
    indoor = np.full((240, 320, 3), (120, 165, 210), dtype=np.uint8)  # warm beige BGR
    cv2.rectangle(indoor, (40, 90), (280, 180), (90, 120, 160), 2)
    cv2.imwrite(str(indoor_path), indoor)
    rep_in = audit_street_captures(
        [{"ok": True, "crop_path": str(st_path), "snapped_dist_m": 30.0, "recomputed_bearing_deg": 90.0, "loading_detected": False}],
        [{"local_path": str(indoor_path), "neighborhood": "سعادت آباد"}],
    )
    assert rep_in.passed is False
    assert any(c.name == "facade_outdoor_exterior_gate" and not c.passed for c in rep_in.checks)

    # Valid live street capture + valid outdoor neighborhood facade -> PASS
    rep_all_ok = audit_street_captures(
        [{"ok": True, "crop_path": str(st_path), "snapped_dist_m": 30.0, "recomputed_bearing_deg": 90.0, "loading_detected": False}],
        [{"local_path": str(divar_path), "neighborhood": "سعادت آباد"}],
    )
    assert rep_all_ok.passed is True


def test_run_with_qa_repair_self_heals() -> None:
    def stage_fn(cycle: int, hints: list[str]) -> pd.DataFrame:
        df = _make_valid_terrain_df()
        if cycle == 1:
            df["mean_grade_pct"] = 9.0  # fails moderate band on cycle 1
        return df

    _, report, history = run_with_qa_repair(
        stage_fn,
        lambda d: audit_terrain_candidates(d, min_sep_m=150.0),
        max_cycles=3,
    )
    assert report.passed is True
    assert len(history) == 2
