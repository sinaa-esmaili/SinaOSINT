"""Offline-safe unit tests for SinaOSINT v5.3.0 visual prior, CLIP router, recovery & OSM failover."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from sina_osint.core.auto_pipeline import (
    _annotate_cross_modal_agreement,
    _evaluate_board_verdict,
    _visual_prior_to_candidates,
)
from sina_osint.core.entity_grounder import (
    _overpass_post_with_mirrors,
    ground_ocr_entities_overpass,
)
from sina_osint.core.horizon_matcher import analyze_horizon_scene
from sina_osint.core.scene_router import classify_scene_zeroshot
from sina_osint.core.self_diagnostics import (
    SIG_HIGH_CROSS_MODAL_CONFLICT,
    SIG_HIGH_VISUAL_ENTROPY,
    SIG_LOW_SNR_BLUR,
    SIG_OVERPASS_TIMEOUT_OR_EMPTY,
    SIG_ZERO_OCR_TOKENS,
    diagnose_pipeline_state,
    run_adaptive_recovery,
)
from sina_osint.core.visual_prior import predict_visual_prior, predict_visual_prior_ensemble


def test_visual_prior_offline_fallback_when_model_missing(tmp_path: Path) -> None:
    """Missing model directory must gracefully fall back offline without crashing."""
    img = np.full((128, 128, 3), 120, dtype=np.uint8)
    res = predict_visual_prior(img, model_dir=tmp_path / "no_model")
    assert res["ok"] is False
    assert res["backend"] == "offline_fallback"
    assert res["is_high_entropy"] is True
    assert res["clusters"] == []

    ens = predict_visual_prior_ensemble([img, img], model_dir=tmp_path / "no_model")
    assert ens["ok"] is False
    assert ens["backend"] == "offline_fallback"


def test_clip_scene_offline_fallback_when_model_missing(tmp_path: Path) -> None:
    """Missing CLIP scene model directory must return offline_fallback cleanly."""
    img = np.full((128, 128, 3), 150, dtype=np.uint8)
    res = classify_scene_zeroshot(img, model_dir=tmp_path / "no_clip")
    assert res["ok"] is False
    assert res["backend"] == "offline_fallback"
    assert res["top_class"] is None


def test_self_diagnostics_detects_all_failure_signatures() -> None:
    flags = diagnose_pipeline_state(
        scene_type="street_level",
        ocr_items=[],
        degradation={"heavy_blur": True, "moderate_blur": False, "max_blockiness": 1.4},
        visual_prior={
            "ok": True,
            "is_high_entropy": True,
            "clusters": [{"lat": 48.8566, "lon": 2.3522}],
        },
        entity_diag={"n_queries": 2, "n_raw_hits": 0, "errors": ["timeout"]},
        ocr_candidates=[{"lat": 35.6892, "lon": 51.3890, "ambiguous": False}],
    )
    assert SIG_ZERO_OCR_TOKENS in flags
    assert SIG_LOW_SNR_BLUR in flags
    assert SIG_OVERPASS_TIMEOUT_OR_EMPTY in flags
    assert SIG_HIGH_VISUAL_ENTROPY in flags
    assert SIG_HIGH_CROSS_MODAL_CONFLICT in flags


def test_self_diagnostics_recovery_skips_decoy_safely(tmp_path: Path) -> None:
    img_p = tmp_path / "decoy.jpg"
    import cv2

    cv2.imwrite(str(img_p), np.full((160, 160, 3), 130, dtype=np.uint8))
    out = run_adaptive_recovery(
        img_path=img_p,
        scene_type="low_signal_unsolvable",
        flags=[SIG_ZERO_OCR_TOKENS, SIG_HIGH_VISUAL_ENTROPY],
        ocr_items=[],
        visual_prior={"ok": False, "is_high_entropy": True, "clusters": []},
        ocr_candidates=[],
        enable_network=False,
        enable_visual_prior=False,
        run_ocr=False,
    )
    assert out["recovered"] is False
    assert out["recovery_actions"] == []


def test_cross_modal_agreement_and_calibration_gates() -> None:
    vp_high = {
        "ok": True,
        "is_high_entropy": True,
        "spatial_dispersion_km": 900.0,
        "top1_cluster_prob": 0.08,
        "clusters": [{"lat": 48.8566, "lon": 2.3522, "cluster_prob": 0.08}],
    }
    vp_cands_high = _visual_prior_to_candidates(vp_high)
    verdict_high = _evaluate_board_verdict(
        case_id="decoy_test",
        media_paths=[],
        candidates=vp_cands_high,
        degradation={"lr_scale": 1.0, "heavy_blur": False},
        scene_type="street_level",
        visual_prior=vp_high,
    )
    assert verdict_high["verdict"] == "ABSTAIN"

    # Tight, low-entropy visual prior emits calibrated SHORTLIST (disp <= 5 km)
    vp_tight = {
        "ok": True,
        "is_high_entropy": False,
        "spatial_dispersion_km": 2.5,
        "top1_cluster_prob": 0.82,
        "peak_sim": 0.45,
        "clusters": [{"lat": 48.8584, "lon": 2.2945, "cluster_prob": 0.82}],
    }
    vp_cands_tight = _visual_prior_to_candidates(
        vp_tight,
        landmark_snap=[{"lat": 48.8584, "lon": 2.2945, "label": "Eiffel Tower", "dist_to_prior_m": 45.0}],
    )
    verdict_tight = _evaluate_board_verdict(
        case_id="landmark_test",
        media_paths=[],
        candidates=vp_cands_tight,
        degradation={"lr_scale": 1.0, "heavy_blur": False},
        scene_type="street_level",
        visual_prior=vp_tight,
    )
    assert verdict_tight["verdict"] == "SHORTLIST"
    assert verdict_tight["top3"][0]["source"] == "overpass_landmark"

    # Cross-modal agreement boost
    ocr_cands = [
        {"lat": 48.8600, "lon": 2.3000, "label": "Champ de Mars", "source": "nominatim", "n_clues": 1, "score": 0.62, "raw_lr": 4.0, "ambiguous": False}
    ]
    _annotate_cross_modal_agreement(ocr_cands, vp_tight, agree_km=35.0)
    assert ocr_cands[0].get("cross_modal_agreed") is True
    assert ocr_cands[0]["n_clues"] >= 2
    assert ocr_cands[0]["score"] >= 0.78


def test_overpass_mirror_failover_monkeypatched(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_post(url: str, data: dict[str, Any] | None = None, headers: dict[str, str] | None = None, timeout: float = 10.0, verify: Any = None) -> Any:
        calls.append(url)
        resp = MagicMock()
        if len(calls) < 3:
            resp.status_code = 504
            resp.json.return_value = {}
        else:
            resp.status_code = 200
            resp.json.return_value = {
                "elements": [
                    {"lat": 48.8584, "lon": 2.2945, "tags": {"name": "Tour Eiffel", "name:en": "Eiffel Tower"}}
                ]
            }
        return resp

    import requests

    monkeypatch.setattr(requests, "post", fake_post)
    mirrors = ["https://m1.invalid/api", "https://m2.invalid/api", "https://m3.invalid/api"]
    data = _overpass_post_with_mirrors("[out:json];node(1);", mirrors=mirrors)
    assert data is not None
    assert len(calls) == 3

    out = ground_ocr_entities_overpass(
        [{"normalized": "Eiffel Tower", "score": 0.9}],
        bbox="2.20,48.80,2.40,48.90",
        mirrors=mirrors,
    )
    assert out["n_raw_hits"] == 1
    assert out["candidates"][0]["source"] == "overpass"


def test_horizon_matcher_with_visual_prior(tmp_path: Path) -> None:
    import cv2

    img = np.zeros((240, 360, 3), dtype=np.uint8)
    img[:100, :] = (230, 215, 195)
    img[100:, :] = (60, 70, 65)
    p = tmp_path / "mtn.jpg"
    cv2.imwrite(str(p), img)

    # High-entropy visual prior stays unconstrained -> has_visual_prior False
    r_hi = analyze_horizon_scene(
        p,
        visual_prior={"ok": True, "is_high_entropy": True, "clusters": [{"lat": 35.9, "lon": 52.1}]},
        enable_network=False,
    )
    assert r_hi["summary"]["has_visual_prior"] is False
    assert r_hi["summary"]["unconstrained_global_horizon"] is True

    # Low-entropy visual prior counts as regional prior
    r_lo = analyze_horizon_scene(
        p,
        visual_prior={"ok": True, "is_high_entropy": False, "clusters": [{"lat": 46.5, "lon": 7.9}]},
        enable_network=False,
    )
    assert r_lo["summary"]["has_visual_prior"] is True
    assert r_lo["summary"]["unconstrained_global_horizon"] is False


def test_v53_rtl_fix_and_mixed_script_noise_filter() -> None:
    """BUG-V53-02 / BUG-V53-03: reverse visual-LTR Arabic/Persian tokens and reject mixed garbage."""
    from sina_osint.core.scene_router import _fix_rtl_if_reversed, _is_meaningful_ocr_token

    assert _fix_rtl_if_reversed("ریبکریما", "paddleocr_arabic_onnx") == "امیرکبیر"
    assert _fix_rtl_if_reversed("PATISSERIE", "rapidocr_default") == "PATISSERIE"
    assert not _is_meaningful_ocr_token("X区区")
    assert not _is_meaningful_ocr_token("K岛山")
    assert _is_meaningful_ocr_token("امیرکبیر")
    assert _is_meaningful_ocr_token("PATISSERIE")
    assert _is_meaningful_ocr_token("神田")


def test_v53_mountain_horizon_requires_corroboration_for_shortlist() -> None:
    """BUG-V53-07: bare mountain_rural_horizon with visual prior only must ABSTAIN."""
    vp_tight = {
        "ok": True,
        "is_high_entropy": False,
        "spatial_dispersion_km": 0.0,
        "top1_cluster_prob": 0.66,
        "clusters": [{"lat": 35.95, "lon": 52.10, "cluster_prob": 0.66}],
    }
    vp_cands = _visual_prior_to_candidates(vp_tight)
    verdict = _evaluate_board_verdict(
        case_id="mtn_test",
        media_paths=[],
        candidates=vp_cands,
        degradation={"lr_scale": 1.0, "heavy_blur": False},
        scene_type="mountain_rural_horizon",
        visual_prior=vp_tight,
    )
    assert verdict["verdict"] == "ABSTAIN"


def test_v53_multiphoto_folder_fusion_offline(tmp_path: Path) -> None:
    """Deep Wave C: multi-photo folder auto pipeline filters decoys and writes outputs."""
    import cv2
    from sina_osint.core.auto_pipeline import run_auto_geolocation

    folder = tmp_path / "case_folder"
    folder.mkdir()
    img1 = np.zeros((240, 320, 3), dtype=np.uint8)
    img1[:90, :] = (230, 215, 195)
    img1[90:, :] = (70, 80, 90)
    img2 = np.full((240, 320, 3), 180, dtype=np.uint8)
    cv2.imwrite(str(folder / "01_view.jpg"), img1)
    cv2.imwrite(str(folder / "02_wall.jpg"), img2)

    out_dir = tmp_path / "out_folder"
    res = run_auto_geolocation(
        sorted(folder.glob("*.jpg")),
        out_dir=out_dir,
        run_ocr=False,
        enable_network=False,
        enable_visual_prior=False,
    )
    assert len(res["scenes"]) == 2
    assert (out_dir / "result.json").is_file()
    assert (out_dir / "top3.csv").is_file()


def test_v53_visual_prior_dispersed_gt_5km_stays_abstain() -> None:
    """Wave A2: visual-prior-only candidate with dispersion > 5 km must ABSTAIN (matches SHORTLIST <=5km contract)."""
    vp_mid = {
        "ok": True,
        "is_high_entropy": False,
        "spatial_dispersion_km": 13.1,
        "top1_cluster_prob": 0.97,
        "peak_sim": 0.47,
        "clusters": [{"lat": 35.69, "lon": 139.77, "cluster_prob": 0.97}],
    }
    vp_cands = _visual_prior_to_candidates(vp_mid)
    verdict = _evaluate_board_verdict(
        case_id="disp_test",
        media_paths=[],
        candidates=vp_cands,
        degradation={"lr_scale": 1.0, "heavy_blur": False},
        scene_type="street_level",
        visual_prior=vp_mid,
    )
    assert verdict["verdict"] == "ABSTAIN"


def test_v53_tta_offline_fallback(tmp_path: Path) -> None:
    from sina_osint.core.visual_prior import predict_visual_prior_tta

    img = np.full((128, 128, 3), 140, dtype=np.uint8)
    out = predict_visual_prior_tta(img, model_dir=tmp_path / "missing")
    assert out["ok"] is False
    assert out["backend"] == "offline_fallback"


def test_v53_moderate_blur_requires_high_consensus_for_vp_only_shortlist() -> None:
    """Blurry image with visual-prior-only p1=0.77 must ABSTAIN; p1=0.98 sharp peak passes."""
    vp_77 = {
        "ok": True,
        "is_high_entropy": False,
        "spatial_dispersion_km": 0.6,
        "top1_cluster_prob": 0.77,
        "peak_sim": 0.47,
        "clusters": [{"lat": 37.98, "lon": 23.73, "cluster_prob": 0.77}],
    }
    res_blur = _evaluate_board_verdict(
        case_id="blur_77",
        media_paths=[],
        candidates=_visual_prior_to_candidates(vp_77),
        degradation={"lr_scale": 0.72, "heavy_blur": False, "moderate_blur": True},
        scene_type="rooftop_panoramic",
        visual_prior=vp_77,
    )
    assert res_blur["verdict"] == "ABSTAIN"

    vp_98 = {
        "ok": True,
        "is_high_entropy": False,
        "spatial_dispersion_km": 0.1,
        "top1_cluster_prob": 0.98,
        "peak_sim": 0.40,
        "clusters": [{"lat": 48.85, "lon": 2.29, "cluster_prob": 0.98}],
    }
    res_strong = _evaluate_board_verdict(
        case_id="blur_98",
        media_paths=[],
        candidates=_visual_prior_to_candidates(vp_98),
        degradation={"lr_scale": 0.72, "heavy_blur": False, "moderate_blur": True},
        scene_type="selfie_with_background",
        visual_prior=vp_98,
    )
    assert res_strong["verdict"] == "SHORTLIST"


def test_v53_cli_auto_mode_smoke_and_playbook_hygiene(tmp_path: Path) -> None:
    """Verify CLI --mode auto executes cleanly offline and agent playbooks exist without GT leakage."""
    import subprocess
    import sys
    import cv2

    img_p = tmp_path / "blank.jpg"
    cv2.imwrite(str(img_p), np.full((120, 160, 3), 180, dtype=np.uint8))
    out_dir = tmp_path / "cli_out"
    proc = subprocess.run(
        [sys.executable, "-m", "sina_osint", "solve", "--mode", "auto", "--input", str(img_p), "--out-dir", str(out_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"CLI auto failed: {proc.stderr}"
    assert (out_dir / "result.json").is_file()
    assert (out_dir / "top3.csv").is_file()

    # Check playbooks exist and contain zero raw GT strings
    for rel in ("AGENTS.md", "CLAUDE.md", "docs/AGENT_PLAYBOOK.md"):
        p = Path(rel)
        assert p.is_file(), f"Missing playbook: {rel}"
        txt = p.read_text(encoding="utf-8")
        assert "35.76" not in txt and "51.39" not in txt
        assert "SinaOSINT_BlindOracle" not in txt
