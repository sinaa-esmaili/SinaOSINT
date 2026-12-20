"""Deterministic offline unit tests for SinaOSINT v6.4.0 release hygiene & modularization."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest
from typer.testing import CliRunner

import sina_osint
from sina_osint.cli import app
from sina_osint.core.auto_pipeline import _annotate_cross_modal_agreement, _evaluate_board_verdict
from sina_osint.core.entity_grounder import _is_junk_ocr_query, _select_ranked_queries
from sina_osint.core.regional_cues import (
    AREA_CODE_REGISTRY,
    CITY_NAME_BBOXES,
    _CITY_NAME_PATTERNS,
    extract_regional_cues,
    list_registered_regions,
    load_regional_cue_pack,
)
from sina_osint.core.self_diagnostics import SIG_ZERO_OCR_TOKENS, run_adaptive_recovery
from sina_osint.core.visual_index import (
    VisualReferenceIndex,
    _is_excluded_source_id,
    compute_nonlocal_hubness,
)


def _write_synthetic_pack(path: Path, lats: list[float], lons: list[float], embeds: np.ndarray, prefix: str = "s") -> None:
    n = len(lats)
    np.savez_compressed(
        path,
        lat=np.asarray(lats, dtype=np.float32),
        lon=np.asarray(lons, dtype=np.float32),
        embed=np.asarray(embeds, dtype=np.float16),
        city_label=np.asarray([f"City{i}" for i in range(n)], dtype=str),
        source_id=np.asarray([f"wm:{prefix}{i}|File:{prefix}{i}.jpg" for i in range(n)], dtype=str),
    )


@pytest.mark.parametrize("n_items", [1, 2, 5])
def test_v2v_tiny_packs_no_nan_or_index_error(tmp_path: Path, n_items: int) -> None:
    rng = np.random.default_rng(42 + n_items)
    embs = rng.normal(size=(n_items, 64)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    lats = [35.6 + 0.1 * i for i in range(n_items)]
    lons = [51.3 + 0.1 * i for i in range(n_items)]
    _write_synthetic_pack(tmp_path / f"tiny_{n_items}.npz", lats, lons, embs)

    idx = VisualReferenceIndex(indices_dir=tmp_path)
    out = idx.query_embedding(embs[0], top_k=20)
    assert out["ok"] is True
    assert out["n_indexed"] == n_items
    assert np.isfinite(out["top1_sim"])
    assert np.isfinite(out["runner_up_sim"])
    assert np.isfinite(out["v2v_margin"])
    assert isinstance(out["confident"], bool)


def test_v2v_all_local_pack_and_zero_k_neighbors(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 20
    embs = rng.normal(size=(n, 32)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    # All 20 items clustered within ~200 m (zero non-local > 5 km neighbors)
    lats = [35.6892 + 0.0002 * i for i in range(n)]
    lons = [51.3890 + 0.0002 * i for i in range(n)]
    _write_synthetic_pack(tmp_path / "all_local.npz", lats, lons, embs)

    r_gal = compute_nonlocal_hubness(
        np.asarray(lats, dtype=np.float32),
        np.asarray(lons, dtype=np.float32),
        embs,
        k_neighbors=0,
        min_far_km=5.0,
    )
    assert r_gal is not None
    assert r_gal.shape == (n,)
    assert np.isfinite(r_gal).all()
    assert float(np.max(np.abs(r_gal))) == 0.0

    idx = VisualReferenceIndex(indices_dir=tmp_path)
    out = idx.query_embedding(embs[0], top_k=20)
    assert out["ok"] is True
    assert out["n_indexed"] == n
    assert np.isfinite(out["top1_sim"])
    assert np.isfinite(out["v2v_margin"])


def test_exclude_source_ids_exact_and_prefix() -> None:
    excluded = {"wm:29165248", "wm:12345|File:Exact.jpg"}
    assert _is_excluded_source_id("wm:29165248|File:SomePhoto.jpg", excluded) is True
    assert _is_excluded_source_id("wm:29165248", excluded) is True
    assert _is_excluded_source_id("wm:12345|File:Exact.jpg", excluded) is True
    assert _is_excluded_source_id("wm:99999|File:Clean.jpg", excluded) is False
    assert _is_excluded_source_id("", excluded) is False


def test_board_verdict_empty_and_none_inputs() -> None:
    res = _evaluate_board_verdict(
        case_id="empty_case",
        media_paths=[],
        candidates=[],
        degradation={"lr_scale": 1.0, "heavy_blur": False, "moderate_blur": False},
        scene_type="street_level",
        visual_prior=None,
        visual_v2v=None,
    )
    assert res["verdict"] == "ABSTAIN"
    assert res["abstain_reason"] == "no_grounded_candidates"
    assert res["top3"] == []


def test_recovery_steps_1abc_tag_vp_derived_bbox(tmp_path: Path) -> None:
    img_p = tmp_path / "street.jpg"
    Image.new("RGB", (64, 64), (120, 120, 120)).save(img_p)

    vp = {
        "ok": True,
        "is_high_entropy": False,
        "top1_cluster_prob": 0.85,
        "peak_sim": 0.45,
        "spatial_dispersion_km": 10.0,
        "clusters": [{"lat": 35.69, "lon": 51.39, "cluster_prob": 0.85}],
    }
    mock_cand = {
        "lat": 35.691,
        "lon": 51.391,
        "label": "Test Street",
        "source": "nominatim",
        "n_clues": 1,
        "score": 0.72,
        "raw_lr": 4.0,
        "ambiguous": False,
    }
    fake_ocr = [{"text": "خیابان تست", "normalized": "خیابان تست", "score": 0.90, "engine": "mock"}]

    with (
        patch("sina_osint.core.self_diagnostics._tiled_ocr_recovery", return_value=fake_ocr),
        patch("sina_osint.core.self_diagnostics._upscaled_signband_ocr_recovery", return_value=[]),
        patch("sina_osint.core.self_diagnostics._blue_plaque_ocr_recovery", return_value=[]),
        patch("sina_osint.core.entity_grounder.ground_ocr_entities", return_value={"candidates": [dict(mock_cand)]}),
    ):
        rec = run_adaptive_recovery(
            img_path=img_p,
            scene_type="street_level",
            flags=[SIG_ZERO_OCR_TOKENS],
            ocr_items=[],
            visual_prior=vp,
            ocr_candidates=[],
            bbox=None,
            enable_network=True,
            enable_visual_prior=False,
            run_ocr=True,
        )

    assert len(rec["ocr_candidates"]) == 1
    assert rec["ocr_candidates"][0].get("vp_derived_bbox") is True
    orig_score = rec["ocr_candidates"][0]["score"]
    _annotate_cross_modal_agreement(rec["ocr_candidates"], vp, agree_km=35.0, vp_derived_bbox=False)
    assert rec["ocr_candidates"][0]["score"] == orig_score
    assert rec["ocr_candidates"][0].get("cross_modal_agreed") is not True


def test_regional_cues_and_ocr_edge_cases() -> None:
    # Empty, whitespace, punctuation-only, and None OCR fields
    assert extract_regional_cues([])["ok"] is False
    assert extract_regional_cues([{"text": None, "normalized": None}])["ok"] is False
    assert extract_regional_cues([{"text": "   ", "normalized": "--- ... !!!"}])["ok"] is False
    assert _is_junk_ocr_query("--- ... !!!") is True
    assert _select_ranked_queries([{"normalized": None}, {"normalized": "...---!!!"}], max_queries=5) == []

    # Mixed Persian, Arabic-Indic, and ASCII digits
    for code_str in ("۰۲۱-۸۸۷۷۶۶۵۵", "٠٢١-٨٨٧٧٦٦٥٥", "021-88776655"):
        res = extract_regional_cues([{"text": code_str, "normalized": code_str}])
        assert res["ok"] is True
        assert res["country_code"] == "ir"
        assert res["city_name"] == "Tehran"

    # Multi-city mention order-invariance (drops bbox on conflict)
    c1 = extract_regional_cues([{"text": "تهران شیراز", "normalized": "تهران شیراز"}])
    c2 = extract_regional_cues([{"text": "شیراز تهران", "normalized": "شیراز تهران"}])
    assert c1["ok"] is True and c2["ok"] is True
    assert c1["bbox"] is None and c2["bbox"] is None
    assert c1["city_name"] is None and c2["city_name"] is None
    assert c1["cues"] == c2["cues"]


def test_pluggable_regional_cue_pack_and_facade_exports(tmp_path: Path) -> None:
    pack_path = tmp_path / "de_pack.json"
    pack_path.write_text(
        json.dumps(
            {
                "country_code": "de",
                "area_codes": {
                    "030": {
                        "city": "Berlin",
                        "province": "Berlin",
                        "bbox": [13.08, 52.33, 13.76, 52.68],
                    }
                },
                "cities": {
                    "berlin": {
                        "city": "Berlin",
                        "bbox": [13.08, 52.33, 13.76, 52.68],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    try:
        summary = load_regional_cue_pack(pack_path)
        assert summary["country_code"] == "de"
        assert summary["n_area_codes"] == 1
        assert summary["n_cities"] == 1
        assert "de" in list_registered_regions()["countries"]

        hit_code = extract_regional_cues([{"text": "(030) 555-1234", "normalized": "(030) 555-1234"}])
        assert hit_code["ok"] is True
        assert hit_code["country_code"] == "de"
        assert hit_code["city_name"] == "Berlin"

        hit_city = extract_regional_cues([{"text": "Welcome to Berlin", "normalized": "Welcome to Berlin"}])
        assert hit_city["ok"] is True
        assert hit_city["country_code"] == "de"
        assert hit_city["city_name"] == "Berlin"

        # Cross-country city mention conflict must drop both bbox AND country_code
        conflict = extract_regional_cues([{"text": "Tehran Berlin", "normalized": "Tehran Berlin"}])
        assert conflict["bbox"] is None
        assert conflict["city_name"] is None
        assert conflict["country_code"] is None
    finally:
        AREA_CODE_REGISTRY.pop("de", None)
        CITY_NAME_BBOXES.pop("berlin", None)
        _CITY_NAME_PATTERNS.pop("berlin", None)

    # Facade & lazy public package API checks
    assert callable(sina_osint.run_auto_geolocation)
    assert callable(sina_osint.load_regional_cue_pack)
    assert callable(sina_osint.list_registered_regions)
    assert callable(sina_osint.query_visual_reference_index)


def test_cli_offline_and_missing_model_exit_codes(tmp_path: Path) -> None:
    runner = CliRunner()
    img_p = tmp_path / "blank.png"
    Image.new("RGB", (64, 64), (10, 10, 10)).save(img_p)
    empty_models = tmp_path / "no_models"
    empty_models.mkdir()

    # 1. --mode auto --offline returns clean exit 0
    r_auto = runner.invoke(
        app,
        ["solve", "--mode", "auto", "--offline", "--no-ocr", "--input", str(img_p), "--out-dir", str(tmp_path / "out_auto")],
    )
    assert r_auto.exit_code == 0, r_auto.output
    assert "ABSTAIN" in r_auto.output

    # 2. --mode A --city --offline returns clean exit 2 with helpful hint
    r_mode_a = runner.invoke(
        app,
        ["solve", "--mode", "A", "--city", "Tehran", "--offline", "--input", str(img_p), "--out-dir", str(tmp_path / "out_a")],
    )
    assert r_mode_a.exit_code == 2
    assert "--bbox" in r_mode_a.output

    # 3. visual-index build with missing ONNX models returns clean exit 1 (no unhandled traceback)
    r_v2v = runner.invoke(
        app,
        ["visual-index", "build", "--cities", "Tehran", "--model-dir", str(empty_models), "--out-dir", str(tmp_path / "idx")],
    )
    assert r_v2v.exit_code == 1
    assert "sina-osint doctor" in r_v2v.output
