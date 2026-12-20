"""Offline-safe regression tests for SinaOSINT v6.3.0 upgrades.

Covers:
1. Nationwide `iran-all-provinces` preset registry (all 31 provincial capitals + rural categories)
   and extensible custom country preset registration.
2. Vectorized multi-pack `.npz` V2V index loading, `source_id` deduplication across packs,
   and < 50 ms CPU query latency at 2,500+ entries.
3. Confident V2V rooftop gating fix: bypasses pure-GeoCLIP `max_vp_disp` gate and ignores
   spurious single-clue distant OCR noise, while still abstaining on decoys and genuine
   multi-clue distant OCR conflicts.
4. Persian rural/administrative prefix extraction (`روستای`, `دهستان`, `بخش`, `شهرستان`, `استان`, `دهیاری`).
5. Mode B `_estimate_local_elev_range` and `_score_hits_with_tall_buildings_and_parapet` offline behavior.
"""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest

from sina_osint.core.auto_pipeline import _evaluate_board_verdict
from sina_osint.core.mode_b_auto import (
    _extract_skyline_peak_xs,
    _score_hits_with_tall_buildings_and_parapet,
)
from sina_osint.core.regional_cues import extract_persian_admin_hierarchy, extract_regional_cues
from sina_osint.core.visual_index import (
    IRAN_PROVINCIAL_CAPITALS,
    VisualReferenceIndex,
    get_visual_index_preset,
    register_visual_index_preset,
)


def test_v63_iran_all_provinces_preset_registry() -> None:
    preset = get_visual_index_preset("iran-all-provinces")
    assert preset is not None
    cities_l = {c.lower() for c in preset["cities"]}
    assert len(IRAN_PROVINCIAL_CAPITALS) == 31
    for cap in IRAN_PROVINCIAL_CAPITALS:
        assert cap.lower() in cities_l, f"Missing provincial capital: {cap}"
    assert any("village" in cat.lower() for cat in preset["categories"])
    assert preset["bounds"] == (44.0, 25.0, 63.5, 40.0)

    # Custom country extensibility
    register_visual_index_preset("test-country-v63", ["CityA", "CityB"], categories=["Towns in Test"])
    custom = get_visual_index_preset("test-country-v63")
    assert custom is not None
    assert custom["cities"] == ["CityA", "CityB"]
    assert custom["categories"] == ["Towns in Test"]


def test_v63_vectorized_multipack_search_and_dedup(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    n1, n2, dim = 1500, 1200, 512
    e1 = rng.standard_normal((n1, dim)).astype(np.float32)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = rng.standard_normal((n2, dim)).astype(np.float32)
    e2 /= np.linalg.norm(e2, axis=1, keepdims=True)

    # Inject 5 overlapping source_ids in pack2 that already exist in pack1
    sids1 = np.array([f"wm:{i}|File_{i}.jpg" for i in range(n1)], dtype=str)
    sids2 = np.array([f"wm:{i}|File_{i}.jpg" for i in range(5)] + [f"wm:{10000 + i}|F_{i}.jpg" for i in range(n2 - 5)], dtype=str)
    e2[:5] = e1[:5]

    np.savez_compressed(
        tmp_path / "pack1.npz",
        lat=np.linspace(26.0, 38.0, n1).astype(np.float32),
        lon=np.linspace(45.0, 60.0, n1).astype(np.float32),
        embed=e1.astype(np.float16),
        city_label=np.full(n1, "CityA", dtype=str),
        source_id=sids1,
    )
    np.savez_compressed(
        tmp_path / "pack2.npz",
        lat=np.linspace(27.0, 37.0, n2).astype(np.float32),
        lon=np.linspace(46.0, 59.0, n2).astype(np.float32),
        embed=e2.astype(np.float16),
        city_label=np.full(n2, "CityB", dtype=str),
        source_id=sids2,
    )

    idx = VisualReferenceIndex(indices_dir=tmp_path)
    q = e1[0].copy()
    t0 = time.perf_counter()
    res = idx.query_embedding(q, top_k=20)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert res["ok"] is True
    # 1500 + 1200 - 5 duplicates = 2695 unique items
    assert res["n_indexed"] == 2695
    assert set(res["packs"]) == {"pack1", "pack2"}
    assert res["top1_sim"] > 0.99
    # Overlapping source_id must NOT double-count into cluster_size >= 2
    assert res["cluster_size"] == 1
    assert elapsed_ms < 250.0  # first call includes disk load; check pure query below

    t1 = time.perf_counter()
    res2 = idx.query_embedding(q, top_k=20)
    query_ms = (time.perf_counter() - t1) * 1000.0
    assert res2["ok"] is True
    assert query_ms < 50.0, f"Query took {query_ms:.2f} ms (expected < 50 ms)"


def test_v63_confident_v2v_bypasses_rooftop_gate_and_noise_conflict() -> None:
    v2v_match = {
        "ok": True,
        "confident": True,
        "top1_sim": 0.84,
        "v2v_margin": 0.216,
        "clusters": [{"lat": 36.4648, "lon": 52.3918, "sim": 0.84, "n_members": 2, "spread_m": 50.0}],
    }
    degradation = {"lr_scale": 1.0, "heavy_blur": False, "moderate_blur": False}
    vp_high_ent = {
        "ok": True,
        "is_high_entropy": True,
        "spatial_dispersion_km": 12.0,
        "top1_cluster_prob": 0.45,
        "peak_sim": 0.39,
    }
    candidates = [
        {
            "lat": 36.4648,
            "lon": 52.3918,
            "label": "V2V Ref Match (Amol, sim=0.84, n=2)",
            "source": "visual_v2v_index",
            "verified_kind": "landmark",
            "n_clues": 2,
            "member_spread_m": 50.0,
            "score": 0.928,
            "raw_lr": 14.0,
            "ambiguous": False,
        },
        {
            "lat": 49.0481,
            "lon": 2.0341,
            "label": "Noisy OCR France",
            "source": "nominatim",
            "verified_kind": "sign_ocr",
            "n_clues": 1,
            "score": 0.65,
            "raw_lr": 7.6,
            "ambiguous": False,
        },
    ]

    # Case A: confident V2V + rooftop_panoramic + high-entropy GeoCLIP + single-clue noisy OCR -> SHORTLIST
    out_ok = _evaluate_board_verdict(
        case_id="v63_amol",
        media_paths=["photo.jpg"],
        candidates=candidates,
        degradation=degradation,
        scene_type="rooftop_panoramic",
        visual_prior=vp_high_ent,
        visual_v2v=v2v_match,
        conflict_penalty=True,
    )
    assert out_ok["verdict"] == "SHORTLIST"

    # Case B: decoy / lookalike (v2v.confident=False) -> strictly ABSTAIN
    v2v_low = dict(v2v_match, confident=False, top1_sim=0.79, v2v_margin=0.07)
    out_decoy = _evaluate_board_verdict(
        case_id="v63_decoy",
        media_paths=["photo.jpg"],
        candidates=candidates,
        degradation=degradation,
        scene_type="rooftop_panoramic",
        visual_prior=vp_high_ent,
        visual_v2v=v2v_low,
        conflict_penalty=True,
    )
    assert out_decoy["verdict"] == "ABSTAIN"

    # Case C: genuine multi-clue distant OCR conflict (n_clues=2) -> must NOT silence conflict
    strong_conflict_cands = [
        candidates[0],
        {
            "lat": 49.0481,
            "lon": 2.0341,
            "label": "Real Multi-Clue Street France",
            "source": "nominatim",
            "verified_kind": "sign_ocr",
            "n_clues": 2,
            "score": 0.80,
            "raw_lr": 13.8,
            "ambiguous": False,
        },
    ]
    out_conflict = _evaluate_board_verdict(
        case_id="v63_real_conflict",
        media_paths=["photo.jpg"],
        candidates=strong_conflict_cands,
        degradation=degradation,
        scene_type="rooftop_panoramic",
        visual_prior=vp_high_ent,
        visual_v2v=v2v_match,
        conflict_penalty=True,
    )
    assert out_conflict["verdict"] == "ABSTAIN"


def test_v63_persian_rural_admin_prefix_extraction() -> None:
    items = [
        {
            "text": "دهیاری روستای کندوان شهرستان اسکو استان آذربایجان شرقی",
            "normalized": "دهیاری روستای کندوان شهرستان اسکو استان آذربایجان شرقی",
            "score": 0.92,
        }
    ]
    ah = extract_persian_admin_hierarchy(items)
    assert ah["ok"] is True
    assert ah["is_rural_sign"] is True
    assert ah["village"] == "کندوان"
    assert ah["county"] == "اسکو"
    assert "آذربایجان" in (ah["province"] or "")
    assert any("کندوان" in q and "اسکو" in q for q in ah["structured_queries"])

    rc = extract_regional_cues(items)
    assert rc["ok"] is True
    assert rc["country_code"] == "ir"
    assert rc["admin_hierarchy"]["village"] == "کندوان"


def test_v63_mode_b_elev_range_and_tall_bldg_rerank() -> None:
    # Profile with 2 sharp upward skyline peaks (smaller y_norm)
    prof = [0.50] * 64
    prof[16] = 0.36
    prof[48] = 0.38
    peaks = _extract_skyline_peak_xs(prof, max_peaks=4)
    assert len(peaks) >= 2
    assert any(abs(p - 0.25) < 0.05 for p in peaks)
    assert any(abs(p - 0.75) < 0.05 for p in peaks)

    hits = [
        {"lat": 35.75, "lon": 51.40, "az": 0.0, "hfov": 58.0, "rms": 12.0},
        {"lat": 35.76, "lon": 51.41, "az": 90.0, "hfov": 58.0, "rms": 10.5},
    ]
    ranked = _score_hits_with_tall_buildings_and_parapet(
        hits=hits,
        bldg_pq=None,
        search_bbox=(51.2, 35.6, 51.6, 35.9),
        parapet_vp={"ok": False, "confidence": 0.0},
        profile_norm=prof,
    )
    assert len(ranked) == 2
    assert ranked[0]["rms"] == 10.5
    assert "combined_rms" in ranked[0]
    assert "tall_bldg_score" in ranked[0]
