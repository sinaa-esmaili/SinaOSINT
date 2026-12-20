"""Independent Red-Team Audit #2 (Opus) adversarial pytest suite for SinaOSINT v6.3.0.

READ-ONLY / TEST-ONLY suite covering ONLY net-new defects not already tested in
`tests/test_redteam_carbon.py`. Every test asserts CORRECT behavior and is expected
to FAIL cleanly with `AssertionError` (0 errors) on unmodified v6.3.0.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from PIL import Image

os.environ.setdefault("GEO_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import sina_osint.core.auto_pipeline as ap
from sina_osint.core import (
    entity_grounder as eg,
    mode_b_auto as mb,
    ranker,
    regional_cues as rc,
    visual_index as vi,
    visual_prior as vpm,
)

DEG_OK: dict[str, Any] = {
    "lr_scale": 1.0,
    "heavy_blur": False,
    "moderate_blur": False,
    "max_blockiness": 1.0,
    "max_occlusion": 0.0,
}


def test_rto01_duckdb_parquet_filename_sql_injection_cannot_write_files(
    tmp_path: Path, monkeypatch
) -> None:
    gis = tmp_path / "gis"
    gis.mkdir()
    valid_pq = gis / "x.parquet"
    con = duckdb.connect()
    try:
        con.execute(f"COPY (SELECT 1 AS a) TO '{valid_pq.as_posix()}' (FORMAT PARQUET)")
    finally:
        con.close()

    evil = gis / "x.parquet'); COPY (SELECT 42 AS pwn) TO 'pwned.csv'; SELECT ('a.parquet"
    evil.write_bytes(b"")

    monkeypatch.chdir(tmp_path)
    mb._discover_overlapping_buildings_parquet((51.0, 35.0, 52.0, 36.0), search_dirs=(gis,))
    pwned = tmp_path / "pwned.csv"
    assert not pwned.exists(), (
        f"Stacked-statement SQL injection via parquet filename created arbitrary file {pwned}"
    )


def test_rto02a_v2v_degenerate_black_frame_below_single_match_threshold() -> None:
    eng = vpm.get_visual_prior_engine()
    assert eng.is_available(), "GeoCLIP ONNX model must be available for real encoder probe"
    black = Image.new("RGB", (640, 480), (0, 0, 0))
    emb = eng.encode_image(black)
    assert emb is not None, "GeoCLIP encoder returned None for solid black frame"
    res = vi.query_visual_reference_index(emb, top_k=20, cluster_radius_km=1.0)
    top_id = (res.get("clusters") or [{}])[0].get("source_id", "")
    assert res["top1_sim"] < 0.82, (
        f"Degenerate black frame scored top1_sim={res['top1_sim']:.4f} >= 0.82 "
        f"(margin={res['v2v_margin']:.4f}, hub={top_id})"
    )


def test_rto02b_shipped_v2v_index_has_no_non_photographic_references() -> None:
    idx = vi.VisualReferenceIndex()
    assert idx._ensure_loaded(), "Shipped V2V index failed to load"
    bad = [
        str(s)
        for s in idx._source_ids
        if str(s).lower().endswith((".png", ".svg", ".gif", ".tif", ".tiff", ".pdf"))
    ]
    assert not bad, f"Shipped V2V index contains {len(bad)} non-photographic refs: {bad}"


def _build_synthetic_geoclip(
    tmp_path: Path,
    city_specs: list[tuple[float, float, float]],
    n_per_city: int = 10,
    dim: int = 128,
) -> vpm.GeoCLIPVisualPrior:
    """Build an exact orthogonal-tail gallery where cosine(row_i, e0) = s_i."""
    coords: list[tuple[float, float]] = []
    embeds: list[np.ndarray] = []
    tail_idx = 1
    for lat, lon, sim in city_specs:
        rem = math.sqrt(max(0.0, 1.0 - sim * sim))
        for j in range(n_per_city):
            coords.append((lat + j * 0.001, lon + j * 0.001))
            vec = np.zeros(dim, dtype=np.float32)
            vec[0] = sim
            vec[tail_idx] = rem
            tail_idx += 1
            embeds.append(vec)
    eng = vpm.GeoCLIPVisualPrior(model_dir=tmp_path)
    eng._ready = True
    eng._coords = np.asarray(coords, dtype=np.float32)
    eng._gallery_embeds = np.vstack(embeds).astype(np.float32)
    return eng


def test_rto03_geoclip_entropy_monotone_in_number_of_competing_regions(tmp_path: Path) -> None:
    e0 = np.zeros(128, dtype=np.float32)
    e0[0] = 1.0

    # Target masses with logit_scale=55:
    # Scenario A: Tehran 0.68, Mashhad 0.32 -> ln(0.32/0.68)/55
    # Scenario B: Tehran 0.68, 4 competitors each 0.08 -> ln(0.08/0.68)/55
    s_a_comp = 0.40 + math.log(0.32 / 0.68) / 55.0
    s_b_comp = 0.40 + math.log(0.08 / 0.68) / 55.0

    eng_a = _build_synthetic_geoclip(
        tmp_path / "a",
        [(35.70, 51.40, 0.40), (36.30, 59.60, s_a_comp)],
    )
    eng_b = _build_synthetic_geoclip(
        tmp_path / "b",
        [
            (35.70, 51.40, 0.40),
            (36.30, 59.60, s_b_comp),
            (38.08, 46.29, s_b_comp),
            (29.61, 52.53, s_b_comp),
            (31.32, 48.67, s_b_comp),
        ],
    )
    res_a = eng_a.score_embedding(e0, top_k=5, cluster_radius_km=50.0)
    res_b = eng_b.score_embedding(e0, top_k=5, cluster_radius_km=50.0)
    assert res_a["ok"] and res_b["ok"], "Synthetic GeoCLIP scoring must succeed"
    assert abs(res_a["top1_cluster_prob"] - 0.68) < 0.02, f"A mass={res_a['top1_cluster_prob']}"
    assert abs(res_b["top1_cluster_prob"] - 0.68) < 0.02, f"B mass={res_b['top1_cluster_prob']}"

    assert res_b["entropy_norm"] >= res_a["entropy_norm"], (
        f"Normalized cluster entropy inverted: 5-region B={res_b['entropy_norm']:.4f} < "
        f"2-region A={res_a['entropy_norm']:.4f} (top1_prob both ≈0.68)"
    )
    assert not (res_a["is_high_entropy"] and not res_b["is_high_entropy"]), (
        f"Gate inverted: 2-region A is_high_entropy={res_a['is_high_entropy']} "
        f"but 5-region B is_high_entropy={res_b['is_high_entropy']}"
    )


def test_rto04_closed_world_v2v_cannot_override_confident_contradicting_geoclip() -> None:
    vp_istanbul = {
        "ok": True,
        "is_high_entropy": False,
        "top1_cluster_prob": 0.90,
        "peak_sim": 0.50,
        "spatial_dispersion_km": 3.0,
        "top1_local_gallery_density": 5000,
        "top1_density_norm_prob": 0.90,
        "clusters": [
            {
                "lat": 41.0086,
                "lon": 28.9802,
                "cluster_prob": 0.90,
                "peak_sim": 0.50,
                "sub_radius_m": 800.0,
            }
        ],
    }
    v2v_isfahan = {
        "ok": True,
        "confident": True,
        "top1_sim": 0.84,
        "v2v_margin": 0.11,
        "clusters": [
            {
                "lat": 32.6575,
                "lon": 51.6776,
                "sim": 0.84,
                "n_members": 1,
                "spread_m": 250.0,
                "city_label": "Isfahan",
            }
        ],
    }
    cands = ap._visual_v2v_to_candidates(v2v_isfahan, DEG_OK, "street_level") + (
        ap._visual_prior_to_candidates(vp_istanbul)
    )
    cands.sort(
        key=lambda c: (
            not bool(c.get("ambiguous", False)),
            float(c.get("score", 0.0)),
            int(c.get("n_clues", 1)),
        ),
        reverse=True,
    )
    res = ap._evaluate_board_verdict(
        "rto04",
        ["a.jpg"],
        cands,
        DEG_OK,
        "street_level",
        visual_prior=vp_istanbul,
        visual_v2v=v2v_isfahan,
    )
    assert res["verdict"] == "ABSTAIN", (
        f"Closed-world Iran V2V in Isfahan overrode confident GeoCLIP in Istanbul "
        f"(verdict={res['verdict']}, max_share={res['max_share']}, top1={res['top3'][:1]})"
    )


def test_rto05_board_winner_must_match_reported_top1(monkeypatch) -> None:
    captured: dict[str, Any] = {}
    orig_cls = ap.EvidentialBoard

    class SpyBoard(orig_cls):
        def evaluate_decision(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            out = super().evaluate_decision(*args, **kwargs)
            captured.update(out)
            return out

    monkeypatch.setattr(ap, "EvidentialBoard", SpyBoard)
    cands = [
        {
            "lat": 35.70,
            "lon": 51.40,
            "source": "nominatim",
            "verified_kind": "sign_ocr",
            "n_clues": 2,
            "score": 0.90,
            "raw_lr": 3.0,
            "member_spread_m": 120.0,
            "ambiguous": False,
            "label": "ocr",
        },
        {
            "lat": 36.05,
            "lon": 51.40,
            "source": "geoclip_visual_prior",
            "verified_kind": "visual_prior",
            "n_clues": 1,
            "score": 0.86,
            "raw_lr": 16.0,
            "ambiguous": False,
            "label": "geoclip",
        },
    ]
    res = ap._evaluate_board_verdict(
        "rto05", ["a.jpg"], cands, DEG_OK, "street_level", conflict_penalty=False
    )
    assert captured.get("top_candidate") == "c1", (
        f"Board winner {captured.get('top_candidate')} != score-ranked top1 'c1' "
        f"(board n_street_verified={captured.get('n_street_verified')}, "
        f"reported max_share={res['max_share']}, verdict={res['verdict']})"
    )


def test_rto06_nan_likelihood_ratio_is_neutral_not_maximal(monkeypatch) -> None:
    recorded: list[tuple[str, float]] = []
    orig_cls = ap.EvidentialBoard

    class SpyBoard(orig_cls):
        def record_evidence(
            self,
            clue_id: str,
            candidate: str,
            lr: float,
            why: str = "",
            artifact_path: str | Path | None = None,
        ) -> dict[str, Any]:
            recorded.append((candidate, float(lr)))
            return super().record_evidence(clue_id, candidate, lr, why=why, artifact_path=artifact_path)

    monkeypatch.setattr(ap, "EvidentialBoard", SpyBoard)
    cands = [
        {
            "lat": 35.70,
            "lon": 51.40,
            "source": "nominatim",
            "verified_kind": "sign_ocr",
            "n_clues": 2,
            "score": 0.90,
            "raw_lr": 4.0,
            "member_spread_m": 120.0,
            "ambiguous": False,
            "label": "ocr",
        },
        {
            "lat": 29.61,
            "lon": 52.53,
            "source": "mode_b_dem",
            "verified_kind": "",
            "n_clues": 1,
            "score": 0.50,
            "raw_lr": float("nan"),
            "ambiguous": False,
            "label": "nan_dem",
        },
    ]
    ap._evaluate_board_verdict("rto06", ["a.jpg"], cands, DEG_OK, "street_level")
    lr_map = dict(recorded)
    lr_c2 = lr_map["c2"]
    assert math.isfinite(lr_c2) and lr_c2 <= 1.0, (
        f"NaN raw_lr was clamped to maximal LR={lr_c2} instead of neutral <= 1.0"
    )


def test_rto07a_generic_queries_not_sent_at_default_max_queries() -> None:
    items = [
        {"normalized": "بانک", "score": 0.9},
        {"normalized": "داروخانه", "score": 0.9},
    ]
    qs = eg._select_ranked_queries(items, max_queries=5)
    assert qs == [], f"Generic-only OCR tokens were selected at max_queries=5: {qs}"


def test_rto07b_two_generic_tokens_do_not_form_unambiguous_anchor() -> None:
    hits = [
        {
            "lat": 35.7000,
            "lon": 51.4000,
            "query": "بانک",
            "label": "بانک ملی",
            "source": "nominatim",
            "match_score": 0.9,
        },
        {
            "lat": 35.7010,
            "lon": 51.4010,
            "query": "داروخانه",
            "label": "داروخانه شبانه روزی",
            "source": "nominatim",
            "match_score": 0.9,
        },
    ]
    out = eg.cluster_and_score_hits(hits)
    assert out[0]["ambiguous"] is True, (
        f"Two generic tokens within 500 m formed an unambiguous anchor: {out[0]}"
    )


def test_rto08_zwnj_and_zwj_variants_not_counted_as_independent_clues() -> None:
    items = [
        {"normalized": "خیابان ولی\u200cعصر", "score": 0.9},  # ZWNJ -> space
        {"normalized": "خیابان ولیعصر", "score": 0.9},        # joined
        {"normalized": "خیابان ولی\u200dعصر", "score": 0.9},  # ZWJ -> unstripped
    ]
    qs = eg._select_ranked_queries(items, max_queries=5)
    assert len(qs) == 1, f"ZWNJ/ZWJ variants of one street name became {len(qs)} queries: {qs}"

    hits = [
        {
            "lat": 35.7000,
            "lon": 51.4000,
            "query": "داروخانه دکتر\u200cرضایی",
            "label": "داروخانه دکتر رضایی",
            "source": "nominatim",
            "match_score": 0.9,
        },
        {
            "lat": 35.7000,
            "lon": 51.4000,
            "query": "داروخانه دکتر رضایی",
            "label": "داروخانه دکتر رضایی",
            "source": "nominatim",
            "match_score": 0.9,
        },
    ]
    out = eg.cluster_and_score_hits(hits)
    assert out[0]["n_clues"] == 1, (
        f"ZWNJ-vs-space duplicate of same sign counted as n_clues={out[0]['n_clues']}"
    )


def test_rto09_conflicting_area_codes_order_invariant() -> None:
    assert "021" in rc.AREA_CODE_REGISTRY["ir"] and "071" in rc.AREA_CODE_REGISTRY["ir"]
    items = [
        {"text": "تلفن 021-88776655", "normalized": "تلفن 021-88776655"},
        {"text": "شعبه 071-32223344", "normalized": "شعبه 071-32223344"},
    ]
    fwd = rc.extract_regional_cues(items)
    rev = rc.extract_regional_cues(list(reversed(items)))
    assert fwd["bbox"] == rev["bbox"], (
        f"Conflicting area codes locked order-dependently: fwd={fwd['city_name']} ({fwd['bbox']}) "
        f"vs rev={rev['city_name']} ({rev['bbox']})"
    )


def test_rto10_nms_posterior_not_renormalized_over_survivors_only() -> None:
    cands = [
        {"lat": 35.0 + i * 0.1, "lon": 51.4, "score": 0.5}
        for i in range(10)
    ]
    out = ranker.spatial_nms_top_k(
        cands,
        k=3,
        min_sep_m=150.0,
        score_key="score",
        higher_is_better=True,
        temperature=1.0 / 6.0,
    )
    assert out[0]["posterior_prob"] <= 0.15, (
        f"NMS renormalized posterior over k=3 survivors only: "
        f"top1={out[0]['posterior_prob']} (expected <= 0.15 across 10 equal clusters)"
    )
