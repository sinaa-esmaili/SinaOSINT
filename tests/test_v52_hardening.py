"""Regression tests for every bug found & fixed in SinaOSINT v5.2.0 blind multi-case stress-testing."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

import sina_osint
from sina_osint.core.auto_pipeline import make_map_links, run_auto_geolocation
from sina_osint.core.entity_grounder import cluster_and_score_hits, fuzzy_name_score, is_generic_query
from sina_osint.core.horizon_matcher import analyze_horizon_scene, extract_sky_horizon_profile
from sina_osint.core.scene_router import (
    _is_meaningful_ocr_token,
    assess_image_quality,
    detect_synthetic_or_foreground_occlusion,
    restore_blurred_image,
)
from sina_osint.core.video_forensics_ocr import normalize_persian_arabic, to_ascii_digits


def test_v52_version_consistency() -> None:
    """BUG-02: package version must be synced to 6.4.0."""
    assert sina_osint.__version__ == "6.4.0"


def test_v52_auto_pipeline_decoy_abstains_and_writes_outputs(tmp_path: Path) -> None:
    """BUG-01 / BUG-06: auto pipeline always writes result.json + top3.csv and abstains on decoy."""
    img = np.full((320, 480, 3), 182, dtype=np.uint8)
    inp = tmp_path / "decoy.jpg"
    cv2.imwrite(str(inp), img)

    out_dir = tmp_path / "out"
    res = run_auto_geolocation([inp], out_dir=out_dir, run_ocr=False, enable_network=False)

    assert res["version"] == sina_osint.__version__
    assert res["verdict"] == "ABSTAIN"
    assert (out_dir / "result.json").is_file()
    assert (out_dir / "top3.csv").is_file()
    loaded = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert loaded["verdict"] == "ABSTAIN"

    links = make_map_links(35.76187, 51.392641)
    assert "google.com/maps" in links["gmaps"]
    assert "neshan.org/maps" in links["neshan"]
    assert "balad.ir/maps" in links["balad"]


def test_v52_persian_arabic_normalization_and_ocr_noise_filter() -> None:
    """BUG-07 / BUG-08: strip diacritics, normalize hamza/ya/kaf/ZWNJ, reject 'XXX' noise."""
    raw = "كِتَابُ أَحْمَد\u200cإِيرَان\u200cآزَادِي ۱۲۳"
    norm = to_ascii_digits(normalize_persian_arabic(raw))
    assert "ک" in norm
    assert "ي" not in norm
    assert "ك" not in norm
    assert "أ" not in norm and "إ" not in norm
    assert "آ" in norm  # Preserve Persian alef-madda for toponyms (e.g. سعادت آباد)
    assert "123" in norm
    assert "\u200c" not in norm

    assert not _is_meaningful_ocr_token("XXX")
    assert not _is_meaningful_ocr_token("|||")
    assert not _is_meaningful_ocr_token("ا")
    assert _is_meaningful_ocr_token("خیابان ولیعصر")


def test_v52_entity_grounder_clustering_and_ambiguity_rejection() -> None:
    """BUG-04: reject generic single-token hits; boost co-located multi-clue clusters."""
    assert is_generic_query("بانک")
    assert is_generic_query("bank")
    assert not is_generic_query("خیابان ولیعصر پلاک 12")
    assert fuzzy_name_score("كافه نادري", "کافه نادری") == 1.0

    # Generic single token must be flagged ambiguous
    gen_res = cluster_and_score_hits([
        {"lat": 35.70, "lon": 51.40, "label": "Bank Melli", "query": "بانک", "source": "nominatim", "match_score": 0.95}
    ])
    assert len(gen_res) == 1
    assert gen_res[0]["ambiguous"] is True

    # Two distinct co-located clues within 500 m boost score and clear ambiguity
    multi_res = cluster_and_score_hits([
        {"lat": 35.7000, "lon": 51.4000, "label": "Valiasr St", "query": "ولیعصر", "source": "nominatim", "match_score": 0.92},
        {"lat": 35.7010, "lon": 51.4005, "label": "Cafe Naderi", "query": "کافه نادری", "source": "nominatim", "match_score": 0.95},
    ])
    assert len(multi_res) == 1
    assert multi_res[0]["ambiguous"] is False
    assert multi_res[0]["n_clues"] == 2
    assert multi_res[0]["score"] >= 0.78


def test_v52_horizon_profile_and_unconstrained_abstain(tmp_path: Path) -> None:
    """BUG-03 / BUG-09: sky-over-ridge extraction succeeds; no prior -> unconstrained_global_horizon."""
    img = np.zeros((320, 480, 3), dtype=np.uint8)
    # Bright sky top
    img[:140, :] = (235, 220, 195)
    # Dark mountain ridge profile
    xs = np.arange(480)
    ridge = (140 + 25 * np.sin(xs / 45.0) + 12 * np.cos(xs / 19.0)).astype(int)
    for x in range(480):
        img[ridge[x] :, x] = (55, 65, 60)

    prof = extract_sky_horizon_profile(img, n_bins=64)
    assert prof["ok"] is True
    assert len(prof["profile_norm"]) == 64
    assert 0.25 <= prof["mean_y_norm"] <= 0.70

    p = tmp_path / "mtn.jpg"
    cv2.imwrite(str(p), img)
    res = analyze_horizon_scene(p, city=None, bbox=None, ocr_candidates=[], enable_network=False)
    assert res["candidates"] == []
    assert res["summary"]["unconstrained_global_horizon"] is True


def test_v52_jpeg_deblocking_and_synthetic_occlusion_mask() -> None:
    """BUG-05: detect flat dark synthetic occlusion block and deblock JPEG Q=20 before unsharp."""
    rng = np.random.default_rng(42)
    base = rng.integers(80, 210, size=(360, 480, 3), dtype=np.uint8)
    # Add ~25% dark flat synthetic foreground occlusion block
    base[140:, 20:220] = (38, 40, 44)
    occ_mask = detect_synthetic_or_foreground_occlusion(base)
    occ_frac = float(np.mean(occ_mask > 0))
    assert 0.18 <= occ_frac <= 0.35, f"Unexpected occlusion fraction: {occ_frac}"

    # Verify JPEG Q=20 restoration runs cleanly without NaNs or shape change
    ok, buf = cv2.imencode(".jpg", base, [int(cv2.IMWRITE_JPEG_QUALITY), 20])
    assert ok
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    q = assess_image_quality(decoded)
    assert q["jpeg_blockiness"] >= 1.15
    restored = restore_blurred_image(decoded, q)
    assert restored.shape == decoded.shape
    assert restored.dtype == np.uint8


def test_v52_oracle_audit_suite_calibration_and_zero_leakage(tmp_path: Path) -> None:
    """Verify oracle.py --audit-suite grades unsolvable/far misses and leaks zero GT coords."""
    from benchmark.oracle import _save_gt_to, audit_suite

    gt_p = tmp_path / "gt.dat"
    aud_p = tmp_path / "audit.log"
    man_p = tmp_path / "manifest.json"
    _save_gt_to(
        {
            "c_ok": {"lat": 35.7000, "lon": 51.4000, "unsolvable": False},
            "c_far": {"lat": 35.7000, "lon": 51.4000, "unsolvable": False},
            "c_decoy_ok": {"lat": 32.6500, "lon": 51.6700, "unsolvable": True},
            "c_decoy_bad": {"lat": 32.6500, "lon": 51.6700, "unsolvable": True},
        },
        str(gt_p),
    )
    man_p.write_text(
        json.dumps(
            {
                "c_ok": {"verdict": "SHORTLIST", "top3": [{"lat": 35.7002, "lon": 51.4002}]},
                "c_far": {"verdict": "SHORTLIST", "top3": [{"lat": 35.9000, "lon": 51.6000}]},
                "c_decoy_ok": {"verdict": "ABSTAIN", "top3": []},
                "c_decoy_bad": {"verdict": "SHORTLIST", "top3": [{"lat": 32.6500, "lon": 51.6700}]},
            }
        ),
        encoding="utf-8",
    )

    rc, out = audit_suite(str(man_p), gt_path=str(gt_p), audit_path=str(aud_p))
    assert rc == 0
    assert "c_ok | SHORTLIST | <=50m | YES(<=400m) | PASS" in out
    assert "c_far | SHORTLIST | >5km | NO | FAIL" in out
    assert "c_decoy_ok | ABSTAIN | N/A | N/A | PASS" in out
    assert "c_decoy_bad | SHORTLIST | N/A | N/A | FAIL" in out
    for secret in ["35.7000", "51.4000", "32.6500", "51.6700"]:
        assert secret not in out, f"GT leak detected: {secret}"
