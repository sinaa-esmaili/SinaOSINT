"""Unit tests for sina_osint.core.evidential_board."""

from pathlib import Path
import pytest

from sina_osint.core.evidential_board import (
    EvidentialBoard,
    ExclusionGateError,
)


def test_clamped_lr_and_deduplication(tmp_path: Path) -> None:
    board = EvidentialBoard("test_case")
    board.add_candidate("alley_a", level="road", lat=35.78, lon=51.42)
    board.add_candidate("alley_b", level="road", lat=35.79, lon=51.43)
    board.add_clue("C_inf", kind="slope", status="inferred", text="looks steep")
    board.add_clue("C_obs", kind="tree", status="observed", text="trees on left")

    # inferred clamped to [1/3, 3]
    r1 = board.record_evidence("C_inf", "alley_a", lr=25.0, why="overconfident")
    assert r1["clamped"] is True
    assert abs(r1["lr"] - 3.0) < 1e-6

    r2 = board.record_evidence("C_inf", "alley_b", lr=0.01, why="too low")
    assert r2["clamped"] is True
    assert abs(r2["lr"] - (1.0 / 3.0)) < 1e-6

    # observed clamped to [1/5, 5]
    r3 = board.record_evidence("C_obs", "alley_a", lr=40.0)
    assert abs(r3["lr"] - 5.0) < 1e-6

    # deduplication: updating same clue+candidate revises instead of duplicating
    board.record_evidence("C_obs", "alley_a", lr=2.5)
    assert len([e for e in board.data["evidence"] if e["clue"] == "C_obs" and e["candidate"] == "alley_a"]) == 1
    assert abs(board.data["evidence"][-1]["lr"] - 2.5) < 1e-6


def test_exclude_gates_status_artifact_and_covers(tmp_path: Path) -> None:
    board = EvidentialBoard("test_excl")
    # 500m diagonal road bbox
    board.add_candidate(
        "long_road",
        level="road",
        lat=35.7800,
        lon=51.4200,
        bbox=[35.7780, 51.4180, 35.7820, 51.4220],
    )
    board.add_clue("C_obs", kind="visual", status="observed", text="looks different")
    board.add_clue("C_comp", kind="360", status="computed", text="verified 360")

    proof = tmp_path / "proof.png"
    proof.write_bytes(b"png")

    # 1. Observed clue cannot exclude
    with pytest.raises(ExclusionGateError):
        board.exclude_candidate("long_road", "C_obs", computed_path=proof, covers=0.8)

    # 2. Missing computed artifact cannot exclude
    with pytest.raises(ExclusionGateError):
        board.exclude_candidate("long_road", "C_comp", computed_path=tmp_path / "missing.png", covers=0.8)

    # 3. Extended level with covers < 0.5 cannot exclude
    with pytest.raises(ExclusionGateError):
        board.exclude_candidate("long_road", "C_comp", computed_path=proof, covers=0.35)

    # 4. Extended level with single-point covers string (< 0.5) cannot exclude
    with pytest.raises(ExclusionGateError):
        board.exclude_candidate("long_road", "C_comp", computed_path=proof, covers="35.7800,51.4200")

    # 5. Valid computed clue + existing file + covers >= 0.5 succeeds
    board.exclude_candidate("long_road", "C_comp", computed_path=proof, covers=0.75, why="full sweep")
    assert board.data["candidates"]["long_road"]["status"] == "excluded"


def test_hard_veto_conflicting_cues_and_abstain() -> None:
    board = EvidentialBoard("test_abstain")
    # 3 distant clusters with only inferred evidence -> max_share ~0.33 < 0.35 & 0 verified => ABSTAIN
    board.add_candidate("c1", level="road", lat=35.760, lon=51.410)
    board.add_candidate("c2", level="road", lat=35.780, lon=51.430)
    board.add_candidate("c3", level="road", lat=35.800, lon=51.450)
    board.add_clue("K1", kind="slope", status="inferred", text="steep")
    board.record_evidence("K1", "c1", lr=1.1)
    board.record_evidence("K1", "c2", lr=1.05)
    board.record_evidence("K1", "c3", lr=1.0)

    dec = board.evaluate_decision("road")
    assert dec["decision"] == "ABSTAIN"
    assert dec["CONFLICTING_CUES"] is True
    assert dec["confidence_tiers"]["Road"] == "Abstain"

    # Hard-Veto on c2
    board.hard_veto("c2", reason="Inside military polygon", source="wikimapia_exclusions")
    assert board.data["candidates"]["c2"]["status"] == "vetoed"
    assert len(board.data["vetoes"]) == 1


def test_conflicting_cues_with_verified_clues_still_abstains_below_035() -> None:
    board = EvidentialBoard("test_conflict_abstain")
    for i in range(4):
        board.add_candidate(f"r{i}", level="road", lat=35.75 + i * 0.015, lon=51.40 + i * 0.01)
    board.add_clue("K1", kind="dem", status="computed", text="dem")
    board.add_clue("K2", kind="sat", status="computed", text="sat")
    for i in range(4):
        board.record_evidence("K1", f"r{i}", lr=3.5)
        board.record_evidence("K2", f"r{i}", lr=4.0)

    dec = board.evaluate_decision("road")
    assert dec["CONFLICTING_CUES"] is True
    assert dec["max_share"] < 0.35
    assert dec["decision"] == "ABSTAIN"


def test_pinpoint_blocked_when_road_low_or_no_street_verified() -> None:
    board = EvidentialBoard("test_no_false_pinpoint")
    board.add_candidate("r1", level="road", lat=35.78, lon=51.37)
    board.add_candidate("r2", level="road", lat=35.75, lon=51.41)
    board.add_clue("K_dem", kind="terrain", status="computed", text="FABDEM slope")
    board.add_clue("K_mt", kind="multitemporal", status="computed", text="Satellite diff")
    board.record_evidence("K_dem", "r1", lr=8.0)
    board.record_evidence("K_mt", "r1", lr=6.0)
    board.record_evidence("K_dem", "r2", lr=1.0)

    # Even with high share (>0.95), 0 landmark/street anchors -> MUST ABSTAIN (v5.0.0 calibration gate)
    dec_no_anchors = board.evaluate_decision("road")
    assert dec_no_anchors["max_share"] > 0.90
    assert dec_no_anchors["n_landmark_verified"] == 0
    assert dec_no_anchors["n_street_verified"] == 0
    assert dec_no_anchors["decision"] == "ABSTAIN"
    assert dec_no_anchors["verdict_class"] == "ABSTAIN"

    # With landmark anchor but 0 street-verified clues -> MUST cap at SHORTLIST, never PINPOINT
    board.add_clue("K_lm", kind="landmark", status="computed", text="Verified tower bearing")
    board.record_evidence("K_lm", "r1", lr=3.0)
    dec_no_street = board.evaluate_decision("road")
    assert dec_no_street["n_landmark_verified"] >= 1
    assert dec_no_street["n_street_verified"] == 0
    assert dec_no_street["confidence_tiers"]["Road"] == "Low"
    assert dec_no_street["decision"] == "SHORTLIST"
    assert dec_no_street["verdict_class"] == "SHORTLIST"

    # Explicit tier_overrides={"Road": "Low"} with street clue -> still SHORTLIST
    board.add_clue("K_sv", kind="street_view", status="computed", text="KartaView match")
    board.record_evidence("K_sv", "r1", lr=4.0)
    dec_low_road = board.evaluate_decision("road", tier_overrides={"Road": "Low"})
    assert dec_low_road["decision"] == "SHORTLIST"

    # With street_view computed clue and Road >= Medium -> PINPOINT (verdict_class == EXACT) allowed
    dec_ok = board.evaluate_decision("road")
    assert dec_ok["n_street_verified"] >= 1
    assert dec_ok["confidence_tiers"]["Road"] in ("Medium", "High")
    assert dec_ok["decision"] == "PINPOINT"
    assert dec_ok["verdict_class"] == "EXACT"
