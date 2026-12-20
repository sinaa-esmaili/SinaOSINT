"""Deep Wave B: Fault-injection & stress torture test suite for SinaOSINT v5.3.0."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import cv2
import numpy as np
import psutil
import pytest

from sina_osint.core.auto_pipeline import http_get_with_retry, run_auto_geolocation
from sina_osint.core.entity_grounder import _overpass_post_with_mirrors, ground_ocr_entities
from sina_osint.core.scene_router import assess_image_quality, route_scene


def test_fault_injection_corrupted_and_empty_inputs(tmp_path: Path) -> None:
    """Truncated JPEGs and 0-byte files must ABSTAIN cleanly without raising."""
    bad_jpg = tmp_path / "corrupt.jpg"
    bad_jpg.write_bytes(b"\xff\xd8\xff\xe0truncated-junk")
    empty_jpg = tmp_path / "empty.jpg"
    empty_jpg.write_bytes(b"")

    for inp in (bad_jpg, empty_jpg):
        out_dir = tmp_path / f"out_{inp.stem}"
        res = run_auto_geolocation(
            [inp],
            out_dir=out_dir,
            run_ocr=False,
            enable_network=False,
            enable_visual_prior=False,
        )
        assert res["verdict"] == "ABSTAIN"
        assert (out_dir / "result.json").is_file()
        assert (out_dir / "top3.csv").is_file()


def test_fault_injection_extreme_aspect_ratios_and_tiny_images(tmp_path: Path) -> None:
    """Tiny 64x64 and ultra-wide panoramic 3200x240 images must not crash."""
    tiny = np.full((64, 64, 3), 140, dtype=np.uint8)
    pano = np.zeros((240, 3200, 3), dtype=np.uint8)
    pano[:90, :] = (210, 200, 185)
    pano[90:, :] = (90, 95, 88)

    p_tiny = tmp_path / "tiny.jpg"
    p_pano = tmp_path / "pano.jpg"
    cv2.imwrite(str(p_tiny), tiny)
    cv2.imwrite(str(p_pano), pano)

    for p in (p_tiny, p_pano):
        q = assess_image_quality(cv2.imread(str(p)))
        assert q["width"] > 0 and q["height"] > 0
        rt = route_scene([p], run_ocr=False)
        assert rt["n_images"] == 1
        assert rt["primary_scene_type"] in (
            "street_level",
            "mountain_rural_horizon",
            "rooftop_panoramic",
            "selfie_with_background",
            "low_signal_unsolvable",
        )


def test_fault_injection_rotated_90_and_180_images(tmp_path: Path) -> None:
    """90° and 180° rotated frames must run cleanly through auto_pipeline."""
    base = np.zeros((320, 480, 3), dtype=np.uint8)
    base[:140, :] = (225, 210, 190)
    cv2.rectangle(base, (120, 140), (360, 300), (100, 100, 110), -1)

    for tag, rot in [("r90", cv2.ROTATE_90_CLOCKWISE), ("r180", cv2.ROTATE_180)]:
        img = cv2.rotate(base, rot)
        p = tmp_path / f"{tag}.jpg"
        cv2.imwrite(str(p), img)
        res = run_auto_geolocation(
            [p],
            out_dir=tmp_path / f"out_{tag}",
            run_ocr=False,
            enable_network=False,
            enable_visual_prior=False,
        )
        assert res["verdict"] in ("ABSTAIN", "SHORTLIST", "EXACT")
        assert (tmp_path / f"out_{tag}" / "result.json").is_file()


def test_fault_injection_simulated_429_504_and_dns_outage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulated HTTP 429/504 and DNS ConnectionError must fail gracefully without unhandled exceptions."""
    import requests

    def fail_get(*args: Any, **kwargs: Any) -> Any:
        raise requests.exceptions.ConnectionError("Simulated DNS failure")

    def fail_504_post(*args: Any, **kwargs: Any) -> Any:
        r = MagicMock()
        r.status_code = 504
        return r

    monkeypatch.setattr(requests, "get", fail_get)
    monkeypatch.setattr(requests, "post", fail_504_post)

    with pytest.raises(requests.exceptions.ConnectionError):
        http_get_with_retry("https://example.invalid/test", max_retries=2, backoff_s=0.01)

    # ground_ocr_entities must catch network exceptions and return empty candidates + error list
    g = ground_ocr_entities([{"normalized": "Valiasr Street", "score": 0.9}], polite_delay_s=0.0)
    assert g["candidates"] == []
    assert len(g["errors"]) >= 1

    # Overpass mirror failover returns None cleanly when all mirrors return 504
    ov = _overpass_post_with_mirrors("[out:json];node(1);", mirrors=["https://m1.invalid", "https://m2.invalid"])
    assert ov is None


def test_fault_injection_20_run_sequential_ram_leak_check(tmp_path: Path) -> None:
    """20 sequential auto_pipeline runs must keep RSS growth tightly bounded."""
    img = np.full((240, 320, 3), 175, dtype=np.uint8)
    p = tmp_path / "seq.jpg"
    cv2.imwrite(str(p), img)
    out_dir = tmp_path / "out_seq"

    # Warmup
    run_auto_geolocation([p], out_dir=out_dir, run_ocr=False, enable_network=False, enable_visual_prior=False)
    gc.collect()
    proc = psutil.Process()
    rss_start_mb = proc.memory_info().rss / (1024.0 * 1024.0)

    for _ in range(20):
        run_auto_geolocation([p], out_dir=out_dir, run_ocr=False, enable_network=False, enable_visual_prior=False)

    gc.collect()
    rss_end_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    delta_mb = rss_end_mb - rss_start_mb
    assert delta_mb < 120.0, f"Unexpected RSS growth over 20 runs: {delta_mb:.1f} MB"


def test_fault_injection_corrupt_png_and_unicode_path(tmp_path: Path) -> None:
    """Corrupt PNG and non-ASCII Unicode folder/file paths must not crash."""
    bad_png = tmp_path / "تست_corrupt.png"
    bad_png.write_bytes(b"\x89PNG\r\n\x1a\nbroken")
    res_bad = run_auto_geolocation(
        [bad_png],
        out_dir=tmp_path / "out_bad_png",
        run_ocr=False,
        enable_network=False,
        enable_visual_prior=False,
    )
    assert res_bad["verdict"] == "ABSTAIN"

    uni_dir = tmp_path / "تهران_東京_café"
    uni_dir.mkdir(parents=True, exist_ok=True)
    uni_img = uni_dir / "photo_۱.jpg"
    ok, buf = cv2.imencode(".jpg", np.full((160, 240, 3), 150, dtype=np.uint8))
    assert ok
    uni_img.write_bytes(buf.tobytes())
    res_uni = run_auto_geolocation(
        [uni_img],
        out_dir=tmp_path / "out_uni",
        run_ocr=False,
        enable_network=False,
        enable_visual_prior=False,
    )
    assert res_uni["verdict"] == "ABSTAIN"
    assert (tmp_path / "out_uni" / "result.json").is_file()
