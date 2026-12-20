"""Offline-safe unit & regression tests for SinaOSINT v6.1.0 upgrades.

Covers:
1. Pluggable sparse-region GeoCLIP gallery augmentation (`gallery_augment.py`)
   and seamless overlay pack loading in `visual_prior.py` (including malformed pack skip).
2. Script-aware country soft prior (`infer_script_country_hint`) + Nominatim preference
   for Iran on Persian signage (`امیرکبیر`) with global fallback when 0 hits.
3. Bounded 2x upscaled signage-band OCR recovery (`_upscaled_signband_ocr_recovery` &
   `run_adaptive_recovery` trigger on weak/zero `street_level` OCR).
4. Folder artifact filtering (`filter_input_media_paths`) skipping generated contact sheets.
5. Dense augmented gallery decoy `ABSTAIN` stability when `peak_sim < 0.34`.
6. `run_auto_mode_b_rooftop_resection` offline safety & high-entropy decoy gating.
"""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from sina_osint.core import auto_pipeline as ap
from sina_osint.core import entity_grounder as eg
from sina_osint.core import gallery_augment as ga
from sina_osint.core import mode_b_auto as mba
from sina_osint.core import self_diagnostics as sd
from sina_osint.core import visual_prior as vp


def _ocr(text: str, score: float = 0.9, normalized: str | None = None) -> dict:
    return {
        "text": text,
        "normalized": text if normalized is None else normalized,
        "score": score,
        "engine": "synthetic",
    }


def test_gallery_augment_grid_and_pack_loading(tmp_path: Path):
    # Create minimal base gallery (10 rows, dim=8)
    rng = np.random.default_rng(42)
    base_coords = np.stack([rng.uniform(48.8, 48.9, 10), rng.uniform(2.3, 2.4, 10)], axis=1).astype(np.float32)
    base_emb = rng.normal(size=(10, 8)).astype(np.float32)
    base_emb /= np.linalg.norm(base_emb, axis=1, keepdims=True)
    with (tmp_path / "coordinates_100K.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["LAT", "LON"])
        for la, lo in base_coords:
            w.writerow([f"{la:.6f}", f"{lo:.6f}"])
    np.save(tmp_path / "gallery_embeds.npy", base_emb.astype(np.float16))
    # Create dummy vision file so is_available() passes (we skip loading ONNX session)
    (tmp_path / "vision_model_int8.onnx").write_bytes(b"stub")

    # Generate multi-scale grid around Tehran
    tehran_grid = ga.generate_multiscale_urban_grid(
        [{"name": "Tehran", "lat": 35.6892, "lon": 51.3890, "rings": [(3000.0, 1000.0)]}],
        dedup_m=200.0,
    )
    assert tehran_grid.ndim == 2 and tehran_grid.shape[1] == 2
    assert tehran_grid.shape[0] >= 20
    assert bool(np.isfinite(tehran_grid).all())

    packs_dir = tmp_path / "augmented_packs"
    packs_dir.mkdir(parents=True, exist_ok=True)
    # Valid overlay pack (dim=8)
    p_emb = rng.normal(size=(tehran_grid.shape[0], 8)).astype(np.float32)
    p_emb /= np.linalg.norm(p_emb, axis=1, keepdims=True)
    ga._write_coords_csv(packs_dir / "iran_test_coords.csv", tehran_grid)
    np.save(packs_dir / "iran_test_embeds.npy", p_emb.astype(np.float16))

    # Malformed overlay pack (wrong row count) must be skipped cleanly
    ga._write_coords_csv(packs_dir / "bad_rows_coords.csv", tehran_grid[:3])
    np.save(packs_dir / "bad_rows_embeds.npy", p_emb[:5].astype(np.float16))

    # Verify list_installed_packs sees both
    packs = ga.list_installed_packs(tmp_path)
    assert {p["pack_name"] for p in packs} == {"bad_rows", "iran_test"}

    # Verify GeoCLIPVisualPrior loads base + valid pack and skips bad_rows
    eng = vp.GeoCLIPVisualPrior(model_dir=tmp_path)
    # Monkeypatch onnxruntime.InferenceSession so test stays offline with stub file
    import onnxruntime as ort

    fake_sess = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="pixel_values")],
        get_outputs=lambda: [SimpleNamespace(name="image_embeds")],
        run=lambda *a, **k: [base_emb[:1]],
    )
    orig_sess = ort.InferenceSession
    try:
        ort.InferenceSession = lambda *a, **k: fake_sess
        assert eng._ensure_loaded() is True
    finally:
        ort.InferenceSession = orig_sess

    assert eng._base_gallery_size == 10
    assert eng._loaded_packs == ["iran_test"]
    assert eng._coords is not None and eng._gallery_embeds is not None
    assert eng._coords.shape[0] == 10 + tehran_grid.shape[0]
    assert eng._gallery_embeds.shape[0] == eng._coords.shape[0]


def test_infer_script_country_hint_persian_japanese_korean():
    assert eg.infer_script_country_hint([_ocr("خیابان امیرکبیر")]) == "ir"
    assert eg.infer_script_country_hint([_ocr("امیرکبیر")]) == "ir"  # Persian ی/ک
    assert eg.infer_script_country_hint([_ocr("تلفن ۰۲۱-۶۶۷۷۸۸۹۹")]) == "ir"
    assert eg.infer_script_country_hint([_ocr("渋谷スクランブル")]) == "jp"
    assert eg.infer_script_country_hint([_ocr("서울특별시")]) == "kr"
    assert eg.infer_script_country_hint([_ocr("Cafe Paris")]) is None


def test_persian_nominatim_prefers_iran_over_iraq_with_fallback(monkeypatch):
    calls: list[dict] = []

    def fake_search(query, city=None, bbox=None, limit=5, countrycodes=None):
        calls.append({"query": query, "countrycodes": countrycodes})
        if countrycodes == "ir":
            return [
                {
                    "lat": 35.6895,
                    "lon": 51.4251,
                    "label": "خیابان امیرکبیر, تهران, ایران",
                    "query": query,
                    "source": "nominatim",
                    "match_score": 0.90,
                    "country_code": "ir",
                }
            ]
        return [
            {
                "lat": 33.3152,
                "lon": 44.3661,
                "label": "Al-Amir, Baghdad, Iraq",
                "query": query,
                "source": "nominatim",
                "match_score": 0.90,
                "country_code": "iq",
            }
        ]

    monkeypatch.setattr(eg, "_nominatim_search", fake_search)
    out = eg.ground_ocr_entities([_ocr("خیابان امیرکبیر")], polite_delay_s=0.0)
    assert out["country_hint"] == "ir"
    assert calls and calls[0]["countrycodes"] == "ir"
    assert out["candidates"]
    assert "ایران" in out["candidates"][0]["label"]

    # Soft prior fallback: if countrycodes=ir returns empty, fall back to global query
    calls.clear()

    def fake_search_fallback(query, city=None, bbox=None, limit=5, countrycodes=None):
        calls.append({"query": query, "countrycodes": countrycodes})
        if countrycodes == "ir":
            return []
        return [
            {
                "lat": 48.8566,
                "lon": 2.3522,
                "label": "Amirkabir Gallery, Paris",
                "query": query,
                "source": "nominatim",
                "match_score": 0.85,
                "country_code": "fr",
            }
        ]

    monkeypatch.setattr(eg, "_nominatim_search", fake_search_fallback)
    out_fb = eg.ground_ocr_entities([_ocr("امیرکبیر")], polite_delay_s=0.0)
    assert len(calls) == 2
    assert calls[0]["countrycodes"] == "ir"
    assert calls[1]["countrycodes"] is None
    assert out_fb["n_raw_hits"] == 1


def test_filter_input_media_paths_skips_generated_artifacts(tmp_path: Path):
    for name in (
        "01_easy.jpg",
        "02_medium.jpg",
        "03_hard.jpg",
        "04_extreme.jpg",
        "01_CASE03_EASY_RESECTION.png",
        "02_CASE03_MEDIUM_HORIZON.png",
        "03_CASE03_FUSION_MAP.png",
        "00_CITY_PREGATE.png",
        "top3.csv",
        "result.json",
        "FINAL_REPORT.md",
    ):
        (tmp_path / name).write_bytes(b"fake")
    (tmp_path / "auto_v60").mkdir()
    (tmp_path / "auto_v60" / "should_ignore.jpg").write_bytes(b"fake")
    (tmp_path / "scripts").mkdir()

    kept = ap.filter_input_media_paths([tmp_path])
    names = [p.name for p in kept]
    assert names == ["01_easy.jpg", "02_medium.jpg", "03_hard.jpg", "04_extreme.jpg"]


def test_upscaled_2x_signband_ocr_triggers_on_weak_street_level(monkeypatch, tmp_path: Path):
    img = tmp_path / "street.jpg"
    cv2.imwrite(str(img), np.full((240, 320, 3), 120, np.uint8))

    seen = {"upscaled_called": False}

    def fake_up(img_path, background_mask=None, min_score=0.68):
        seen["upscaled_called"] = True
        return [_ocr("Naderi Hotel", score=0.88)]

    monkeypatch.setattr(sd, "_upscaled_signband_ocr_recovery", fake_up)
    out = sd.run_adaptive_recovery(
        img_path=img,
        scene_type="street_level",
        flags=[],
        ocr_items=[_ocr("cafe", score=0.55)],  # generic & weak -> should trigger 2x pass
        visual_prior={"ok": False, "is_high_entropy": True, "clusters": []},
        ocr_candidates=[],
        enable_network=False,
        enable_visual_prior=False,
        run_ocr=True,
    )
    assert seen["upscaled_called"] is True
    assert any("upscaled_2x_signband_ocr" in a for a in out["recovery_actions"])
    assert any(it["normalized"] == "Naderi Hotel" for it in out["ocr_items"])


def test_dense_gallery_decoy_stays_abstain(tmp_path: Path):
    # Even with 400 dense pins around a city, a weak decoy embedding (peak_sim < 0.34) MUST stay high-entropy/ABSTAIN
    rng = np.random.default_rng(123)
    n = 400
    coords = np.stack([rng.uniform(35.60, 35.80, n), rng.uniform(51.30, 51.50, n)], axis=1).astype(np.float32)
    embeds = rng.normal(size=(n, 16)).astype(np.float32)
    embeds /= np.linalg.norm(embeds, axis=1, keepdims=True)

    # Craft query vector orthogonal/weak against gallery so max cosine sim < 0.30
    q = np.zeros(16, dtype=np.float32)
    q[0] = 1.0
    embeds[:, 0] = 0.0
    embeds /= np.linalg.norm(embeds, axis=1, keepdims=True)
    embeds[0, 0] = 0.25
    embeds[0] /= np.linalg.norm(embeds[0])

    eng = vp.GeoCLIPVisualPrior(model_dir=tmp_path)
    eng._coords = coords
    eng._gallery_embeds = embeds
    eng._ready = True
    out = eng.score_embedding(q)
    assert out["ok"] is True
    assert out["peak_sim"] < 0.34
    assert out["is_high_entropy"] is True


def test_mode_b_auto_skips_high_entropy_decoy(tmp_path: Path):
    img = tmp_path / "rooftop.jpg"
    cv2.imwrite(str(img), np.full((240, 320, 3), 180, np.uint8))
    entries = [{"source": str(img), "ok": True, "scene_type": "rooftop_panoramic"}]
    res = mba.run_auto_mode_b_rooftop_resection(
        valid_entries=entries,
        visual_prior={"ok": True, "is_high_entropy": True, "spatial_dispersion_km": 1200.0, "clusters": [{"lat": 35.7, "lon": 51.4}]},
        out_dir=tmp_path / "out",
        enable_network=False,
    )
    assert res["ok"] is False
    assert res["candidates"] == []
    assert res.get("reason") == "skipped_high_entropy_or_no_prior"
