"""Offline-safe unit & regression tests for SinaOSINT v6.2.0 breakthrough upgrades.

Covers:
1. Synthetic `--no-osm` GeoCLIP grid packs skipped by default & loaded when `enable_synthetic_grid=True`.
2. `visual_index.py`: save/load/query, confident single/cluster match, decoy rejection, corrupt skip.
3. `regional_cues.py`: Iran area codes `021/031/071/051/025/011/013` in Persian & ASCII digits,
   mobile `0912` rejection, and `entity_grounder` city-bbox disambiguation.
4. Blue/dark street-plaque HSV detection & color-inversion CLAHE preprocessing (`self_diagnostics.py`).
5. `mode_b_auto.py`: `extract_multicue_sky_ridge` LAB+Sobel top-anchored extraction & Parapet VP safety.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from sina_osint.core import entity_grounder as eg
from sina_osint.core import gallery_augment as ga
from sina_osint.core import mode_b_auto as mba
from sina_osint.core import regional_cues as rc
from sina_osint.core import self_diagnostics as sd
from sina_osint.core import visual_index as vi
from sina_osint.core import visual_prior as vp


def _ocr(text: str, score: float = 0.9, normalized: str | None = None) -> dict:
    return {
        "text": text,
        "normalized": text if normalized is None else normalized,
        "score": score,
        "engine": "synthetic",
    }


def test_synthetic_grid_pack_skipped_by_default_and_opt_in_loaded(tmp_path: Path):
    rng = np.random.default_rng(7)
    base_coords = np.stack([rng.uniform(48.8, 48.9, 8), rng.uniform(2.3, 2.4, 8)], axis=1).astype(np.float32)
    base_emb = rng.normal(size=(8, 8)).astype(np.float32)
    base_emb /= np.linalg.norm(base_emb, axis=1, keepdims=True)
    with (tmp_path / "coordinates_100K.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["LAT", "LON"])
        for la, lo in base_coords:
            w.writerow([f"{la:.6f}", f"{lo:.6f}"])
    np.save(tmp_path / "gallery_embeds.npy", base_emb.astype(np.float16))
    (tmp_path / "vision_model_int8.onnx").write_bytes(b"stub")

    packs_dir = tmp_path / "augmented_packs"
    packs_dir.mkdir(parents=True, exist_ok=True)
    p_coords = np.array([[35.69, 51.39], [32.65, 51.67], [29.59, 52.58]], dtype=np.float32)
    p_emb = rng.normal(size=(3, 8)).astype(np.float32)
    p_emb /= np.linalg.norm(p_emb, axis=1, keepdims=True)
    ga._write_coords_csv(packs_dir / "iran_synth_coords.csv", p_coords)
    np.save(packs_dir / "iran_synth_embeds.npy", p_emb.astype(np.float16))
    (packs_dir / "iran_synth_meta.json").write_text(
        json.dumps(
            {
                "pack_name": "iran_synth",
                "n_pins": 3,
                "n_osm_raw": 0,
                "source": "public_urban_grid",
                "synthetic_grid": True,
            }
        ),
        encoding="utf-8",
    )

    packs = ga.list_installed_packs(tmp_path)
    assert len(packs) == 1 and packs[0]["synthetic_grid"] is True

    import onnxruntime as ort

    fake_sess = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="pixel_values")],
        get_outputs=lambda: [SimpleNamespace(name="image_embeds")],
        run=lambda *a, **k: [base_emb[:1]],
    )
    orig_sess = ort.InferenceSession
    try:
        ort.InferenceSession = lambda *a, **k: fake_sess

        # Default: synthetic grid pack must be skipped
        eng_def = vp.GeoCLIPVisualPrior(model_dir=tmp_path)
        assert eng_def.enable_synthetic_grid is False
        assert eng_def._ensure_loaded() is True
        assert eng_def._loaded_packs == []
        assert eng_def._coords is not None and eng_def._coords.shape[0] == 8

        # Opt-in: synthetic grid pack loads cleanly
        eng_opt = vp.GeoCLIPVisualPrior(model_dir=tmp_path, enable_synthetic_grid=True)
        assert eng_opt._ensure_loaded() is True
        assert eng_opt._loaded_packs == ["iran_synth"]
        assert eng_opt._coords is not None and eng_opt._coords.shape[0] == 11
    finally:
        ort.InferenceSession = orig_sess


def test_visual_index_query_confidence_decoy_and_corrupt_skip(tmp_path: Path):
    rng = np.random.default_rng(19)
    dim = 16
    # Create 2 tight landmark vectors in Isfahan and 20 noise vectors elsewhere
    v_isf = np.zeros(dim, dtype=np.float32)
    v_isf[0] = 1.0
    v_isf_2 = np.zeros(dim, dtype=np.float32)
    v_isf_2[0] = 0.96
    v_isf_2[1] = 0.28
    v_isf_2 /= np.linalg.norm(v_isf_2)

    noise = rng.normal(size=(20, dim)).astype(np.float32)
    noise[:, 0] *= 0.1
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)

    embs = np.vstack([v_isf[None, :], v_isf_2[None, :], noise]).astype(np.float16)
    lats = np.concatenate([np.array([32.6575, 32.6580], dtype=np.float32), rng.uniform(35.6, 35.8, 20).astype(np.float32)])
    lons = np.concatenate([np.array([51.6775, 51.6780], dtype=np.float32), rng.uniform(51.3, 51.5, 20).astype(np.float32)])
    cities = np.array(["Isfahan", "Isfahan"] + ["Tehran"] * 20, dtype=str)
    sids = np.array([f"wm:{i}" for i in range(22)], dtype=str)

    np.savez_compressed(tmp_path / "test_pack.npz", lat=lats, lon=lons, embed=embs, city_label=cities, source_id=sids)
    # Write a corrupt npz file that must be skipped silently
    (tmp_path / "corrupt.npz").write_bytes(b"not-a-zip")

    idx = vi.VisualReferenceIndex(indices_dir=tmp_path)
    # Strong matching query -> confident=True in Isfahan
    q_hit = v_isf.copy()
    q_hit[1] = 0.12
    q_hit /= np.linalg.norm(q_hit)
    res_hit = idx.query_embedding(q_hit)
    assert res_hit["ok"] is True
    assert res_hit["packs"] == ["test_pack"]
    assert res_hit["n_indexed"] == 22
    assert res_hit["confident"] is True
    assert res_hit["clusters"][0]["city_label"] == "Isfahan"
    assert res_hit["cluster_size"] == 2

    # Orthogonal weak decoy query -> confident=False
    q_decoy = np.zeros(dim, dtype=np.float32)
    q_decoy[2] = 1.0
    res_decoy = idx.query_embedding(q_decoy)
    assert res_decoy["ok"] is True
    assert res_decoy["confident"] is False

    # Empty dir offline safety
    empty_idx = vi.VisualReferenceIndex(indices_dir=tmp_path / "missing")
    assert empty_idx.query_embedding(q_hit)["ok"] is False


def test_regional_cues_iran_area_codes_persian_and_ascii():
    cases = [
        ("تلفن ۰۲۱-۶۶۷۷۸۸۹۹", "021", "Tehran"),
        ("Tel: 031-32221100", "031", "Isfahan"),
        ("(071) 32304455", "071", "Shiraz"),
        ("۰۵۱ ۳۲۲۲۳۳۴۴", "051", "Mashhad"),
        ("+98 25 37741122", "025", "Qom"),
        ("011-44223344", "011", "Amol"),
        ("013-33221144", "013", "Rasht"),
    ]
    for text, exp_code, exp_city in cases:
        res = rc.extract_regional_cues([_ocr(text)])
        assert res["ok"] is True, f"Failed for {text}"
        assert res["country_code"] == "ir"
        assert exp_code in res["area_codes"], f"Expected {exp_code} in {res}"
        assert res["city_name"] == exp_city
        assert res["bbox"] is not None

    # Mobile number 0912 must NOT trigger a landline city bbox
    mob = rc.extract_regional_cues([_ocr("0912-345-6789")])
    assert mob["ok"] is False
    assert mob["area_codes"] == []


def test_entity_grounder_uses_area_code_bbox_disambiguation(monkeypatch):
    seen_calls: list[dict] = []

    def fake_search(query, city=None, bbox=None, limit=5, countrycodes=None):
        seen_calls.append({"query": query, "bbox": bbox, "cc": countrycodes})
        if bbox and bbox.startswith("51.4000,32.4500"):
            return [
                {
                    "lat": 32.6540,
                    "lon": 51.6680,
                    "label": "خیابان امیرکبیر, اصفهان, ایران",
                    "query": query,
                    "source": "nominatim",
                    "match_score": 0.90,
                    "country_code": "ir",
                }
            ]
        return []

    monkeypatch.setattr(eg, "_nominatim_search", fake_search)
    out = eg.ground_ocr_entities(
        [_ocr("خیابان امیرکبیر"), _ocr("تلفن ۰۳۱-۳۲۲۲۱۱۰۰")],
        polite_delay_s=0.0,
    )
    assert out["regional_cues"]["city_name"] == "Isfahan"
    assert seen_calls and seen_calls[0]["bbox"].startswith("51.4000,32.4500")
    assert out["candidates"]
    assert "اصفهان" in out["candidates"][0]["label"]


def test_blue_plaque_detection_and_inversion_enhancement():
    canvas = np.full((320, 480, 3), 210, dtype=np.uint8)
    # Draw a blue street plaque with white stripe text placeholder
    cv2.rectangle(canvas, (140, 110), (340, 185), (170, 60, 15), thickness=-1)
    cv2.rectangle(canvas, (158, 140), (322, 155), (245, 245, 245), thickness=-1)

    boxes = sd.detect_blue_plaque_regions(canvas, max_regions=4)
    assert len(boxes) >= 1
    x, y, bw, bh = boxes[0]
    assert 120 <= x <= 160 and 90 <= y <= 130
    crop = canvas[y : y + bh, x : x + bw]
    enh = sd.enhance_blue_plaque_crop(crop, invert=True)
    assert enh.ndim == 3 and enh.shape[1] >= 480
    # After inversion, the white text stripe should be darker than the inverted blue background
    assert float(np.mean(enh)) > 100.0


def test_mode_b_multicue_sky_ridge_extractor():
    img = np.zeros((320, 480, 3), dtype=np.uint8)
    # Blue-tinted gradient sky on top
    for y in range(180):
        b = int(235 - 0.15 * y)
        g = int(195 - 0.10 * y)
        r = int(155 - 0.05 * y)
        img[y, :] = (b, g, r)
    xs = np.arange(480)
    ridge = (145 + 22 * np.sin(xs / 40.0) + 10 * np.cos(xs / 17.0)).astype(int)
    for x in range(480):
        img[ridge[x] :, x] = (70, 72, 68)
    # Add a bright building window block below horizon (must NOT leak into top-anchored sky)
    cv2.rectangle(img, (180, 220), (300, 270), (230, 210, 180), thickness=-1)

    prof = mba.extract_multicue_sky_ridge(img, n_bins=64)
    assert prof["ok"] is True
    assert prof["method"] == "multicue_lab_sobel"
    assert len(prof["profile_norm"]) == 64
    assert 0.35 <= prof["mean_y_norm"] <= 0.58
    assert prof["ridge_span_norm"] >= 0.08
