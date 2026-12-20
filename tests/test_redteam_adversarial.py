"""SinaOSINT v5.3.0 red-team adversarial suite (offline-safe, oracle-free).

Every test is EXPECTED TO FAIL on v5.3.0; each failure proves a bug in REDTEAM_AUDIT.md.
No network, no GPU, no model files, no ground truth.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image

import sina_osint
from sina_osint.core import auto_pipeline as ap
from sina_osint.core import entity_grounder as eg
from sina_osint.core import evidential_board as ebm
from sina_osint.core import self_diagnostics as sd
from sina_osint.core import visual_prior as vpm
from sina_osint.core.evidential_board import haversine_m

REPO = Path(__file__).resolve().parents[1]
DEG_OK = {"lr_scale": 1.0, "heavy_blur": False, "moderate_blur": False, "max_blockiness": 1.0, "max_occlusion": 0.0}
TEHRAN_BBOX = "51.30,35.60,51.50,35.80"
FA_STREET_12 = "\u062e\u06cc\u0627\u0628\u0627\u0646 \u06f1\u06f2 \u0641\u0631\u0648\u0631\u062f\u06cc\u0646"


class _Resp:
    def __init__(self, status=200, payload=None):
        self.status_code = status
        self._payload = payload

    def json(self):
        if self._payload is None:
            raise ValueError("no json body")
        return self._payload


def _ocr(text, score=0.9):
    return {"text": text, "normalized": text, "score": score, "engine": "synthetic"}


def _capture_overpass(monkeypatch, responder=None):
    calls = []

    def fake_post(url, data=None, **kw):
        calls.append((url, (data or {}).get("data", "")))
        return responder(url) if responder else _Resp(200, {"elements": []})

    monkeypatch.setattr(requests, "post", fake_post)
    return calls


def _fake_engine(tmp_path, coords, gallery):
    eng = vpm.GeoCLIPVisualPrior(model_dir=tmp_path)
    eng._coords = np.asarray(coords, dtype=np.float32)
    eng._gallery_embeds = np.asarray(gallery, dtype=np.float32)
    eng._ready = True
    return eng


def _cand(lat, lon, score, n_clues=1, src="nominatim", kind="sign_ocr", raw_lr=8.0, amb=False, label="x"):
    return {"lat": lat, "lon": lon, "label": label, "source": src, "n_clues": n_clues, "score": score,
            "raw_lr": raw_lr, "ambiguous": amb, "verified_kind": kind, "why": "synthetic"}


def _imported_modules(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
        elif isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
    return mods


# ---------------- Vector 1: Overpass / Nominatim ----------------
def test_rt01_overpass_http200_runtime_timeout_remark_must_fail_over(monkeypatch):
    def responder(url):
        if "mirror-a" in url:
            return _Resp(200, {"version": 0.6, "elements": [],
                               "remark": 'runtime error: Query timed out in "query" at line 1 after 10 seconds.'})
        return _Resp(200, {"elements": [{"type": "node", "lat": 35.70, "lon": 51.40, "tags": {"name": "Naderi Hotel"}}]})
    calls = _capture_overpass(monkeypatch, responder)
    out = eg.ground_ocr_entities_overpass(
        [_ocr("Naderi Hotel")], bbox=TEHRAN_BBOX,
        mirrors=["https://mirror-a.example/api/interpreter", "https://mirror-b.example/api/interpreter"])
    assert len(calls) == 2, f"HTTP-200 timeout remark accepted as success; only {len(calls)} mirror(s) queried"
    assert out["n_raw_hits"] >= 1


def test_rt02_overpass_ql_unescaped_double_quote_breaks_query(monkeypatch):
    calls = _capture_overpass(monkeypatch)
    eg.ground_ocr_entities_overpass([_ocr('Cafe "Naderi" 1928')], bbox=TEHRAN_BBOX,
                                    mirrors=["https://m.example/api/interpreter"])
    ql = calls[0][1]
    assert '~"Cafe "Naderi"' not in ql, f"raw double quote injected into Overpass QL literal: {ql[:120]}"


def test_rt03_overpass_regex_cannot_match_persian_digit_osm_names(monkeypatch):
    calls = _capture_overpass(monkeypatch)
    eg.ground_ocr_entities_overpass([_ocr(FA_STREET_12)], bbox=TEHRAN_BBOX,
                                    mirrors=["https://m.example/api/interpreter"])
    m = re.search(r'nwr\["name"~"(.*?)",i\]', calls[0][1])
    assert m is not None
    assert re.search(m.group(1), FA_STREET_12, re.IGNORECASE), (
        f"Overpass regex {m.group(1)!r} cannot match the OSM-form name {FA_STREET_12!r} (Persian digits forced to ASCII)")


def test_rt04_overpass_failover_logs_hits0_without_sending_any_request(monkeypatch, tmp_path):
    calls = _capture_overpass(monkeypatch)
    img = tmp_path / "x.jpg"
    cv2.imwrite(str(img), np.full((200, 200, 3), 128, np.uint8))
    vp = {"ok": True, "is_high_entropy": True, "spatial_dispersion_km": 1800.0,
          "clusters": [{"lat": 35.7, "lon": 51.4, "cluster_prob": 0.2}]}
    out = sd.run_adaptive_recovery(
        img_path=img, scene_type="street_level", flags=[sd.SIG_OVERPASS_TIMEOUT_OR_EMPTY],
        ocr_items=[_ocr("Naderi Hotel Jomhouri")], visual_prior=vp, ocr_candidates=[], bbox=None,
        enable_network=True, enable_visual_prior=False, run_ocr=False)
    acts = " | ".join(out["recovery_actions"])
    assert calls or "skip" in acts.lower(), f"zero Overpass requests sent, yet recovery logged: {acts}"


def test_rt05_nominatim_http_403_silently_reported_as_zero_hits(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Resp(403, None))
    out = eg.ground_ocr_entities([_ocr("Naderi Hotel")], polite_delay_s=0.0)
    assert out["n_queries"] == 1
    assert out["errors"], "HTTP 403 swallowed: errors=[] is indistinguishable from a genuine 'no match'"


def test_rt06_query_budget_burned_on_long_junk_not_distinctive_toponym(monkeypatch):
    seen = []
    monkeypatch.setattr(eg, "_nominatim_search", lambda q, **k: seen.append(q) or [])
    items = [_ocr("09121234567", 0.99), _ocr("www.shop-example-tehran.com", 0.99),
             _ocr("Tel: 021-8877-6655", 0.99), _ocr("SALE 50% OFF ALL ITEMS TODAY", 0.99),
             _ocr("Welcome to our store since", 0.99), _ocr("Naderi", 0.95)]
    eg.ground_ocr_entities(items, polite_delay_s=0.0)
    assert "Naderi" in seen, f"distinctive toponym dropped from the 5-query budget; queried: {seen}"


# ---------------- Vector 2 / 5: visual prior math & I/O ----------------
def test_rt07_nan_embedding_yields_trusted_low_entropy_prior(tmp_path):
    rng = np.random.default_rng(7)
    coords = np.stack([rng.uniform(35.6, 35.8, 300), rng.uniform(51.3, 51.5, 300)], 1)
    g = rng.normal(size=(300, 8))
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    out = _fake_engine(tmp_path, coords, g).score_embedding(np.full(8, np.nan, dtype=np.float32))
    assert out["is_high_entropy"] is True or out.get("ok") is False, (
        f"NaN prior fails OPEN: is_high_entropy={out['is_high_entropy']} top1={out['top1_cluster_prob']} peak={out['peak_sim']}")


def test_rt08_visual_prior_cluster_centroid_breaks_at_antimeridian(tmp_path):
    n = 300
    coords = [[-17.0, 179.99] if i % 2 == 0 else [-17.0, -179.99] for i in range(n)]
    v = np.zeros(8)
    v[0] = 1.0
    out = _fake_engine(tmp_path, coords, np.tile(v, (n, 1))).score_embedding(v.astype(np.float32))
    lon = out["clusters"][0]["lon"]
    assert abs(lon) > 179.0, f"Fiji-area cluster (lon +/-179.99) centroid teleported to lon={lon}"


def test_rt09_entity_cluster_centroid_breaks_at_antimeridian():
    out = eg.cluster_and_score_hits([
        {"lat": -16.5, "lon": 179.9995, "query": "Suva Harbour", "match_score": 0.9, "label": "a"},
        {"lat": -16.5, "lon": -179.9995, "query": "Victoria Parade", "match_score": 0.9, "label": "b"}])
    assert len(out) == 1
    assert abs(out[0]["lon"]) > 179.0, f"OCR cluster centroid lon={out[0]['lon']} (~20,000 km error)"


def test_rt10_gallery_csv_malformed_rows_shift_index_alignment(tmp_path):
    p = tmp_path / "coordinates_100K.csv"
    p.write_text("LAT,LON\n1.0,2.0\nbad,3.0\n5.0,6.0\n,\n", encoding="utf-8")
    arr = vpm._load_coordinates_csv(p)
    assert arr.shape[0] == 4, f"{arr.shape[0]} coords for 4 rows -> embeds[i] no longer maps to coords[i]: {arr.tolist()}"
    assert not any(float(a) == 0.0 and float(b) == 0.0 for a, b in arr), "blank row fabricated Null Island (0,0)"


def test_rt11_exif_orientation_mismatch_between_geoclip_and_router(tmp_path):
    p = tmp_path / "phone_portrait.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (400, 200), (10, 120, 200)).save(p, exif=exif.tobytes())
    cv_h, cv_w = cv2.imread(str(p), cv2.IMREAD_COLOR).shape[:2]
    pil = vpm._load_rgb_pil(p)
    assert pil.size == (cv_w, cv_h), f"GeoCLIP sees {pil.size} (w,h) but router/mask sees {(cv_w, cv_h)}"


# ---------------- Verdict / calibration math ----------------
def test_rt12_unique_multi_clue_cluster_abstained_by_inverted_mc_radius():
    r = ap._evaluate_board_verdict("rt12", [], [_cand(35.70, 51.40, 0.95, n_clues=3, raw_lr=20.0)], DEG_OK, "street_level")
    assert r["verdict"] == "SHORTLIST", (
        f"3 co-located OCR clues, zero competitors -> {r['verdict']} ({r['abstain_reason']}), mc_radius={r['mc_radius_m']}")


def test_rt13_high_entropy_prior_still_grants_cross_modal_corroboration():
    vp = {"ok": True, "is_high_entropy": True, "spatial_dispersion_km": 2500.0, "top1_cluster_prob": 0.12, "peak_sim": 0.20,
          "clusters": [{"lat": 35.90, "lon": 51.50, "cluster_prob": 0.12},
                       {"lat": -23.55, "lon": -46.63, "cluster_prob": 0.10},
                       {"lat": 40.71, "lon": -74.00, "cluster_prob": 0.09}]}
    weak = _cand(35.70, 51.40, 0.56)
    ap._annotate_cross_modal_agreement([weak], vp, agree_km=35.0)
    r = ap._evaluate_board_verdict("rt13", [], [weak] + ap._visual_prior_to_candidates(vp), DEG_OK,
                                   "street_level", visual_prior=vp)
    assert not weak.get("cross_modal_agreed") and r["verdict"] == "ABSTAIN", (
        f"weak single OCR hit 'corroborated' by a HIGH-ENTROPY prior: n_clues={weak['n_clues']} "
        f"score={weak['score']} -> {r['verdict']}")


def test_rt14_pipeline_verdict_contradicts_its_own_evidential_board(monkeypatch):
    boards = []

    class Spy(ebm.EvidentialBoard):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            boards.append(self)

    monkeypatch.setattr(ap, "EvidentialBoard", Spy)
    vp = {"ok": True, "is_high_entropy": False, "spatial_dispersion_km": 1.0, "top1_cluster_prob": 0.95, "peak_sim": 0.50}
    cands = [_cand(35.7000, 51.4000, 0.80, src="geoclip_visual_prior", kind="visual_prior", raw_lr=15.0),
             _cand(35.7005, 51.4005, 0.50, src="geoclip_visual_prior", kind="visual_prior", raw_lr=3.0)]
    r = ap._evaluate_board_verdict("rt14", [], cands, DEG_OK, "street_level", visual_prior=vp)
    dec = boards[-1].evaluate_decision(level="point")
    assert r["verdict"] == dec["decision"], f"pipeline={r['verdict']} but its board={dec['decision']} ({dec['abstain_reason']})"


def test_rt15_softmax_temperature_caps_max_share_below_shortlist_gate():
    cands = [_cand(35.70 + i * 1e-4, 51.40, 1.0 if i == 0 else 0.0, label=f"c{i}") for i in range(10)]
    r = ap._evaluate_board_verdict("rt15", [], cands, DEG_OK, "street_level")
    assert r["max_share"] >= 0.90, f"perfectly separated scores (1.0 vs 9x0.0) -> max_share={r['max_share']} (< 0.55 gate)"


def test_rt16_single_photo_prior_and_horizon_run_on_decoy_inputs0(monkeypatch, tmp_path):
    import sina_osint.core.horizon_matcher as hm
    decoy, scene = tmp_path / "a_decoy.jpg", tmp_path / "b_scene.jpg"
    cv2.imwrite(str(decoy), np.full((64, 64, 3), 90, np.uint8))
    cv2.imwrite(str(scene), np.full((64, 64, 3), 160, np.uint8))

    def res(src, st):
        return {"source": str(src), "ok": True, "scene_type": st, "selfie": {"occlusion_fraction": 0.0},
                "quality": {"blur_level": "sharp", "jpeg_blockiness": 1.0}, "signage": None,
                "background_mask": None, "recommended_extractors": []}

    monkeypatch.setattr(ap, "route_scene", lambda inputs, run_ocr=False: {
        "primary_scene_type": "mountain_rural_horizon", "recommended_extractors": [],
        "results": [res(decoy, "low_signal_unsolvable"), res(scene, "mountain_rural_horizon")]})
    low = {"ok": True, "backend": "fake", "is_high_entropy": False, "top1_cluster_prob": 0.9, "peak_sim": 0.5,
           "spatial_dispersion_km": 1.0, "entropy_norm": 0.1, "confidence": 0.9,
           "clusters": [{"lat": 35.7, "lon": 51.4, "cluster_prob": 0.9, "peak_sim": 0.5}]}
    seen = {}

    def fake_vp(path, **k):
        seen["vp"] = Path(str(path)).name
        return dict(low)

    def fake_ens(paths, **k):
        seen["vp_ens"] = [Path(str(p)).name for p in paths]
        return dict(low)

    def fake_h(path, **k):
        seen["horizon"] = Path(str(path)).name
        return {"candidates": [], "summary": {}}

    monkeypatch.setattr(vpm, "predict_visual_prior", fake_vp)
    monkeypatch.setattr(vpm, "predict_visual_prior_ensemble", fake_ens)
    monkeypatch.setattr(vpm, "predict_visual_prior_tta", lambda *a, **k: dict(low))
    monkeypatch.setattr(hm, "analyze_horizon_scene", fake_h)
    ap.run_auto_geolocation([decoy, scene], tmp_path / "out", enable_network=False, run_ocr=False)
    assert seen.get("vp") == "b_scene.jpg" and seen.get("horizon") == "b_scene.jpg", (
        f"prior/horizon ran on the decoy inputs[0], not the only valid scene: {seen}")


# ---------------- Vector 3: routing ----------------
def test_rt17_skin_gate_passes_beige_brick_facade_as_selfie(tmp_path):
    from sina_osint.core.scene_router import detect_and_mask_foreground_person
    rng = np.random.default_rng(0)
    img = np.zeros((480, 640, 3), np.uint8)
    img[:170] = (235, 206, 135)  # clear sky (BGR)
    noise = rng.integers(-12, 12, size=(310, 640, 3))
    img[170:] = np.clip(np.array([120, 160, 200]) + noise, 0, 255).astype(np.uint8)  # tan brick facade, no person
    r = detect_and_mask_foreground_person(img, model_path=tmp_path / "missing_selfie.onnx")
    assert not r["is_selfie_occluded"], (
        f"person-free beige facade flagged selfie: occ={r['occlusion_fraction']} backend={r['backend']}")


# ---------------- Vector 4: architecture ----------------
def test_rt18_auto_mode_never_reaches_mode_b_engines_or_region_adapters():
    core = Path(sina_osint.__file__).resolve().parent / "core"
    mods = _imported_modules(core / "auto_pipeline.py") | _imported_modules(core / "self_diagnostics.py")
    mode_b = {"sina_osint.core.camera_metrology", "sina_osint.core.urban_basin_dem",
              "sina_osint.core.ranker", "sina_osint.engines.urban_basin_dem"}
    assert mods & mode_b, "auto pipeline never bridges into Mode B geometry (camera_metrology/urban_basin_dem/ranker)"
    assert any(m.startswith("sina_osint.adapters") for m in mods), "--region ir_tehran is a no-op label in --mode auto"


def test_rt19_top3_contains_near_duplicate_hypotheses():
    cands = [_cand(35.70000, 51.40000, 0.90, label="a"), _cand(35.70005, 51.40005, 0.85, label="a-dup"),
             _cand(35.75000, 51.45000, 0.60, label="b")]
    r = ap._evaluate_board_verdict("rt19", [], cands, DEG_OK, "street_level")
    pts = [(h["lat"], h["lon"]) for h in r["top3"]]
    seps = [haversine_m(*pts[i], *pts[j]) for i in range(len(pts)) for j in range(i + 1, len(pts))]
    assert seps and min(seps) >= 150.0, f"Top-3 not spatially distinct (no NMS): min separation={min(seps):.1f} m"


# ---------------- Vector 5: docs / version hygiene ----------------
def test_rt20_version_and_test_count_claims_inconsistent(monkeypatch):
    problems = []
    cl = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
    rd = (REPO / "README.md").read_text(encoding="utf-8")
    m_cl = re.search(r"\*\*(\d+) passing", cl)
    m_rd = re.search(r"Tests-(\d+)%20Passed", rd)
    if m_cl and m_rd and m_cl.group(1) != m_rd.group(1):
        problems.append(f"CHANGELOG claims {m_cl.group(1)} tests, README badge claims {m_rd.group(1)}")
    captured = {}

    def fake_get(url, params=None, headers=None, **kw):
        captured.update(headers or {})
        return _Resp(200, {})

    monkeypatch.setattr(requests, "get", fake_get)
    ap.http_get_with_retry("https://example.invalid", max_retries=1)
    ua = captured.get("User-Agent", "")
    if sina_osint.__version__ not in ua:
        problems.append(f"HTTP User-Agent {ua!r} does not carry package version {sina_osint.__version__}")
    assert not problems, "; ".join(problems)
