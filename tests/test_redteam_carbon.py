"""SinaOSINT v6.3.0 Independent Red-Team Carbon Suite (offline-safe, oracle-free).

Every test asserts the CORRECT calibrated, secure, or crash-free behavior and is
EXPECTED TO FAIL cleanly with AssertionError on SinaOSINT v6.3.0.
Zero live network calls, zero GPU/model loading, zero ground-truth reads.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from types import SimpleNamespace

import cv2
import duckdb
import numpy as np
import rasterio
import requests
from rasterio.transform import from_bounds

from sina_osint.adapters.ir_tehran import divar_balad_pivot as dbp
from sina_osint.adapters.ir_tehran import street_fallbacks as sf
from sina_osint.core import auto_pipeline as ap
from sina_osint.core import entity_grounder as eg
from sina_osint.core import ethics
from sina_osint.core import finalist_tiebreaker as ft
from sina_osint.core import mode_b_auto as mba
from sina_osint.core import regional_cues as rc
from sina_osint.core import urban_basin_dem as ubd
from sina_osint.core import visual_index as vi
from sina_osint.core import visual_prior as vp

REPO = Path(__file__).resolve().parents[1]
DEG_OK = {
    "lr_scale": 1.0,
    "heavy_blur": False,
    "moderate_blur": False,
    "max_blockiness": 1.0,
    "max_occlusion": 0.0,
}


class _FakeResp:
    def __init__(self, status_code: int = 200, payload: dict | None = None, text: str = "", content: bytes = b"") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text
        self.content = content

    def json(self) -> dict:
        if self._payload is None:
            raise ValueError("no json body")
        return self._payload


def _ocr(text: str, score: float = 0.90) -> dict:
    return {"text": text, "normalized": text, "score": score, "engine": "synthetic"}


# ---------------- Vector 1: V2V Index Provenance, Leakage & Fuzzing ----------------


def test_rtc01_shipped_v2v_packs_free_of_case04_source_and_orbital_iss_outliers() -> None:
    d = vi.DEFAULT_VISUAL_INDICES_DIR
    assert d.is_dir(), f"Missing visual indices directory: {d}"
    case04_sid = "wm:29165248|File:Char Bagh Isfahan by Eugène Flandin.jpg"
    found_case04: list[str] = []
    found_iss: list[str] = []
    for npz_p in sorted(d.glob("*.npz")):
        with np.load(npz_p, allow_pickle=False) as z:
            sids = z["source_id"].astype(str).tolist() if "source_id" in z else []
            if any("wm:29165248|" in s for s in sids):
                found_case04.append(npz_p.name)
            for s in sids:
                if "ISS061-E-" in s:
                    found_iss.append(f"{npz_p.name}:{s}")
    assert not found_case04, f"Exact case_04 source ({case04_sid}) leaked into shipped V2V pack(s): {found_case04}"
    assert not found_iss, f"NASA ISS orbital photos indexed as ground landmarks: {found_iss}"


def test_rtc02_visual_index_cross_pack_dedup_enforces_5m_spatial_cap(tmp_path: Path) -> None:
    v = np.zeros(16, dtype=np.float32)
    v[0] = 0.78
    v[1] = float(np.sqrt(1.0 - 0.78**2))
    other = np.zeros(16, dtype=np.float32)
    other[2] = 1.0

    # Two distinct source_ids at the EXACT SAME coordinate (0.0 m apart) across pack1 & pack2
    np.savez_compressed(
        tmp_path / "pack1.npz",
        lat=np.array([36.464767, 29.5918], dtype=np.float32),
        lon=np.array([52.391781, 52.5837], dtype=np.float32),
        embed=np.vstack([v, other]).astype(np.float16),
        city_label=np.array(["Amol", "Shiraz"], dtype=str),
        source_id=np.array(["wm:1001", "wm:1099"], dtype=str),
    )
    np.savez_compressed(
        tmp_path / "pack2.npz",
        lat=np.array([36.464767], dtype=np.float32),
        lon=np.array([52.391781], dtype=np.float32),
        embed=v[None, :].astype(np.float16),
        city_label=np.array(["Amol"], dtype=str),
        source_id=np.array(["wm:2002"], dtype=str),
    )

    q = np.zeros(16, dtype=np.float32)
    q[0] = 1.0
    res = vi.VisualReferenceIndex(tmp_path).query_embedding(q)
    assert res["cluster_size"] == 1 and res["confident"] is False, (
        f"Cross-pack 0.0 m duplicate bypassed <=5 m dedup and inflated cluster_size={res['cluster_size']} "
        f"to bypass min_single_sim=0.82 (sim={res['top1_sim']}, confident={res['confident']})"
    )


def test_rtc03_visual_index_single_cluster_topk_does_not_fabricate_huge_margin(tmp_path: Path) -> None:
    dim = 16
    q = np.zeros(dim, dtype=np.float32)
    q[0] = 1.0

    # 20 items in Isfahan at sim=0.77, plus 1 competing item in Shiraz (rank #21) at sim=0.768 (true margin=0.002)
    embs: list[np.ndarray] = []
    lats: list[float] = []
    lons: list[float] = []
    cities: list[str] = []
    sids: list[str] = []
    for i in range(20):
        vec = np.zeros(dim, dtype=np.float32)
        vec[0] = 0.77
        vec[1 + (i % 14)] = float(np.sqrt(1.0 - 0.77**2))
        embs.append(vec)
        lats.append(32.657 + i * 1e-5)
        lons.append(51.677)
        cities.append("Isfahan")
        sids.append(f"isf:{i}")

    vb = np.zeros(dim, dtype=np.float32)
    vb[0] = 0.768
    vb[15] = float(np.sqrt(1.0 - 0.768**2))
    embs.append(vb)
    lats.append(29.5918)
    lons.append(52.5837)
    cities.append("Shiraz")
    sids.append("shz:0")

    np.savez_compressed(
        tmp_path / "dense_single_cluster.npz",
        lat=np.asarray(lats, dtype=np.float32),
        lon=np.asarray(lons, dtype=np.float32),
        embed=np.vstack(embs).astype(np.float16),
        city_label=np.asarray(cities, dtype=str),
        source_id=np.asarray(sids, dtype=str),
    )

    res = vi.VisualReferenceIndex(tmp_path).query_embedding(q, top_k=20)
    assert res["v2v_margin"] < 0.05 and res["confident"] is False, (
        f"Single-cluster top_k=20 saturation fabricated runner_up_sim={res['runner_up_sim']}, "
        f"v2v_margin={res['v2v_margin']}, confident={res['confident']} (true margin=0.002)"
    )


def test_rtc04_visual_index_skips_bad_first_pack_dim_invalid_wgs84_and_zero_norm(tmp_path: Path) -> None:
    # Alphabetically first pack has dim=128 and all-NaN coordinates/embeddings
    np.savez_compressed(
        tmp_path / "00_corrupt_dim.npz",
        lat=np.array([np.nan], dtype=np.float32),
        lon=np.array([np.nan], dtype=np.float32),
        embed=np.full((1, 128), np.nan, dtype=np.float16),
    )
    # Second pack has valid dim=512 plus 1 out-of-range WGS84 row and 1 all-zero embedding row
    embs = np.zeros((3, 512), dtype=np.float32)
    embs[0, 0] = 1.0  # valid
    embs[1, 0] = 1.0  # invalid WGS84 (999, 999)
    # embs[2] stays all-zero norm
    np.savez_compressed(
        tmp_path / "01_valid_512.npz",
        lat=np.array([35.70, 999.0, 32.65], dtype=np.float32),
        lon=np.array([51.40, 999.0, 51.67], dtype=np.float32),
        embed=embs.astype(np.float16),
        city_label=np.array(["Tehran", "BadCoords", "ZeroNorm"], dtype=str),
        source_id=np.array(["ok:1", "bad:wgs84", "bad:zero"], dtype=str),
    )

    idx = vi.VisualReferenceIndex(tmp_path)
    q = np.zeros(512, dtype=np.float32)
    q[0] = 1.0
    res = idx.query_embedding(q)
    assert res["ok"] is True and res["n_indexed"] == 1, (
        f"Expected valid pack dim=512 with 1 valid row; got ok={res['ok']}, "
        f"n_indexed={res['n_indexed']}, packs={res['packs']}"
    )


def test_rtc05_encode_images_batch_rejects_zero_norm_onnx_outputs(tmp_path: Path) -> None:
    eng = vp.GeoCLIPVisualPrior(model_dir=tmp_path)
    eng._ready = True
    eng._in_name = "pixel_values"
    eng._out_name = "image_embeds"
    eng._sess = SimpleNamespace(
        run=lambda outs, feeds: [np.zeros((feeds["pixel_values"].shape[0], 8), dtype=np.float32)]
    )
    im_ok = np.full((64, 64, 3), 128, dtype=np.uint8)
    out = eng.encode_images_batch([im_ok, tmp_path / "missing.jpg"])
    assert out[0] is None and out[1] is None, (
        f"encode_images_batch leaked zero-norm embedding instead of returning None: {out}"
    )


# ---------------- Vector 2: V2V Rooftop Gating, OCR Clobbering & Circular Agreement ----------------


def test_rtc06_v2v_borderline_match_does_not_clobber_unambiguous_distant_ocr() -> None:
    v2v = {
        "ok": True,
        "confident": True,
        "top1_sim": 0.82,
        "v2v_margin": 0.10,
        "clusters": [
            {
                "lat": 37.2808,
                "lon": 49.5832,
                "sim": 0.82,
                "n_members": 1,
                "spread_m": 250.0,
                "city_label": "Rasht",
            }
        ],
    }
    cands = ap._visual_v2v_to_candidates(v2v, DEG_OK, "street_level") + [
        {
            "lat": 29.6100,
            "lon": 52.5300,
            "label": "Shahrdari Shiraz",
            "source": "nominatim",
            "verified_kind": "sign_ocr",
            "n_clues": 1,
            "score": 0.90,
            "raw_lr": 10.0,
            "ambiguous": False,
        },
        {
            "lat": 29.6180,
            "lon": 52.5350,
            "label": "Arg Karimkhan Shiraz",
            "source": "nominatim",
            "verified_kind": "sign_ocr",
            "n_clues": 1,
            "score": 0.88,
            "raw_lr": 9.5,
            "ambiguous": False,
        },
    ]
    res = ap._evaluate_board_verdict(
        "rtc06", ["a.jpg"], cands, DEG_OK, "street_level", visual_v2v=v2v, conflict_penalty=True
    )
    assert res["verdict"] == "ABSTAIN", (
        f"Borderline V2V (sim=0.82, n=1) suppressed two unambiguous distant OCR hits 500+ km away: "
        f"verdict={res['verdict']}, top1={res['top3'][0]['label'] if res['top3'] else None}"
    )


def test_rtc07_competing_ocr_and_confident_v2v_cannot_emit_pinpoint() -> None:
    v2v_rasht = {
        "ok": True,
        "confident": True,
        "top1_sim": 0.85,
        "v2v_margin": 0.15,
        "clusters": [
            {
                "lat": 37.2808,
                "lon": 49.5832,
                "sim": 0.85,
                "n_members": 2,
                "spread_m": 50.0,
                "city_label": "Rasht",
            }
        ],
    }
    cands = [
        {
            "lat": 29.6100,
            "lon": 52.5300,
            "label": "Shiraz Street+Shop",
            "source": "nominatim",
            "verified_kind": "sign_ocr",
            "n_clues": 2,
            "member_spread_m": 45.0,
            "score": 0.96,
            "raw_lr": 35.0,
            "ambiguous": False,
        }
    ] + ap._visual_v2v_to_candidates(v2v_rasht, DEG_OK, "street_level")
    res = ap._evaluate_board_verdict(
        "rtc07", ["a.jpg"], cands, DEG_OK, "street_level", visual_v2v=v2v_rasht, conflict_penalty=False
    )
    assert res["verdict"] != "PINPOINT", (
        f"Emitted PINPOINT despite confident V2V contradicting OCR by >800 km (max_share={res['max_share']})"
    )


def test_rtc08_recovery_vp_bounded_requery_causes_circular_cross_modal_shortlist(
    monkeypatch, tmp_path: Path
) -> None:
    img = tmp_path / "scene.jpg"
    cv2.imwrite(str(img), np.full((240, 320, 3), 140, np.uint8))
    vp_tehran = {
        "ok": True,
        "backend": "fake",
        "is_high_entropy": False,
        "top1_cluster_prob": 0.72,
        "top1_density_norm_prob": 0.72,
        "top1_local_gallery_density": 200,
        "peak_sim": 0.38,
        "entropy_norm": 0.30,
        "spatial_dispersion_km": 60.0,  # >50 km so Hook 1 leaves vp_derived_bbox=False
        "confidence": 0.78,
        "clusters": [
            {
                "lat": 35.7000,
                "lon": 51.4000,
                "cluster_prob": 0.72,
                "peak_sim": 0.38,
                "n_points": 20,
                "sub_radius_m": 800.0,
            }
        ],
    }

    monkeypatch.setattr(
        ap,
        "route_scene",
        lambda inputs, run_ocr=True: {
            "primary_scene_type": "rooftop_panoramic",
            "recommended_extractors": [],
            "results": [
                {
                    "source": str(img),
                    "ok": True,
                    "scene_type": "rooftop_panoramic",
                    "quality": {"blur_level": "sharp", "jpeg_blockiness": 1.0},
                    "selfie": {"occlusion_fraction": 0.0},
                    "background_mask": None,
                    "signage": {
                        "ok": True,
                        "items": [
                            {
                                "text": "کافه نادری",
                                "normalized": "کافه نادری",
                                "score": 0.90,
                                "engine": "synthetic",
                            }
                        ],
                    },
                }
            ],
        },
    )
    monkeypatch.setattr(vp, "predict_visual_prior", lambda *a, **k: dict(vp_tehran))

    def fake_ground(ocr_items, city=None, bbox=None, **kw):
        if bbox and "51." in bbox:
            return {
                "n_queries": 1,
                "n_raw_hits": 1,
                "n_clusters": 1,
                "errors": [],
                "candidates": [
                    {
                        "lat": 35.7050,
                        "lon": 51.4050,
                        "label": "PriorBounded Fuzzy Tehran",
                        "source": "nominatim",
                        "verified_kind": "sign_ocr",
                        "n_clues": 1,
                        "score": 0.70,
                        "raw_lr": 7.5,
                        "ambiguous": False,
                    }
                ],
            }
        return {
            "n_queries": 1,
            "n_raw_hits": 1,
            "n_clusters": 1,
            "errors": [],
            "candidates": [
                {
                    "lat": 29.6100,
                    "lon": 52.5300,
                    "label": "Exact Shiraz Match",
                    "source": "nominatim",
                    "verified_kind": "sign_ocr",
                    "n_clues": 1,
                    "score": 0.72,
                    "raw_lr": 8.0,
                    "ambiguous": False,
                }
            ],
        }

    monkeypatch.setattr(eg, "ground_ocr_entities", fake_ground)
    res = ap.run_auto_geolocation([img], tmp_path / "out", enable_network=True, run_ocr=True)
    assert res["verdict"] == "ABSTAIN", (
        f"Circular VP-bounded recovery requery boosted itself as independent cross-modal agreement: "
        f"verdict={res['verdict']}, top1={res['top3'][0]['label'] if res['top3'] else None}, "
        f"n_clues={res['top3'][0]['n_clues'] if res['top3'] else None}"
    )


# ---------------- Vector 3: Rural Persian Admin Cues & Regional Prior False Locks ----------------


def test_rtc09_city_name_bboxes_substring_match_false_locks_wrong_province() -> None:
    traps = [
        ("خیابان فرشته", "Rasht"),
        ("میدان امیرچقماق", "Qom"),
        ("بیمارستان لقمان", "Qom"),
        ("Darakeh Trail", "Arak"),
        ("Qeysariyeh Bazaar", "Sari"),
    ]
    bad: list[str] = []
    for text, wrong_city in traps:
        res = rc.extract_regional_cues([_ocr(text)])
        if res.get("bbox") is not None:
            bad.append(f"{text!r} -> locked to {res.get('city_name')} (expected no lock, trap={wrong_city})")
    assert not bad, f"Unanchored substring matches in CITY_NAME_BBOXES caused false province locks: {bad}"


def test_rtc10_ten_digit_national_or_postal_code_false_locks_landline_area_code() -> None:
    samples = [
        "کد ملی 0213456789",
        "کد پستی 0312345678",
        "شماره سریال 0711223344",
    ]
    bad: list[str] = []
    for text in samples:
        res = rc.extract_regional_cues([_ocr(text)])
        if res.get("area_codes") or res.get("bbox") is not None:
            bad.append(f"{text!r} -> codes={res.get('area_codes')} city={res.get('city_name')}")
    assert not bad, f"10-digit non-phone ID/serial numbers falsely locked landline area codes: {bad}"


def test_rtc11_non_iranian_arabic_and_afghan_toponyms_not_forced_to_country_ir() -> None:
    samples = [
        "میدان التحریر بغداد",
        "مسجد الحسین کربلا",
        "پل سوخته کابل",
    ]
    bad: list[str] = []
    for text in samples:
        r_cue = rc.extract_regional_cues([_ocr(text)])
        r_hint = eg.infer_script_country_hint([_ocr(text)])
        if r_cue.get("country_code") == "ir" or r_hint == "ir":
            bad.append(f"{text!r} -> regional_cues.cc={r_cue.get('country_code')}, script_hint={r_hint}")
    assert not bad, f"Non-Iranian Arabic/Dari city toponyms forced to country_code='ir': {bad}"


# ---------------- Vector 4: Auto Mode-B Precision, DuckDB Sampling & Failure Modes ----------------


def test_rtc12_estimate_local_elev_range_preserves_below_sea_level_caspian_basins(tmp_path: Path) -> None:
    tif_p = tmp_path / "caspian.tif"
    arr_dem = np.full((32, 32), -26.0, dtype=np.float32)
    with rasterio.open(
        tif_p,
        "w",
        driver="GTiff",
        height=32,
        width=32,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_bounds(49.4, 37.4, 49.6, 37.5, 32, 32),
    ) as ds:
        ds.write(arr_dem, 1)

    pq_p = tmp_path / "anzali_bldgs.parquet"
    con = duckdb.connect()
    con.execute("LOAD spatial;")
    con.execute(
        f"""
        COPY (
            SELECT i AS id,
                   {{'xmin': 49.45 + i*0.001, 'ymin': 37.45, 'xmax': 49.4502 + i*0.001, 'ymax': 37.4502}} AS bbox,
                   ST_MakeEnvelope(49.45 + i*0.001, 37.45, 49.4502 + i*0.001, 37.4502) AS geometry
            FROM range(30) t(i)
        ) TO '{pq_p.as_posix()}' (FORMAT PARQUET)
        """
    )
    con.close()

    lo, hi = mba._estimate_local_elev_range(tif_p, (49.4, 37.4, 49.6, 37.5), bldg_pq=pq_p)
    assert lo <= -26.0 <= hi, (
        f"Below-sea-level Caspian basin (-26 m) clipped out by max(0.0, ...) clamp: elev_range_m=({lo}, {hi})"
    )


def test_rtc13_urban_basin_dem_v2_handles_zero_surviving_200m_cells_without_crash(tmp_path: Path) -> None:
    tif_p = tmp_path / "flat.tif"
    with rasterio.open(
        tif_p,
        "w",
        driver="GTiff",
        height=32,
        width=32,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_bounds(51.3, 35.6, 51.5, 35.8, 32, 32),
    ) as ds:
        ds.write(np.full((32, 32), 1400.0, dtype=np.float32), 1)

    pq_p = tmp_path / "sparse_bldgs.parquet"
    con = duckdb.connect()
    con.execute("LOAD spatial;")
    con.execute(
        f"""
        COPY (
            SELECT i AS id,
                   {{'xmin': 51.35 + i*0.01, 'ymin': 35.65, 'xmax': 51.3502 + i*0.01, 'ymax': 35.6502}} AS bbox,
                   ST_MakeEnvelope(51.35 + i*0.01, 35.65, 51.3502 + i*0.01, 35.6502) AS geometry
            FROM range(3) t(i)
        ) TO '{pq_p.as_posix()}' (FORMAT PARQUET)
        """
    )
    con.close()

    ridge_p = tmp_path / "ridge.json"
    ridge_p.write_text('{"points": [[0, 300], [320, 290], [639, 305]]}', encoding="utf-8")

    try:
        res = ubd.run_urban_basin_dem_v2(
            tif_p,
            ridge_p,
            pq_p,
            bbox=(51.3, 35.6, 51.5, 35.8),
            basin_bbox=(51.28, 35.58, 51.52, 35.82),
            elev_range_m=(1200.0, 1600.0),
        )
    except IndexError as exc:
        raise AssertionError(
            f"run_urban_basin_dem_v2 crashed with IndexError on empty 200 m cell query result: {exc}"
        ) from exc
    assert res.get("hits") == []


def test_rtc14_discover_buildings_parquet_handles_apostrophe_in_directory_path(tmp_path: Path) -> None:
    qdir = tmp_path / "O'Brien_gis"
    qdir.mkdir(parents=True)
    pq_q = qdir / "buildings.parquet"
    pq_sql = pq_q.as_posix().replace("'", "''")
    con = duckdb.connect()
    con.execute("LOAD spatial;")
    con.execute(
        f"""
        COPY (
            SELECT i AS id,
                   {{'xmin': 51.35 + (i%20)*0.001, 'ymin': 35.70 + (i//20)*0.001, 'xmax': 51.3504 + (i%20)*0.001, 'ymax': 35.7004 + (i//20)*0.001}} AS bbox,
                   ST_MakeEnvelope(51.35 + (i%20)*0.001, 35.70 + (i//20)*0.001, 51.3504 + (i%20)*0.001, 35.7004 + (i//20)*0.001) AS geometry
            FROM range(250) t(i)
        ) TO '{pq_sql}' (FORMAT PARQUET)
        """
    )
    con.close()

    found = mba._discover_overlapping_buildings_parquet((51.30, 35.65, 51.45, 35.80), search_dirs=(qdir,))
    assert found == pq_q, (
        f"Unescaped DuckDB SQL f-string silently dropped valid Parquet in path containing apostrophe: {found}"
    )


# ---------------- Vector 5: Security, Resource Safety & Public Release Hygiene ----------------


def test_rtc15_remote_api_token_and_candidate_id_cannot_traverse_outside_out_dir(
    monkeypatch, tmp_path: Path
) -> None:
    out_sub = tmp_path / "nested" / "pivots"
    out_sub.mkdir(parents=True)
    rng = np.random.default_rng(1)
    _, buf = cv2.imencode(".jpg", rng.integers(40, 220, size=(160, 200, 3), dtype=np.uint8))
    jpg_bytes = buf.tobytes()

    monkeypatch.setattr(
        requests,
        "post",
        lambda *a, **k: _FakeResp(
            200,
            payload={
                "list_widgets": [
                    {
                        "widget_type": "POST_ROW",
                        "data": {
                            "title": "t",
                            "action": {"payload": {"token": "x/../../traversed_write"}},
                        },
                    }
                ]
            },
        ),
    )

    def fake_get(url, **k):
        if "posts-v2" in url:
            return _FakeResp(200, text="https://s100.divarcdn.com/static/photo/post/x.jpg")
        if "kartaview" in url:
            return _FakeResp(
                200,
                payload={"result": {"data": [{"fileurlLTh": "https://img.example/1.jpg", "lat": 35.7, "lng": 51.4}]}},
            )
        return _FakeResp(200, content=jpg_bytes)

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(dbp, "classify_outdoor_exterior", lambda *a, **k: {"is_outdoor_exterior": True})
    monkeypatch.setattr(sf, "classify_outdoor_exterior", lambda *a, **k: {"is_outdoor_exterior": True})

    ft._query_divar_exact_alley_photos("کوچه تست", out_sub, max_photos=1)
    sf.kartaview_street_peek("../escaped", 35.7, 51.4, 0.0, out_sub)

    escaped_divar = tmp_path / "nested" / "traversed_write.jpg"
    escaped_kv = tmp_path / "nested" / "escaped_kartaview.jpg"
    assert not escaped_divar.exists() and not escaped_kv.exists(), (
        f"Path traversal escaped out_sub: divar_escaped={escaped_divar.exists()}, "
        f"kartaview_escaped={escaped_kv.exists()}"
    )


def test_rtc16_custody_ledger_detects_stripped_hash_chain_fields(tmp_path: Path) -> None:
    ev = tmp_path / "ev.jpg"
    ev.write_bytes(b"original_evidence")
    ledger = ethics.CustodyLedger("rtc16")
    ledger.record_artifact(ev, role="input_media")
    coc_path = ledger.save(tmp_path / "chain_of_custody.json")

    # Tamper with artifact, update its sha256, and strip chain links
    ev.write_bytes(b"FORGED_EVIDENCE")
    raw = json.loads(coc_path.read_text(encoding="utf-8"))
    raw["records"][0]["sha256"] = ethics.sha256_file(ev)
    raw["records"][0]["size_bytes"] = ev.stat().st_size
    raw["records"][0]["prev_sha256"] = ""
    raw["records"][0]["entry_sha256"] = ""
    coc_path.write_text(json.dumps(raw), encoding="utf-8")

    ver = ethics.CustodyLedger.load(coc_path).verify_all()
    assert ver[0]["ok"] is False and ver[0]["chain_ok"] is False, (
        f"Stripping prev_sha256/entry_sha256 bypassed hash-chain verification: {ver[0]}"
    )


def test_rtc17_corrupt_zero_byte_sibling_in_folder_does_not_poison_sharp_image_degradation() -> None:
    routing = {
        "primary_scene_type": "street_level",
        "results": [
            {
                "source": "00_corrupt.jpg",
                "ok": False,
                "scene_type": "low_signal_unsolvable",
                "quality": {"blur_level": "heavy_blur", "jpeg_blockiness": 1.0},
                "selfie": {"occlusion_fraction": 0.0},
            },
            {
                "source": "01_sharp.jpg",
                "ok": True,
                "scene_type": "street_level",
                "quality": {"blur_level": "sharp", "jpeg_blockiness": 1.01},
                "selfie": {"occlusion_fraction": 0.0},
            },
        ],
    }
    deg = ap._compute_degradation_penalty(routing)
    assert deg["heavy_blur"] is False and deg["lr_scale"] == 1.0, (
        f"Unreadable 0-byte file (ok=False) poisoned sharp sibling image degradation: {deg}"
    )


def test_rtc18_public_release_hygiene_no_case_paths_plaintext_http_or_stale_readme_badge() -> None:
    violations: list[str] = []
    np_load_re = re.compile(r"np\.load\((?![^)]*allow_pickle\s*=\s*False)[^)]*\)")
    http_re = re.compile(r"http://(?!127\.0\.0\.1)")

    for py in sorted((REPO / "sina_osint").rglob("*.py")):
        txt = py.read_text(encoding="utf-8")
        rel = py.relative_to(REPO).as_posix()
        if re.search(r"cases/case_\d+", txt):
            violations.append(f"hardcoded_case_path:{rel}")
        for m in http_re.finditer(txt):
            line_no = txt[: m.start()].count("\n") + 1
            violations.append(f"plaintext_http:{rel}:{line_no}")
        for m in np_load_re.finditer(txt):
            line_no = txt[: m.start()].count("\n") + 1
            violations.append(f"np_load_missing_allow_pickle_false:{rel}:{line_no}")

    readme = (REPO / "README.md").read_text(encoding="utf-8")
    m_badge = re.search(r"Tests-(\d+)%20Passed", readme)
    if not m_badge or int(m_badge.group(1)) < 136:
        violations.append(
            f"stale_readme_test_badge:found={m_badge.group(1) if m_badge else None},expected=136"
        )

    assert not violations, f"Public release hygiene violations: {violations}"
