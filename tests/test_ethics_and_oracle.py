"""Unit tests for Berkeley Protocol SHA-256 custody and strict oracle self-test."""

from pathlib import Path
import subprocess
import sys

from sina_osint.core.ethics import CustodyLedger, sha256_file


def test_custody_ledger_hash_and_tamper_detection(tmp_path: Path) -> None:
    sample = tmp_path / "video.mp4"
    sample.write_bytes(b"original-video-bytes")

    ledger = CustodyLedger("case_test")
    rec = ledger.record_artifact(sample, role="input_media")
    assert rec.sha256 == sha256_file(sample)

    saved = ledger.save(tmp_path / "custody.json")
    loaded = CustodyLedger.load(saved)
    res_ok = loaded.verify_all()
    assert len(res_ok) == 1 and res_ok[0]["ok"] is True

    # Tamper file
    sample.write_bytes(b"tampered-video-bytes")
    res_bad = loaded.verify_all()
    assert res_bad[0]["ok"] is False
    assert res_bad[0]["status"] == "TAMPERED"


def test_oracle_strict_self_test() -> None:
    res = subprocess.run(
        [sys.executable, "benchmark/oracle.py", "--strict", "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"oracle self-test failed: {res.stdout}\n{res.stderr}"
    assert "PASS" in res.stdout or "[OK]" in res.stdout


def test_oracle_audit_funnel_zero_leakage_and_buckets(tmp_path: Path) -> None:
    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import LineString
    from benchmark.oracle import _save_gt_to, audit_funnel

    gt_lat, gt_lon = 35.757500, 51.409900
    gt_p = tmp_path / "gt.dat"
    aud_p = tmp_path / "audit.log"
    _save_gt_to({"mock_case": [gt_lat, gt_lon]}, str(gt_p))

    # Build a GeoParquet stage where row 250 (Bottom) is within 50m of GT
    far_geom = LineString([(51.3000, 35.7000), (51.3010, 35.7000)])
    near_geom = LineString([(gt_lon - 0.0005, gt_lat + 0.0002), (gt_lon + 0.0005, gt_lat + 0.0002)])
    geoms = [far_geom] * 249 + [near_geom] + [far_geom] * 10
    s_geo = tmp_path / "stage_geo.parquet"
    gpd.GeoDataFrame(
        {"name": [f"street_{i}" for i in range(len(geoms))], "geometry": geoms},
        geometry="geometry",
        crs="EPSG:4326",
    ).to_parquet(s_geo)

    # Top-200 (rank 120, ~250 m away -> 100m=NO, 400m=YES)
    dlat_250m = 250.0 / 110574.0
    rows_200 = [{"lat": 35.70, "lon": 51.30, "name": "Decoy Alley"}] * 119 + [
        {"lat": gt_lat + dlat_250m, "lon": gt_lon, "name": "Secret Target Alley"}
    ] + [{"lat": 35.70, "lon": 51.30, "name": "Decoy Alley"}] * 40
    s_200 = tmp_path / "stage_200.csv"
    pd.DataFrame(rows_200).to_csv(s_200, index=False)

    # Top-50 (rank 25, ~75 m away -> 50m=NO, 100m=YES, 400m=YES)
    dlat_75m = 75.0 / 110574.0
    rows_50 = [{"lat": 35.70, "lon": 51.30}] * 24 + [{"lat": gt_lat + dlat_75m, "lon": gt_lon}]
    s_50 = tmp_path / "stage_50.csv"
    pd.DataFrame(rows_50).to_csv(s_50, index=False)

    # Top-10 (rank 1, N=1 -> 50m=YES, 100m=YES, 400m=YES)
    s_1 = tmp_path / "stage_rank1.csv"
    pd.DataFrame([{"lat": gt_lat, "lon": gt_lon}]).to_csv(s_1, index=False)

    # DROPPED
    s_drop = tmp_path / "stage_drop.csv"
    pd.DataFrame([{"lat": 35.70, "lon": 51.30}] * 5).to_csv(s_drop, index=False)

    rc, out = audit_funnel(
        "mock_case",
        [str(s_geo), str(s_200), str(s_50), str(s_1), f"dropped={s_drop}"],
        gt_path=str(gt_p),
        audit_path=str(aud_p),
    )
    assert rc == 0
    lines = out.strip().splitlines()
    assert len(lines) == 5
    assert "Stage stage_geo (N=260): Retained within 50 m? YES | Retained within 100 m? YES | Retained within 400 m? YES | Percentile Bucket: Bottom" == lines[0]
    assert "Stage stage_200 (N=160): Retained within 50 m? NO | Retained within 100 m? NO | Retained within 400 m? YES | Percentile Bucket: Top-200" == lines[1]
    assert "Stage stage_50 (N=25): Retained within 50 m? NO | Retained within 100 m? YES | Retained within 400 m? YES | Percentile Bucket: Top-50" == lines[2]
    assert "Stage stage_rank1 (N=1): Retained within 50 m? YES | Retained within 100 m? YES | Retained within 400 m? YES | Percentile Bucket: Top-10" == lines[3]
    assert "Stage dropped (N=5): Retained within 50 m? NO | Retained within 100 m? NO | Retained within 400 m? NO | Percentile Bucket: DROPPED" == lines[4]

    # Strict zero-leakage checks
    for forbidden in ["35.7575", "51.4099", "Secret Target", "Decoy Alley", "km", "250.0", "250 m", "rank="]:
        assert forbidden not in out, f"Leakage '{forbidden}' found in audit_funnel output"

    # Confirm AUDIT_FUNNEL logged without touching attempts JSON
    aud_txt = aud_p.read_text(encoding="utf-8")
    assert "mode=AUDIT_FUNNEL" in aud_txt
    assert not (tmp_path / "attempts.json").exists()
