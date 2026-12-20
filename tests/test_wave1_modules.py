"""Unit tests for Wave 1 new modules: street_morphometry and audio_osint."""

from __future__ import annotations

from pathlib import Path
import wave

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString

from sina_osint.core.audio_osint import analyze_audio_forensics, extract_audio_toponyms
from sina_osint.core.street_morphometry import compute_canopy_periodicity, compute_street_morphometry


def test_street_morphometry_t_junction_angle() -> None:
    cands = pd.DataFrame(
        [
            {"lat": 35.7800, "lon": 51.3700, "az_uphill_deg": 0.0, "length_m": 100.0},
            {"lat": 35.7850, "lon": 51.3750, "az_uphill_deg": 0.0, "length_m": 100.0},
        ]
    )
    # Candidate 0 meets an East-West arterial at its uphill end (90 deg T-junction)
    # Candidate 1 has no nearby cross street
    roads = gpd.GeoDataFrame(
        [
            {"highway": "secondary", "geometry": LineString([(51.368, 35.7805), (51.372, 35.7805)])},
            {"highway": "secondary", "geometry": LineString([(51.368, 35.7795), (51.372, 35.7795)])},
        ],
        geometry="geometry",
        crs="EPSG:4326",
    )
    out = compute_street_morphometry(cands, roads_gdf=roads, buildings_parquet=None)
    assert out.loc[0, "uphill_junc_type"] == "T_perp"
    assert 80.0 <= float(out.loc[0, "uphill_junc_angle_deg"]) <= 90.0
    assert float(out.loc[0, "s_morphometry"]) > float(out.loc[1, "s_morphometry"])


def test_canopy_periodicity_detects_periodic_trees() -> None:
    patch = np.full((256, 256, 3), 60, dtype=np.uint8)
    # Periodic green trees along left side of uphill alley (x=70..105)
    for y in range(40, 220, 24):
        cv2.circle(patch, (88, y), 7, (30, 190, 35), -1)
    res = compute_canopy_periodicity(patch, az_uphill_deg=0.0)
    assert res["canopy_continuity"] > 0.3
    assert res["canopy_periodicity"] > 0.15


def test_audio_osint_enf_50hz_vs_60hz_and_toponyms(tmp_path: Path) -> None:
    sr = 16000
    t = np.arange(0, sr * 5) / sr
    # Synthetic 50 Hz mains hum + noise
    sig = 0.05 * np.sin(2.0 * np.pi * 50.0 * t) + 0.002 * np.random.default_rng(0).normal(size=len(t))
    pcm = np.clip(sig * 32767.0, -32767, 32767).astype(np.int16)
    wav_p = tmp_path / "hum50.wav"
    with wave.open(str(wav_p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    info = analyze_audio_forensics(wav_p)
    assert info["ok"] is True
    assert info["enf_region_hint"] == "50Hz_EUR_ASIA_IR"
    assert info["enf_50_minus_60_db"] > 3.0

    tops = extract_audio_toponyms("الان داریم میریم سمت سعادت آباد نزدیک مترو")
    assert "سعادت آباد" in tops
    assert "مترو" in tops
