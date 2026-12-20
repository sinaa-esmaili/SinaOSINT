"""Unit tests for Stage 4 micro_resection, Bing quadkey, and construction_listing_pivot."""

from __future__ import annotations

from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_bounds
from shapely.geometry import LineString

from sina_osint.adapters.ir_tehran.construction_listing_pivot import (
    expand_tehran_neighborhood_slugs,
    match_listings_to_micro_alleys,
    normalize_persian_alley_name,
)
from sina_osint.core.micro_resection import (
    dedup_cluster_centers,
    extract_micro_zone_alleys,
    score_micro_zone_alleys,
)
from sina_osint.core.multitemporal_change import tile_to_quadkey


def test_tile_to_quadkey_and_cluster_dedup() -> None:
    assert tile_to_quadkey(0, 0, 1) == "0"
    assert tile_to_quadkey(1, 1, 1) == "3"
    assert len(tile_to_quadkey(336820, 206410, 19)) == 19

    df = pd.DataFrame(
        [
            {"lat": 35.7800, "lon": 51.4200, "s_v7": 0.92},
            {"lat": 35.7810, "lon": 51.4210, "s_v7": 0.90},  # ~140m away -> merged into cluster 1
            {"lat": 35.7600, "lon": 51.4770, "s_v7": 0.89},  # >5 km away -> cluster 2
        ]
    )
    clusters = dedup_cluster_centers(df, cluster_radius_m=500.0, max_clusters=3)
    assert len(clusters) == 2


def test_extract_and_score_micro_zone_alleys(tmp_path: Path) -> None:
    # Synthetic 3% DEM
    w, s, e, n = 51.415, 35.775, 51.430, 35.788
    dem = np.tile(np.linspace(1500.0, 1545.0, 100, dtype=np.float32), (100, 1))
    dem_p = tmp_path / "syn.tif"
    with rasterio.open(
        dem_p, "w", driver="GTiff", height=100, width=100, count=1,
        dtype="float32", crs="EPSG:4326", transform=from_bounds(w, s, e, n, 100, 100),
    ) as dst:
        dst.write(dem, 1)

    roads = gpd.GeoDataFrame(
        [
            {"feature_id": "alley_target", "name": "کوچه گلدان", "highway": "residential", "length_m": 110.0, "geometry": LineString([(51.420, 35.781), (51.4212, 35.781)])},
            {"feature_id": "alley_decoy", "name": "کوچه دیگر", "highway": "residential", "length_m": 110.0, "geometry": LineString([(51.420, 35.782), (51.4212, 35.782)])},
            {"feature_id": "alley_far", "name": "دور", "highway": "residential", "length_m": 110.0, "geometry": LineString([(51.450, 35.781), (51.4512, 35.781)])},
        ],
        geometry="geometry",
        crs="EPSG:4326",
    )
    clusters = [{"cluster_id": 1, "lat": 35.7812, "lon": 51.4206}]
    micro_df = extract_micro_zone_alleys(clusters, roads, dem_p, buildings_parquet=None, radius_m=500.0)
    assert set(micro_df["feature_id"]) == {"alley_target", "alley_decoy"}

    # Synthetic multi-epoch patches: alley_target gets strong right-side construction + left-side green canopy
    def _mock_epochs(la: float, lo: float) -> dict[str, np.ndarray | None]:
        base = np.full((256, 256, 3), 65, dtype=np.uint8)
        after = base.copy()
        if abs(la - 35.781) < 0.0004:
            # Left green canopy + upper-right bright construction/blue hoarding
            after[30:220, 50:115, :] = (35, 165, 45)
            after[30:170, 145:215, :] = (230, 150, 40)
        return {"esri_2025": after, "wb_2021": base, "wb_2023": base, "wb_2024": base, "bing_19": base, "yandex_18": None}

    scored = score_micro_zone_alleys(micro_df, epochs_fn=_mock_epochs)
    assert scored.iloc[0]["feature_id"] == "alley_target"
    assert scored.iloc[0]["right_multi_change"] > scored.iloc[1]["right_multi_change"]
    assert scored.iloc[0]["strict_left_canopy"] > scored.iloc[1]["strict_left_canopy"]


def test_construction_listing_pivot_persian_matching() -> None:
    assert normalize_persian_alley_name("کوچه گل‌افشان") == "گل افشان"
    slugs = expand_tehran_neighborhood_slugs("جردن - پارک ملت")
    assert "جردن" in slugs and "امانیه" in slugs

    micro_df = pd.DataFrame(
        [
            {"feature_id": "f1", "name": "کوچه گل افشان", "lat": 35.7800, "lon": 51.4210},
            {"feature_id": "f2", "name": "کوچه سرو", "lat": 35.7820, "lon": 51.4220},
        ]
    )
    listings = [
        {"token": "tok1", "title": "پیش فروش آپارتمان جردن گل افشان", "description": "در حال ساخت طبقه ۴", "lat": None, "lon": None},
    ]
    matches = match_listings_to_micro_alleys(micro_df, listings)
    assert "f1" in matches and matches["f1"]["listing_match_score"] >= 0.85
    assert "f2" not in matches
