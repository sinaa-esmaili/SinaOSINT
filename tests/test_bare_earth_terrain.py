"""Unit tests for sina_osint.core.bare_earth_terrain."""

from pathlib import Path
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from shapely.geometry import LineString, Polygon

from sina_osint.core.bare_earth_terrain import (
    consolidate_residential_ways,
    filter_excluded_roads,
    score_terrain_candidates,
)


def test_consolidate_colinear_split_ways_and_zero_drop_parallel() -> None:
    # Alley A split into 3 colinear 30m segments (each < 75m, total ~90m)
    # Parallel Alley B 70m north (also ~90m)
    # Total ~111,320 m/deg lon * cos(35.78) ~ 90,300 m/deg
    dlon_30m = 30.0 / (111320.0 * 0.811)
    dlat_70m = 70.0 / 110574.0
    lat0, lon0 = 35.7800, 51.4200

    roads = gpd.GeoDataFrame(
        [
            {
                "feature_id": "a1",
                "name": "کوچه الف",
                "highway": "residential",
                "geometry": LineString([(lon0, lat0), (lon0 + dlon_30m, lat0)]),
            },
            {
                "feature_id": "a2",
                "name": "کوچه الف",
                "highway": "residential",
                "geometry": LineString([(lon0 + dlon_30m, lat0), (lon0 + 2 * dlon_30m, lat0)]),
            },
            {
                "feature_id": "a3",
                "name": "کوچه الف",
                "highway": "residential",
                "geometry": LineString([(lon0 + 2 * dlon_30m, lat0), (lon0 + 3 * dlon_30m, lat0)]),
            },
            {
                "feature_id": "b1",
                "name": "کوچه ب",
                "highway": "residential",
                "geometry": LineString([(lon0, lat0 + dlat_70m), (lon0 + 3 * dlon_30m, lat0 + dlat_70m)]),
            },
        ],
        geometry="geometry",
        crs="EPSG:4326",
    )

    merged = consolidate_residential_ways(roads, min_length_m=35.0)
    assert len(merged) == 2
    assert set(merged["name"]) == {"کوچه الف", "کوچه ب"}
    assert merged.loc[merged["name"] == "کوچه الف", "n_merged"].iloc[0] == 3
    assert merged.loc[merged["name"] == "کوچه الف", "length_m"].iloc[0] >= 85.0


def test_soft_slope_scoring_and_exclusion_filtering(tmp_path: Path) -> None:
    # Create synthetic bare-earth DEM raster sloping upward to the East at ~4.5% grade
    # (which the old >=6.0% cutoff dropped, but FABDEM >=3.0% soft scoring retains!)
    w, s, e, n = 51.410, 35.775, 51.430, 35.785
    width, height = 200, 100
    # East-west span ~1806 m -> 4.5% grade = ~81 m rise across raster
    x_elev = np.linspace(1400.0, 1481.0, width, dtype=np.float32)
    dem = np.tile(x_elev, (height, 1))
    dem_path = tmp_path / "syn_fabdem.tif"
    tf = from_bounds(w, s, e, n, width, height)
    with rasterio.open(
        dem_path, "w", driver="GTiff", height=height, width=width, count=1,
        dtype="float32", crs="EPSG:4326", transform=tf,
    ) as dst:
        dst.write(dem, 1)

    roads = gpd.GeoDataFrame(
        [
            {
                "feature_id": "keep_alley",
                "name": "کوچه ۴.۵ درصد",
                "highway": "residential",
                "length_m": 180.0,
                "geometry": LineString([(51.415, 35.780), (51.417, 35.780)]),
            },
            {
                "feature_id": "mil_alley",
                "name": "پادگان",
                "highway": "residential",
                "length_m": 180.0,
                "geometry": LineString([(51.422, 35.780), (51.424, 35.780)]),
            },
        ],
        geometry="geometry",
        crs="EPSG:4326",
    )
    exclusions = gpd.GeoDataFrame(
        [
            {
                "name": "Military Base",
                "category": "military",
                "geometry": Polygon([(51.421, 35.778), (51.425, 35.778), (51.425, 35.782), (51.421, 35.782)]),
            }
        ],
        geometry="geometry",
        crs="EPSG:4326",
    )

    kept, removed = filter_excluded_roads(roads, exclusions)
    assert len(kept) == 1 and kept.iloc[0]["feature_id"] == "keep_alley"
    assert len(removed) == 1 and removed.iloc[0]["feature_id"] == "mil_alley"

    scored = score_terrain_candidates(kept, dem_path, min_grade_pct=3.0)
    assert len(scored) == 1
    assert 3.5 <= scored.iloc[0]["mean_grade_pct"] <= 5.5
    assert scored.iloc[0]["s_slope"] > 0.3
