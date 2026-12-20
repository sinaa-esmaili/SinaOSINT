"""Global fallback adapter (zero region-specific dependencies)."""

from __future__ import annotations

import geopandas as gpd

from sina_osint.adapters.base import ClueHit, FacadePhoto, StreetPeekResult


class GlobalFallbackAdapter:
    code: str = "global"

    def street_view_peek(
        self,
        lat: float,
        lon: float,
        bearing_deg: float,
        radius_m: float = 120.0,
    ) -> list[StreetPeekResult]:
        return [
            StreetPeekResult(
                lat=lat,
                lon=lon,
                bearing_deg=bearing_deg,
                source="global_fallback",
                ok=False,
                note="No regional street-view adapter configured; use Mapillary/Panoramax or satellite verification.",
            )
        ]

    def real_estate_pivot(
        self,
        lat: float,
        lon: float,
        query: str = "",
        radius_m: float = 250.0,
    ) -> list[FacadePhoto]:
        return []

    def exclusion_polygons(self, bbox: tuple[float, float, float, float]) -> gpd.GeoDataFrame:
        return gpd.GeoDataFrame(columns=["name", "category", "geometry"], geometry="geometry", crs="EPSG:4326")

    def regional_clues(self, ocr_texts: list[str]) -> list[ClueHit]:
        return []
