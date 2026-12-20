"""Boilerplate regional adapter implementing the RegionAdapter protocol."""

from __future__ import annotations

import geopandas as gpd

from sina_osint.adapters.base import ClueHit, FacadePhoto, StreetPeekResult


class TemplateRegionAdapter:
    """Copy and customize this class for a new regional adapter."""

    code: str = "template_region"

    def street_view_peek(
        self,
        lat: float,
        lon: float,
        bearing_deg: float,
        radius_m: float = 120.0,
    ) -> list[StreetPeekResult]:
        """Fetch or synthesize street-level imagery near (lat, lon) along bearing_deg."""
        return [
            StreetPeekResult(
                lat=lat,
                lon=lon,
                bearing_deg=bearing_deg,
                source=self.code,
                ok=False,
                note="Not implemented: connect a public street-level imagery provider.",
            )
        ]

    def real_estate_pivot(
        self,
        lat: float,
        lon: float,
        query: str = "",
        radius_m: float = 250.0,
    ) -> list[FacadePhoto]:
        """Return outdoor-verified facade photos from local public listings."""
        return []

    def exclusion_polygons(self, bbox: tuple[float, float, float, float]) -> gpd.GeoDataFrame:
        """Return regional non-residential exclusion polygons in EPSG:4326."""
        return gpd.GeoDataFrame(
            columns=["name", "category", "geometry"],
            geometry="geometry",
            crs="EPSG:4326",
        )

    def regional_clues(self, ocr_texts: list[str]) -> list[ClueHit]:
        """Extract region-specific postal, phone, transit, or signage clues from OCR text."""
        return []
