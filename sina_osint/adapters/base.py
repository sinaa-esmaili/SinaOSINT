"""Pluggable regional adapter protocol for SinaOSINT v2."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol


@dataclass
class StreetPeekResult:
    lat: float
    lon: float
    bearing_deg: float
    source: str
    ok: bool
    image_path: str = ""
    crop_path: str = ""
    junction_dist_m: float = 0.0
    achieved_bearing_deg: float | None = None
    snapped_lat: float | None = None
    snapped_lon: float | None = None
    snapped_dist_m: float | None = None
    recomputed_bearing_deg: float | None = None
    laplacian_var: float = 0.0
    edge_density: float = 0.0
    loading_detected: bool = False
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FacadePhoto:
    source: str
    title: str
    neighborhood: str
    image_url: str
    local_path: str = ""
    lat: float | None = None
    lon: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ClueHit:
    clue_type: str
    raw_text: str
    normalized_text: str
    region_hint: str
    confidence: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RegionAdapter(Protocol):
    """Protocol implemented by every regional adapter (ir_tehran, global, etc.)."""

    code: str

    def street_view_peek(
        self,
        lat: float,
        lon: float,
        bearing_deg: float,
        radius_m: float = 120.0,
    ) -> list[StreetPeekResult]: ...

    def real_estate_pivot(
        self,
        lat: float,
        lon: float,
        query: str = "",
        radius_m: float = 250.0,
    ) -> list[FacadePhoto]: ...

    def exclusion_polygons(self, bbox: tuple[float, float, float, float]) -> Any: ...

    def regional_clues(self, ocr_texts: list[str]) -> list[ClueHit]: ...
