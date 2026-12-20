"""Iran / Tehran regional adapter (Neshan 360 Junction-Peek, Balad, Divar, Wikimapia)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sina_osint.adapters.base import ClueHit, FacadePhoto, StreetPeekResult
from sina_osint.adapters.ir_tehran.divar_balad_pivot import balad_lookup, divar_neighborhood_photos, is_specific_neighborhood
from sina_osint.adapters.ir_tehran.neshan_junction_peek import NeshanJunctionPeeker, find_nearest_arterial_junction
from sina_osint.adapters.ir_tehran.street_fallbacks import multi_provider_street_peek, wikimedia_geosearch_photos
from sina_osint.adapters.ir_tehran.wikimapia_exclusions import load_tehran_exclusions
from sina_osint.core.video_forensics_ocr import normalize_persian_arabic, to_ascii_digits


class IrTehranAdapter:
    code: str = "ir_tehran"

    def __init__(self, out_dir: str | Path = Path("cases/ir_tehran_cache")) -> None:
        self.out_dir = Path(out_dir)
        self.peeker = NeshanJunctionPeeker(out_dir=self.out_dir / "neshan_peek")

    def street_view_peek(
        self,
        lat: float,
        lon: float,
        bearing_deg: float,
        radius_m: float = 120.0,
        roads_gdf: Any = None,
        candidate_id: str = "cand",
    ) -> list[StreetPeekResult]:
        junc = find_nearest_arterial_junction(lat, lon, bearing_deg, roads_gdf=roads_gdf, max_dist_m=radius_m)
        res = self.peeker.peek_junction(
            candidate_id=candidate_id,
            j_lat=junc["j_lat"],
            j_lon=junc["j_lon"],
            look_bearing_deg=junc["look_bearing_deg"],
            junction_dist_m=junc["dist_m"],
        )
        if not res.ok:
            fb = multi_provider_street_peek(
                candidate_id=candidate_id,
                lat=lat,
                lon=lon,
                bearing_deg=junc["look_bearing_deg"],
                out_dir=self.out_dir / "street_fallbacks",
                radius_m=max(radius_m, 150.0),
            )
            if fb.ok:
                return [fb]
        return [res]

    def real_estate_pivot(
        self,
        lat: float,
        lon: float,
        query: str = "",
        radius_m: float = 250.0,
    ) -> list[FacadePhoto]:
        nb = query.strip()
        if not is_specific_neighborhood(nb):
            rev = balad_lookup(lat, lon)
            nb = str(rev.get("neighborhood") or "").strip()
        photos: list[FacadePhoto] = []
        if is_specific_neighborhood(nb):
            photos.extend(
                divar_neighborhood_photos(
                    neighborhood_query=nb,
                    lat=lat,
                    lon=lon,
                    max_photos=6,
                    out_dir=self.out_dir / "divar",
                    require_outdoor=True,
                )
            )
        if len(photos) < 4:
            photos.extend(
                wikimedia_geosearch_photos(
                    lat=lat,
                    lon=lon,
                    out_dir=self.out_dir / "wikimedia",
                    neighborhood=nb or "geosearch",
                    radius_m=int(max(radius_m, 500.0)),
                    max_photos=4 - len(photos),
                )
            )
        return photos

    def exclusion_polygons(self, bbox: tuple[float, float, float, float]) -> Any:
        return load_tehran_exclusions(bbox=bbox)

    def regional_clues(self, ocr_texts: list[str]) -> list[ClueHit]:
        hits: list[ClueHit] = []
        for raw in ocr_texts:
            norm = normalize_persian_arabic(raw)
            ascii_txt = to_ascii_digits(norm)
            if "داربست" in norm:
                hits.append(ClueHit("scaffolding_banner", raw, norm, "Iran scaffolding banner", 0.75))
            if "110" in ascii_txt:
                hits.append(ClueHit("graffiti_110", raw, ascii_txt, "Iran police / tag 110", 0.5))
            if "تهران" in norm or "021" in ascii_txt:
                hits.append(ClueHit("tehran_prefix", raw, ascii_txt, "Tehran 021 / city tag", 0.85))
        return hits
