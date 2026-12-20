# Regional Adapter Template

Use this template to add a new city or country adapter to **SinaOSINT** without modifying `sina_osint/core/`.

## Steps

1. Copy this directory (`_template/`) to `sina_osint/adapters/<region_code>/` (for example, `de_berlin` or `jp_tokyo`).
2. Rename `adapter_template.py` to `adapter.py` and add an `__init__.py` exporting your adapter class.
3. Implement all four methods of the `RegionAdapter` protocol (`sina_osint/adapters/base.py`):
   - `street_view_peek(lat, lon, bearing_deg, radius_m)` -> `list[StreetPeekResult]`
   - `real_estate_pivot(lat, lon, query, radius_m)` -> `list[FacadePhoto]`
   - `exclusion_polygons(bbox)` -> `geopandas.GeoDataFrame` (`EPSG:4326`)
   - `regional_clues(ocr_texts)` -> `list[ClueHit]`
4. Ensure all network calls respect rate limits, use `timeout=...`, and degrade gracefully on errors.
5. Add unit tests under `tests/` and run `pytest -v` with `GEO_DEVICE=cpu`.
