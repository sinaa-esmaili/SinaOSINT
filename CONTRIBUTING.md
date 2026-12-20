# Contributing to SinaOSINT

Thank you for your interest in contributing to **SinaOSINT**!

## Development Setup (CPU-Only)

1. Clone the repository and create a Python 3.11+ virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
   ```
2. Verify your environment and dependencies:
   ```powershell
   $env:GEO_DEVICE = "cpu"
   .\.venv\Scripts\python.exe -m sina_osint doctor --network
   ```
3. Run the full test suite before making changes:
   ```powershell
   $env:GEO_DEVICE = "cpu"
   .\.venv\Scripts\python.exe -m pytest -v
   ```

## Adding a New Regional Adapter

SinaOSINT separates global geolocation algorithms (`sina_osint/core/`) from region-specific data providers (`sina_osint/adapters/`).

1. Copy `sina_osint/adapters/_template/` to `sina_osint/adapters/<region_code>/` (for example, `de_berlin` or `jp_tokyo`).
2. Implement the `RegionAdapter` protocol defined in `sina_osint/adapters/base.py`:
   - `street_view_peek(lat, lon, bearing_deg, radius_m)`
   - `real_estate_pivot(lat, lon, query, radius_m)`
   - `exclusion_polygons(bbox)`
   - `regional_clues(ocr_texts)`
3. Follow the instructions in [sina_osint/adapters/_template/README.md](sina_osint/adapters/_template/README.md) and add unit tests under `tests/`.
4. Keep `sina_osint/core/` 100% region-agnostic and free of hardcoded coordinates or local provider logic.

## Pull Request Checklist

- [ ] All tests pass (`pytest -v` with `GEO_DEVICE=cpu`).
- [ ] **Oracle-Free Isolation:** `sina_osint/` contains zero imports or references to `benchmark.oracle` or `oracle.py`.
- [ ] **Zero Privacy Leaks:** No personal photos, video frames, private coordinates, local OS paths (`C:\Users\...`), or API keys/tokens are included.
- [ ] **CPU-Only Compatibility:** No mandatory GPU/CUDA dependencies added to core modules.
- [ ] Documentation (`README.md`, `CHANGELOG.md`, or docstrings) updated where applicable.
