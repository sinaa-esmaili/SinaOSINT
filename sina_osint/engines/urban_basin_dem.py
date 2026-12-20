"""Compatibility shim re-exporting `sina_osint.core.urban_basin_dem` (RT-24).

The legacy duplicate implementation in `sina_osint/engines/urban_basin_dem.py` has been
consolidated into `sina_osint.core.urban_basin_dem`.
"""

from __future__ import annotations

from sina_osint.core.urban_basin_dem import *  # noqa: F401, F403
from sina_osint.core.urban_basin_dem import run_urban_basin_dem_v2 as run_urban_basin_dem

__all__ = ["run_urban_basin_dem", "run_urban_basin_dem_v2"]
