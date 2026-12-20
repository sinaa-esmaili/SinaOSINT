"""SinaOSINT v6.4.0 — CPU-first, Street-View-free visual geolocation engine."""

from __future__ import annotations

import os
from typing import Any

os.environ.setdefault("GEO_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

__version__ = "6.4.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "run_auto_geolocation": ("sina_osint.core.auto_pipeline", "run_auto_geolocation"),
    "load_regional_cue_pack": ("sina_osint.core.regional_cues", "load_regional_cue_pack"),
    "list_registered_regions": ("sina_osint.core.regional_cues", "list_registered_regions"),
    "query_visual_reference_index": ("sina_osint.core.visual_index", "query_visual_reference_index"),
    "build_visual_index": ("sina_osint.core.visual_index", "build_visual_index"),
    "list_visual_indices": ("sina_osint.core.visual_index", "list_visual_indices"),
}

__all__ = ["__version__", *sorted(_LAZY_EXPORTS)]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    import importlib

    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
