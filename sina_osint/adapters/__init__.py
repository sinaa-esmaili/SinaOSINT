"""Pluggable regional adapters for SinaOSINT v6.0.0."""

from sina_osint.adapters.base import ClueHit, FacadePhoto, RegionAdapter, StreetPeekResult


def get_region_adapter(region: str = "global") -> RegionAdapter:
    """Resolve a region code to its pluggable adapter (defaults to global fallback)."""
    key = (region or "global").strip().lower()
    if key in ("ir_tehran", "tehran", "ir-tehran"):
        from sina_osint.adapters.ir_tehran.adapter import TehranAdapter

        return TehranAdapter()
    from sina_osint.adapters.global_fallback.adapter import GlobalFallbackAdapter

    return GlobalFallbackAdapter()


__all__ = ["ClueHit", "FacadePhoto", "RegionAdapter", "StreetPeekResult", "get_region_adapter"]
