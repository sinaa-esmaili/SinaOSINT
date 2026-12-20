"""Pluggable JSON/YAML registry for regional area-code and city-bbox cue packs.

Allows contributors to extend SinaOSINT beyond Iran without modifying core regex
or matching logic in `regional_cues.py`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any


def _validate_bbox(bbox: Any, label: str) -> tuple[float, float, float, float]:
    """Validate and return a finite WGS84 `(west, south, east, north)` tuple."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"Invalid bbox for '{label}': expected 4-element [west, south, east, north]")
    try:
        w, s, e, n = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric bbox for '{label}': {bbox!r}") from exc
    if not all(math.isfinite(v) for v in (w, s, e, n)):
        raise ValueError(f"Non-finite bbox for '{label}': {bbox!r}")
    if not (-180.0 <= w < e <= 180.0 and -90.0 <= s < n <= 90.0):
        raise ValueError(f"Out-of-range WGS84 bbox for '{label}': {(w, s, e, n)}")
    return (w, s, e, n)


def register_country_area_codes(
    country_code: str,
    codes: dict[str, tuple[str, str, tuple[float, float, float, float]]],
) -> None:
    """Extension hook to register additional country landline area-code tables."""
    from sina_osint.core import regional_cues as rc

    cc = country_code.strip().lower()
    if not cc:
        return
    normalized: dict[str, tuple[str, str, tuple[float, float, float, float]]] = {}
    for code, entry in codes.items():
        code_s = str(code).strip()
        if not code_s:
            continue
        city_n, prov_n, bb = entry
        normalized[code_s] = (str(city_n).strip(), str(prov_n).strip(), _validate_bbox(bb, f"{cc}:{code_s}"))
    rc.AREA_CODE_REGISTRY.setdefault(cc, {}).update(normalized)


def register_city_bboxes(
    cities: dict[str, tuple[str, str, tuple[float, float, float, float]]],
) -> None:
    """Register city-name tokens and keep word-boundary regexes synchronized in-place."""
    from sina_osint.core import regional_cues as rc

    for raw_tok, entry in cities.items():
        tok = str(raw_tok).strip().lower()
        if not tok:
            continue
        city_n, cc, bb = entry
        cc_n = str(cc).strip().lower()
        if not cc_n:
            raise ValueError(f"Missing country_code for city token '{tok}'")
        rc.CITY_NAME_BBOXES[tok] = (str(city_n).strip(), cc_n, _validate_bbox(bb, tok))
        rc._CITY_NAME_PATTERNS[tok] = re.compile(
            rf"(?<![\w\u0600-\u06ff]){re.escape(tok)}(?![\w\u0600-\u06ff])",
            re.IGNORECASE,
        )


def load_regional_cue_pack(path: str | Path) -> dict[str, Any]:
    """Load and register an external regional cue pack (`.json`, `.yaml`, or `.yml`).

    Expected schema::

        {
          "country_code": "de",
          "area_codes": {
            "030": {"city": "Berlin", "province": "Berlin", "bbox": [13.08, 52.33, 13.76, 52.68]}
          },
          "cities": {
            "berlin": {"city": "Berlin", "bbox": [13.08, 52.33, 13.76, 52.68]}
          },
          "foreign_toponyms": {}
        }
    """
    pack_path = Path(path)
    if not pack_path.is_file():
        raise FileNotFoundError(f"Regional cue pack not found: {pack_path}")

    suffix = pack_path.suffix.lower()
    raw_text = pack_path.read_text(encoding="utf-8")
    if suffix == ".json":
        data = json.loads(raw_text)
    elif suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "Loading YAML regional cue packs requires PyYAML (`pip install pyyaml`). "
                "Use `.json` packs for zero extra dependencies."
            ) from exc
        data = yaml.safe_load(raw_text)
    else:
        raise ValueError(f"Unsupported regional cue pack format '{suffix}'. Use .json, .yaml, or .yml.")

    if not isinstance(data, dict):
        raise ValueError(f"Regional cue pack root must be an object/mapping: {pack_path}")

    cc = str(data.get("country_code", "") or "").strip().lower()
    if not cc or len(cc) < 2:
        raise ValueError(f"Regional cue pack requires a valid ISO 'country_code': {pack_path}")

    area_codes_in = data.get("area_codes") or {}
    if not isinstance(area_codes_in, dict):
        raise ValueError("'area_codes' must be a mapping of code -> {city, province, bbox}")
    parsed_codes: dict[str, tuple[str, str, tuple[float, float, float, float]]] = {}
    for code, info in area_codes_in.items():
        if not isinstance(info, dict):
            raise ValueError(f"Invalid area code entry for '{code}': expected mapping")
        city_n = str(info.get("city", "") or "").strip()
        prov_n = str(info.get("province", city_n) or city_n).strip()
        if not city_n:
            raise ValueError(f"Area code '{code}' is missing 'city'")
        parsed_codes[str(code).strip()] = (city_n, prov_n, _validate_bbox(info.get("bbox"), f"{cc}:{code}"))

    cities_in = data.get("cities") or {}
    if not isinstance(cities_in, dict):
        raise ValueError("'cities' must be a mapping of token -> {city, bbox[, country_code]}")
    parsed_cities: dict[str, tuple[str, str, tuple[float, float, float, float]]] = {}
    for tok, info in cities_in.items():
        if not isinstance(info, dict):
            raise ValueError(f"Invalid city entry for '{tok}': expected mapping")
        city_n = str(info.get("city", "") or "").strip()
        city_cc = str(info.get("country_code", cc) or cc).strip().lower()
        if not city_n:
            raise ValueError(f"City token '{tok}' is missing 'city'")
        parsed_cities[str(tok).strip().lower()] = (city_n, city_cc, _validate_bbox(info.get("bbox"), str(tok)))

    if parsed_codes:
        register_country_area_codes(cc, parsed_codes)
    if parsed_cities:
        register_city_bboxes(parsed_cities)

    foreign_in = data.get("foreign_toponyms") or {}
    if isinstance(foreign_in, dict) and foreign_in:
        from sina_osint.core import regional_cues as rc

        for tok, f_cc in foreign_in.items():
            tok_s = str(tok).strip()
            fcc_s = str(f_cc).strip().lower()
            if tok_s and fcc_s:
                rc.FOREIGN_ARABIC_DARI_TOPONYMS[tok_s] = fcc_s
                rc._FOREIGN_TOPONYM_PATTERNS.append(
                    (tok_s, fcc_s, re.compile(rf"(?<![\w\u0600-\u06ff]){re.escape(tok_s)}(?![\w\u0600-\u06ff])"))
                )

    return {
        "country_code": cc,
        "n_area_codes": len(parsed_codes),
        "n_cities": len(parsed_cities),
        "path": str(pack_path),
    }


def list_registered_regions() -> dict[str, Any]:
    """Return a summary of currently registered country area-code and city cue tables."""
    from sina_osint.core import regional_cues as rc

    area_counts = {cc: len(codes) for cc, codes in sorted(rc.AREA_CODE_REGISTRY.items())}
    city_counts: dict[str, int] = {}
    for _, cc, _ in rc.CITY_NAME_BBOXES.values():
        city_counts[cc] = city_counts.get(cc, 0) + 1
    countries = sorted(set(area_counts) | set(city_counts))
    return {
        "countries": countries,
        "area_code_counts": area_counts,
        "city_cue_counts": dict(sorted(city_counts.items())),
    }


__all__ = [
    "register_country_area_codes",
    "register_city_bboxes",
    "load_regional_cue_pack",
    "list_registered_regions",
]
