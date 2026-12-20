"""Extensible regional phone area-code and urban prefix cue extractor (100% global core module).

Zero oracle / ground-truth reads. Pure public national numbering plans and city-level
bounding boxes used to disambiguate ambiguous street/business OCR tokens (e.g. `امیرکبیر`).

Starts with Iran's complete national landline area-code registry (Persian `۰۲۱` and ASCII `021`
digits) and provides `register_country_area_codes(...)` for extending to any other country.
"""

from __future__ import annotations

import re
from typing import Any

from sina_osint.core.video_forensics_ocr import normalize_persian_arabic, to_ascii_digits

# Format: country_code -> { area_code: (city_name, province, (west, south, east, north)) }
AREA_CODE_REGISTRY: dict[str, dict[str, tuple[str, str, tuple[float, float, float, float]]]] = {
    "ir": {
        "021": ("Tehran", "Tehran", (51.05, 35.52, 51.65, 35.85)),
        "026": ("Karaj", "Alborz", (50.65, 35.72, 51.15, 35.98)),
        "031": ("Isfahan", "Isfahan", (51.40, 32.45, 51.95, 32.85)),
        "071": ("Shiraz", "Fars", (52.32, 29.40, 52.82, 29.78)),
        "051": ("Mashhad", "Razavi Khorasan", (59.35, 36.12, 59.88, 36.45)),
        "025": ("Qom", "Qom", (50.65, 34.48, 51.08, 34.78)),
        "011": ("Amol", "Mazandaran", (50.55, 36.15, 53.95, 36.90)),
        "013": ("Rasht", "Gilan", (48.85, 36.95, 50.25, 37.65)),
        "041": ("Tabriz", "East Azerbaijan", (45.98, 37.90, 46.55, 38.25)),
        "035": ("Yazd", "Yazd", (54.10, 31.70, 54.60, 32.08)),
        "061": ("Ahvaz", "Khuzestan", (48.45, 31.15, 48.95, 31.50)),
        "034": ("Kerman", "Kerman", (56.82, 30.10, 57.30, 30.45)),
        "083": ("Kermanshah", "Kermanshah", (46.85, 34.18, 47.30, 34.48)),
        "044": ("Urmia", "West Azerbaijan", (44.85, 37.38, 45.28, 37.70)),
        "081": ("Hamadan", "Hamadan", (48.32, 34.65, 48.72, 34.95)),
        "028": ("Qazvin", "Qazvin", (49.82, 36.12, 50.22, 36.42)),
        "024": ("Zanjan", "Zanjan", (48.30, 36.52, 48.70, 36.82)),
        "045": ("Ardabil", "Ardabil", (48.10, 38.10, 48.50, 38.40)),
        "076": ("Bandar Abbas", "Hormozgan", (56.05, 27.05, 56.50, 27.35)),
        "077": ("Bushehr", "Bushehr", (50.65, 28.78, 51.02, 29.10)),
        "054": ("Zahedan", "Sistan and Baluchestan", (60.65, 29.32, 61.05, 29.65)),
        "086": ("Arak", "Markazi", (49.50, 33.95, 49.90, 34.25)),
        "087": ("Sanandaj", "Kurdistan", (46.82, 35.15, 47.20, 35.48)),
        "066": ("Khorramabad", "Lorestan", (48.18, 33.32, 48.55, 33.65)),
        "017": ("Gorgan", "Golestan", (54.22, 36.70, 54.65, 37.00)),
        "023": ("Semnan", "Semnan", (53.20, 35.42, 53.60, 35.72)),
        "038": ("Shahrekord", "Chaharmahal and Bakhtiari", (50.68, 32.18, 51.05, 32.48)),
        "074": ("Yasuj", "Kohgiluyeh and Boyer-Ahmad", (51.42, 30.52, 51.78, 30.82)),
        "084": ("Ilam", "Ilam", (46.25, 33.48, 46.60, 33.80)),
        "056": ("Birjand", "South Khorasan", (59.02, 32.72, 59.42, 33.02)),
        "058": ("Bojnurd", "North Khorasan", (57.15, 37.32, 57.55, 37.62)),
    }
}

# Explicit city-name secondary cues (Persian / English) for when no landline area code appears in OCR.
CITY_NAME_BBOXES: dict[str, tuple[str, str, tuple[float, float, float, float]]] = {
    "تهران": ("Tehran", "ir", (51.05, 35.52, 51.65, 35.85)),
    "tehran": ("Tehran", "ir", (51.05, 35.52, 51.65, 35.85)),
    "اصفهان": ("Isfahan", "ir", (51.40, 32.45, 51.95, 32.85)),
    "isfahan": ("Isfahan", "ir", (51.40, 32.45, 51.95, 32.85)),
    "شیراز": ("Shiraz", "ir", (52.32, 29.40, 52.82, 29.78)),
    "shiraz": ("Shiraz", "ir", (52.32, 29.40, 52.82, 29.78)),
    "مشهد": ("Mashhad", "ir", (59.35, 36.12, 59.88, 36.45)),
    "mashhad": ("Mashhad", "ir", (59.35, 36.12, 59.88, 36.45)),
    "قم": ("Qom", "ir", (50.65, 34.48, 51.08, 34.78)),
    "qom": ("Qom", "ir", (50.65, 34.48, 51.08, 34.78)),
    "آمل": ("Amol", "ir", (52.20, 36.36, 52.50, 36.58)),
    "amol": ("Amol", "ir", (52.20, 36.36, 52.50, 36.58)),
    "رشت": ("Rasht", "ir", (49.42, 37.16, 49.74, 37.40)),
    "rasht": ("Rasht", "ir", (49.42, 37.16, 49.74, 37.40)),
    "تبریز": ("Tabriz", "ir", (45.98, 37.90, 46.55, 38.25)),
    "tabriz": ("Tabriz", "ir", (45.98, 37.90, 46.55, 38.25)),
    "یزد": ("Yazd", "ir", (54.10, 31.70, 54.60, 32.08)),
    "yazd": ("Yazd", "ir", (54.10, 31.70, 54.60, 32.08)),
    "کرج": ("Karaj", "ir", (50.65, 35.72, 51.15, 35.98)),
    "karaj": ("Karaj", "ir", (50.65, 35.72, 51.15, 35.98)),
    "اهواز": ("Ahvaz", "ir", (48.45, 31.15, 48.95, 31.50)),
    "ahvaz": ("Ahvaz", "ir", (48.45, 31.15, 48.95, 31.50)),
    "کرمان": ("Kerman", "ir", (56.82, 30.10, 57.30, 30.45)),
    "kerman": ("Kerman", "ir", (56.82, 30.10, 57.30, 30.45)),
    "کرمانشاه": ("Kermanshah", "ir", (46.85, 34.18, 47.30, 34.48)),
    "kermanshah": ("Kermanshah", "ir", (46.85, 34.18, 47.30, 34.48)),
    "ارومیه": ("Urmia", "ir", (44.85, 37.38, 45.28, 37.70)),
    "urmia": ("Urmia", "ir", (44.85, 37.38, 45.28, 37.70)),
    "زاهدان": ("Zahedan", "ir", (60.65, 29.32, 61.05, 29.65)),
    "zahedan": ("Zahedan", "ir", (60.65, 29.32, 61.05, 29.65)),
    "بندرعباس": ("Bandar Abbas", "ir", (56.05, 27.05, 56.50, 27.35)),
    "بندر عباس": ("Bandar Abbas", "ir", (56.05, 27.05, 56.50, 27.35)),
    "bandar abbas": ("Bandar Abbas", "ir", (56.05, 27.05, 56.50, 27.35)),
    "سنندج": ("Sanandaj", "ir", (46.82, 35.15, 47.20, 35.48)),
    "sanandaj": ("Sanandaj", "ir", (46.82, 35.15, 47.20, 35.48)),
    "همدان": ("Hamadan", "ir", (48.32, 34.65, 48.72, 34.95)),
    "hamadan": ("Hamadan", "ir", (48.32, 34.65, 48.72, 34.95)),
    "اراک": ("Arak", "ir", (49.50, 33.95, 49.90, 34.25)),
    "arak": ("Arak", "ir", (49.50, 33.95, 49.90, 34.25)),
    "ساری": ("Sari", "ir", (52.90, 36.44, 53.22, 36.70)),
    "sari": ("Sari", "ir", (52.90, 36.44, 53.22, 36.70)),
    "گرگان": ("Gorgan", "ir", (54.22, 36.70, 54.65, 37.00)),
    "gorgan": ("Gorgan", "ir", (54.22, 36.70, 54.65, 37.00)),
    "قزوین": ("Qazvin", "ir", (49.82, 36.12, 50.22, 36.42)),
    "qazvin": ("Qazvin", "ir", (49.82, 36.12, 50.22, 36.42)),
    "زنجان": ("Zanjan", "ir", (48.30, 36.52, 48.70, 36.82)),
    "zanjan": ("Zanjan", "ir", (48.30, 36.52, 48.70, 36.82)),
    "اردبیل": ("Ardabil", "ir", (48.10, 38.10, 48.50, 38.40)),
    "ardabil": ("Ardabil", "ir", (48.10, 38.10, 48.50, 38.40)),
    "بوشهر": ("Bushehr", "ir", (50.65, 28.78, 51.02, 29.10)),
    "bushehr": ("Bushehr", "ir", (50.65, 28.78, 51.02, 29.10)),
    "خرم آباد": ("Khorramabad", "ir", (48.18, 33.32, 48.55, 33.65)),
    "khorramabad": ("Khorramabad", "ir", (48.18, 33.32, 48.55, 33.65)),
    "بیرجند": ("Birjand", "ir", (59.02, 32.72, 59.42, 33.02)),
    "birjand": ("Birjand", "ir", (59.02, 32.72, 59.42, 33.02)),
    "بجنورد": ("Bojnurd", "ir", (57.15, 37.32, 57.55, 37.62)),
    "bojnurd": ("Bojnurd", "ir", (57.15, 37.32, 57.55, 37.62)),
    "سمنان": ("Semnan", "ir", (53.20, 35.42, 53.60, 35.72)),
    "semnan": ("Semnan", "ir", (53.20, 35.42, 53.60, 35.72)),
    "یاسوج": ("Yasuj", "ir", (51.42, 30.52, 51.78, 30.82)),
    "yasuj": ("Yasuj", "ir", (51.42, 30.52, 51.78, 30.82)),
    "ایلام": ("Ilam", "ir", (46.25, 33.48, 46.60, 33.80)),
    "ilam": ("Ilam", "ir", (46.25, 33.48, 46.60, 33.80)),
    "شهرکرد": ("Shahrekord", "ir", (50.68, 32.18, 51.05, 32.48)),
    "shahrekord": ("Shahrekord", "ir", (50.68, 32.18, 51.05, 32.48)),
    "کاشان": ("Kashan", "ir", (51.25, 33.85, 51.58, 34.12)),
    "kashan": ("Kashan", "ir", (51.25, 33.85, 51.58, 34.12)),
    "لاهیجان": ("Lahijan", "ir", (49.85, 37.10, 50.15, 37.32)),
    "lahijan": ("Lahijan", "ir", (49.85, 37.10, 50.15, 37.32)),
    "رامسر": ("Ramsar", "ir", (50.50, 36.82, 50.80, 37.05)),
    "ramsar": ("Ramsar", "ir", (50.50, 36.82, 50.80, 37.05)),
}

PERSIAN_ADMIN_PREFIXES: tuple[str, ...] = (
    "روستای", "روستا", "دهستان", "بخش", "شهرستان", "استان",
    "دهیاری", "شهرداری", "میدان", "بلوار", "خیابان", "کوچه", "پل", "مسجد",
)

# Boundary keywords used to stop greedy captures in Persian administrative sign lines
_ADMIN_STOP_WORDS = (
    r"روستای|روستا|دهستان|بخش|شهرستان|استان|دهیاری|شهرداری|مرکز|خانه|بهداشت|مدرسه|دبستان|مسجد|میدان|بلوار|خیابان|کوچه|پل"
)
_ADMIN_FIELD_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("village", re.compile(rf"(?:دهیاری\s+)?روستای\s+([^\d,،\-|/]+?)(?=\s+(?:{_ADMIN_STOP_WORDS})\b|$)")),
    ("rural_district", re.compile(rf"دهستان\s+([^\d,،\-|/]+?)(?=\s+(?:{_ADMIN_STOP_WORDS})\b|$)")),
    ("district", re.compile(rf"بخش\s+([^\d,،\-|/]+?)(?=\s+(?:{_ADMIN_STOP_WORDS})\b|$)")),
    ("county", re.compile(rf"شهرستان\s+([^\d,،\-|/]+?)(?=\s+(?:{_ADMIN_STOP_WORDS})\b|$)")),
    ("province", re.compile(rf"استان\s+([^\d,،\-|/]+?)(?=\s+(?:{_ADMIN_STOP_WORDS})\b|$)")),
]
_URBAN_FEATURE_RE = re.compile(
    rf"(میدان|بلوار|خیابان|پل|مسجد)\s+([^\d,،\-|/]+?)(?=\s+(?:{_ADMIN_STOP_WORDS})\b|$)"
)


def extract_persian_admin_hierarchy(ocr_items: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract Persian rural/urban administrative hierarchy from OCR items."""
    out: dict[str, Any] = {
        "ok": False,
        "province": None,
        "county": None,
        "district": None,
        "rural_district": None,
        "village": None,
        "is_rural_sign": False,
        "urban_features": [],
        "structured_queries": [],
    }
    if not ocr_items:
        return out

    seen_feat: set[str] = set()
    for it in ocr_items:
        raw = f"{it.get('normalized') or ''} {it.get('text') or ''}"
        norm = to_ascii_digits(normalize_persian_arabic(raw)).strip()
        if not norm:
            continue
        if any(tok in norm for tok in ("روستای", "دهستان", "دهیاری")):
            out["is_rural_sign"] = True
        for field, pat in _ADMIN_FIELD_PATTERNS:
            if out[field] is not None:
                continue
            m = pat.search(norm)
            if m:
                val = " ".join(m.group(1).split()[:3]).strip(" .:-،,")
                if len(val) >= 2:
                    out[field] = val
        for m in _URBAN_FEATURE_RE.finditer(norm):
            pref = m.group(1).strip()
            name = " ".join(m.group(2).split()[:3]).strip(" .:-،,")
            if len(name) >= 2:
                feat = f"{pref} {name}"
                if feat not in seen_feat:
                    seen_feat.add(feat)
                    out["urban_features"].append(feat)

    queries: list[str] = []
    if out["village"]:
        parts = [out["village"]]
        if out["county"]:
            parts.append(out["county"])
        if out["province"]:
            parts.append(out["province"])
        queries.append(" ".join(parts))
        if out["county"]:
            queries.append(f"روستای {out['village']} {out['county']}")
    elif out["county"] and out["province"]:
        queries.append(f"{out['county']} {out['province']}")
    for feat in out["urban_features"][:2]:
        if out["county"]:
            queries.append(f"{feat} {out['county']}")
        elif out["province"]:
            queries.append(f"{feat} {out['province']}")
        else:
            queries.append(feat)

    # Deduplicate while preserving order
    dedup_q: list[str] = []
    seen_q: set[str] = set()
    for q in queries:
        ql = q.strip().lower()
        if ql and ql not in seen_q:
            seen_q.add(ql)
            dedup_q.append(q.strip())
    out["structured_queries"] = dedup_q
    out["ok"] = bool(
        out["village"]
        or out["county"]
        or out["province"]
        or out["rural_district"]
        or out["urban_features"]
    )
    return out

# Precompiled strict word-boundary patterns so short city tokens never match inside street/landmark names (RTC-09)
_CITY_NAME_PATTERNS: dict[str, re.Pattern[str]] = {
    tok: re.compile(rf"(?<![\w\u0600-\u06ff]){re.escape(tok)}(?![\w\u0600-\u06ff])", re.IGNORECASE)
    for tok in CITY_NAME_BBOXES
}

_STREET_PREFIX_GUARD_RE = re.compile(
    r"(?:خیابان|کوچه|بلوار|بزرگراه|میدان|بیمارستان)\s+$"
)

# Explicit non-Iranian Arabic / Dari / Tajik cities & countries so shared generic nouns
# (میدان، مسجد، پل) never force country_code="ir" (RTC-11).
FOREIGN_ARABIC_DARI_TOPONYMS: dict[str, str] = {
    # Iraq
    "بغداد": "iq", "کربلا": "iq", "نجف": "iq", "بصره": "iq", "موصل": "iq",
    "اربیل": "iq", "سلیمانیه": "iq", "سامرا": "iq", "کاظمین": "iq", "عراق": "iq",
    # Afghanistan
    "کابل": "af", "هرات": "af", "قندهار": "af", "مزارشریف": "af", "مزار شریف": "af",
    "جلال آباد": "af", "کندز": "af", "غزنی": "af", "بامیان": "af", "افغانستان": "af",
    # Tajikistan
    "دوشنبه": "tj", "خجند": "tj", "تاجیکستان": "tj",
    # Levant / Gulf / Egypt
    "دمشق": "sy", "حلب": "sy", "سوریه": "sy",
    "بیروت": "lb", "لبنان": "lb",
    "قاهره": "eg", "اسکندریه": "eg", "مصر": "eg",
    "ریاض": "sa", "جده": "sa", "مکه": "sa", "مدینه": "sa", "عربستان": "sa",
}
_FOREIGN_TOPONYM_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (tok, cc, re.compile(rf"(?<![\w\u0600-\u06ff]){re.escape(tok)}(?![\w\u0600-\u06ff])"))
    for tok, cc in FOREIGN_ARABIC_DARI_TOPONYMS.items()
]


def detect_foreign_arabic_dari_country(texts: list[str]) -> str | None:
    """Return ISO country code if an explicit non-Iranian Arabic/Dari/Tajik city or country appears."""
    for raw in texts:
        norm = to_ascii_digits(normalize_persian_arabic(raw))
        if not norm.strip():
            continue
        for _, cc, pat in _FOREIGN_TOPONYM_PATTERNS:
            if pat.search(norm):
                return cc
    return None


# Landline patterns (strictly excludes mobile 09x, 10-digit national/postal codes, and short random numbers)
_NON_PHONE_ID_SPAN_RE = re.compile(
    r"(?:کد\s*ملی|شماره\s*ملی|شناسه\s*ملی|کد\s*پستی|شماره\s*سریال|سریال|"
    r"شماره\s*حساب|حساب|شبا|کد\s*اقتصادی|national\s*id|postal\s*code|serial)"
    r"\s*[:\-]?\s*[\d\s\-–—]{6,26}",
    re.IGNORECASE,
)
_IR_PAREN_RE = re.compile(r"\(\s*(0[1-8]\d)\s*\)")
_IR_SEP_RE = re.compile(r"(?:^|\D)(0[1-8]\d)[\s\-–—]+(\d{3,4})[\s\-–—]*(\d{3,5})(?!\d)")
_IR_INTL_RE = re.compile(r"(?:\+?98|0098)[\s\-–—]*([1-8]\d)[\s\-–—]*(\d{6,8})(?!\d)")
# Strict 11-digit compact Iranian landline: 3-digit area code (0[1-8]d) + 8-digit subscriber (RTC-10)
_IR_COMPACT_RE = re.compile(r"(?<!\d)(0[1-8]\d)(\d{8})(?!\d)")


def _format_bbox_tuple(b: tuple[float, float, float, float]) -> str:
    w, s, e, n = b
    return f"{w:.4f},{s:.4f},{e:.4f},{n:.4f}"


def extract_regional_cues(ocr_items: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract landline area codes, city cues, and Persian admin hierarchy from OCR items."""
    admin_hierarchy = extract_persian_admin_hierarchy(ocr_items)
    empty: dict[str, Any] = {
        "ok": False,
        "country_code": None,
        "area_codes": [],
        "city_name": None,
        "province": None,
        "bbox": None,
        "cues": [],
        "admin_hierarchy": admin_hierarchy,
    }
    if not ocr_items:
        return empty

    ir_codes = AREA_CODE_REGISTRY.get("ir", {})
    found_codes: list[str] = []
    cues: list[dict[str, Any]] = []
    seen_codes: set[str] = set()
    raw_texts: list[str] = []

    for it in ocr_items:
        raw = f"{it.get('text') or ''} {it.get('normalized') or ''}"
        raw_texts.append(raw)
        norm = to_ascii_digits(normalize_persian_arabic(raw))
        if not norm.strip():
            continue
        # Strip non-phone ID/postal/serial spans before landline extraction (RTC-10)
        phone_text = _NON_PHONE_ID_SPAN_RE.sub(" ", norm)

        candidates: list[str] = []
        for m in _IR_PAREN_RE.finditer(phone_text):
            candidates.append(m.group(1))
        for m in _IR_SEP_RE.finditer(phone_text):
            candidates.append(m.group(1))
        for m in _IR_INTL_RE.finditer(phone_text):
            candidates.append("0" + m.group(1))
        for m in _IR_COMPACT_RE.finditer(phone_text):
            candidates.append(m.group(1))

        for code in candidates:
            if code in ir_codes and code not in seen_codes:
                seen_codes.add(code)
                found_codes.append(code)
                city_n, prov_n, bb = ir_codes[code]
                cues.append(
                    {
                        "kind": "area_code",
                        "code": code,
                        "country_code": "ir",
                        "city_name": city_n,
                        "province": prov_n,
                        "bbox": _format_bbox_tuple(bb),
                    }
                )

    if cues:
        # Strict order-invariance: sort deterministically; if multiple distinct cities conflict,
        # drop bbox instead of locking whichever appeared first (RTO-09).
        cues.sort(key=lambda c: (str(c["code"]), str(c["city_name"])))
        found_codes = [str(c["code"]) for c in cues]
        distinct_cities = sorted({str(c["city_name"]) for c in cues})
        if len(distinct_cities) == 1:
            top = cues[0]
            return {
                "ok": True,
                "country_code": top["country_code"],
                "area_codes": found_codes,
                "city_name": top["city_name"],
                "province": top["province"],
                "bbox": top["bbox"],
                "cues": cues,
                "admin_hierarchy": admin_hierarchy,
            }
        return {
            "ok": True,
            "country_code": "ir",
            "area_codes": found_codes,
            "city_name": None,
            "province": None,
            "bbox": None,
            "cues": cues,
            "admin_hierarchy": admin_hierarchy,
        }

    # Check explicit non-Iranian Arabic/Dari/Tajik cities/countries before Iranian fallbacks (RTC-11)
    foreign_cc = detect_foreign_arabic_dari_country(raw_texts)

    # Secondary cue: explicit city name mention (word-boundary regex, order-invariant) (RTC-09, RTO-09)
    matched_cities: dict[str, dict[str, Any]] = {}
    for it in ocr_items:
        norm = to_ascii_digits(normalize_persian_arabic(f"{it.get('text') or ''} {it.get('normalized') or ''}")).lower()
        for tok, (city_n, cc, bb) in CITY_NAME_BBOXES.items():
            pat = _CITY_NAME_PATTERNS[tok]
            for m in pat.finditer(norm):
                prefix_ctx = norm[max(0, m.start() - 24) : m.start()]
                if _STREET_PREFIX_GUARD_RE.search(prefix_ctx):
                    continue
                if city_n not in matched_cities:
                    bb_s = _format_bbox_tuple(bb)
                    matched_cities[city_n] = {
                        "kind": "city_mention",
                        "token": tok,
                        "country_code": cc,
                        "city_name": city_n,
                        "bbox": bb_s,
                    }
                break

    if matched_cities:
        sorted_city_cues = [matched_cities[k] for k in sorted(matched_cities)]
        if len(sorted_city_cues) == 1:
            mc = sorted_city_cues[0]
            return {
                "ok": True,
                "country_code": mc["country_code"],
                "area_codes": [],
                "city_name": mc["city_name"],
                "province": admin_hierarchy.get("province") or mc["city_name"],
                "bbox": mc["bbox"],
                "cues": sorted_city_cues,
                "admin_hierarchy": admin_hierarchy,
            }
        distinct_ccs = {str(c["country_code"]) for c in sorted_city_cues if c.get("country_code")}
        return {
            "ok": True,
            "country_code": next(iter(distinct_ccs)) if len(distinct_ccs) == 1 else None,
            "area_codes": [],
            "city_name": None,
            "province": None,
            "bbox": None,
            "cues": sorted_city_cues,
            "admin_hierarchy": admin_hierarchy,
        }

    # Explicit non-Iranian toponym without Iranian city/phone cues (RTC-11)
    if foreign_cc is not None:
        return {
            "ok": False,
            "country_code": foreign_cc,
            "area_codes": [],
            "city_name": None,
            "province": None,
            "bbox": None,
            "cues": [],
            "admin_hierarchy": admin_hierarchy,
        }

    # Tertiary cue: explicit Persian rural/administrative hierarchy (NOT generic urban nouns alone)
    has_explicit_ir_admin = bool(
        admin_hierarchy.get("village")
        or admin_hierarchy.get("rural_district")
        or admin_hierarchy.get("district")
        or admin_hierarchy.get("county")
        or admin_hierarchy.get("province")
        or admin_hierarchy.get("is_rural_sign")
    )
    if has_explicit_ir_admin:
        return {
            "ok": True,
            "country_code": "ir",
            "area_codes": [],
            "city_name": admin_hierarchy.get("county") or admin_hierarchy.get("village"),
            "province": admin_hierarchy.get("province"),
            "bbox": None,
            "cues": [
                {
                    "kind": "admin_hierarchy",
                    "country_code": "ir",
                    "village": admin_hierarchy.get("village"),
                    "county": admin_hierarchy.get("county"),
                    "province": admin_hierarchy.get("province"),
                    "is_rural_sign": bool(admin_hierarchy.get("is_rural_sign", False)),
                }
            ],
            "admin_hierarchy": admin_hierarchy,
        }

    # Check any additional registered non-IR countries via safe parenthesized/separated patterns
    extra_cues: list[dict[str, Any]] = []
    seen_extra: set[tuple[str, str]] = set()
    for cc, code_map in AREA_CODE_REGISTRY.items():
        if cc == "ir" or not code_map:
            continue
        for raw in raw_texts:
            norm = to_ascii_digits(normalize_persian_arabic(raw))
            if not norm.strip():
                continue
            phone_text = _NON_PHONE_ID_SPAN_RE.sub(" ", norm)
            for code, (city_n, prov_n, bb) in code_map.items():
                code_esc = re.escape(str(code))
                pat_p = re.compile(rf"\(\s*{code_esc}\s*\)")
                pat_s = re.compile(rf"(?:^|\D){code_esc}[\s\-–—]+(\d{{3,4}})[\s\-–—]*(\d{{3,5}})(?!\d)")
                if pat_p.search(phone_text) or pat_s.search(phone_text):
                    key = (cc, str(code))
                    if key not in seen_extra:
                        seen_extra.add(key)
                        extra_cues.append(
                            {
                                "kind": "area_code",
                                "code": str(code),
                                "country_code": cc,
                                "city_name": city_n,
                                "province": prov_n,
                                "bbox": _format_bbox_tuple(bb),
                            }
                        )
    if extra_cues:
        extra_cues.sort(key=lambda c: (str(c["country_code"]), str(c["code"]), str(c["city_name"])))
        distinct_cities = sorted({str(c["city_name"]) for c in extra_cues})
        distinct_ccs = sorted({str(c["country_code"]) for c in extra_cues})
        if len(distinct_cities) == 1 and len(distinct_ccs) == 1:
            top = extra_cues[0]
            return {
                "ok": True,
                "country_code": top["country_code"],
                "area_codes": [str(c["code"]) for c in extra_cues],
                "city_name": top["city_name"],
                "province": top["province"],
                "bbox": top["bbox"],
                "cues": extra_cues,
                "admin_hierarchy": admin_hierarchy,
            }
        return {
            "ok": True,
            "country_code": distinct_ccs[0] if len(distinct_ccs) == 1 else None,
            "area_codes": [str(c["code"]) for c in extra_cues],
            "city_name": None,
            "province": None,
            "bbox": None,
            "cues": extra_cues,
            "admin_hierarchy": admin_hierarchy,
        }

    return empty


# Facade re-exports from pluggable registry module
from sina_osint.core.regional_cue_registry import (  # noqa: E402
    list_registered_regions,
    load_regional_cue_pack,
    register_city_bboxes,
    register_country_area_codes,
)
