"""Multi-script OCR entity grounding via Nominatim & Overpass (100% global core module).

Features:
- Persian/Arabic & Latin normalization and fuzzy similarity matching.
- Spatial clustering of co-located hits (<= 500 m) to boost multi-clue posterior LR.
- Strict ambiguity rejection: generic shop/service tokens (e.g. 'بانک', 'داروخانه', 'bank', 'cafe')
  with no co-occurring street/city/landmark anchor are flagged `ambiguous=True` so
  EvidentialBoard emits ABSTAIN instead of hallucinating.
"""

from __future__ import annotations

import math
import re
from difflib import SequenceMatcher
import time
from typing import Any

import sina_osint
from sina_osint.core.evidential_board import haversine_m
from sina_osint.core.video_forensics_ocr import normalize_persian_arabic, to_ascii_digits


def _user_agent() -> str:
    return f"SinaOSINT/{sina_osint.__version__} (+https://github.com/sina-osint/sina-osint; research geolocation)"

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
NOMINATIM_REVERSE_URL = "https://nominatim.openstreetmap.org/reverse"
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]

# Generic tokens that appear thousands of times per city; never unique alone.
GENERIC_TOKENS: set[str] = {
    "بانک", "داروخانه", "سوپرمارکت", "نانوایی", "کافه", "رستوران", "بیمارستان",
    "مدرسه", "مسجد", "پارک", "خیابان", "میدان", "کوچه", "بلوار", "پاساژ",
    "فروشگاه", "تعمیرگاه", "آرایشگاه", "اداره", "شرکت", "هتل", "مترو",
    "bank", "pharmacy", "cafe", "coffee", "restaurant", "hotel", "market",
    "supermarket", "school", "mosque", "park", "street", "avenue", "square",
    "shop", "store", "clinic", "hospital", "metro", "open", "closed", "exit",
    "stop", "parking", "taxi", "bus", "atm", "wifi", "sale",
    "patisserie", "boulangerie", "bijoux", "brasserie", "tabac", "pharmacie",
    "bar", "pub", "bakery", "deli", "pizza", "sushi", "bistro", "salon",
}


def is_generic_query(text: str) -> bool:
    """Return True if a normalized OCR string contains only generic/short tokens."""
    norm = to_ascii_digits(normalize_persian_arabic(text)).strip().lower()
    tokens = [t for t in norm.split() if len(t) >= 2]
    if not tokens:
        return True
    if len(tokens) == 1 and tokens[0] in GENERIC_TOKENS:
        return True
    return all(t in GENERIC_TOKENS for t in tokens)


def fuzzy_name_score(query: str, target_name: str) -> float:
    """Compute normalized fuzzy match score in [0, 1] across Persian/Arabic/Latin scripts."""
    q = to_ascii_digits(normalize_persian_arabic(query)).strip().lower()
    t = to_ascii_digits(normalize_persian_arabic(target_name)).strip().lower()
    if not q or not t:
        return 0.0
    if q == t:
        return 1.0
    if q in t or t in q:
        return 0.90
    q_toks = set(q.split())
    t_toks = set(t.split())
    tok_overlap = len(q_toks & t_toks) / max(1, len(q_toks))
    seq = SequenceMatcher(None, q, t).ratio()
    return round(float(max(seq, tok_overlap * 0.95)), 4)


def _circular_lon_mean_list(lons: list[float]) -> float:
    """Compute circular mean longitude in degrees (antimeridian-safe)."""
    if not lons:
        return 0.0
    sin_s = sum(math.sin(math.radians(lo)) for lo in lons)
    cos_s = sum(math.cos(math.radians(lo)) for lo in lons)
    if math.hypot(sin_s, cos_s) < 1e-12:
        return float(lons[0])
    return math.degrees(math.atan2(sin_s, cos_s))


def _cluster_hits(hits: list[dict[str, Any]], cluster_radius_m: float = 500.0) -> list[dict[str, Any]]:
    """Group spatially close hits (<= cluster_radius_m) and combine distinct OCR clues."""
    clusters: list[dict[str, Any]] = []
    for h in sorted(hits, key=lambda x: float(x.get("match_score", 0.0)), reverse=True):
        la, lo = float(h["lat"]), float(h["lon"])
        placed = False
        for cl in clusters:
            if haversine_m(la, lo, float(cl["lat"]), float(cl["lon"])) <= cluster_radius_m:
                cl["hits"].append(h)
                cl["queries"].add(str(h.get("query", "")))
                n = len(cl["hits"])
                cl["lat"] = sum(float(x["lat"]) for x in cl["hits"]) / n
                cl["lon"] = _circular_lon_mean_list([float(x["lon"]) for x in cl["hits"]])
                cl["max_match"] = max(float(cl["max_match"]), float(h.get("match_score", 0.0)))
                placed = True
                break
        if not placed:
            clusters.append(
                {
                    "lat": la,
                    "lon": lo,
                    "label": str(h.get("label", "")),
                    "source": str(h.get("source", "nominatim")),
                    "max_match": float(h.get("match_score", 0.0)),
                    "queries": {str(h.get("query", ""))},
                    "hits": [h],
                }
            )
    return clusters


def _canonical_clue_key(text: str) -> str:
    """Canonical dedup key stripping ZWNJ/ZWJ/tatweel/punctuation/whitespace (RTO-08)."""
    norm = to_ascii_digits(normalize_persian_arabic(text)).strip().lower()
    return re.sub(r"[\s\u200c\u200d\u200e\u200f\u0640\-_،,.]+", "", norm)


def cluster_and_score_hits(
    raw_hits: list[dict[str, Any]],
    cluster_radius_m: float = 500.0,
) -> list[dict[str, Any]]:
    """Score spatial clusters and apply strict generic-token ambiguity rejection."""
    if not raw_hits:
        return []
    clusters = _cluster_hits(raw_hits, cluster_radius_m=cluster_radius_m)
    out: list[dict[str, Any]] = []
    for cl in clusters:
        canon_keys = {_canonical_clue_key(q) for q in cl["queries"] if _canonical_clue_key(q)}
        n_clues = max(1, len(canon_keys))
        has_non_generic = any(not is_generic_query(q) for q in cl["queries"] if q)
        # If there are many distinct hits across the region for a single query, it is ambiguous
        query_fanout = max(
            sum(1 for h in raw_hits if h.get("query") == q)
            for q in cl["queries"]
        ) if cl["queries"] else 1
        ambiguous = (not has_non_generic) or (n_clues == 1 and query_fanout >= 4)

        base_sc = float(cl["max_match"]) * 0.72 + min(0.28, 0.14 * max(0, n_clues - 1))
        if ambiguous:
            score = round(min(0.45, base_sc * 0.5), 4)
            raw_lr = 1.2
        else:
            score = round(min(1.0, base_sc), 4)
            raw_lr = round(min(40.0, 4.0 + 6.0 * (n_clues - 1) + 4.0 * float(cl["max_match"])), 2)

        dists_m = [
            haversine_m(float(cl["lat"]), float(cl["lon"]), float(x["lat"]), float(x["lon"]))
            for x in cl["hits"]
        ]
        if len(dists_m) >= 2:
            member_spread_m = max(120.0 if n_clues >= 2 else 250.0, float(max(dists_m)))
        else:
            member_spread_m = 120.0 if n_clues >= 2 else 250.0

        out.append(
            {
                "lat": round(float(cl["lat"]), 6),
                "lon": round(float(cl["lon"]), 6),
                "label": cl["label"],
                "source": cl["source"],
                "n_clues": n_clues,
                "score": score,
                "raw_lr": raw_lr,
                "member_spread_m": round(member_spread_m, 1),
                "ambiguous": bool(ambiguous),
                "verified_kind": "sign_ocr" if not ambiguous else "",
                "why": f"ocr_cluster(n_clues={n_clues}, fanout={query_fanout}, ambig={ambiguous})",
            }
        )
    out.sort(key=lambda x: (not x["ambiguous"], x["score"], x["n_clues"]), reverse=True)
    return out


_URL_RE = re.compile(r"(https?://|www\.|\.(com|ir|org|net|info|io|co)\b|@[a-z0-9_.-]+)", re.IGNORECASE)
_PHONE_PREFIX_RE = re.compile(r"^\s*(tel|fax|phone|mob|call|whatsapp|تلفن|تماس|فکس)\s*[:\-]?", re.IGNORECASE)
_PROMO_PATTERNS = (
    "% off",
    "sale ",
    " sale",
    "discount",
    "welcome to",
    "all items",
    "open 24",
    "free delivery",
    "since ",
    "تخفیف",
    "حراج",
    "فروش ویژه",
    "خوش آمدید",
    "ارسال رایگان",
)


def _is_junk_ocr_query(text: str) -> bool:
    """Reject phone numbers, URLs, digit-dominant strings, and promo slogans."""
    s = to_ascii_digits(normalize_persian_arabic(text)).strip()
    if len(s) < 3 or not any(ch.isalpha() for ch in s):
        return True
    sl = s.lower()
    if _URL_RE.search(sl):
        return True
    if _PHONE_PREFIX_RE.search(sl):
        return True
    digits = sum(1 for ch in s if ch.isdigit())
    non_space = max(1, sum(1 for ch in s if not ch.isspace()))
    if digits >= 5 or (digits / non_space) > 0.40:
        return True
    if any(p in sl for p in _PROMO_PATTERNS):
        return True
    if sl.startswith("sale ") or sl.startswith("welcome "):
        return True
    return False


def _toponym_rank_key(item: dict[str, Any]) -> tuple[Any, ...]:
    """Rank OCR items by toponym likelihood rather than raw string length."""
    raw = str(item.get("normalized") or "").strip()
    norm = to_ascii_digits(normalize_persian_arabic(raw)).strip()
    is_junk = _is_junk_ocr_query(norm)
    is_gen = is_generic_query(norm)
    toks = [t for t in norm.split() if len(t) >= 2]
    n_tok = len(toks)
    good_tok_count = 1 <= n_tok <= 3
    has_proper_shape = any(ch.isalpha() for ch in norm) and sum(1 for ch in norm if ch.isdigit()) <= 2
    ocr_score = float(item.get("score", 0.0))
    # Prefer concise 1-3 token proper names close to ~12 chars
    len_fit = -abs(len(norm) - 12)
    return (
        not is_junk,
        not is_gen,
        good_tok_count,
        has_proper_shape,
        round(ocr_score, 3),
        len_fit,
    )


def _select_ranked_queries(ocr_items: list[dict[str, Any]], max_queries: int) -> list[str]:
    """Select up to `max_queries` non-junk, non-generic OCR queries ranked by toponym likelihood."""
    ranked = sorted(ocr_items, key=_toponym_rank_key, reverse=True)
    queries: list[str] = []
    seen_q: set[str] = set()
    for it in ranked:
        norm = to_ascii_digits(normalize_persian_arabic(str(it.get("normalized") or ""))).strip()
        if len(norm) < 3 or _is_junk_ocr_query(norm):
            continue
        if is_generic_query(norm):
            continue
        key = _canonical_clue_key(norm)
        if not key or key in seen_q:
            continue
        seen_q.add(key)
        queries.append(norm)
        if len(queries) >= max_queries:
            break
    return queries


_PERSIAN_EXCLUSIVE_RE = re.compile(r"[\u067e\u0686\u0698\u06af\u06f0-\u06f9]")  # پ چ ژ گ ۰-۹
_PERSIAN_LETTER_RE = re.compile(r"[\u06cc\u06a9]")  # ی ک (distinct from Arabic ي ك)
_ARABIC_ONLY_LETTER_RE = re.compile(r"[\u064a\u0643\u0629\u0649]")  # ي ك ة ى
_IR_PHONE_RE = re.compile(r"(?:^|\D)(?:0098|\+?98|0(?:21|31|51|71|26|41|35|25|61|13|91|93|99))\d")
# Exclude shared Arabic/Dari generic nouns (میدان، مسجد، پل، خیابان، بلوار) from ir-forcing list (RTC-11)
_PERSIAN_URBAN_WORDS: tuple[str, ...] = (
    "کوچه", "بزرگراه", "پلاک", "چهارراه",
    "تعمیرگاه", "شهرداری", "ایران", "تهران",
    "اصفهان", "شیراز", "مشهد", "تبریز", "کرج", "یزد", "اهواز", "رشت",
    "روستای", "دهستان", "شهرستان", "استان", "دهیاری",
)
_JP_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_KR_HANGUL_RE = re.compile(r"[\uac00-\ud7af]")
_TH_RE = re.compile(r"[\u0e00-\u0e7f]")
_EL_RE = re.compile(r"[\u0370-\u03ff]")
_HE_RE = re.compile(r"[\u0590-\u05ff]")


def infer_script_country_hint(ocr_items: list[dict[str, Any]]) -> str | None:
    """Infer a soft ISO-3166-1 alpha-2 country hint from script-exclusive OCR cues."""
    if not ocr_items:
        return None
    from sina_osint.core.regional_cues import detect_foreign_arabic_dari_country

    scores: dict[str, int] = {}
    for it in ocr_items:
        raw = str(it.get("text", "") or "")
        norm = str(it.get("normalized", "") or "")
        combined = f"{raw} {norm}"
        if not combined.strip():
            continue
        foreign_cc = detect_foreign_arabic_dari_country([combined])
        if foreign_cc is not None:
            scores[foreign_cc] = scores.get(foreign_cc, 0) + 8
            if _IR_PHONE_RE.search(to_ascii_digits(combined)):
                scores["ir"] = scores.get("ir", 0) + 3
            if any(w in combined for w in _PERSIAN_URBAN_WORDS):
                scores["ir"] = scores.get("ir", 0) + 2
            continue
        if _PERSIAN_EXCLUSIVE_RE.search(raw) or _PERSIAN_EXCLUSIVE_RE.search(norm):
            scores["ir"] = scores.get("ir", 0) + 3
        if _IR_PHONE_RE.search(to_ascii_digits(combined)):
            scores["ir"] = scores.get("ir", 0) + 3
        if any(w in combined for w in _PERSIAN_URBAN_WORDS):
            scores["ir"] = scores.get("ir", 0) + 2
        if _PERSIAN_LETTER_RE.search(raw) and not _ARABIC_ONLY_LETTER_RE.search(raw):
            scores["ir"] = scores.get("ir", 0) + 1
        if _JP_KANA_RE.search(combined):
            scores["jp"] = scores.get("jp", 0) + 3
        if _KR_HANGUL_RE.search(combined):
            scores["kr"] = scores.get("kr", 0) + 3
        if _TH_RE.search(combined):
            scores["th"] = scores.get("th", 0) + 3
        if _EL_RE.search(combined):
            scores["gr"] = scores.get("gr", 0) + 3
        if _HE_RE.search(combined):
            scores["il"] = scores.get("il", 0) + 3
    if not scores:
        return None
    best_cc, best_sc = max(scores.items(), key=lambda kv: kv[1])
    return best_cc if best_sc >= 1 else None


def _nominatim_search(
    query: str,
    city: str | None = None,
    bbox: str | None = None,
    limit: int = 5,
    countrycodes: str | None = None,
) -> list[dict[str, Any]]:
    from sina_osint.core.auto_pipeline import http_get_with_retry

    q = f"{query}, {city}" if city else query
    params: dict[str, Any] = {
        "q": q,
        "format": "jsonv2",
        "limit": int(limit),
        "addressdetails": 1,
    }
    if countrycodes:
        params["countrycodes"] = str(countrycodes).strip().lower()
    if bbox:
        try:
            w, s, e, n = [float(x.strip()) for x in bbox.split(",")]
            params["viewbox"] = f"{w},{n},{e},{s}"
            params["bounded"] = 1
        except Exception:
            pass
    resp = http_get_with_retry(NOMINATIM_URL, params=params, timeout=10.0, max_retries=2)
    if resp.status_code != 200:
        raise RuntimeError(f"http_{resp.status_code}")
    data = resp.json()
    if not isinstance(data, list):
        return []
    out: list[dict[str, Any]] = []
    for item in data:
        try:
            la = float(item["lat"])
            lo = float(item["lon"])
            name = str(item.get("display_name", item.get("name", query)))
            short_name = str(item.get("name") or name.split(",")[0]).strip()
            # Reject pure-digit / single-char house-number false hits (BUG-V53-04)
            if len(short_name) < 2 or short_name.isdigit():
                continue
            ms = max(fuzzy_name_score(query, short_name), fuzzy_name_score(query, name) * 0.85)
            if ms < 0.45:
                continue
            cc = str((item.get("address") or {}).get("country_code", "") or "").strip().lower()
            out.append(
                {
                    "lat": la,
                    "lon": lo,
                    "label": name[:120],
                    "query": query,
                    "source": "nominatim",
                    "match_score": round(ms, 4),
                    "country_code": cc,
                }
            )
        except Exception:
            continue
    return out


def ground_ocr_entities(
    ocr_items: list[dict[str, Any]],
    city: str | None = None,
    bbox: str | None = None,
    max_queries: int = 5,
    polite_delay_s: float = 0.8,
    countrycodes: str | None = None,
) -> dict[str, Any]:
    """Query Nominatim for top distinct OCR tokens, cluster spatially, and reject ambiguity."""
    if not ocr_items:
        return {
            "n_queries": 0,
            "n_raw_hits": 0,
            "n_clusters": 0,
            "candidates": [],
            "errors": [],
            "country_hint": None,
            "regional_cues": {"ok": False, "area_codes": [], "bbox": None},
        }

    queries = _select_ranked_queries(ocr_items, max_queries=max_queries)
    inferred_cc = countrycodes
    cue_bbox = bbox
    regional_cues: dict[str, Any] = {"ok": False, "area_codes": [], "bbox": None}
    if not bbox and not city:
        try:
            from sina_osint.core.regional_cues import extract_regional_cues

            regional_cues = extract_regional_cues(ocr_items)
            if regional_cues.get("ok"):
                if regional_cues.get("bbox"):
                    cue_bbox = str(regional_cues["bbox"])
                if inferred_cc is None and regional_cues.get("country_code"):
                    inferred_cc = str(regional_cues["country_code"])
            ah = regional_cues.get("admin_hierarchy") or {}
            ah_queries = [str(q).strip() for q in (ah.get("structured_queries") or []) if str(q).strip()]
            if ah_queries:
                merged: list[str] = []
                seen_m: set[str] = set()
                for q in ah_queries[:2] + queries:
                    ql = q.lower()
                    if ql not in seen_m:
                        seen_m.add(ql)
                        merged.append(q)
                queries = merged[:max(max_queries, 2)]
        except Exception:
            regional_cues = {"ok": False, "area_codes": [], "bbox": None}
    if inferred_cc is None and not bbox and not city:
        inferred_cc = infer_script_country_hint(ocr_items)

    raw_hits: list[dict[str, Any]] = []
    errors: list[str] = []
    for i, q in enumerate(queries):
        try:
            hits: list[dict[str, Any]] = []
            if cue_bbox and cue_bbox != bbox:
                hits = _nominatim_search(q, city=city, bbox=cue_bbox, limit=5, countrycodes=inferred_cc)
                if hits:
                    for h in hits:
                        h["match_score"] = round(min(1.0, float(h.get("match_score", 0.0)) + 0.08), 4)
            if not hits and inferred_cc:
                hits = _nominatim_search(q, city=city, bbox=bbox, limit=5, countrycodes=inferred_cc)
                if hits:
                    for h in hits:
                        h["match_score"] = round(min(1.0, float(h.get("match_score", 0.0)) + 0.06), 4)
            if not hits:
                hits = _nominatim_search(q, city=city, bbox=bbox, limit=5)
            raw_hits.extend(hits)
            if i + 1 < len(queries) and polite_delay_s > 0:
                time.sleep(polite_delay_s)
        except Exception as exc:
            err_msg = str(exc).strip()
            if err_msg.startswith("http_"):
                errors.append(f"{q}: {err_msg}")
            else:
                errors.append(f"{q}: {type(exc).__name__}")

    clusters = cluster_and_score_hits(raw_hits, cluster_radius_m=500.0)
    return {
        "n_queries": len(queries),
        "n_raw_hits": len(raw_hits),
        "n_clusters": len(clusters),
        "candidates": clusters[:10],
        "errors": errors,
        "country_hint": inferred_cc,
        "regional_cues": regional_cues,
    }


_DIGIT_CLASS_MAP: dict[str, str] = {
    "0": "[0\u06f0\u0660]",
    "1": "[1\u06f1\u0661]",
    "2": "[2\u06f2\u0662]",
    "3": "[3\u06f3\u0663]",
    "4": "[4\u06f4\u0664]",
    "5": "[5\u06f5\u0665]",
    "6": "[6\u06f6\u0666]",
    "7": "[7\u06f7\u0667]",
    "8": "[8\u06f8\u0668]",
    "9": "[9\u06f9\u0669]",
    "\u06f0": "[0\u06f0\u0660]",
    "\u06f1": "[1\u06f1\u0661]",
    "\u06f2": "[2\u06f2\u0662]",
    "\u06f3": "[3\u06f3\u0663]",
    "\u06f4": "[4\u06f4\u0664]",
    "\u06f5": "[5\u06f5\u0665]",
    "\u06f6": "[6\u06f6\u0666]",
    "\u06f7": "[7\u06f7\u0667]",
    "\u06f8": "[8\u06f8\u0668]",
    "\u06f9": "[9\u06f9\u0669]",
    "\u0660": "[0\u06f0\u0660]",
    "\u0661": "[1\u06f1\u0661]",
    "\u0662": "[2\u06f2\u0662]",
    "\u0663": "[3\u06f3\u0663]",
    "\u0664": "[4\u06f4\u0664]",
    "\u0665": "[5\u06f5\u0665]",
    "\u0666": "[6\u06f6\u0666]",
    "\u0667": "[7\u06f7\u0667]",
    "\u0668": "[8\u06f8\u0668]",
    "\u0669": "[9\u06f9\u0669]",
}
_OVERPASS_TIMEOUT_TOKENS = ("runtime error", "timed out", "timeout", "out of memory", "dispatcher_client")


def _escape_overpass_regex(text: str) -> str:
    """Escape regex metacharacters, QL string delimiters, and strip control chars."""
    special = set(r"\.^$*+?{}[]|()")
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if code < 32 or code == 127:
            continue
        if ch in _DIGIT_CLASS_MAP:
            out.append(_DIGIT_CLASS_MAP[ch])
        elif ch in ("ی", "ي"):
            out.append("[یي]")
        elif ch in ("ک", "ك"):
            out.append("[کك]")
        elif ch == "\u200c":
            out.append(r"[\s\u200c]?")
        elif ch == '"':
            out.append('\\"')
        elif ch in special:
            out.append("\\" + ch)
        else:
            out.append(ch)
    return "".join(out)


def _overpass_post_with_mirrors(
    query_ql: str,
    mirrors: list[str] | None = None,
    timeout: float = 25.0,
    diag_errors: list[str] | None = None,
) -> dict[str, Any] | None:
    import certifi
    import requests

    urls = mirrors or OVERPASS_URLS
    hdrs = {"User-Agent": _user_agent()}
    for url in urls:
        try:
            resp = requests.post(
                url,
                data={"data": query_ql},
                headers=hdrs,
                timeout=timeout,
                verify=certifi.where(),
            )
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict) and "elements" in data:
                    remark = str(data.get("remark") or "").lower()
                    if any(tok in remark for tok in _OVERPASS_TIMEOUT_TOKENS):
                        if diag_errors is not None:
                            diag_errors.append(f"overpass_timeout@{url}")
                        continue
                    return data
            elif diag_errors is not None:
                diag_errors.append(f"overpass_http_{resp.status_code}@{url}")
        except Exception as exc:
            if diag_errors is not None:
                diag_errors.append(f"overpass_{type(exc).__name__}@{url}")
            continue
    return None


def ground_ocr_entities_overpass(
    ocr_items: list[dict[str, Any]],
    bbox: str | None = None,
    mirrors: list[str] | None = None,
    max_queries: int = 3,
) -> dict[str, Any]:
    """Query Overpass mirrors with script/digit-tolerant name regex inside a capped bbox."""
    if not ocr_items or not bbox:
        return {"n_queries": 0, "n_raw_hits": 0, "candidates": [], "errors": []}
    try:
        w, s, e, n = [float(x.strip()) for x in bbox.split(",")]
    except Exception:
        return {"n_queries": 0, "n_raw_hits": 0, "candidates": [], "errors": ["invalid_bbox"]}

    # Cap bbox span to max 1.5° x 1.5° to prevent Overpass query timeouts
    if (e - w) > 1.5:
        mid_lon = 0.5 * (w + e)
        w, e = mid_lon - 0.75, mid_lon + 0.75
    if (n - s) > 1.5:
        mid_lat = 0.5 * (s + n)
        s, n = mid_lat - 0.75, mid_lat + 0.75

    queries = _select_ranked_queries(ocr_items, max_queries=max_queries)

    raw_hits: list[dict[str, Any]] = []
    errors: list[str] = []
    bbox_ql = f"{s:.5f},{w:.5f},{n:.5f},{e:.5f}"

    for q in queries:
        rx = _escape_overpass_regex(q)
        ql = (
            f"[out:json][timeout:25];("
            f'nwr["name"~"{rx}",i]({bbox_ql});'
            f'nwr["name:fa"~"{rx}",i]({bbox_ql});'
            f'nwr["name:en"~"{rx}",i]({bbox_ql});'
            f'nwr["int_name"~"{rx}",i]({bbox_ql});'
            f");out center 10;"
        )
        data = _overpass_post_with_mirrors(ql, mirrors=mirrors, timeout=25.0, diag_errors=errors)
        if data is None:
            errors.append(f"{q}: overpass_failed")
            continue
        for el in data.get("elements", []):
            la = el.get("lat")
            lo = el.get("lon")
            if la is None or lo is None:
                center = el.get("center") or {}
                la = center.get("lat")
                lo = center.get("lon")
            if la is None or lo is None:
                continue
            tags = el.get("tags") or {}
            best_name = (
                tags.get("name:en")
                or tags.get("name")
                or tags.get("name:fa")
                or tags.get("int_name")
                or q
            )
            ms = max(
                fuzzy_name_score(q, str(tags.get(k, "")))
                for k in ("name", "name:en", "name:fa", "name:ja", "name:ko", "int_name")
                if tags.get(k)
            ) if any(tags.get(k) for k in ("name", "name:en", "name:fa", "name:ja", "name:ko", "int_name")) else 0.7
            raw_hits.append(
                {
                    "lat": float(la),
                    "lon": float(lo),
                    "label": str(best_name)[:120],
                    "query": q,
                    "source": "overpass",
                    "match_score": round(ms, 4),
                }
            )

    clusters = cluster_and_score_hits(raw_hits, cluster_radius_m=500.0)
    return {
        "n_queries": len(queries),
        "n_raw_hits": len(raw_hits),
        "n_clusters": len(clusters),
        "candidates": clusters[:10],
        "errors": errors,
    }


def reverse_geocode_label(lat: float, lon: float) -> str:
    """Best-effort human-readable place label via Nominatim reverse geocoding."""
    from sina_osint.core.auto_pipeline import http_get_with_retry

    try:
        resp = http_get_with_retry(
            NOMINATIM_REVERSE_URL,
            params={"lat": f"{lat:.6f}", "lon": f"{lon:.6f}", "format": "jsonv2", "zoom": 14},
            timeout=8.0,
            max_retries=1,
        )
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, dict):
                return str(data.get("display_name", ""))[:120]
    except Exception:
        pass
    return ""


def query_regional_landmarks(
    lat: float,
    lon: float,
    radius_m: int = 3000,
    limit: int = 5,
    mirrors: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Find notable tourism/historic/landmark OSM entities near a visual-prior peak."""
    rad = max(250, min(10000, int(radius_m)))
    ql = (
        f"[out:json][timeout:10];("
        f'nwr["tourism"~"attraction|viewpoint|museum|monument|tower"](around:{rad},{lat:.5f},{lon:.5f});'
        f'nwr["historic"~"monument|memorial|castle|mosque|palace"](around:{rad},{lat:.5f},{lon:.5f});'
        f'nwr["place"="square"]["name"](around:{rad},{lat:.5f},{lon:.5f});'
        f");out center {int(max(5, limit * 3))};"
    )
    data = _overpass_post_with_mirrors(ql, mirrors=mirrors, timeout=10.0)
    if data is None:
        return []
    out: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for el in data.get("elements", []):
        la = el.get("lat")
        lo = el.get("lon")
        if la is None or lo is None:
            center = el.get("center") or {}
            la = center.get("lat")
            lo = center.get("lon")
        if la is None or lo is None:
            continue
        tags = el.get("tags") or {}
        name = str(tags.get("name:en") or tags.get("name") or tags.get("int_name") or "").strip()
        if not name or name.lower() in seen_names:
            continue
        seen_names.add(name.lower())
        has_wiki = bool(tags.get("wikipedia") or tags.get("wikidata"))
        dist_m = haversine_m(float(lat), float(lon), float(la), float(lo))
        out.append(
            {
                "lat": round(float(la), 6),
                "lon": round(float(lo), 6),
                "label": name[:120],
                "source": "overpass_landmark",
                "has_wikipedia": has_wiki,
                "dist_to_prior_m": round(dist_m, 1),
            }
        )
    out.sort(key=lambda x: (not x["has_wikipedia"], x["dist_to_prior_m"]))
    return out[:limit]
