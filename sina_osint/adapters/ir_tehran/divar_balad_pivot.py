"""Balad POI/alley lookup (_slim compressed) and strict outdoor-filtered Divar facade pivot."""

from __future__ import annotations

import os
from pathlib import Path
import re
import time
from typing import Any

import certifi
import cv2
import numpy as np
import requests

from sina_osint.adapters.base import FacadePhoto
from sina_osint.core.outdoor_classifier import classify_outdoor_exterior
from sina_osint.core.video_forensics_ocr import normalize_persian_arabic

os.environ.setdefault("SSL_CERT_FILE", certifi.where())

_DROP_KEYS = {"icon", "icons", "metadata", "token", "seo", "analytics", "schema", "action_log", "widgets_meta"}
GENERIC_CITY_QUERIES = {"", "تهران", "tehran", "ایران", "iran", "استان تهران", "unknown"}


def _norm_persian_token(text: str) -> str:
    s = normalize_persian_arabic(text or "").strip().lower()
    s = re.sub(r"^در\s+", "", s)
    s = re.sub(r"[\s\u200c\-_،,]+", "", s)
    return s


def is_specific_neighborhood(name: str | None) -> bool:
    """Return True only if neighborhood query is a specific district/street, not generic city."""
    if not name:
        return False
    cleaned = normalize_persian_arabic(name).strip().lower()
    if cleaned in GENERIC_CITY_QUERIES:
        return False
    if _norm_persian_token(cleaned) in {_norm_persian_token(g) for g in GENERIC_CITY_QUERIES if g}:
        return False
    return len(cleaned) >= 2


def _slim(val: Any, top: bool = False) -> Any:
    """Recursively strip bloated nested JSON keys (modeled on balad-mcp _slim)."""
    if isinstance(val, dict):
        out: dict[str, Any] = {}
        for k, v in val.items():
            if not top and k in _DROP_KEYS:
                continue
            cleaned = _slim(v, top=False)
            if cleaned is not None and cleaned != [] and cleaned != {}:
                out[k] = cleaned
        return out
    if isinstance(val, list):
        return [_slim(x, top=False) for x in val[:25]]
    return val


def balad_lookup(
    lat: float,
    lon: float,
    query: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Query Balad / Nominatim reverse geocoding with _slim compression and structured address."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SinaOSINT/3.0",
        "Accept": "application/json",
        "Referer": "https://balad.ir/",
    }
    urls: list[tuple[str, dict[str, Any] | None]] = []
    if query:
        urls.append(("https://search.raah.ir/v4/placeslist/cat/", {"text": query, "latitude": lat, "longitude": lon}))
    urls.append((f"https://balad.ir/location?latitude={lat:.6f}&longitude={lon:.6f}&zoom=18", None))

    for url, params in urls:
        for attempt in range(1, 3):
            try:
                r = requests.get(url, params=params, headers=headers, timeout=timeout, verify=certifi.where())
                if r.status_code == 200:
                    ct = r.headers.get("content-type", "")
                    if "json" in ct:
                        return {"ok": True, "url": r.url, "data": _slim(r.json(), top=True), "neighborhood": ""}
                    title_m = re.search(r"<title>(.*?)</title>", r.text, re.IGNORECASE | re.DOTALL)
                    title_txt = title_m.group(1).strip() if title_m else ""
                    if title_txt and "نقشه و مسیریاب بلد" not in title_txt:
                        return {"ok": True, "url": r.url, "title": title_txt, "neighborhood": ""}
            except Exception:
                time.sleep(0.5 * attempt)

    # Nominatim reverse geocoding for structured road + neighborhood
    try:
        time.sleep(1.0)
        nom = requests.get(
            "https://nominatim.openstreetmap.org/reverse",
            params={"format": "jsonv2", "lat": lat, "lon": lon, "accept-language": "fa,en"},
            headers={"User-Agent": "SinaOSINT/3.0"},
            timeout=timeout,
            verify=certifi.where(),
        )
        if nom.status_code == 200:
            nd = nom.json()
            addr = nd.get("address", {})
            road = addr.get("road") or addr.get("pedestrian") or addr.get("residential") or ""
            nb = addr.get("neighbourhood") or addr.get("suburb") or addr.get("city_district") or ""
            display = f"{road} — {nb}".strip(" —") or nd.get("display_name", "")
            return {
                "ok": True,
                "url": nom.url,
                "title": display,
                "road": road,
                "neighborhood": nb,
                "data": _slim(nd, top=True),
            }
    except Exception:
        pass
    return {"ok": False, "lat": lat, "lon": lon, "neighborhood": "", "note": "Balad/Nominatim lookup unavailable"}


def _download_and_filter_outdoor(
    url: str,
    dest_path: Path | None,
    headers: dict[str, str],
    timeout: float,
) -> tuple[bool, str, dict[str, Any]]:
    """Download image, decode in memory, and verify it is an outdoor building/street exterior."""
    try:
        ir = requests.get(url, headers={"User-Agent": headers["User-Agent"]}, timeout=timeout, verify=certifi.where())
        if ir.status_code != 200 or len(ir.content) < 1200:
            return False, "", {"reason": f"http_{ir.status_code}_or_tiny"}
        arr = np.frombuffer(ir.content, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or min(img.shape[:2]) < 96:
            return False, "", {"reason": "decode_failed_or_small"}
        audit = classify_outdoor_exterior(img)
        if not audit["is_outdoor_exterior"]:
            return False, "", audit
        local_p = ""
        if dest_path is not None:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dest_path), img)
            local_p = str(dest_path.as_posix())
        return True, local_p, audit
    except Exception as exc:
        return False, "", {"reason": f"err:{exc}"}


def divar_neighborhood_photos(
    neighborhood_query: str = "سعادت آباد",
    max_photos: int = 8,
    out_dir: str | Path | None = None,
    timeout: float = 10.0,
    lat: float | None = None,
    lon: float | None = None,
    require_outdoor: bool = True,
    fetch_post_galleries: bool = True,
    max_per_post: int = 1,
) -> list[FacadePhoto]:
    """Fetch strict neighborhood-matched, outdoor-exterior Divar building facade photos."""
    nb_query = normalize_persian_arabic(neighborhood_query or "").strip()
    if not is_specific_neighborhood(nb_query) and lat is not None and lon is not None:
        rev = balad_lookup(lat, lon, timeout=timeout)
        nb_query = normalize_persian_arabic(str(rev.get("neighborhood") or "")).strip()

    if not is_specific_neighborhood(nb_query):
        return []

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    nb_norm = _norm_persian_token(nb_query)
    # Expand compound Nominatim neighborhood strings (e.g., "جردن - پارک ملت" -> ["جردن - پارک ملت", "جردن", "پارک ملت"])
    sub_slugs = [nb_query]
    for part in re.split(r"\s*[-–—،,/|]\s*", nb_query):
        part = part.strip()
        if is_specific_neighborhood(part) and part not in sub_slugs:
            sub_slugs.append(part)

    # Query facade-specific terms first, then neighborhood name
    search_queries: list[str] = []
    for sl in sub_slugs:
        search_queries.extend([f"{sl} نما", sl])
    matched_posts: list[dict[str, str]] = []
    seen_tokens: set[str] = set()

    for q_str in search_queries:
        slug_norms = {_norm_persian_token(sl) for sl in sub_slugs}
        payload = {
            "city_ids": ["1"],
            "pagination_data": {"@type": "type.googleapis.com/post_list.PaginationData"},
            "search_data": {
                "form_data": {"data": {"category": {"str": {"value": "apartment-sell"}}}},
                "query": q_str,
            },
        }
        for attempt in range(1, 3):
            try:
                r = requests.post(
                    "https://api.divar.ir/v8/postlist/w/search",
                    json=payload,
                    headers=headers,
                    timeout=timeout,
                    verify=certifi.where(),
                )
                if r.status_code != 200:
                    continue
                data = r.json()
                for w in data.get("list_widgets", []):
                    if w.get("widget_type") != "POST_ROW":
                        continue
                    wd = w.get("data", {})
                    tok = str(wd.get("action", {}).get("payload", {}).get("token", "")).strip()
                    if not tok or tok in seen_tokens:
                        continue
                    title = str(wd.get("title", ""))
                    bottom = str(wd.get("bottom_description_text", ""))
                    # Strict neighborhood filter: district text or title MUST match requested neighborhood or its specific sub-slug
                    b_norm = _norm_persian_token(bottom)
                    t_norm = _norm_persian_token(title)
                    if not any(sn in b_norm or sn in t_norm for sn in slug_norms if sn):
                        continue
                    seen_tokens.add(tok)
                    thumb_url = ""
                    img_urls = wd.get("image_url") or []
                    if isinstance(img_urls, list) and img_urls:
                        first = img_urls[0]
                        thumb_url = first.get("src", "") if isinstance(first, dict) else str(first)
                    matched_posts.append(
                        {
                            "token": tok,
                            "title": title,
                            "district_raw": bottom,
                            "thumb_url": thumb_url,
                        }
                    )
                if matched_posts:
                    break
            except Exception:
                time.sleep(0.5 * attempt)
        if len(matched_posts) >= 12:
            break

    if not matched_posts:
        return []

    candidate_imgs: list[tuple[dict[str, str], str]] = []
    for post in matched_posts[:15]:
        urls_for_post: list[str] = []
        if fetch_post_galleries:
            try:
                rp = requests.get(
                    f"https://api.divar.ir/v8/posts-v2/web/{post['token']}",
                    headers={"User-Agent": headers["User-Agent"], "Accept": "application/json"},
                    timeout=timeout,
                    verify=certifi.where(),
                )
                if rp.status_code == 200:
                    found = re.findall(r"https://s100\.divarcdn\.com/static/photo/[^\"'\\\s<>]+", rp.text)
                    # Prefer full webp_post / post URLs over thumbnails
                    full_urls = [u for u in dict.fromkeys(found) if "thumbnail" not in u]
                    urls_for_post.extend(full_urls or list(dict.fromkeys(found)))
            except Exception:
                pass
        if not urls_for_post and post["thumb_url"]:
            urls_for_post.append(post["thumb_url"])
        for u in urls_for_post[:5]:
            candidate_imgs.append((post, u))

    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)

    photos: list[FacadePhoto] = []
    seen_urls: set[str] = set()
    per_post_kept: dict[str, int] = {}
    rejected_indoor = 0
    rejected_stock = 0

    for post, u in candidate_imgs:
        tok = post["token"]
        if per_post_kept.get(tok, 0) >= max_per_post:
            continue
        if u in seen_urls:
            continue
        seen_urls.add(u)
        idx = len(photos)
        dest = (Path(out_dir) / f"divar_{idx:02d}.jpg") if out_dir is not None else None

        if require_outdoor:
            ok, local_p, audit = _download_and_filter_outdoor(u, dest, headers, timeout)
            if not ok:
                if audit.get("is_indoor_room"):
                    rejected_indoor += 1
                if audit.get("is_stock_or_graphic"):
                    rejected_stock += 1
                continue
        else:
            local_p = ""
            audit = {"is_outdoor_exterior": True, "bypassed": True}
            if dest is not None:
                try:
                    ir = requests.get(u, headers={"User-Agent": headers["User-Agent"]}, timeout=timeout, verify=certifi.where())
                    if ir.status_code == 200 and len(ir.content) > 500:
                        arr = np.frombuffer(ir.content, dtype=np.uint8)
                        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if img is not None:
                            cv2.imwrite(str(dest), img)
                            local_p = str(dest.as_posix())
                except Exception:
                    pass

        photos.append(
            FacadePhoto(
                source="divar.ir",
                title=post["title"][:80] or f"Divar ({nb_query}) #{idx + 1}",
                neighborhood=nb_query,
                image_url=u,
                local_path=local_p,
                lat=lat,
                lon=lon,
                meta={
                    "post_token": post["token"],
                    "district_raw": post["district_raw"],
                    "outdoor_audit": audit,
                    "rejected_indoor_count": rejected_indoor,
                    "rejected_stock_count": rejected_stock,
                },
            )
        )
        per_post_kept[tok] = per_post_kept.get(tok, 0) + 1
        if len(photos) >= max_photos:
            break

    return photos
