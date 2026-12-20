"""Tehran Active-Construction & Pre-Sale Real-Estate Pivot + Named OSM Road Extractor."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import time
from typing import Any

import certifi
import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import box

from sina_osint.adapters.ir_tehran.divar_balad_pivot import (
    _download_and_filter_outdoor,
    is_specific_neighborhood,
)
from sina_osint.core.evidential_board import haversine_m
from sina_osint.core.video_forensics_ocr import normalize_persian_arabic, to_ascii_digits

os.environ.setdefault("SSL_CERT_FILE", certifi.where())

_PERSIAN_ROAD_PREFIXES = (
    "کوچه ",
    "کوی ",
    "بن بست ",
    "بن‌بست ",
    "خیابان ",
    "بلوار ",
    "پاساژ ",
    "میدان ",
)

_NEIGHBORHOOD_SYNONYMS: dict[str, list[str]] = {
    "جردن": ["جردن", "امانیه"],
    "پارک ملت": ["امانیه", "جردن"],
    "هروی": ["هروی", "حسین آباد"],
    "سعادت آباد": ["سعادت آباد"],
    "درختی": ["درختی", "شهرک غرب"],
}


def normalize_persian_alley_name(name: str | None) -> str:
    """Normalize Persian road/alley name and strip generic thoroughfare prefixes."""
    if not name:
        return ""
    s = to_ascii_digits(normalize_persian_arabic(str(name))).strip().lower()
    for pref in _PERSIAN_ROAD_PREFIXES:
        p_norm = normalize_persian_arabic(pref).strip().lower() + " "
        if s.startswith(p_norm):
            s = s[len(p_norm) :].strip()
    s = re.sub(r"[^\w\u0600-\u06ff\s]+", " ", s)
    return " ".join(s.split())


def expand_tehran_neighborhood_slugs(raw_neighborhood: str) -> list[str]:
    """Split compound Nominatim/Balad neighborhood names into specific Divar-searchable slugs."""
    if not raw_neighborhood:
        return []
    parts = re.split(r"\s*[-–—،,/|]\s*", normalize_persian_arabic(raw_neighborhood))
    slugs: list[str] = []
    for p in parts:
        p = p.strip()
        if not is_specific_neighborhood(p):
            continue
        if p not in slugs:
            slugs.append(p)
        for syn in _NEIGHBORHOOD_SYNONYMS.get(p, []):
            if is_specific_neighborhood(syn) and syn not in slugs:
                slugs.append(syn)
    return slugs


def extract_named_osm_roads(
    pbf_path: str | Path,
    bbox: tuple[float, float, float, float],
    out_parquet: str | Path,
) -> gpd.GeoDataFrame:
    """Extract named OSM roads inside bbox from local .osm.pbf via quackosm (cached)."""
    out_p = Path(out_parquet)
    if out_p.is_file() and out_p.stat().st_size > 100:
        return gpd.read_parquet(out_p)

    import quackosm as qosm

    gdf = qosm.convert_pbf_to_geodataframe(
        str(pbf_path),
        tags_filter={"highway": ["residential", "living_street", "unclassified", "tertiary", "secondary", "primary"]},
        geometry_filter=box(*bbox),
        keep_all_tags=True,
    )
    if gdf is None or gdf.empty:
        return gpd.GeoDataFrame(columns=["highway", "name", "geometry"], geometry="geometry", crs="EPSG:4326")

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")

    names: list[str] = []
    if "name" in gdf.columns:
        names = [str(x or "").strip() for x in gdf["name"].fillna("")]
    elif "tags" in gdf.columns:
        for t in gdf["tags"]:
            if isinstance(t, dict):
                names.append(str(t.get("name") or t.get("name:fa") or "").strip())
            elif isinstance(t, str) and "name" in t:
                try:
                    td = json.loads(t)
                    names.append(str(td.get("name") or td.get("name:fa") or "").strip())
                except Exception:
                    names.append("")
            else:
                names.append("")
    else:
        names = [""] * len(gdf)

    hw = gdf["highway"].astype(str) if "highway" in gdf.columns else "residential"
    out_gdf = gpd.GeoDataFrame({"highway": hw, "name": names, "geometry": gdf.geometry}, geometry="geometry", crs="EPSG:4326")
    out_gdf = out_gdf[out_gdf["name"] != ""].reset_index(drop=True)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_gdf.to_parquet(out_p)
    return out_gdf


def query_divar_construction_listings(
    neighborhoods: list[str],
    max_posts_per_nb: int = 12,
    fetch_details: bool = True,
    out_dir: str | Path | None = None,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    """Query Divar for active construction, pre-sale, and newly-built listings in target neighborhoods."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    slugs: list[str] = []
    for nb in neighborhoods:
        for s in expand_tehran_neighborhood_slugs(nb):
            if s not in slugs:
                slugs.append(s)

    seen_tokens: set[str] = set()
    listings: list[dict[str, Any]] = []
    out_p = Path(out_dir) if out_dir is not None else None
    if out_p is not None:
        out_p.mkdir(parents=True, exist_ok=True)

    for slug in slugs[:6]:
        queries = [
            ("presell", slug),
            ("apartment-sell", f"{slug} در حال ساخت"),
            ("apartment-sell", f"{slug} نوساز"),
            ("apartment-sell", f"{slug} پیش فروش"),
        ]
        nb_count = 0
        for cat, q_str in queries:
            if nb_count >= max_posts_per_nb:
                break
            payload = {
                "city_ids": ["1"],
                "pagination_data": {"@type": "type.googleapis.com/post_list.PaginationData"},
                "search_data": {
                    "form_data": {"data": {"category": {"str": {"value": cat}}}},
                    "query": q_str,
                },
            }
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
                for w in r.json().get("list_widgets", []):
                    if w.get("widget_type") != "POST_ROW":
                        continue
                    wd = w.get("data", {})
                    tok = str(wd.get("action", {}).get("payload", {}).get("token", "")).strip()
                    if not tok or tok in seen_tokens:
                        continue
                    seen_tokens.add(tok)
                    title = str(wd.get("title", ""))
                    bottom = str(wd.get("bottom_description_text", ""))
                    desc = ""
                    p_lat: float | None = None
                    p_lon: float | None = None
                    outdoor_img = ""

                    if fetch_details:
                        try:
                            rp = requests.get(
                                f"https://api.divar.ir/v8/posts-v2/web/{tok}",
                                headers={"User-Agent": headers["User-Agent"], "Accept": "application/json"},
                                timeout=timeout,
                                verify=certifi.where(),
                            )
                            if rp.status_code == 200:
                                txt = rp.text
                                dm = re.search(r'"description"\s*:\s*"(.*?)"', txt)
                                if dm:
                                    desc = dm.group(1).encode("utf-8").decode("unicode_escape", errors="ignore")
                                cm = re.search(r'"latitude"\s*:\s*(35\.\d+).*?"longitude"\s*:\s*(51\.\d+)', txt)
                                if cm:
                                    p_lat, p_lon = float(cm.group(1)), float(cm.group(2))
                                if out_p is not None:
                                    imgs = re.findall(r"https://s100\.divarcdn\.com/static/photo/[^\"'\\\s<>]+", txt)
                                    for u in [u for u in dict.fromkeys(imgs) if "thumbnail" not in u][:3]:
                                        dest = out_p / f"const_{tok}.jpg"
                                        ok, local_p, _ = _download_and_filter_outdoor(u, dest, headers, timeout)
                                        if ok:
                                            outdoor_img = local_p
                                            break
                        except Exception:
                            pass

                    listings.append(
                        {
                            "token": tok,
                            "category": cat,
                            "query_slug": slug,
                            "title": title,
                            "district_raw": bottom,
                            "description": desc[:500],
                            "lat": p_lat,
                            "lon": p_lon,
                            "outdoor_image_path": outdoor_img,
                        }
                    )
                    nb_count += 1
                    if nb_count >= max_posts_per_nb:
                        break
            except Exception:
                time.sleep(0.3)

    return listings


_GENERIC_ALLEY_STOPWORDS = {
    "باغ", "پارک", "میدان", "شرقی", "غربی", "شمالی", "جنوبی",
    "یکم", "دوم", "سوم", "چهارم", "پنجم", "ششم", "هفتم", "هشتم",
    "گل", "ثنا", "سرو", "مهر", "نور", "صبا", "لاله", "رز", "یاس",
}


def match_listings_to_micro_alleys(
    micro_df: pd.DataFrame,
    listings: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Match Divar construction/pre-sale listings to micro-zone alleys by Persian name & coordinates."""
    if micro_df is None or micro_df.empty or not listings:
        return {}

    results: dict[str, dict[str, Any]] = {}
    for _, row in micro_df.iterrows():
        fid = str(row.get("feature_id", ""))
        alley_raw = str(row.get("name", "") or "")
        alley_norm = normalize_persian_alley_name(alley_raw)
        la, lo = float(row["lat"]), float(row["lon"])

        best_score = 0.0
        matched_tokens: list[str] = []
        reasons: list[str] = []

        for lst in listings:
            sc = 0.0
            raw_blob = to_ascii_digits(normalize_persian_arabic(f"{lst.get('title', '')} {lst.get('description', '')}")).strip().lower()
            blob = normalize_persian_alley_name(raw_blob)
            if alley_norm and len(alley_norm) >= 4 and alley_norm not in _GENERIC_ALLEY_STOPWORDS:
                if re.search(rf"(?:^|\s){re.escape(alley_norm)}(?:\s|$)", blob):
                    sc = max(sc, 0.85)
                    reasons.append(f"name:{alley_norm}")
            elif alley_norm and len(alley_norm) >= 2:
                # Short/stopword names require explicit street-type prefix ("کوچه X" / "بن بست X" / "خیابان X")
                for pref in ("کوچه", "بن بست", "بن‌بست", "خیابان"):
                    if re.search(rf"(?:^|\s){pref}\s+{re.escape(alley_norm)}(?:\s|$)", raw_blob):
                        sc = max(sc, 0.85)
                        reasons.append(f"pref_name:{alley_norm}")
                        break
            l_lat, l_lon = lst.get("lat"), lst.get("lon")
            if l_lat is not None and l_lon is not None:
                d = haversine_m(la, lo, float(l_lat), float(l_lon))
                if d <= 60.0:
                    sc = max(sc, 1.0)
                    reasons.append(f"pin<={d:.0f}m")
                elif d <= 120.0:
                    sc = max(sc, 0.65)
                    reasons.append(f"pin<={d:.0f}m")
            if sc > 0.0:
                best_score = max(best_score, sc)
                matched_tokens.append(str(lst.get("token", "")))

        if best_score > 0.0:
            results[fid] = {
                "listing_match_score": round(best_score, 4),
                "matched_tokens": matched_tokens[:5],
                "detail": ",".join(sorted(set(reasons))),
            }

    return results
