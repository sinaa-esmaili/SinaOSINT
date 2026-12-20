"""Multi-provider street-level & exterior photo fallbacks when Neshan 360 is blocked.

Cleanly queries KartaView, Panoramax, Wikimedia Commons Geosearch, Balad POI,
and optional Mapillary (when MAPILLARY_TOKEN is set), filtering exterior photos
with outdoor_classifier so indoor/stock images never enter street verification.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import certifi
import cv2
import numpy as np
import requests

from sina_osint.adapters.base import FacadePhoto, StreetPeekResult
from sina_osint.core.evidential_board import haversine_m
from sina_osint.core.outdoor_classifier import classify_outdoor_exterior
from sina_osint.core.qa_gate import inspect_street_image_quality

os.environ.setdefault("SSL_CERT_FILE", certifi.where())

_UA = "SinaOSINT/3.0 (https://github.com/sina-osint; research)"


def _download_image_verified(
    url: str,
    dest_path: Path,
    timeout: float = 10.0,
    require_outdoor: bool = True,
) -> tuple[bool, dict[str, Any]]:
    try:
        r = requests.get(url, headers={"User-Agent": _UA}, timeout=timeout, verify=certifi.where())
        if r.status_code != 200 or len(r.content) < 1500:
            return False, {"reason": f"http_{r.status_code}"}
        arr = np.frombuffer(r.content, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or min(img.shape[:2]) < 96:
            return False, {"reason": "decode_failed"}
        if require_outdoor:
            audit = classify_outdoor_exterior(img)
            if not audit["is_outdoor_exterior"]:
                return False, audit
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dest_path), img)
        q = inspect_street_image_quality(dest_path)
        if not q["ok"]:
            dest_path.unlink(missing_ok=True)
            return False, q
        return True, q
    except Exception as exc:
        return False, {"reason": str(exc)}


def kartaview_street_peek(
    candidate_id: str,
    lat: float,
    lon: float,
    bearing_deg: float,
    out_dir: Path,
    radius_m: float = 150.0,
    timeout: float = 10.0,
) -> StreetPeekResult | None:
    """Query KartaView 2.0 public photo API within radius_m."""
    try:
        r = requests.get(
            "https://api.kartaview.org/2.0/photo/",
            params={"lat": lat, "lng": lon, "radius": int(radius_m)},
            headers={"User-Agent": _UA},
            timeout=timeout,
            verify=certifi.where(),
        )
        if r.status_code != 200:
            return None
        items = (r.json().get("result") or {}).get("data") or []
        if not items:
            return None
        safe_cid = re.sub(r"[^A-Za-z0-9_-]", "", str(candidate_id or ""))[:64] or "cand"
        out_p = Path(out_dir)
        out_root = out_p.resolve()
        for item in items[:5]:
            img_url = item.get("fileurlLTh") or item.get("fileurl") or item.get("name")
            if not img_url or not str(img_url).startswith("http"):
                continue
            p_lat = float(item.get("lat", lat))
            p_lon = float(item.get("lng", lon))
            dist_m = round(haversine_m(lat, lon, p_lat, p_lon), 1)
            dest = out_p / f"{safe_cid}_kartaview.jpg"
            if not dest.resolve().is_relative_to(out_root):
                continue
            ok, q = _download_image_verified(str(img_url), dest, timeout=timeout, require_outdoor=True)
            if ok:
                return StreetPeekResult(
                    lat=lat,
                    lon=lon,
                    bearing_deg=bearing_deg,
                    source="kartaview",
                    ok=True,
                    image_path=str(dest.as_posix()),
                    crop_path=str(dest.as_posix()),
                    junction_dist_m=dist_m,
                    achieved_bearing_deg=float(item.get("heading")) if item.get("heading") is not None else bearing_deg,
                    snapped_lat=p_lat,
                    snapped_lon=p_lon,
                    snapped_dist_m=dist_m,
                    recomputed_bearing_deg=bearing_deg,
                    laplacian_var=float(q.get("laplacian_var", 0.0)),
                    edge_density=float(q.get("edge_density", 0.0)),
                    loading_detected=False,
                    note=f"KartaView photo at {dist_m}m",
                )
    except Exception:
        pass
    return None


def panoramax_street_peek(
    candidate_id: str,
    lat: float,
    lon: float,
    bearing_deg: float,
    out_dir: Path,
    radius_m: float = 150.0,
    timeout: float = 10.0,
) -> StreetPeekResult | None:
    """Query Panoramax STAC API within radius_m."""
    dlat = radius_m / 110574.0
    dlon = radius_m / (111320.0 * max(0.2, math.cos(math.radians(lat))))
    bbox = f"{lon - dlon:.6f},{lat - dlat:.6f},{lon + dlon:.6f},{lat + dlat:.6f}"
    try:
        r = requests.get(
            "https://api.panoramax.xyz/api/search",
            params={"bbox": bbox, "limit": 5},
            headers={"User-Agent": _UA},
            timeout=timeout,
            verify=certifi.where(),
        )
        if r.status_code != 200:
            return None
        feats = r.json().get("features") or []
        safe_cid = re.sub(r"[^A-Za-z0-9_-]", "", str(candidate_id or ""))[:64] or "cand"
        out_p = Path(out_dir)
        out_root = out_p.resolve()
        for feat in feats:
            assets = feat.get("assets") or {}
            href = (assets.get("sd") or assets.get("hd") or assets.get("thumb") or {}).get("href")
            coords = (feat.get("geometry") or {}).get("coordinates") or []
            if not href or len(coords) < 2:
                continue
            p_lon, p_lat = float(coords[0]), float(coords[1])
            dist_m = round(haversine_m(lat, lon, p_lat, p_lon), 1)
            dest = out_p / f"{safe_cid}_panoramax.jpg"
            if not dest.resolve().is_relative_to(out_root):
                continue
            ok, q = _download_image_verified(str(href), dest, timeout=timeout, require_outdoor=True)
            if ok:
                return StreetPeekResult(
                    lat=lat,
                    lon=lon,
                    bearing_deg=bearing_deg,
                    source="panoramax",
                    ok=True,
                    image_path=str(dest.as_posix()),
                    crop_path=str(dest.as_posix()),
                    junction_dist_m=dist_m,
                    achieved_bearing_deg=bearing_deg,
                    snapped_lat=p_lat,
                    snapped_lon=p_lon,
                    snapped_dist_m=dist_m,
                    recomputed_bearing_deg=bearing_deg,
                    laplacian_var=float(q.get("laplacian_var", 0.0)),
                    edge_density=float(q.get("edge_density", 0.0)),
                    loading_detected=False,
                    note=f"Panoramax photo at {dist_m}m",
                )
    except Exception:
        pass
    return None


def mapillary_street_peek(
    candidate_id: str,
    lat: float,
    lon: float,
    bearing_deg: float,
    out_dir: Path,
    radius_m: float = 150.0,
    timeout: float = 10.0,
) -> StreetPeekResult | None:
    """Query Mapillary Graph API v4 when MAPILLARY_TOKEN is configured."""
    token = os.environ.get("MAPILLARY_TOKEN", "").strip()
    if not token:
        return None
    dlat = radius_m / 110574.0
    dlon = radius_m / (111320.0 * max(0.2, math.cos(math.radians(lat))))
    bbox = f"{lon - dlon:.6f},{lat - dlat:.6f},{lon + dlon:.6f},{lat + dlat:.6f}"
    try:
        r = requests.get(
            "https://graph.mapillary.com/images",
            params={
                "access_token": token,
                "fields": "id,thumb_1024_url,compass_angle,computed_geometry",
                "bbox": bbox,
                "limit": 5,
            },
            headers={"User-Agent": _UA},
            timeout=timeout,
            verify=certifi.where(),
        )
        if r.status_code != 200:
            return None
        safe_cid = re.sub(r"[^A-Za-z0-9_-]", "", str(candidate_id or ""))[:64] or "cand"
        out_p = Path(out_dir)
        out_root = out_p.resolve()
        for item in r.json().get("data") or []:
            href = item.get("thumb_1024_url")
            coords = (item.get("computed_geometry") or {}).get("coordinates") or []
            if not href or len(coords) < 2:
                continue
            p_lon, p_lat = float(coords[0]), float(coords[1])
            dist_m = round(haversine_m(lat, lon, p_lat, p_lon), 1)
            dest = out_p / f"{safe_cid}_mapillary.jpg"
            if not dest.resolve().is_relative_to(out_root):
                continue
            ok, q = _download_image_verified(str(href), dest, timeout=timeout, require_outdoor=True)
            if ok:
                return StreetPeekResult(
                    lat=lat,
                    lon=lon,
                    bearing_deg=bearing_deg,
                    source="mapillary",
                    ok=True,
                    image_path=str(dest.as_posix()),
                    crop_path=str(dest.as_posix()),
                    junction_dist_m=dist_m,
                    achieved_bearing_deg=float(item.get("compass_angle", bearing_deg)),
                    snapped_lat=p_lat,
                    snapped_lon=p_lon,
                    snapped_dist_m=dist_m,
                    recomputed_bearing_deg=bearing_deg,
                    laplacian_var=float(q.get("laplacian_var", 0.0)),
                    edge_density=float(q.get("edge_density", 0.0)),
                    loading_detected=False,
                    note=f"Mapillary photo at {dist_m}m",
                )
    except Exception:
        pass
    return None


def wikimedia_geosearch_photos(
    lat: float,
    lon: float,
    out_dir: Path,
    neighborhood: str = "",
    radius_m: int = 500,
    max_photos: int = 4,
    timeout: float = 10.0,
) -> list[FacadePhoto]:
    """Query Wikimedia Commons Geosearch for outdoor photos near (lat, lon)."""
    photos: list[FacadePhoto] = []
    try:
        r = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "list": "geosearch",
                "gscoord": f"{lat:.6f}|{lon:.6f}",
                "gsradius": min(10000, max(50, int(radius_m))),
                "gslimit": max_photos * 2,
                "gsnamespace": 6,
                "format": "json",
            },
            headers={"User-Agent": _UA},
            timeout=timeout,
            verify=certifi.where(),
        )
        if r.status_code != 200:
            return photos
        hits = (r.json().get("query") or {}).get("geosearch") or []
        if not hits:
            return photos
        page_ids = "|".join(str(h["pageid"]) for h in hits[: max_photos * 2])
        ri = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "pageids": page_ids,
                "prop": "imageinfo",
                "iiprop": "url",
                "iiurlwidth": 640,
                "format": "json",
            },
            headers={"User-Agent": _UA},
            timeout=timeout,
            verify=certifi.where(),
        )
        if ri.status_code != 200:
            return photos
        pages = (ri.json().get("query") or {}).get("pages") or {}
        for idx, (_, pg) in enumerate(pages.items()):
            ii = (pg.get("imageinfo") or [{}])[0]
            img_url = ii.get("thumburl") or ii.get("url")
            if not img_url:
                continue
            dest = out_dir / f"wikimedia_{idx:02d}.jpg"
            ok, q = _download_image_verified(str(img_url), dest, timeout=timeout, require_outdoor=True)
            if ok:
                photos.append(
                    FacadePhoto(
                        source="wikimedia_commons",
                        title=str(pg.get("title", "Wikimedia photo"))[:80],
                        neighborhood=neighborhood or "geosearch",
                        image_url=str(img_url),
                        local_path=str(dest.as_posix()),
                        lat=lat,
                        lon=lon,
                        meta={"quality": q},
                    )
                )
            if len(photos) >= max_photos:
                break
    except Exception:
        pass
    return photos


def balad_poi_exterior_photos(
    lat: float,
    lon: float,
    out_dir: str | Path,
    neighborhood: str = "",
    radius_m: float = 150.0,
    max_photos: int = 4,
    timeout: float = 10.0,
) -> list[FacadePhoto]:
    """Query public Balad/Raah POI search near (lat, lon) for outdoor-verified exterior photos."""
    photos: list[FacadePhoto] = []
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": _UA, "Accept": "application/json", "Referer": "https://balad.ir/"}
    try:
        r = requests.get(
            "https://search.raah.ir/v4/placeslist/cat/",
            params={"latitude": lat, "longitude": lon, "text": neighborhood or "ساختمان"},
            headers=headers,
            timeout=timeout,
            verify=certifi.where(),
        )
        if r.status_code != 200:
            return photos
        items = r.json().get("items") or r.json().get("results") or []
        for idx, it in enumerate(items[: max_photos * 3]):
            if not isinstance(it, dict):
                continue
            p_lat = it.get("latitude") or (it.get("geom") or {}).get("latitude")
            p_lon = it.get("longitude") or (it.get("geom") or {}).get("longitude")
            if p_lat is not None and p_lon is not None:
                if haversine_m(lat, lon, float(p_lat), float(p_lon)) > radius_m:
                    continue
            img_url = it.get("image") or it.get("image_url") or ((it.get("images") or [None])[0])
            if isinstance(img_url, dict):
                img_url = img_url.get("url") or img_url.get("src")
            if not img_url or not str(img_url).startswith("http"):
                continue
            dest = out_p / f"balad_poi_{idx:02d}.jpg"
            ok, q = _download_image_verified(str(img_url), dest, timeout=timeout, require_outdoor=True)
            if ok:
                photos.append(
                    FacadePhoto(
                        source="balad_poi",
                        title=str(it.get("title") or it.get("name") or "Balad POI")[:80],
                        neighborhood=neighborhood or "balad_poi",
                        image_url=str(img_url),
                        local_path=str(dest.as_posix()),
                        lat=float(p_lat) if p_lat is not None else lat,
                        lon=float(p_lon) if p_lon is not None else lon,
                        meta={"quality": q},
                    )
                )
            if len(photos) >= max_photos:
                break
    except Exception:
        pass
    return photos


def multi_provider_street_peek(
    candidate_id: str,
    lat: float,
    lon: float,
    bearing_deg: float,
    out_dir: str | Path,
    radius_m: float = 150.0,
) -> StreetPeekResult:
    """Cascade across KartaView -> Panoramax -> Mapillary when Neshan 360 is unavailable."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    for fn in (kartaview_street_peek, panoramax_street_peek, mapillary_street_peek):
        res = fn(candidate_id, lat, lon, bearing_deg, out_p, radius_m=radius_m)
        if res is not None and res.ok:
            return res
    return StreetPeekResult(
        lat=lat,
        lon=lon,
        bearing_deg=bearing_deg,
        source="multi_provider_none",
        ok=False,
        note="No live street-view coverage in Neshan (403 Sotoon CDN), KartaView, Panoramax, or Mapillary within radius.",
    )
