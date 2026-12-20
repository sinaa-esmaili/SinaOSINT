"""Multi-temporal satellite change, Esri SRC_DATE, CDSE STAC, and Yandex EPSG:3395->3857.

100% global core module (zero region hardcoding).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import threading
import time
from typing import Any

import certifi
import cv2
import numpy as np
import pyproj
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject
import requests

os.environ.setdefault("GEO_DEVICE", "cpu")
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

EARTH_RADIUS_M = 6378137.0
ORIGIN_SHIFT = math.pi * EARTH_RADIUS_M

_TF_4326_TO_3857 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
_TF_4326_TO_3395 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3395", always_xy=True)
_TF_3395_TO_4326 = pyproj.Transformer.from_crs("EPSG:3395", "EPSG:4326", always_xy=True)
_TF_3857_TO_4326 = pyproj.Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)

_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        import sina_osint

        sess = requests.Session()
        sess.headers.update({"User-Agent": f"SinaOSINT/{sina_osint.__version__}"})
        _THREAD_LOCAL.session = sess
    return sess


def _get_with_retry(url: str, params: dict[str, Any] | None = None, timeout: float | tuple[float, float] = (5.0, 8.0), max_retries: int = 2) -> requests.Response:
    last_exc: Exception | None = None
    sess = _get_session()
    for attempt in range(1, max_retries + 1):
        try:
            r = sess.get(
                url,
                params=params,
                timeout=timeout,
                verify=certifi.where(),
            )
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
            return r
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(0.8 * (2 ** (attempt - 1)))
    raise RuntimeError(f"HTTP GET failed after {max_retries} attempts for {url}: {last_exc}")


def wgs84_to_webmerc_tile(lat: float, lon: float, zoom: int) -> tuple[int, int]:
    mx, my = _TF_4326_TO_3857.transform(lon, lat)
    n = 2 ** zoom
    tx = int(max(0, min(n - 1, math.floor((mx + ORIGIN_SHIFT) / (2.0 * ORIGIN_SHIFT) * n))))
    ty = int(max(0, min(n - 1, math.floor((ORIGIN_SHIFT - my) / (2.0 * ORIGIN_SHIFT) * n))))
    return tx, ty


def webmerc_tile_bounds_3857(tx: int, ty: int, zoom: int) -> tuple[float, float, float, float]:
    n = 2 ** zoom
    tile_span = (2.0 * ORIGIN_SHIFT) / n
    xmin = -ORIGIN_SHIFT + tx * tile_span
    xmax = xmin + tile_span
    ymax = ORIGIN_SHIFT - ty * tile_span
    ymin = ymax - tile_span
    return xmin, ymin, xmax, ymax


def wgs84_to_yandex_tile(lat: float, lon: float, zoom: int) -> tuple[int, int]:
    """Convert WGS84 (lat, lon) to Yandex EPSG:3395 tile (tx, ty)."""
    mx, my = _TF_4326_TO_3395.transform(lon, lat)
    n = 2 ** zoom
    tx = int(max(0, min(n - 1, math.floor((mx + ORIGIN_SHIFT) / (2.0 * ORIGIN_SHIFT) * n))))
    ty = int(max(0, min(n - 1, math.floor((ORIGIN_SHIFT - my) / (2.0 * ORIGIN_SHIFT) * n))))
    return tx, ty


def yandex_tile_bounds_3395(tx: int, ty: int, zoom: int) -> tuple[float, float, float, float]:
    n = 2 ** zoom
    tile_span = (2.0 * ORIGIN_SHIFT) / n
    xmin = -ORIGIN_SHIFT + tx * tile_span
    xmax = xmin + tile_span
    ymax = ORIGIN_SHIFT - ty * tile_span
    ymin = ymax - tile_span
    return xmin, ymin, xmax, ymax


def yandex_tile_bounds_wgs84(tx: int, ty: int, zoom: int) -> tuple[float, float, float, float]:
    xmin, ymin, xmax, ymax = yandex_tile_bounds_3395(tx, ty, zoom)
    w, s = _TF_3395_TO_4326.transform(xmin, ymin)
    e, n = _TF_3395_TO_4326.transform(xmax, ymax)
    return w, s, e, n


def _decode_tile_bytes(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def _fetch_tile_cached(url: str, cache_path: Path) -> np.ndarray | None:
    if cache_path.is_file() and cache_path.stat().st_size > 200:
        img = cv2.imread(str(cache_path), cv2.IMREAD_COLOR)
        if img is not None:
            return img
    try:
        r = _get_with_retry(url, timeout=12.0, max_retries=3)
        if r.status_code != 200 or not r.content:
            return None
        img = _decode_tile_bytes(r.content)
        if img is None:
            return None
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(r.content)
        return img
    except Exception:
        return None


def query_esri_src_date(lat: float, lon: float) -> dict[str, Any]:
    """Query Esri World_Imagery identify/layer0 endpoint for true SRC_DATE & resolution."""
    url = "https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/identify"
    params = {
        "f": "json",
        "geometry": f"{lon},{lat}",
        "geometryType": "esriGeometryPoint",
        "sr": "4326",
        "layers": "all",
        "tolerance": "1",
        "mapExtent": f"{lon - 0.01},{lat - 0.01},{lon + 0.01},{lat + 0.01}",
        "imageDisplay": "256,256,96",
        "returnGeometry": "false",
    }
    try:
        r = _get_with_retry(url, params=params, timeout=(6.0, 12.0), max_retries=2)
        data = r.json()
        results = data.get("results", [])
        if not results:
            q_url = "https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/0/query"
            r2 = _get_with_retry(
                q_url,
                params={
                    "f": "json",
                    "geometry": f"{lon},{lat}",
                    "geometryType": "esriGeometryPoint",
                    "inSR": "4326",
                    "spatialRel": "esriSpatialRelIntersects",
                    "outFields": "SRC_DATE,SRC_RES,NICE_NAME,SRC_DATE2",
                    "returnGeometry": "false",
                },
                timeout=12.0,
                max_retries=2,
            )
            feats = r2.json().get("features", [])
            attrs = feats[0].get("attributes", {}) if feats else {}
        else:
            attrs = results[0].get("attributes", {})

        if not attrs:
            return {"ok": False, "src_date": None, "raw": data}

        up = {str(k).upper(): v for k, v in attrs.items()}
        src_date = up.get("SRC_DATE") or up.get("DATE (YYYYMMDD)") or up.get("SRC_DATE2")
        src_res = up.get("SRC_RES") or up.get("RESOLUTION (M)")
        nice_name = up.get("NICE_NAME") or up.get("SOURCE_INFO") or up.get("SOURCE")
        return {
            "ok": True,
            "src_date": str(src_date) if src_date is not None else None,
            "src_res": str(src_res) if src_res is not None else None,
            "nice_name": str(nice_name) if nice_name is not None else None,
            "attributes": attrs,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "src_date": None}


def fetch_esri_patch(
    lat: float,
    lon: float,
    zoom: int = 19,
    out_px: int = 256,
    radius_m: float = 65.0,
    wayback_release: str | None = None,
    cache_dir: str | Path = Path("data/tile_cache"),
) -> np.ndarray | None:
    """Fetch an EPSG:3857 Esri World_Imagery (latest or Wayback) patch centered at (lat, lon)."""
    cx, cy = _TF_4326_TO_3857.transform(lon, lat)
    half = float(radius_m) / max(0.2, math.cos(math.radians(lat)))
    dst_xmin, dst_xmax = cx - half, cx + half
    dst_ymin, dst_ymax = cy - half, cy + half

    w_lon, s_lat = _TF_3857_TO_4326.transform(dst_xmin, dst_ymin)
    e_lon, n_lat = _TF_3857_TO_4326.transform(dst_xmax, dst_ymax)
    tx0, ty1 = wgs84_to_webmerc_tile(s_lat, w_lon, zoom)
    tx1, ty0 = wgs84_to_webmerc_tile(n_lat, e_lon, zoom)

    nx = max(1, tx1 - tx0 + 1)
    ny = max(1, ty1 - ty0 + 1)
    mosaic = np.zeros((ny * 256, nx * 256, 3), dtype=np.uint8)

    tag = f"wb_{wayback_release}" if wayback_release else "latest"
    base_cache = Path(cache_dir) / "esri" / tag / str(zoom)

    loaded = 0
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            if wayback_release:
                url = f"https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/{wayback_release}/{zoom}/{ty}/{tx}"
            else:
                url = f"https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zoom}/{ty}/{tx}"
            tile = _fetch_tile_cached(url, base_cache / f"{tx}_{ty}.jpg")
            if tile is not None:
                yy = (ty - ty0) * 256
                xx = (tx - tx0) * 256
                mosaic[yy:yy + 256, xx:xx + 256] = tile[:256, :256]
                loaded += 1
    if loaded == 0:
        return None

    src_xmin, _, _, src_ymax = webmerc_tile_bounds_3857(tx0, ty0, zoom)
    _, src_ymin, src_xmax, _ = webmerc_tile_bounds_3857(tx1, ty1, zoom)
    src_tf = from_bounds(src_xmin, src_ymin, src_xmax, src_ymax, nx * 256, ny * 256)
    dst_tf = from_bounds(dst_xmin, dst_ymin, dst_xmax, dst_ymax, out_px, out_px)

    dst_arr = np.zeros((3, out_px, out_px), dtype=np.uint8)
    src_arr = np.transpose(mosaic, (2, 0, 1))
    reproject(
        source=src_arr,
        destination=dst_arr,
        src_transform=src_tf,
        src_crs="EPSG:3857",
        dst_transform=dst_tf,
        dst_crs="EPSG:3857",
        resampling=Resampling.bilinear,
    )
    return np.transpose(dst_arr, (1, 2, 0))


def fetch_yandex_patch_reprojected(
    lat: float,
    lon: float,
    zoom: int = 18,
    out_px: int = 256,
    radius_m: float = 65.0,
    cache_dir: str | Path = Path("data/tile_cache"),
) -> np.ndarray | None:
    """Fetch Yandex Satellite (EPSG:3395) tiles and reproject exactly to EPSG:3857."""
    cx, cy = _TF_4326_TO_3857.transform(lon, lat)
    half = float(radius_m) / max(0.2, math.cos(math.radians(lat)))
    dst_xmin, dst_xmax = cx - half, cx + half
    dst_ymin, dst_ymax = cy - half, cy + half

    w_lon, s_lat = _TF_3857_TO_4326.transform(dst_xmin, dst_ymin)
    e_lon, n_lat = _TF_3857_TO_4326.transform(dst_xmax, dst_ymax)
    tx0, ty1 = wgs84_to_yandex_tile(s_lat, w_lon, zoom)
    tx1, ty0 = wgs84_to_yandex_tile(n_lat, e_lon, zoom)

    nx = max(1, tx1 - tx0 + 1)
    ny = max(1, ty1 - ty0 + 1)
    mosaic = np.zeros((ny * 256, nx * 256, 3), dtype=np.uint8)
    base_cache = Path(cache_dir) / "yandex" / str(zoom)

    loaded = 0
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            url = f"https://sat01.maps.yandex.net/tiles?l=sat&x={tx}&y={ty}&z={zoom}"
            tile = _fetch_tile_cached(url, base_cache / f"{tx}_{ty}.jpg")
            if tile is not None:
                yy = (ty - ty0) * 256
                xx = (tx - tx0) * 256
                mosaic[yy:yy + 256, xx:xx + 256] = tile[:256, :256]
                loaded += 1
    if loaded == 0:
        return None

    src_xmin, _, _, src_ymax = yandex_tile_bounds_3395(tx0, ty0, zoom)
    _, src_ymin, src_xmax, _ = yandex_tile_bounds_3395(tx1, ty1, zoom)
    src_tf = from_bounds(src_xmin, src_ymin, src_xmax, src_ymax, nx * 256, ny * 256)
    dst_tf = from_bounds(dst_xmin, dst_ymin, dst_xmax, dst_ymax, out_px, out_px)

    dst_arr = np.zeros((3, out_px, out_px), dtype=np.uint8)
    src_arr = np.transpose(mosaic, (2, 0, 1))
    reproject(
        source=src_arr,
        destination=dst_arr,
        src_transform=src_tf,
        src_crs="EPSG:3395",
        dst_transform=dst_tf,
        dst_crs="EPSG:3857",
        resampling=Resampling.bilinear,
    )
    return np.transpose(dst_arr, (1, 2, 0))


WAYBACK_DEFAULT_RELEASES: dict[str, str] = {
    "2021": "26120",
    "2022": "45134",
    "2023": "56102",
    "2024": "16453",
    "2025": "13192",
}


def tile_to_quadkey(tx: int, ty: int, zoom: int) -> str:
    """Convert WebMercator tile (tx, ty, zoom) to Bing Maps quadkey string."""
    qk: list[str] = []
    for i in range(zoom, 0, -1):
        digit = 0
        mask = 1 << (i - 1)
        if tx & mask:
            digit += 1
        if ty & mask:
            digit += 2
        qk.append(str(digit))
    return "".join(qk)


def fetch_bing_aerial_patch(
    lat: float,
    lon: float,
    zoom: int = 19,
    out_px: int = 256,
    radius_m: float = 65.0,
    cache_dir: str | Path = Path("data/tile_cache"),
) -> np.ndarray | None:
    """Fetch Bing Aerial (EPSG:3857) tiles via quadkey and crop/reproject to centered patch."""
    cx, cy = _TF_4326_TO_3857.transform(lon, lat)
    half = float(radius_m) / max(0.2, math.cos(math.radians(lat)))
    dst_xmin, dst_xmax = cx - half, cx + half
    dst_ymin, dst_ymax = cy - half, cy + half

    w_lon, s_lat = _TF_3857_TO_4326.transform(dst_xmin, dst_ymin)
    e_lon, n_lat = _TF_3857_TO_4326.transform(dst_xmax, dst_ymax)
    tx0, ty1 = wgs84_to_webmerc_tile(s_lat, w_lon, zoom)
    tx1, ty0 = wgs84_to_webmerc_tile(n_lat, e_lon, zoom)

    nx = max(1, tx1 - tx0 + 1)
    ny = max(1, ty1 - ty0 + 1)
    mosaic = np.zeros((ny * 256, nx * 256, 3), dtype=np.uint8)
    base_cache = Path(cache_dir) / "bing" / str(zoom)

    loaded = 0
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            qk = tile_to_quadkey(tx, ty, zoom)
            url = f"https://ecn.t0.tiles.virtualearth.net/tiles/a{qk}.jpeg?g=14000"
            tile = _fetch_tile_cached(url, base_cache / f"{tx}_{ty}.jpg")
            if tile is not None:
                yy = (ty - ty0) * 256
                xx = (tx - tx0) * 256
                mosaic[yy : yy + 256, xx : xx + 256] = tile[:256, :256]
                loaded += 1
    if loaded == 0:
        return None

    src_xmin, _, _, src_ymax = webmerc_tile_bounds_3857(tx0, ty0, zoom)
    _, src_ymin, src_xmax, _ = webmerc_tile_bounds_3857(tx1, ty1, zoom)
    src_tf = from_bounds(src_xmin, src_ymin, src_xmax, src_ymax, nx * 256, ny * 256)
    dst_tf = from_bounds(dst_xmin, dst_ymin, dst_xmax, dst_ymax, out_px, out_px)

    dst_arr = np.zeros((3, out_px, out_px), dtype=np.uint8)
    src_arr = np.transpose(mosaic, (2, 0, 1))
    reproject(
        source=src_arr,
        destination=dst_arr,
        src_transform=src_tf,
        src_crs="EPSG:3857",
        dst_transform=dst_tf,
        dst_crs="EPSG:3857",
        resampling=Resampling.bilinear,
    )
    return np.transpose(dst_arr, (1, 2, 0))


def fetch_multi_epoch_stack(
    lat: float,
    lon: float,
    zoom: int = 19,
    out_px: int = 256,
    radius_m: float = 65.0,
    cache_dir: str | Path = Path("data/tile_cache"),
) -> dict[str, np.ndarray | None]:
    """Fetch Esri 2025, Wayback 2021/2023/2024, Bing z=19, and Yandex z=18 concurrently."""
    from concurrent.futures import ThreadPoolExecutor

    tasks: dict[str, Any] = {
        "esri_2025": lambda: fetch_esri_patch(lat, lon, zoom=zoom, out_px=out_px, radius_m=radius_m, wayback_release=None, cache_dir=cache_dir),
        "wb_2021": lambda: fetch_esri_patch(lat, lon, zoom=zoom, out_px=out_px, radius_m=radius_m, wayback_release=WAYBACK_DEFAULT_RELEASES["2021"], cache_dir=cache_dir),
        "wb_2023": lambda: fetch_esri_patch(lat, lon, zoom=zoom, out_px=out_px, radius_m=radius_m, wayback_release=WAYBACK_DEFAULT_RELEASES["2023"], cache_dir=cache_dir),
        "wb_2024": lambda: fetch_esri_patch(lat, lon, zoom=zoom, out_px=out_px, radius_m=radius_m, wayback_release=WAYBACK_DEFAULT_RELEASES["2024"], cache_dir=cache_dir),
        "bing_19": lambda: fetch_bing_aerial_patch(lat, lon, zoom=zoom, out_px=out_px, radius_m=radius_m, cache_dir=cache_dir),
        "yandex_18": lambda: fetch_yandex_patch_reprojected(lat, lon, zoom=min(18, zoom), out_px=out_px, radius_m=radius_m, cache_dir=cache_dir),
    }
    out: dict[str, np.ndarray | None] = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {k: ex.submit(fn) for k, fn in tasks.items()}
        for k, fut in futs.items():
            try:
                out[k] = fut.result()
            except Exception:
                out[k] = None
    return out


def query_cdse_sentinel2(
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    max_cloud: float = 20.0,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Query Copernicus CDSE STAC catalog for Sentinel-2 L2A scenes."""
    from pystac_client import Client

    os.environ["SSL_CERT_FILE"] = certifi.where()
    last_exc: Exception | None = None
    for attempt in range(1, 4):
        try:
            cat = Client.open("https://catalogue.dataspace.copernicus.eu/stac")
            search = cat.search(
                collections=["sentinel-2-l2a"],
                bbox=[lon - 0.02, lat - 0.02, lon + 0.02, lat + 0.02],
                datetime=f"{start_date}/{end_date}",
                query={"eo:cloud_cover": {"lt": max_cloud}},
                max_items=limit,
            )
            out = []
            for item in search.items():
                out.append(
                    {
                        "id": item.id,
                        "datetime": item.datetime.isoformat() if item.datetime else None,
                        "cloud_cover": item.properties.get("eo:cloud_cover"),
                    }
                )
            return out
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(1.0 * attempt)
    return [{"error": str(last_exc)}]


def rotate_patch_uphill(bgr: np.ndarray, az_uphill_deg: float) -> np.ndarray:
    """Rotate north-up patch so az_uphill_deg points UP (-y) with left/right preserved."""
    h, w = bgr.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(az_uphill_deg), 1.0)
    return cv2.warpAffine(bgr, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


def _exg_vegetation_score(bgr: np.ndarray) -> float:
    f = bgr.astype(np.float32) / 255.0
    b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    exg = 2.0 * g - r - b
    return float(np.clip(np.mean(exg > 0.06), 0.0, 1.0))


def compute_vegetation_mask_exg(bgr: np.ndarray, thresh: float = 0.06) -> np.ndarray:
    """Return boolean mask of vegetated pixels using Excess Green index (2G - R - B > thresh)."""
    f = bgr.astype(np.float32) / 255.0
    b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    return (2.0 * g - r - b) > float(thresh)


def rasterize_road_and_parcel_masks(
    lat: float,
    lon: float,
    cam_az_deg: float,
    radius_m: float = 65.0,
    out_px: int = 256,
    roads_geoms: list[Any] | None = None,
    bldg_geoms: list[Any] | None = None,
    road_buffer_m: float = 5.0,
) -> dict[str, np.ndarray]:
    """Rasterize WGS84 road buffers and building parcels into the rotated cam_az-up patch frame.

    Returns boolean masks (`True` = road / `True` = building parcel) aligned pixel-for-pixel with
    `rotate_patch_uphill(patch, cam_az_deg)`.
    """
    from shapely import transform as shp_transform

    road_mask = np.zeros((out_px, out_px), dtype=np.uint8)
    parcel_mask = np.zeros((out_px, out_px), dtype=np.uint8)
    if not roads_geoms and not bldg_geoms:
        return {"road_mask": road_mask.astype(bool), "parcel_mask": parcel_mask.astype(bool)}

    m_per_deg_lat = 110950.0
    m_per_deg_lon = 111320.0 * math.cos(math.radians(float(lat)))
    scale = float(out_px) / (2.0 * float(radius_m))
    cx = out_px * 0.5
    cy = out_px * 0.5
    rad = math.radians(float(cam_az_deg))
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    def _to_local_m(coords: np.ndarray) -> np.ndarray:
        # coords is (N, 2) or (N, 3) array of (lon, lat[, z])
        out = coords.copy()
        out[:, 0] = (coords[:, 0] - float(lon)) * m_per_deg_lon
        out[:, 1] = (coords[:, 1] - float(lat)) * m_per_deg_lat
        return out

    def _draw_poly_or_mp(geom: Any, target: np.ndarray) -> None:
        if geom is None or geom.is_empty:
            return
        gtype = geom.geom_type
        if gtype == "Polygon":
            polys = [geom]
        elif gtype == "MultiPolygon":
            polys = list(geom.geoms)
        elif gtype == "GeometryCollection":
            polys = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
            flat: list[Any] = []
            for p in polys:
                flat.extend(list(p.geoms) if p.geom_type == "MultiPolygon" else [p])
            polys = flat
        else:
            return
        for poly in polys:
            if poly.is_empty:
                continue
            coords = np.asarray(poly.exterior.coords, dtype=np.float64)
            dx = coords[:, 0]
            dy = coords[:, 1]
            # Rotate so cam_az points UP (-y): right = dx*cos - dy*sin; up = dx*sin + dy*cos
            rx = dx * cos_a - dy * sin_a
            ry_up = dx * sin_a + dy * cos_a
            px = np.round(cx + rx * scale).astype(np.int32)
            py = np.round(cy - ry_up * scale).astype(np.int32)
            pts = np.column_stack([px, py]).reshape((-1, 1, 2))
            cv2.fillPoly(target, [pts], 1)

    if roads_geoms:
        buf = max(0.5, float(road_buffer_m))
        for g in roads_geoms:
            if g is None or g.is_empty:
                continue
            g_m = shp_transform(g, _to_local_m)
            if g_m.geom_type in ("LineString", "MultiLineString"):
                g_m = g_m.buffer(buf)
            _draw_poly_or_mp(g_m, road_mask)

    if bldg_geoms:
        for g in bldg_geoms:
            if g is None or g.is_empty:
                continue
            g_m = shp_transform(g, _to_local_m)
            _draw_poly_or_mp(g_m, parcel_mask)

    return {"road_mask": road_mask.astype(bool), "parcel_mask": parcel_mask.astype(bool)}


def estimate_sector_shadow_tallness(
    patch_bgr: np.ndarray,
    cam_az_deg: float,
    radius_m: float = 65.0,
    rel_bearing_range_deg: tuple[float, float] = (-40.0, -5.0),
    dist_range_m: tuple[float, float] = (15.0, 60.0),
    shadow_v_thresh: int = 70,
) -> dict[str, float]:
    """Dataset-free proxy for nearby tall buildings using cast-shadow fraction & edge density.

    Complements ML-derived LoD1 heights (which often compress residential heights toward
    the city mean) by checking whether a directional foreground sector casts more dark
    building shadows than the surrounding patch background.
    """
    if patch_bgr is None or patch_bgr.size == 0:
        return {"sector_shadow_frac": 0.0, "bg_shadow_frac": 0.0, "shadow_tallness_score": 0.0}

    rot = rotate_patch_uphill(patch_bgr, float(cam_az_deg))
    h, w = rot.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    m_per_px = (2.0 * float(radius_m)) / max(1.0, float(min(h, w)))

    yy, xx = np.mgrid[0:h, 0:w]
    dx_m = (xx - cx) * m_per_px
    dy_up_m = (cy - yy) * m_per_px
    dist_m = np.hypot(dx_m, dy_up_m)
    rel_deg = np.rad2deg(np.arctan2(dx_m, dy_up_m))  # -180..+180, 0 = straight ahead

    b_lo, b_hi = float(rel_bearing_range_deg[0]), float(rel_bearing_range_deg[1])
    d_lo, d_hi = float(dist_range_m[0]), float(dist_range_m[1])
    sector = (dist_m >= d_lo) & (dist_m <= d_hi) & (rel_deg >= b_lo) & (rel_deg <= b_hi)
    bg = (dist_m >= 10.0) & (~sector)

    hsv = cv2.cvtColor(rot, cv2.COLOR_BGR2HSV)
    shadow = hsv[:, :, 2] <= int(shadow_v_thresh)

    sec_frac = float(np.mean(shadow[sector])) if np.any(sector) else 0.0
    bg_frac = float(np.mean(shadow[bg])) if np.any(bg) else 0.0
    score = max(0.0, min(1.0, (sec_frac - bg_frac * 0.85) * 4.0))
    return {
        "sector_shadow_frac": round(sec_frac, 4),
        "bg_shadow_frac": round(bg_frac, 4),
        "shadow_tallness_score": round(score, 4),
    }


def _shadow_free_structural_diff(before_bgr: np.ndarray, after_bgr: np.ndarray) -> tuple[float, np.ndarray, float]:
    """Shadow-masked (HSV V>=65) LAB + gradient + bright-material structural difference."""
    b_hsv = cv2.cvtColor(before_bgr, cv2.COLOR_BGR2HSV)
    a_hsv = cv2.cvtColor(after_bgr, cv2.COLOR_BGR2HSV)
    # Mask out dark cast shadows (V < 65) in either epoch so moving building shadows don't score
    valid_mask = (b_hsv[:, :, 2] >= 65) & (a_hsv[:, :, 2] >= 65)
    shadow_masked_frac = float(1.0 - np.mean(valid_mask))

    b_lab = cv2.cvtColor(before_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    a_lab = cv2.cvtColor(after_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Emphasize chromaticity (a, b) + zero-mean lightness structure
    b_lab[:, :, 0] -= np.mean(b_lab[:, :, 0])
    a_lab[:, :, 0] -= np.mean(a_lab[:, :, 0])
    chroma_diff = np.abs(a_lab[:, :, 1] - b_lab[:, :, 1]) + np.abs(a_lab[:, :, 2] - b_lab[:, :, 2])
    l_diff = np.abs(a_lab[:, :, 0] - b_lab[:, :, 0]) * 0.45

    gb = cv2.Sobel(cv2.cvtColor(before_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 1, 1, ksize=3)
    ga = cv2.Sobel(cv2.cvtColor(after_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 1, 1, ksize=3)
    gdiff = np.abs(np.abs(ga) - np.abs(gb)) * 0.20

    combined = (chroma_diff * 0.65 + l_diff + gdiff) * valid_mask.astype(np.float32)
    if np.any(valid_mask):
        score = float(np.percentile(combined[valid_mask], 85))
    else:
        score = 0.0
    norm_u8 = np.clip(combined * 3.0, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(norm_u8, cv2.COLORMAP_INFERNO)
    return score, heat, shadow_masked_frac


def _ndbi_bsi_construction_proxy(before_bgr: np.ndarray, after_bgr: np.ndarray) -> float:
    """Estimate bright bare-soil/concrete/blue-hoarding construction increase (NDBI/BSI proxy)."""
    bf = before_bgr.astype(np.float32) / 255.0
    af = after_bgr.astype(np.float32) / 255.0
    # Bare soil / concrete / blue hoarding: high (R+B - 2G) or bright low-vegetation disturbance
    b_bsi = np.clip((bf[:, :, 2] + bf[:, :, 0] - 2.0 * bf[:, :, 1]), 0.0, 1.0)
    a_bsi = np.clip((af[:, :, 2] + af[:, :, 0] - 2.0 * af[:, :, 1]), 0.0, 1.0)
    return float(np.clip(np.mean(np.maximum(0.0, a_bsi - b_bsi)) * 4.0, 0.0, 1.0))


def score_directional_change(
    before_bgr: np.ndarray,
    after_bgr: np.ndarray,
    az_uphill_deg: float,
    yandex_bgr: np.ndarray | None = None,
) -> dict[str, Any]:
    """Rotate patches along travel azimuth and score shadow-free left-vs-right construction change."""
    rot_b = rotate_patch_uphill(before_bgr, az_uphill_deg)
    rot_a = rotate_patch_uphill(after_bgr, az_uphill_deg)

    h, w = rot_a.shape[:2]
    y1, y2 = int(0.15 * h), int(0.85 * h)
    lx1, lx2 = int(0.18 * w), int(0.46 * w)
    rx1, rx2 = int(0.54 * w), int(0.82 * w)

    left_canopy = _exg_vegetation_score(rot_a[y1:y2, lx1:lx2])
    right_canopy = _exg_vegetation_score(rot_a[y1:y2, rx1:rx2])

    left_change, _, left_sm = _shadow_free_structural_diff(rot_b[y1:y2, lx1:lx2], rot_a[y1:y2, lx1:lx2])
    right_change, _, right_sm = _shadow_free_structural_diff(rot_b[y1:y2, rx1:rx2], rot_a[y1:y2, rx1:rx2])
    _, full_heat, full_sm = _shadow_free_structural_diff(rot_b, rot_a)
    s2_proxy = _ndbi_bsi_construction_proxy(rot_b[y1:y2, rx1:rx2], rot_a[y1:y2, rx1:rx2])

    yandex_right_change = 0.0
    if yandex_bgr is not None:
        rot_y = rotate_patch_uphill(yandex_bgr, az_uphill_deg)
        yandex_right_change, _, _ = _shadow_free_structural_diff(rot_b[y1:y2, rx1:rx2], rot_y[y1:y2, rx1:rx2])

    asym_change = right_change - left_change
    return {
        "left_canopy_exg": round(left_canopy, 4),
        "right_canopy_exg": round(right_canopy, 4),
        "left_change_score": round(left_change, 2),
        "right_change_score": round(right_change, 2),
        "yandex_right_change": round(yandex_right_change, 2),
        "directional_change_asym": round(asym_change, 2),
        "shadow_masked_frac": round(0.5 * (left_sm + right_sm) if (left_sm + right_sm) > 0 else full_sm, 3),
        "s2_ndbi_bsi_change": round(s2_proxy, 4),
        "rot_before": rot_b,
        "rot_after": rot_a,
        "diff_heat": full_heat,
    }


def fetch_candidate_patches_parallel(
    coords: list[tuple[int, float, float]],
    zoom: int = 18,
    out_px: int = 192,
    radius_m: float = 60.0,
    wayback_release: str | None = None,
    cache_dir: str | Path = Path("data/tile_cache"),
    max_workers: int = 4,
) -> dict[int, tuple[np.ndarray | None, np.ndarray | None]]:
    """Fetch (before, after) Esri patches concurrently via I/O ThreadPoolExecutor."""
    from concurrent.futures import ThreadPoolExecutor

    def _one(item: tuple[int, float, float]) -> tuple[int, np.ndarray | None, np.ndarray | None]:
        idx, lat, lon = item
        after = fetch_esri_patch(lat, lon, zoom=zoom, out_px=out_px, radius_m=radius_m, wayback_release=None, cache_dir=cache_dir)
        before = (
            fetch_esri_patch(lat, lon, zoom=zoom, out_px=out_px, radius_m=radius_m, wayback_release=wayback_release, cache_dir=cache_dir)
            if wayback_release
            else fetch_yandex_patch_reprojected(lat, lon, zoom=zoom, out_px=out_px, radius_m=radius_m, cache_dir=cache_dir)
        )
        return idx, before, after

    out: dict[int, tuple[np.ndarray | None, np.ndarray | None]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for idx, b, a in ex.map(_one, coords):
            out[idx] = (b, a)
    return out
