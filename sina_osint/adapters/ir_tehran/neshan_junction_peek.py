"""Neshan 360 Junction-Peek engine via Chrome CDP (SwiftShader WebGL + Snap-Coordinate Fix)."""

from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import time
from typing import Any

import cv2
import geopandas as gpd
import numpy as np
import requests
from shapely.geometry import Point

from sina_osint.adapters.base import StreetPeekResult
from sina_osint.core.evidential_board import haversine_m
from sina_osint.core.qa_gate import inspect_street_image_quality

_ARTERIAL_CLASSES = {
    "primary",
    "secondary",
    "tertiary",
    "trunk",
    "primary_link",
    "secondary_link",
    "tertiary_link",
}


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def find_nearest_arterial_junction(
    lat: float,
    lon: float,
    az_uphill_deg: float,
    roads_gdf: gpd.GeoDataFrame | None = None,
    max_dist_m: float = 120.0,
) -> dict[str, Any]:
    """Find nearest intersecting arterial road node (<=120 m) and bearing looking DOWN the alley."""
    if roads_gdf is None or roads_gdf.empty:
        rev_rad = math.radians((az_uphill_deg + 180.0) % 360.0)
        j_lat = lat + (40.0 * math.cos(rev_rad)) / 110574.0
        j_lon = lon + (40.0 * math.sin(rev_rad)) / (111320.0 * max(0.2, math.cos(math.radians(lat))))
        return {
            "j_lat": round(j_lat, 6),
            "j_lon": round(j_lon, 6),
            "dist_m": 40.0,
            "look_bearing_deg": round(az_uphill_deg % 360.0, 1),
            "arterial_name": "estimated_mouth",
        }

    r = roads_gdf
    if "highway" in r.columns:
        art = r[r["highway"].isin(_ARTERIAL_CLASSES)]
        if art.empty:
            art = r
    else:
        art = r

    dlat = max_dist_m / 110574.0 * 1.5
    dlon = max_dist_m / (111320.0 * max(0.2, math.cos(math.radians(lat)))) * 1.5
    cand = art.cx[lon - dlon : lon + dlon, lat - dlat : lat + dlat]
    if cand.empty:
        cand = art

    pt = Point(lon, lat)
    best: dict[str, Any] | None = None
    for _, row in cand.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty or geom.geom_type not in ("LineString", "MultiLineString"):
            continue
        nearest_pt = geom.interpolate(geom.project(pt))
        d = haversine_m(lat, lon, nearest_pt.y, nearest_pt.x)
        if d <= max_dist_m and (best is None or d < best["dist_m"]):
            look_b = _bearing_deg(nearest_pt.y, nearest_pt.x, lat, lon)
            best = {
                "j_lat": round(float(nearest_pt.y), 6),
                "j_lon": round(float(nearest_pt.x), 6),
                "dist_m": round(float(d), 1),
                "look_bearing_deg": round(float(look_b), 1),
                "arterial_name": str(row.get("name", "") or row.get("highway", "arterial")),
            }

    if best is not None:
        return best

    rev_rad = math.radians((az_uphill_deg + 180.0) % 360.0)
    j_lat = lat + (45.0 * math.cos(rev_rad)) / 110574.0
    j_lon = lon + (45.0 * math.sin(rev_rad)) / (111320.0 * max(0.2, math.cos(math.radians(lat))))
    return {
        "j_lat": round(j_lat, 6),
        "j_lon": round(j_lon, 6),
        "dist_m": 45.0,
        "look_bearing_deg": round(az_uphill_deg % 360.0, 1),
        "arterial_name": "estimated_mouth",
    }


def find_both_alley_mouths(
    lat: float,
    lon: float,
    az_uphill_deg: float,
    length_m: float = 120.0,
    roads_gdf: gpd.GeoDataFrame | None = None,
    max_dist_m: float = 120.0,
) -> list[dict[str, Any]]:
    """Return primary nearest arterial junction plus opposite alley mouth for fallback."""
    j1 = find_nearest_arterial_junction(lat, lon, az_uphill_deg, roads_gdf=roads_gdf, max_dist_m=max_dist_m)
    half = max(35.0, min(90.0, length_m * 0.45))
    up_rad = math.radians(az_uphill_deg)
    u_lat = lat + (half * math.cos(up_rad)) / 110574.0
    u_lon = lon + (half * math.sin(up_rad)) / (111320.0 * max(0.2, math.cos(math.radians(lat))))
    j2 = find_nearest_arterial_junction(u_lat, u_lon, (az_uphill_deg + 180.0) % 360.0, roads_gdf=roads_gdf, max_dist_m=max_dist_m)
    j2["look_bearing_deg"] = round(_bearing_deg(j2["j_lat"], j2["j_lon"], lat, lon), 1)
    j2["dist_m"] = round(haversine_m(j2["j_lat"], j2["j_lon"], lat, lon), 1)
    if haversine_m(j1["j_lat"], j1["j_lon"], j2["j_lat"], j2["j_lon"]) < 25.0:
        return [j1]
    return [j1, j2]


def _find_chrome() -> Path | None:
    for p in (
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe")),
    ):
        if p.is_file():
            return p
    found = shutil.which("chrome") or shutil.which("google-chrome")
    return Path(found) if found else None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _parse_neshan_hash_coords(url: str) -> tuple[float | None, float | None]:
    m = re.search(r"#c(-?\d+\.\d+)-(-?\d+\.\d+)-", url or "")
    if not m:
        return None, None
    return float(m.group(1)), float(m.group(2))


class NeshanJunctionPeeker:
    """Drives persistent Chrome CDP (SwiftShader WebGL) with snap-offset correction & anti-spinner QA."""

    def __init__(self, out_dir: str | Path = Path("cases/neshan_peek"), headless: bool = True) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.headless = headless
        self._proc: subprocess.Popen[bytes] | None = None
        self._ws: Any = None
        self._tmpdir: str | None = None
        self._mid: int = 1
        self._pano_hits: int = 0

    def _start_browser(self) -> bool:
        if self._ws is not None:
            return True
        chrome = _find_chrome()
        if chrome is None:
            return False
        import websocket

        port = _free_port()
        self._tmpdir = tempfile.mkdtemp(prefix="sina_neshan_")
        flags = [
            str(chrome),
            f"--remote-debugging-port={port}",
            f"--user-data-dir={self._tmpdir}",
            "--window-size=1280,820",
            "--no-first-run",
            "--no-default-browser-check",
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
            "--ignore-gpu-blocklist",
            "--lang=fa-IR",
            "--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        ]
        if self.headless:
            flags.append("--headless=new")
        else:
            flags.append("--window-position=-2200,0")
        flags.append("about:blank")

        self._proc = subprocess.Popen(flags, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ws_url = None
        deadline = time.monotonic() + 14.0
        while time.monotonic() < deadline:
            try:
                pages = requests.get(f"http://127.0.0.1:{port}/json/list", timeout=1.5).json()
                for pg in pages:
                    if pg.get("type") == "page" and pg.get("webSocketDebuggerUrl"):
                        ws_url = pg["webSocketDebuggerUrl"]
                        break
                if ws_url:
                    break
            except Exception:
                pass
            time.sleep(0.35)
        if not ws_url:
            self.close()
            return False
        self._ws = websocket.create_connection(ws_url, timeout=20.0)
        self._cdp_call("Page.enable")
        self._cdp_call("Runtime.enable")
        self._cdp_call("Network.enable")
        return True

    def close(self) -> None:
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
            self._ws = None
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None
        if self._tmpdir:
            shutil.rmtree(self._tmpdir, ignore_errors=True)
            self._tmpdir = None

    def __enter__(self) -> "NeshanJunctionPeeker":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _cdp_call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        assert self._ws is not None
        mid = self._mid
        self._mid += 1
        self._ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            msg = json.loads(self._ws.recv())
            if msg.get("method") == "Network.responseReceived":
                u = msg.get("params", {}).get("response", {}).get("url", "")
                st = msg.get("params", {}).get("response", {}).get("status", 0)
                if ("panorama-images" in u or "street-view" in u) and st == 200:
                    self._pano_hits += 1
            if msg.get("id") == mid:
                return msg
        raise TimeoutError(f"CDP timeout on {method}")

    def peek_junction(
        self,
        candidate_id: str,
        j_lat: float,
        j_lon: float,
        look_bearing_deg: float,
        target_lat: float | None = None,
        target_lon: float | None = None,
        junction_dist_m: float = 0.0,
        max_retries: int = 2,
    ) -> StreetPeekResult:
        """Open Neshan at junction, activate 360, read actual snapped coords, orient, and audit."""
        t_lat = target_lat if target_lat is not None else j_lat
        t_lon = target_lon if target_lon is not None else j_lon

        if not self._start_browser():
            return StreetPeekResult(
                lat=j_lat, lon=j_lon, bearing_deg=look_bearing_deg,
                source="neshan_360", ok=False, junction_dist_m=junction_dist_m,
                note="Chrome CDP unavailable",
            )

        try:
            self._pano_hits = 0
            url = f"https://neshan.org/maps/#c{j_lat:.6f}-{j_lon:.6f}-18z-0p"
            self._cdp_call("Page.navigate", {"url": url})
            time.sleep(4.5)

            # Check for ArvanCloud 403 / block
            blk = self._cdp_call(
                "Runtime.evaluate",
                {"expression": "(document.body.innerText || '').slice(0, 120)", "returnByValue": True},
            ).get("result", {}).get("result", {}).get("value", "")
            if "403" in str(blk) or "Forbidden" in str(blk):
                return StreetPeekResult(
                    lat=j_lat, lon=j_lon, bearing_deg=look_bearing_deg,
                    source="neshan_blocked_403", ok=False, junction_dist_m=junction_dist_m,
                    note="Neshan returned HTTP 403 Forbidden (Sotoon CDN) in headless/CDP",
                )

            has_360 = False
            loading_still = False
            href_now = url
            for attempt in range(1, max_retries + 1):
                for ev_type, btn, btns in [("mousePressed", "right", 2), ("mouseReleased", "right", 0)]:
                    self._cdp_call(
                        "Input.dispatchMouseEvent",
                        {"type": ev_type, "x": 640, "y": 410, "button": btn, "buttons": btns, "clickCount": 1},
                    )
                time.sleep(0.9)
                js_click = """
                (() => {
                    const hits = Array.from(document.querySelectorAll('button, li, span, div, a'))
                        .filter(e => e.children.length <= 2 && ((e.innerText || '').includes('۳۶۰') || (e.innerText || '').includes('360')));
                    if (hits.length) { hits[hits.length - 1].click(); return 'clicked'; }
                    return 'not_found';
                })()
                """
                self._cdp_call("Runtime.evaluate", {"expression": js_click})

                # Wait up to 20s for loading overlay to clear & psv-canvas/tiles to render
                for _ in range(10):
                    time.sleep(2.0)
                    st = self._cdp_call(
                        "Runtime.evaluate",
                        {
                            "expression": """JSON.stringify({
                                href: location.href,
                                loading: (document.body.innerText || '').includes('در حال بارگذاری'),
                                psv: Boolean(document.querySelector('canvas.psv-canvas, .psv-canvas, .psv-container, [class*=psv]'))
                            })""",
                            "returnByValue": True,
                        },
                    ).get("result", {}).get("result", {}).get("value", "{}")
                    info = json.loads(st)
                    href_now = info.get("href", url)
                    loading_still = bool(info.get("loading", False))
                    if info.get("psv") and not loading_still and self._pano_hits > 0:
                        has_360 = True
                        break
                if has_360:
                    break
                time.sleep(1.5 * attempt)

            # Snap-coordinate correction: read actual snapped (pano_lat, pano_lon)
            s_lat, s_lon = _parse_neshan_hash_coords(href_now)
            if s_lat is not None and s_lon is not None:
                s_dist = round(haversine_m(s_lat, s_lon, t_lat, t_lon), 1)
                reb = round(_bearing_deg(s_lat, s_lon, t_lat, t_lon), 1)
            else:
                s_lat, s_lon = j_lat, j_lon
                s_dist = round(junction_dist_m, 1)
                reb = round(look_bearing_deg, 1)

            if has_360:
                drag_px = int(((reb % 360.0) / 360.0) * 600.0)
                if drag_px > 20:
                    self._cdp_call("Input.dispatchMouseEvent", {"type": "mousePressed", "x": 640, "y": 410, "button": "left", "buttons": 1})
                    for s in range(1, 7):
                        nx = 640 - int((drag_px * s) / 6)
                        self._cdp_call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": nx, "y": 410, "button": "left", "buttons": 1})
                        time.sleep(0.08)
                    self._cdp_call("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": 640 - drag_px, "y": 410, "button": "left", "buttons": 0})
                    time.sleep(1.5)

            shot = self._cdp_call("Page.captureScreenshot", {"format": "png"})
            b64 = shot.get("result", {}).get("data", "")
            full_path = self.out_dir / f"{candidate_id}_peek.png"
            crop_path = self.out_dir / f"{candidate_id}_peek_crop.png"
            lap_var, edge_dens, spinner = 0.0, 0.0, loading_still
            if b64:
                raw_bytes = base64.b64decode(b64)
                full_path.write_bytes(raw_bytes)
                img = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    ih, iw = img.shape[:2]
                    crop = img[int(0.15 * ih) : int(0.85 * ih), int(0.20 * iw) : int(0.80 * iw)]
                    cv2.imwrite(str(crop_path), crop)
                    q = inspect_street_image_quality(crop_path)
                    lap_var = q["laplacian_var"]
                    edge_dens = q["edge_density"]
                    if q["is_uniform_spinner"]:
                        spinner = True
                        has_360 = False

            return StreetPeekResult(
                lat=j_lat,
                lon=j_lon,
                bearing_deg=look_bearing_deg,
                source="neshan_360" if has_360 else "neshan_map_fallback",
                ok=has_360 and not spinner and s_dist <= 120.0,
                image_path=str(full_path.as_posix()) if full_path.is_file() else "",
                crop_path=str(crop_path.as_posix()) if crop_path.is_file() else "",
                junction_dist_m=junction_dist_m,
                achieved_bearing_deg=reb if has_360 else None,
                snapped_lat=s_lat,
                snapped_lon=s_lon,
                snapped_dist_m=s_dist,
                recomputed_bearing_deg=reb,
                laplacian_var=lap_var,
                edge_density=edge_dens,
                loading_detected=spinner,
                note="Neshan 360 snapped & rendered" if (has_360 and not spinner) else ("Loading spinner / low texture" if spinner else "No 360 pano rendered; use Divar facade fallback"),
            )
        except Exception as exc:
            return StreetPeekResult(
                lat=j_lat, lon=j_lon, bearing_deg=look_bearing_deg,
                source="neshan_360", ok=False, junction_dist_m=junction_dist_m,
                note=f"CDP error: {exc}",
            )
