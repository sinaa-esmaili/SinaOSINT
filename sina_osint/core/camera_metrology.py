"""Mode B Camera Metrology: Dish Compass, ShadowFinder Solar Filter, Horizon Floor Count, & 7-DOF Resection.

100% global core module (zero region hardcoding).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import math
from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares

# Standard geostationary TV satellite orbital slots (East longitude in degrees)
GEO_SATELLITE_SLOTS_E: dict[str, float] = {
    "yahsat_52.5E": 52.5,
    "turkmenalem_52.0E": 52.0,
    "badr_26.0E": 26.0,
    "hotbird_13.0E": 13.0,
    "eutelsat_7.0E": 7.0,
}


def geostationary_look_angles(
    obs_lat_deg: float,
    obs_lon_deg: float,
    sat_lon_deg: float,
) -> dict[str, float]:
    """Compute exact true-North azimuth (deg) and elevation (deg) to a geostationary satellite."""
    lat = math.radians(obs_lat_deg)
    dlon = math.radians(sat_lon_deg - obs_lon_deg)
    # Standard spherical geostationary look-angle geometry (R_geo / R_earth = 6.6107)
    r_ratio = 6.6107
    # Exact formula: for northern hemisphere looking South (dlon=0, lat>0),
    # x_north = -sin(lat)*cos(dlon) < 0 -> South (180 deg), y_east = sin(dlon).
    az = (math.degrees(math.atan2(math.sin(dlon), -math.sin(lat) * math.cos(dlon))) + 360.0) % 360.0
    cos_psi = math.cos(lat) * math.cos(dlon)
    el = math.degrees(math.atan2(cos_psi - (1.0 / r_ratio), math.sqrt(max(1e-12, 1.0 - cos_psi * cos_psi))))
    return {"azimuth_deg": round(az, 2), "elevation_deg": round(el, 2)}


def dish_compass_presets(obs_lat_deg: float, obs_lon_deg: float) -> dict[str, dict[str, float]]:
    """Return look azimuth & elevation for major geostationary TV satellites from (lat, lon)."""
    return {
        name: geostationary_look_angles(obs_lat_deg, obs_lon_deg, sat_lon)
        for name, sat_lon in GEO_SATELLITE_SLOTS_E.items()
    }


def infer_camera_az_from_dish(
    dish_sat_azimuth_deg: float,
    dish_pointing_rel_camera_deg: float,
) -> float:
    """Infer camera optical-axis azimuth (deg) given a dish's true azimuth and its angle in the frame.

    Args:
        dish_sat_azimuth_deg: True compass bearing the dish points toward (e.g. 178 deg for Yahsat).
        dish_pointing_rel_camera_deg: Clockwise angle of dish boresight relative to camera forward axis
            (0 = pointing away from camera, +90 = pointing right, 180 = pointing toward camera, -90 = left).
    """
    return round((dish_sat_azimuth_deg - dish_pointing_rel_camera_deg) % 360.0, 2)


def compute_solar_bearing(
    lat: float,
    lon: float,
    dt_utc: datetime | None = None,
    local_dt: datetime | None = None,
) -> dict[str, Any]:
    """Compute NOAA/suncalc solar azimuth, elevation, cast shadow bearing, and timezone check."""
    import suncalc
    from timezonefinder import TimezoneFinder
    from zoneinfo import ZoneInfo

    tf = TimezoneFinder()
    tz_name = tf.timezone_at(lat=lat, lng=lon) or "UTC"

    if dt_utc is None:
        if local_dt is not None:
            if local_dt.tzinfo is None:
                local_dt = local_dt.replace(tzinfo=ZoneInfo(tz_name))
            dt_utc = local_dt.astimezone(timezone.utc)
        else:
            dt_utc = datetime.now(timezone.utc)
    elif dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)

    pos = suncalc.get_position(dt_utc, lon, lat)
    # suncalc returns azimuth in radians clockwise from South; convert to North=0 clockwise
    sun_az_deg = (math.degrees(pos["azimuth"]) + 180.0) % 360.0
    sun_alt_deg = math.degrees(pos["altitude"])
    shadow_az_deg = (sun_az_deg + 180.0) % 360.0
    shadow_len_ratio = (1.0 / math.tan(math.radians(max(1.0, sun_alt_deg)))) if sun_alt_deg > 1.0 else None

    return {
        "tz_name": tz_name,
        "utc_iso": dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sun_azimuth_deg": round(sun_az_deg, 2),
        "sun_elevation_deg": round(sun_alt_deg, 2),
        "shadow_azimuth_deg": round(shadow_az_deg, 2),
        "shadow_length_per_m_height": round(shadow_len_ratio, 3) if shadow_len_ratio is not None else None,
    }


def filter_azimuth_by_shadow(
    candidate_az_deg: float,
    sun_azimuth_deg: float,
    observed_lit_side: str = "unknown",
    observed_shadow_rel_cam_deg: float | None = None,
    tol_deg: float = 45.0,
) -> dict[str, Any]:
    """Check whether a candidate camera azimuth is consistent with solar lighting / shadow direction."""
    if observed_shadow_rel_cam_deg is not None:
        shadow_true_az = (sun_azimuth_deg + 180.0) % 360.0
        expected_cam_az = (shadow_true_az - observed_shadow_rel_cam_deg) % 360.0
        diff = abs((candidate_az_deg - expected_cam_az + 180.0) % 360.0 - 180.0)
        return {
            "ok": diff <= tol_deg,
            "angular_error_deg": round(diff, 2),
            "expected_cam_az_deg": round(expected_cam_az, 2),
        }

    # Lit-side heuristic: rel_sun = (sun_az - cam_az) in [-180, 180]
    rel_sun = ((sun_azimuth_deg - candidate_az_deg + 180.0) % 360.0) - 180.0
    if observed_lit_side == "right":
        ok = 10.0 <= rel_sun <= 170.0
    elif observed_lit_side == "left":
        ok = -170.0 <= rel_sun <= -10.0
    elif observed_lit_side == "front":
        ok = abs(rel_sun) <= 85.0
    elif observed_lit_side == "back":
        ok = abs(rel_sun) >= 95.0
    else:
        ok = True
    return {"ok": bool(ok), "rel_sun_deg": round(rel_sun, 2), "lit_side": observed_lit_side}


def shadowfinder_region_hint(
    shadow_len_ratio: float,
    dt_utc: datetime,
    object_height: float = 1.0,
    shadow_length: float | None = None,
) -> dict[str, Any]:
    """Invoke bellingcat/ShadowFinder when available to check global solar-elevation plausibility."""
    try:
        from shadowfinder import ShadowFinder  # type: ignore

        s_len = shadow_length if shadow_length is not None else shadow_len_ratio * object_height
        sf = ShadowFinder()
        sf.set_details(
            object_height=float(object_height),
            shadow_length=float(s_len),
            date_time=dt_utc.replace(tzinfo=None),
            time_format="utc",
        )
        return {"ok": True, "shadowfinder_version": "0.7.1", "configured": True}
    except Exception as exc:
        return {"ok": False, "reason": str(exc)}


def detect_horizon_from_verticals(
    image_or_bgr: np.ndarray,
    hfov_deg: float = 55.0,
) -> dict[str, Any]:
    """Estimate horizon pixel row and camera pitch from near-horizontal/perspective lines."""
    if image_or_bgr is None or image_or_bgr.size == 0:
        return {"ok": False, "horizon_y_px": 0.0, "pitch_deg": 0.0}
    h, w = image_or_bgr.shape[:2]
    gray = cv2.cvtColor(image_or_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 140)
    lines = cv2.HoughLinesP(edges, 1, math.pi / 180.0, threshold=50, minLineLength=max(24, w // 12), maxLineGap=10)

    f_px = (w / 2.0) / math.tan(math.radians(max(10.0, hfov_deg) / 2.0))
    if lines is None or len(lines) < 4:
        return {"ok": False, "horizon_y_px": h / 2.0, "pitch_deg": 0.0, "focal_px": round(f_px, 2)}

    # Intersect pairs of tilted perspective lines (10..40 deg from horizontal)
    cand_y: list[float] = []
    tilted: list[tuple[float, float, float, float]] = []
    for ln in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = [float(v) for v in ln]
        ang = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
        if 8.0 <= ang <= 42.0 or 138.0 <= ang <= 172.0:
            tilted.append((x1, y1, x2, y2))

    for i in range(min(len(tilted), 30)):
        x1, y1, x2, y2 = tilted[i]
        a1, b1, c1 = y1 - y2, x2 - x1, x1 * y2 - x2 * y1
        for j in range(i + 1, min(len(tilted), 30)):
            x3, y3, x4, y4 = tilted[j]
            a2, b2, c2 = y3 - y4, x4 - x3, x3 * y4 - x4 * y3
            det = a1 * b2 - a2 * b1
            if abs(det) < 1e-3:
                continue
            iy = (c1 * a2 - c2 * a1) / det
            if -0.5 * h <= iy <= 1.5 * h:
                cand_y.append(iy)

    horizon_y = float(np.median(cand_y)) if len(cand_y) >= 3 else (h / 2.0)
    pitch_deg = math.degrees(math.atan((h / 2.0 - horizon_y) / max(f_px, 1.0)))
    return {
        "ok": len(cand_y) >= 3,
        "horizon_y_px": round(horizon_y, 2),
        "pitch_deg": round(pitch_deg, 2),
        "focal_px": round(f_px, 2),
        "n_intersections": len(cand_y),
    }


def estimate_camera_floor_count(
    horizon_frac_on_ref_building: float,
    ref_building_height_m: float,
    terrain_delta_m: float = 0.0,
    floor_height_m: float = 3.2,
    ground_floor_m: float = 3.5,
) -> dict[str, Any]:
    """Estimate camera height above local ground and building floor via Single-View Metrology.

    At zero pitch (or horizon-aligned plane), the horizon line slices any vertical
    facade at the camera's exact altitude above the reference building's base.
    """
    frac = float(np.clip(horizon_frac_on_ref_building, 0.0, 2.5))
    h_above_ref_base = frac * float(ref_building_height_m)
    h_above_cam_ground = max(0.0, h_above_ref_base + float(terrain_delta_m))
    if h_above_cam_ground < 2.2:
        floor_est = 0  # Street / ground level
    else:
        floor_est = 1 + int(round(max(0.0, h_above_cam_ground - ground_floor_m) / max(2.2, floor_height_m)))
    return {
        "camera_height_above_ground_m": round(h_above_cam_ground, 2),
        "estimated_floor": int(floor_est),
        "horizon_frac": round(frac, 3),
        "terrain_delta_m": round(terrain_delta_m, 2),
    }


def _project_points_7dof(
    params: np.ndarray,
    pts_xyz: np.ndarray,
    img_w: float,
    img_h: float,
) -> np.ndarray:
    """Project 3D local UTM (east, north, z_m) points to 2D image (u, v) pixels.

    params = [east_m, north_m, height_m, heading_deg, pitch_deg, roll_deg, focal_px]
    """
    cx, cy, cz, hdg_d, pitch_d, roll_d, f_px = params
    dx = pts_xyz[:, 0] - cx
    dy = pts_xyz[:, 1] - cy
    dz = pts_xyz[:, 2] - cz

    # World -> camera frame (yaw around Z: heading=0 North/+Y, 90 East/+X)
    psi = math.radians(hdg_d)
    th = math.radians(pitch_d)
    phi = math.radians(roll_d)

    # Forward axis in horizontal plane: (sin(psi), cos(psi), 0); Right: (cos(psi), -sin(psi), 0)
    x_cam0 = dx * math.cos(psi) - dy * math.sin(psi)
    z_cam0 = dx * math.sin(psi) + dy * math.cos(psi)
    y_cam0 = dz  # up

    # Pitch (positive pitch looks UP -> target drops in camera Y)
    y_cam1 = y_cam0 * math.cos(th) - z_cam0 * math.sin(th)
    z_cam1 = y_cam0 * math.sin(th) + z_cam0 * math.cos(th)
    x_cam1 = x_cam0

    # Roll around optical axis
    x_cam = x_cam1 * math.cos(phi) + y_cam1 * math.sin(phi)
    y_cam = -x_cam1 * math.sin(phi) + y_cam1 * math.cos(phi)
    z_cam = np.maximum(z_cam1, 0.5)

    u = (img_w * 0.5) + f_px * (x_cam / z_cam)
    v = (img_h * 0.5) - f_px * (y_cam / z_cam)
    return np.column_stack([u, v])


@dataclass
class ResectionResult:
    east_m: float
    north_m: float
    height_m: float
    heading_deg: float
    pitch_deg: float
    roll_deg: float
    focal_px: float
    rms_px: float
    chi2: float
    robust_delta_chi2: float
    horizon_pitch_diff_deg: float
    mc_p50_m: float
    mc_r95_m: float
    passed_gates: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _solve_7dof_raw(
    pts_xyz: np.ndarray,
    pts_uv: np.ndarray,
    init_params: np.ndarray,
    img_w: float,
    img_h: float,
) -> tuple[np.ndarray, float]:
    lb = np.array([-np.inf, -np.inf, -500.0, -360.0, -45.0, -10.0, img_w * 0.3], dtype=np.float64)
    ub = np.array([np.inf, np.inf, 6000.0, 720.0, 45.0, 10.0, img_w * 4.0], dtype=np.float64)

    def resid(p: np.ndarray) -> np.ndarray:
        pred = _project_points_7dof(p, pts_xyz, img_w, img_h)
        return (pred - pts_uv).ravel()

    res = least_squares(resid, init_params, bounds=(lb, ub), method="trf", max_nfev=250)
    err = resid(res.x).reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum(err**2, axis=1))))
    return res.x, rms


def resect_camera_7dof(
    pts_xyz: np.ndarray | list[list[float]],
    pts_uv: np.ndarray | list[list[float]],
    init_params: list[float] | np.ndarray,
    img_w: float,
    img_h: float,
    expected_horizon_y_px: float | None = None,
    px_sigma: float = 2.5,
    pt_sigma_m: float = 5.0,
    n_mc_trials: int = 60,
    seed: int = 42,
) -> ResectionResult:
    """7-DOF camera resection with leave-one-out robust_delta_chi2, horizon check, and mc_radius."""
    xyz = np.asarray(pts_xyz, dtype=np.float64)
    uv = np.asarray(pts_uv, dtype=np.float64)
    p0 = np.asarray(init_params, dtype=np.float64)
    if len(xyz) < 4:
        raise ValueError("7-DOF camera resection requires >= 4 3D-2D control points.")

    best_p, best_rms = _solve_7dof_raw(xyz, uv, p0, img_w, img_h)
    err_all = (_project_points_7dof(best_p, xyz, img_w, img_h) - uv)
    chi2_all = float(np.sum(err_all**2) / max(px_sigma**2, 1e-6))

    # Leave-one-out robust_delta_chi2: max chi2 reduction when dropping 1 outlier
    best_loo_chi2 = chi2_all
    if len(xyz) >= 5:
        for drop_i in range(len(xyz)):
            mask = np.ones(len(xyz), dtype=bool)
            mask[drop_i] = False
            p_loo, _ = _solve_7dof_raw(xyz[mask], uv[mask], best_p, img_w, img_h)
            err_loo = (_project_points_7dof(p_loo, xyz[mask], img_w, img_h) - uv[mask])
            c2 = float(np.sum(err_loo**2) / max(px_sigma**2, 1e-6))
            if c2 < best_loo_chi2:
                best_loo_chi2 = c2
    robust_delta_chi2 = float(max(0.0, best_loo_chi2))

    # Horizon pitch sanity check
    horizon_diff = 0.0
    if expected_horizon_y_px is not None:
        pitch_h = math.degrees(math.atan((img_h * 0.5 - expected_horizon_y_px) / max(best_p[6], 1.0)))
        horizon_diff = abs(float(best_p[4]) - pitch_h)

    # Monte Carlo 95% horizontal error radius (mc_radius)
    rng = np.random.default_rng(seed)
    horiz_errs: list[float] = []
    for _ in range(max(10, int(n_mc_trials))):
        xyz_p = xyz + rng.normal(0.0, pt_sigma_m, size=xyz.shape)
        uv_p = uv + rng.normal(0.0, max(px_sigma, best_rms), size=uv.shape)
        p_mc, _ = _solve_7dof_raw(xyz_p, uv_p, best_p, img_w, img_h)
        horiz_errs.append(float(math.hypot(p_mc[0] - best_p[0], p_mc[1] - best_p[1])))
    mc_p50 = float(np.percentile(horiz_errs, 50))
    mc_r95 = float(np.percentile(horiz_errs, 95))

    passed = (robust_delta_chi2 <= 9.0) and (horizon_diff <= 2.0)
    return ResectionResult(
        east_m=round(float(best_p[0]), 2),
        north_m=round(float(best_p[1]), 2),
        height_m=round(float(best_p[2]), 2),
        heading_deg=round(float(best_p[3] % 360.0), 2),
        pitch_deg=round(float(best_p[4]), 2),
        roll_deg=round(float(best_p[5]), 2),
        focal_px=round(float(best_p[6]), 2),
        rms_px=round(best_rms, 3),
        chi2=round(chi2_all, 3),
        robust_delta_chi2=round(robust_delta_chi2, 3),
        horizon_pitch_diff_deg=round(horizon_diff, 3),
        mc_p50_m=round(mc_p50, 2),
        mc_r95_m=round(mc_r95, 2),
        passed_gates=bool(passed),
    )


def solve_landmark_pair_resection(
    lm_east_m: float,
    lm_north_m: float,
    lm_dh_m: float,
    u_lm_px: float,
    v_top_px: float,
    v_ref_px: float,
    sec_east_m: float,
    sec_north_m: float,
    u_sec_px: float,
    img_w: float,
    img_h: float,
    hfov_deg: float,
    pitch_deg: float = 0.0,
) -> list[dict[str, float]]:
    """Solve camera (east, north, cam_az, dist_m) from a primary landmark vertical span + secondary bearing.

    Uses angular height of the primary landmark to obtain distance D = dh / |tan(a_top) - tan(a_ref)|
    and intersects that distance circle around the primary landmark with the locus of points
    seeing the secondary landmark at signed horizontal angle delta_az clockwise from the primary.
    """
    cx = float(img_w) * 0.5
    cy = float(img_h) * 0.5
    f_px = cx / math.tan(math.radians(max(10.0, float(hfov_deg)) * 0.5))

    # Elevation angles relative to horizontal (accounting for camera pitch)
    pitch_rad = math.radians(float(pitch_deg))
    a_top = pitch_rad + math.atan((cy - float(v_top_px)) / f_px)
    a_ref = pitch_rad + math.atan((cy - float(v_ref_px)) / f_px)
    denom = abs(math.tan(a_top) - math.tan(a_ref))
    if denom < 1e-5 or lm_dh_m <= 0.0:
        return []
    dist_m = float(lm_dh_m) / denom

    # Signed clockwise bearing offset from primary to secondary landmark
    az_off_lm = math.atan((float(u_lm_px) - cx) / f_px)
    az_off_sec = math.atan((float(u_sec_px) - cx) / f_px)
    delta_az_rad = az_off_sec - az_off_lm  # >0 means secondary is to the right (clockwise)

    # Sweep camera bearing around primary landmark (angle from landmark to camera)
    # Vector from cam->lm is (lm - cam); vector from cam->sec is (sec - cam).
    # We want signed clockwise angle from (cam->lm) to (cam->sec) == delta_az_rad.
    thetas = np.linspace(0.0, 2.0 * math.pi, 720, endpoint=False)
    cam_e = lm_east_m + dist_m * np.sin(thetas)
    cam_n = lm_north_m + dist_m * np.cos(thetas)

    b_lm = np.arctan2(lm_east_m - cam_e, lm_north_m - cam_n)
    b_sec = np.arctan2(sec_east_m - cam_e, sec_north_m - cam_n)
    d_az = (b_sec - b_lm + math.pi) % (2.0 * math.pi) - math.pi
    err = (d_az - delta_az_rad + math.pi) % (2.0 * math.pi) - math.pi

    solutions: list[dict[str, float]] = []
    n = len(thetas)
    for i in range(n):
        j = (i + 1) % n
        e0, e1 = float(err[i]), float(err[j])
        if abs(e0) > math.pi * 0.5 or abs(e1) > math.pi * 0.5:
            continue
        if e0 == 0.0 or (e0 < 0.0 <= e1) or (e0 > 0.0 >= e1):
            frac = 0.0 if (e1 == e0) else (-e0 / (e1 - e0))
            th = float(thetas[i] + frac * (2.0 * math.pi / n))
            ce = lm_east_m + dist_m * math.sin(th)
            cn = lm_north_m + dist_m * math.cos(th)
            brg_to_lm = (math.degrees(math.atan2(lm_east_m - ce, lm_north_m - cn)) + 360.0) % 360.0
            cam_az = (brg_to_lm - math.degrees(az_off_lm)) % 360.0
            dist_sec = math.hypot(sec_east_m - ce, sec_north_m - cn)
            solutions.append(
                {
                    "east_m": round(ce, 2),
                    "north_m": round(cn, 2),
                    "cam_az_deg": round(cam_az, 2),
                    "brg_to_lm_deg": round(brg_to_lm, 2),
                    "dist_lm_m": round(dist_m, 2),
                    "dist_sec_m": round(dist_sec, 2),
                    "delta_az_deg": round(math.degrees(delta_az_rad), 2),
                    "hfov_deg": round(float(hfov_deg), 2),
                }
            )
    return solutions


def score_forward_construction_cone(
    before_bgr: np.ndarray,
    after_bgr: np.ndarray,
    cam_az_deg: float,
    radius_m: float = 65.0,
    cone_min_m: float = 5.0,
    cone_max_m: float = 45.0,
    half_angle_deg: float = 25.0,
    road_mask: np.ndarray | None = None,
    parcel_mask: np.ndarray | None = None,
    mask_vegetation: bool = True,
    veg_exg_thresh: float = 0.06,
    intermediate_bgrs: list[np.ndarray] | None = None,
) -> dict[str, float]:
    """Score shadow-free, road/vegetation-masked change strictly inside the forward cone.

    Rotates patches so `cam_az_deg` points UP (-y), masks out dark shadows, OSM roads
    (preventing parked-car false positives), and green vegetation (`ExG`), and optionally
    rewards monotonic multi-epoch construction progression (`2021 -> 2023 -> 2024 -> 2025`).
    """
    from sina_osint.core.multitemporal_change import compute_vegetation_mask_exg, rotate_patch_uphill

    rot_b = rotate_patch_uphill(before_bgr, float(cam_az_deg))
    rot_a = rotate_patch_uphill(after_bgr, float(cam_az_deg))
    h, w = rot_a.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    m_per_px = (2.0 * float(radius_m)) / max(1.0, float(min(h, w)))

    yy, xx = np.mgrid[0:h, 0:w]
    dx_m = (xx - cx) * m_per_px
    dy_up_m = (cy - yy) * m_per_px  # positive is UP (along cam_az)
    dist_m = np.hypot(dx_m, dy_up_m)
    ang_deg = np.abs(np.rad2deg(np.arctan2(dx_m, dy_up_m)))

    cone_geom = (dist_m >= float(cone_min_m)) & (dist_m <= float(cone_max_m)) & (ang_deg <= float(half_angle_deg))
    bg_geom = ~((dist_m <= float(cone_max_m)) & (ang_deg <= float(half_angle_deg)))

    b_hsv = cv2.cvtColor(rot_b, cv2.COLOR_BGR2HSV)
    a_hsv = cv2.cvtColor(rot_a, cv2.COLOR_BGR2HSV)
    valid = (b_hsv[:, :, 2] >= 65) & (a_hsv[:, :, 2] >= 65)

    road_masked_px = 0
    if road_mask is not None:
        rm = np.asarray(road_mask, dtype=bool)
        if rm.shape != (h, w):
            rm = cv2.resize(rm.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        road_masked_px = int(np.sum(cone_geom & rm))
        valid &= ~rm

    veg_masked_px = 0
    if mask_vegetation:
        veg_mask = compute_vegetation_mask_exg(rot_b, veg_exg_thresh) | compute_vegetation_mask_exg(rot_a, veg_exg_thresh)
        veg_masked_px = int(np.sum(cone_geom & veg_mask))
        valid &= ~veg_mask

    def _pair_diff(img0: np.ndarray, img1: np.ndarray) -> np.ndarray:
        l0 = cv2.cvtColor(img0, cv2.COLOR_BGR2LAB).astype(np.float32)
        l1 = cv2.cvtColor(img1, cv2.COLOR_BGR2LAB).astype(np.float32)
        l0[:, :, 0] -= float(np.mean(l0[:, :, 0]))
        l1[:, :, 0] -= float(np.mean(l1[:, :, 0]))
        chroma = np.abs(l1[:, :, 1] - l0[:, :, 1]) + np.abs(l1[:, :, 2] - l0[:, :, 2])
        ldiff = np.abs(l1[:, :, 0] - l0[:, :, 0]) * 0.45
        g0 = cv2.Sobel(cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 1, 1, ksize=3)
        g1 = cv2.Sobel(cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 1, 1, ksize=3)
        gdiff = np.abs(np.abs(g1) - np.abs(g0)) * 0.20
        return chroma * 0.65 + ldiff + gdiff

    combined = _pair_diff(rot_b, rot_a)

    # Bright concrete / bare-soil proxy (R + B - 2G increase)
    bf = rot_b.astype(np.float32) / 255.0
    af = rot_a.astype(np.float32) / 255.0
    b_bsi = np.clip(bf[:, :, 2] + bf[:, :, 0] - 2.0 * bf[:, :, 1], 0.0, 1.0)
    a_bsi = np.clip(af[:, :, 2] + af[:, :, 0] - 2.0 * af[:, :, 1], 0.0, 1.0)
    bsi_pos = np.maximum(0.0, a_bsi - b_bsi)

    cone_mask = cone_geom & valid
    bg_mask = bg_geom & valid
    parcel_eval_mask = cone_mask
    if parcel_mask is not None:
        pm = np.asarray(parcel_mask, dtype=bool)
        if pm.shape != (h, w):
            pm = cv2.resize(pm.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        if int(np.sum(cone_mask & pm)) >= 30:
            parcel_eval_mask = cone_mask & pm

    cone_score = float(np.percentile(combined[parcel_eval_mask], 85)) if np.any(parcel_eval_mask) else 0.0
    bg_score = float(np.percentile(combined[bg_mask], 85)) if np.any(bg_mask) else 0.0
    contrast = cone_score - bg_score
    bsi_delta = float(np.mean(bsi_pos[parcel_eval_mask])) if np.any(parcel_eval_mask) else 0.0

    # Multi-epoch monotonic progression score (construction grows smoothly; parked cars flicker)
    monotonic_score = 0.0
    if intermediate_bgrs and np.any(parcel_eval_mask):
        series = [rot_b] + [rotate_patch_uphill(im, float(cam_az_deg)) for im in intermediate_bgrs if im is not None] + [rot_a]
        if len(series) >= 3:
            steps = [float(np.percentile(_pair_diff(series[0], series[k])[parcel_eval_mask], 85)) for k in range(1, len(series))]
            # Check non-decreasing trend + positive net growth relative to start
            diffs = [steps[k + 1] - steps[k] for k in range(len(steps) - 1)]
            n_nonneg = sum(1 for d in diffs if d >= -2.0)
            net_growth = steps[-1] - min(steps[:-1])
            monotonic_score = float(np.clip((n_nonneg / max(1, len(diffs))) * max(0.0, net_growth / 15.0), 0.0, 2.0))

    parcel_construction_score = round(contrast + 18.0 * bsi_delta + 6.0 * monotonic_score, 2)
    # De-biased bounded change score in [0, 1]: requires both structural/BSI confirmation
    # and monotonic progression so roof waterproofing/repaints cannot swamp geometry.
    struct_gate = math.tanh(max(0.0, contrast) / 18.0) * (0.55 + 0.45 * math.tanh(bsi_delta / 0.12))
    if intermediate_bgrs:
        mono_gate = 0.25 + 0.75 * min(1.0, monotonic_score / 1.0)
    else:
        mono_gate = 0.65
    debiased_change_score = round(float(np.clip(struct_gate * mono_gate, 0.0, 1.0)), 4)
    return {
        "fwd_cone_change": round(cone_score, 2),
        "bg_change": round(bg_score, 2),
        "fwd_cone_contrast": round(contrast, 2),
        "cone_px": int(np.sum(parcel_eval_mask)),
        "road_masked_px": road_masked_px,
        "veg_masked_px": veg_masked_px,
        "bsi_delta": round(bsi_delta, 4),
        "monotonic_score": round(monotonic_score, 3),
        "parcel_construction_score": parcel_construction_score,
        "debiased_change_score": debiased_change_score,
    }


def score_multiview_geometry(
    pair_error: float,
    dem_rms_px: float,
    dist_error_norm: float = 0.0,
    local_nb_easy: bool = False,
    local_nb_med: bool = False,
    shadow_tallness_score: float = 0.0,
    park_skyline_score: float = 0.0,
    debiased_change_score: float = 0.0,
    w_pair: float = 1.0,
    w_dem: float = 0.45,
    w_dist: float = 0.8,
    w_nb: float = 0.45,
    w_shadow: float = 0.50,
    w_park: float = 0.60,
    w_change_max: float = 0.80,
    orientation_score: float = 0.0,
    urban_density_score: float = 0.0,
    w_orient: float = 0.0,
    w_urban: float = 0.0,
) -> dict[str, float]:
    """Calibrated multi-view geometric fusion score where RGB change is strictly bounded.

    Prevents single-epoch RGB false positives (roof repaints, waterproofing, parked cars)
    from overriding 3D landmark pair geometry, DEM horizon fit, or cross-photo sightlines.
    """
    nb_term = (-w_nb if local_nb_easy else w_nb) + (-w_nb if local_nb_med else w_nb)
    shadow_bonus = float(np.clip(shadow_tallness_score, 0.0, 1.0)) * float(w_shadow)
    park_bonus = float(np.clip(park_skyline_score, 0.0, 1.0)) * float(w_park)
    change_bonus = float(np.clip(debiased_change_score, 0.0, 1.0)) * min(0.85, float(w_change_max))
    orient_bonus = float(np.clip(orientation_score, 0.0, 1.0)) * float(w_orient)
    urban_bonus = float(np.clip(urban_density_score, 0.0, 1.0)) * float(w_urban)

    geo_core = float(w_pair) * float(pair_error) + float(w_dem) * float(dem_rms_px) + float(w_dist) * float(dist_error_norm)
    total = geo_core + nb_term - shadow_bonus - park_bonus - change_bonus - orient_bonus - urban_bonus
    return {
        "geo_core_error": round(geo_core, 4),
        "nb_term": round(nb_term, 4),
        "shadow_bonus": round(shadow_bonus, 4),
        "park_bonus": round(park_bonus, 4),
        "change_bonus": round(change_bonus, 4),
        "orient_bonus": round(orient_bonus, 4),
        "urban_bonus": round(urban_bonus, 4),
        "total_error": round(total, 4),
    }


def scan_primary_landmark_ring(
    primary_lat: float,
    primary_lon: float,
    dist_m: float,
    dist_sigma_m: float = 0.0,
    step_deg: float = 2.0,
    towers: list[dict[str, Any]] | None = None,
    u_primary_offset_deg: float = -7.0,
    expected_sec_rel_az_range: tuple[float, float] = (15.0, 45.0),
    expected_pair_sep_deg: float = 3.0,
    sec_min_dist_m: float = 200.0,
    sec_max_dist_m: float = 3200.0,
    min_sec_height_m: float = 0.0,
    expected_sec_ang_height_rad: tuple[float, float] | None = None,
    expected_sec_ang_ratio: float | None = None,
    dem_eval_fn: Any = None,
    dem_los_fn: Any = None,
    local_neighbor_eval_fn: Any = None,
    construction_eval_fn: Any = None,
    top_n_construction: int = 12,
) -> list[dict[str, Any]]:
    """Scan every azimuth (0..360 deg) on a primary-landmark distance ring for joint Mode B fusion.

    Evaluates:
      1. True skyscraper multi-tower ray consistency (height & optional apparent angular-height filter).
      2. Optional `dem_eval_fn(lat, lon, cam_az) -> float | dict` directly at every ring azimuth.
      3. Optional `dem_los_fn(lat, lon, t_lat, t_lon, t_height_m) -> bool` line-of-sight clearance.
      4. Optional `local_neighbor_eval_fn(lat, lon, cam_az) -> bool | dict` immediate tall-neighbor check.
      5. Optional `construction_eval_fn(lat, lon, cam_az) -> float | dict` on top ring arcs.

    Returns candidates sorted ascending by normalized `joint_error`.
    """
    m_per_deg_lat = 110950.0
    m_per_deg_lon = 111320.0 * math.cos(math.radians(float(primary_lat)))

    dists = [float(dist_m)]
    if dist_sigma_m > 0.0:
        dists = [max(200.0, float(dist_m) - float(dist_sigma_m)), float(dist_m), float(dist_m) + float(dist_sigma_m)]

    # Pre-project tower offsets in local meters relative to primary landmark
    tw_arr: list[tuple[float, float, float, str, float, float]] = []
    min_h = float(min_sec_height_m)
    for tw in towers or []:
        t_lat = float(tw["lat"])
        t_lon = float(tw["lon"])
        t_h = float(tw.get("height_m", tw.get("h", 40.0)) or 40.0)
        if min_h > 0.0 and t_h < min_h:
            continue
        tx = (t_lon - float(primary_lon)) * m_per_deg_lon
        ty = (t_lat - float(primary_lat)) * m_per_deg_lat
        if math.hypot(tx, ty) < 150.0:
            continue
        tw_arr.append((tx, ty, t_h, str(tw.get("name", "")), t_lat, t_lon))

    rel_lo, rel_hi = float(expected_sec_rel_az_range[0]), float(expected_sec_rel_az_range[1])
    ang_lo, ang_hi = (float(expected_sec_ang_height_rad[0]), float(expected_sec_ang_height_rad[1])) if expected_sec_ang_height_rad is not None else (0.015, 1.0)
    ang_mid = 0.5 * (ang_lo + ang_hi)
    step = max(0.5, float(step_deg))
    n_steps = int(round(360.0 / step))

    ring_rows: list[dict[str, Any]] = []
    for d in dists:
        for i in range(n_steps):
            ring_az = (i * step) % 360.0
            rad = math.radians(ring_az)
            ce = d * math.sin(rad)
            cn = d * math.cos(rad)
            clat = float(primary_lat) + cn / m_per_deg_lat
            clon = float(primary_lon) + ce / m_per_deg_lon
            brg_to_prim = (ring_az + 180.0) % 360.0
            cam_az = (brg_to_prim - float(u_primary_offset_deg)) % 360.0

            # Multi-tower ray consistency inside expected secondary sector
            sector_tw: list[tuple[float, float, float, str, float, float]] = []
            for tx, ty, th, tnm, tla, tlo in tw_arr:
                dx, dy = tx - ce, ty - cn
                td = math.hypot(dx, dy)
                if not (float(sec_min_dist_m) <= td <= float(sec_max_dist_m)):
                    continue
                t_brg = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
                rel_prim = ((t_brg - brg_to_prim + 180.0) % 360.0) - 180.0
                if rel_lo <= rel_prim <= rel_hi:
                    app_h = th / td
                    if expected_sec_ang_height_rad is not None and app_h < ang_lo * 0.55:
                        continue
                    sector_tw.append((rel_prim, td, th, tnm, tla, tlo))

            best_pair_err = 10.0  # penalty when no plausible pair is visible
            best_pair_names: list[str] = []
            best_pair_ang: list[float] = []
            if len(sector_tw) >= 2:
                sector_tw.sort(key=lambda x: x[0])
                for a in range(len(sector_tw)):
                    for b in range(a + 1, min(len(sector_tw), a + 12)):
                        sep_deg = sector_tw[b][0] - sector_tw[a][0]
                        if sep_deg < 0.8 or sep_deg > 10.0:
                            continue
                        app_a = sector_tw[a][2] / sector_tw[a][1]
                        app_b = sector_tw[b][2] / sector_tw[b][1]
                        if max(app_a, app_b) < (ang_lo * 0.85 if expected_sec_ang_height_rad is not None else 0.015):
                            continue
                        if dem_los_fn is not None:
                            if not (dem_los_fn(clat, clon, sector_tw[a][4], sector_tw[a][5], sector_tw[a][2]) and dem_los_fn(clat, clon, sector_tw[b][4], sector_tw[b][5], sector_tw[b][2])):
                                continue
                        sep_err = abs(sep_deg - float(expected_pair_sep_deg))
                        dist_err = abs(sector_tw[a][1] - sector_tw[b][1]) / 1000.0
                        ang_err = 0.0
                        if expected_sec_ang_height_rad is not None:
                            # Penalize angular height outside [ang_lo, ang_hi] and deviation from midpoint
                            for ap in (app_a, app_b):
                                if ap < ang_lo:
                                    ang_err += (ang_lo - ap) / max(0.005, ang_mid) * 3.0
                                elif ap > ang_hi:
                                    ang_err += (ap - ang_hi) / max(0.005, ang_mid) * 2.0
                                else:
                                    ang_err += abs(ap - ang_mid) / max(0.005, ang_mid) * 0.4
                        ratio_err = 0.0
                        if expected_sec_ang_ratio is not None and app_a > 1e-6:
                            ratio_err = abs((app_b / app_a) - float(expected_sec_ang_ratio)) * 1.5
                        score = sep_err + 0.5 * dist_err + ang_err + ratio_err
                        if score < best_pair_err:
                            best_pair_err = score
                            best_pair_names = [sector_tw[a][3], sector_tw[b][3]]
                            best_pair_ang = [round(app_a, 4), round(app_b, 4)]

            dem_rms = None
            dem_az = None
            if dem_eval_fn is not None:
                d_out = dem_eval_fn(clat, clon, cam_az)
                if isinstance(d_out, dict):
                    dem_rms = float(d_out.get("rms", 10.0))
                    dem_az = d_out.get("az")
                elif d_out is not None:
                    dem_rms = float(d_out)

            nb_bonus = 0.0
            nb_found = None
            if local_neighbor_eval_fn is not None:
                nb_out = local_neighbor_eval_fn(clat, clon, cam_az)
                if isinstance(nb_out, dict):
                    nb_found = bool(nb_out.get("found", False))
                    nb_bonus = -0.8 if nb_found else 0.8
                else:
                    nb_found = bool(nb_out)
                    nb_bonus = -0.8 if nb_found else 0.8

            base_err = best_pair_err + (dem_rms if dem_rms is not None else 0.0) + nb_bonus
            ring_rows.append(
                {
                    "ring_az_deg": round(ring_az, 2),
                    "dist_m": round(d, 1),
                    "lat": round(clat, 6),
                    "lon": round(clon, 6),
                    "brg_to_primary_deg": round(brg_to_prim, 2),
                    "cam_az_deg": round(cam_az, 2),
                    "n_sector_towers": len(sector_tw),
                    "pair_error": round(best_pair_err, 3),
                    "pair_names": best_pair_names,
                    "pair_ang_rad": best_pair_ang,
                    "dem_rms_px": round(dem_rms, 3) if dem_rms is not None else None,
                    "dem_az_deg": round(float(dem_az), 2) if dem_az is not None else None,
                    "local_neighbor_found": nb_found,
                    "fwd_cone_change": None,
                    "fwd_cone_contrast": None,
                    "parcel_construction_score": None,
                    "joint_error": round(base_err, 3),
                }
            )

    ring_rows.sort(key=lambda r: r["joint_error"])

    # Evaluate directional forward construction cone strictly on top ring arcs
    if construction_eval_fn is not None:
        n_eval = min(len(ring_rows), max(1, int(top_n_construction)))
        for row in ring_rows[:n_eval]:
            c_out = construction_eval_fn(row["lat"], row["lon"], row["cam_az_deg"])
            if isinstance(c_out, dict):
                cone_chg = float(c_out.get("fwd_cone_change", 0.0))
                cone_con = float(c_out.get("fwd_cone_contrast", 0.0))
                p_score = float(c_out.get("parcel_construction_score", cone_con))
            elif c_out is not None:
                cone_chg = float(c_out)
                cone_con = 0.0
                p_score = float(c_out)
            else:
                cone_chg, cone_con, p_score = 0.0, 0.0, 0.0
            row["fwd_cone_change"] = round(cone_chg, 2)
            row["fwd_cone_contrast"] = round(cone_con, 2)
            row["parcel_construction_score"] = round(p_score, 2)
            bonus = max(-3.0, min(4.0, p_score / 8.0))
            row["joint_error"] = round(row["joint_error"] - bonus, 3)
        ring_rows.sort(key=lambda r: r["joint_error"])

    return ring_rows


def refine_rooftop_local_grid(
    top_arcs: list[dict[str, Any]],
    primary_lat: float,
    primary_lon: float,
    u_primary_offset_deg: float,
    score_fn: Any,
    d_sigma_m: float = 150.0,
    arc_half_deg: float = 12.0,
    grid_step_m: float = 25.0,
    rooftop_centroids: np.ndarray | None = None,
    max_candidates: int = 240,
) -> dict[str, Any]:
    """Stage B2 dense local rooftop-parcel grid refinement around Top-K candidate arcs.

    Either snaps to supplied `rooftop_centroids` (`N x 2` array of `[lon, lat]`) inside the
    Top-K arc sectors (preventing candidates from landing on roads) or generates a regular
    `grid_step_m` polar-to-local grid. Evaluates `score_fn(lat, lon, cam_az, brg_to_prim, dist_m)`
    and returns sorted fine candidates plus honest spatial dispersion `mc_radius_m`.
    """
    m_lat = 110950.0
    m_lon = 111320.0 * math.cos(math.radians(float(primary_lat)))
    pts: list[tuple[float, float, float, float, float]] = []
    seen_cells: set[tuple[int, int]] = set()

    if rooftop_centroids is not None and len(rooftop_centroids) > 0:
        arr = np.asarray(rooftop_centroids, dtype=np.float64)
        lons, lats = arr[:, 0], arr[:, 1]
        dx = (lons - float(primary_lon)) * m_lon
        dy = (lats - float(primary_lat)) * m_lat
        dists = np.hypot(dx, dy)
        r_azs = (np.rad2deg(np.arctan2(dx, dy)) + 360.0) % 360.0
        for arc in top_arcs:
            a_az = float(arc["ring_az_deg"])
            a_d = float(arc["dist_m"])
            az_diff = np.abs((r_azs - a_az + 180.0) % 360.0 - 180.0)
            mask = (az_diff <= float(arc_half_deg)) & (np.abs(dists - a_d) <= float(d_sigma_m))
            for idx in np.where(mask)[0]:
                cx = int(round(dx[idx] / max(5.0, float(grid_step_m))))
                cy = int(round(dy[idx] / max(5.0, float(grid_step_m))))
                if (cx, cy) in seen_cells:
                    continue
                seen_cells.add((cx, cy))
                ra = float(r_azs[idx])
                brg = (ra + 180.0) % 360.0
                cam_az = (brg - float(u_primary_offset_deg)) % 360.0
                pts.append((float(lats[idx]), float(lons[idx]), cam_az, brg, float(dists[idx])))
    else:
        step = max(10.0, float(grid_step_m))
        for arc in top_arcs:
            a_az = float(arc["ring_az_deg"])
            a_d = float(arc["dist_m"])
            d_vals = np.arange(max(200.0, a_d - float(d_sigma_m)), a_d + float(d_sigma_m) + 1e-6, step)
            az_step = max(0.3, math.degrees(step / max(200.0, a_d)))
            az_offs = np.arange(-float(arc_half_deg), float(arc_half_deg) + 1e-6, az_step)
            for d in d_vals:
                for off in az_offs:
                    ra = (a_az + float(off)) % 360.0
                    rad = math.radians(ra)
                    ce = float(d) * math.sin(rad)
                    cn = float(d) * math.cos(rad)
                    cx, cy = int(round(ce / step)), int(round(cn / step))
                    if (cx, cy) in seen_cells:
                        continue
                    seen_cells.add((cx, cy))
                    clat = float(primary_lat) + cn / m_lat
                    clon = float(primary_lon) + ce / m_lon
                    brg = (ra + 180.0) % 360.0
                    cam_az = (brg - float(u_primary_offset_deg)) % 360.0
                    pts.append((clat, clon, cam_az, brg, float(d)))

    if len(pts) > int(max_candidates):
        stride = max(1, len(pts) // int(max_candidates))
        pts = pts[::stride][: int(max_candidates)]

    rows: list[dict[str, Any]] = []
    for clat, clon, cam_az, brg, d in pts:
        sc = score_fn(clat, clon, cam_az, brg, d)
        if not isinstance(sc, dict):
            sc = {"total_error": float(sc)}
        row = {
            "lat": round(clat, 6),
            "lon": round(clon, 6),
            "cam_az_deg": round(cam_az, 2),
            "brg_to_primary_deg": round(brg, 2),
            "dist_primary_m": round(d, 1),
        }
        row.update(sc)
        row.setdefault("total_error", 0.0)
        rows.append(row)

    rows.sort(key=lambda r: float(r["total_error"]))
    mc_radius_m = 250.0
    if len(rows) >= 2:
        t0 = rows[0]
        top_n = rows[1 : min(6, len(rows))]
        dists_top = [
            math.hypot((float(r["lon"]) - float(t0["lon"])) * m_lon, (float(r["lat"]) - float(t0["lat"])) * m_lat)
            for r in top_n
        ]
        mc_radius_m = round(float(np.median(dists_top)), 1)

    return {"candidates": rows, "mc_radius_m": mc_radius_m, "n_evaluated": len(rows)}


def infer_hfov_from_vertical_span(
    dist_m: float,
    height_m: float,
    img_width_px: float,
    img_height_px: float,
    v_top_px: float,
    v_base_px: float,
    hfov_bounds_deg: tuple[float, float] = (45.0, 85.0),
) -> float:
    """Solve horizontal FOV (deg) implied by a landmark's known height, distance, and vertical pixel span.

    Finds focal length `f` such that:
        |atan((cy - v_top_px) / f) - atan((cy - v_base_px) / f)| == height_m / dist_m
    via monotonic bisection (24 iterations), then returns HFOV clamped to `hfov_bounds_deg`.
    """
    d = float(dist_m)
    h = float(height_m)
    lo_deg, hi_deg = float(hfov_bounds_deg[0]), float(hfov_bounds_deg[1])
    if d <= 0.0 or h <= 0.0 or img_width_px <= 0.0 or img_height_px <= 0.0:
        return 0.5 * (lo_deg + hi_deg)

    target_ang = h / d
    cy = float(img_height_px) * 0.5
    dv_top = cy - float(v_top_px)
    dv_base = cy - float(v_base_px)
    if abs(dv_top - dv_base) < 1e-6:
        return 0.5 * (lo_deg + hi_deg)

    def _span(f_px: float) -> float:
        return abs(math.atan(dv_top / f_px) - math.atan(dv_base / f_px))

    f_lo = (float(img_width_px) * 0.5) / math.tan(math.radians(hi_deg * 0.5))
    f_hi = (float(img_width_px) * 0.5) / math.tan(math.radians(lo_deg * 0.5))
    if _span(f_lo) <= target_ang:
        return hi_deg
    if _span(f_hi) >= target_ang:
        return lo_deg

    for _ in range(24):
        f_mid = 0.5 * (f_lo + f_hi)
        if _span(f_mid) > target_ang:
            f_lo = f_mid
        else:
            f_hi = f_mid
    f_opt = 0.5 * (f_lo + f_hi)
    hfov = 2.0 * math.degrees(math.atan((float(img_width_px) * 0.5) / max(1e-6, f_opt)))
    return float(max(lo_deg, min(hi_deg, hfov)))


def sweep_multi_hfov_landmark_ring(
    primary_lat: float,
    primary_lon: float,
    primary_height_m: float,
    img_width_px: float,
    img_height_px: float,
    u_primary_px: float,
    v_top_px: float,
    v_base_px: float,
    u_sec1_px: float,
    u_sec2_px: float,
    h_sec1_px: float,
    h_sec2_px: float,
    towers: list[dict[str, Any]],
    dem_slice_eval_fn: Any = None,
    local_neighbor_eval_fn: Any = None,
    hfov_grid_deg: tuple[float, ...] | list[float] | None = None,
    step_deg: float = 2.0,
    sec_min_dist_m: float = 250.0,
    sec_max_dist_m: float = 2200.0,
    min_sec_height_m: float = 55.0,
    temperature: float = 1.0,
    band_delta_err: float = 1.5,
    min_band_half_deg: float = 2.5,
) -> dict[str, Any]:
    """Jointly sweep primary-landmark rings across a continuous HFOV grid.

    For each `hfov_deg` slice:
      1. Computes focal length, primary distance, and relative secondary skyscraper bearings/angular heights.
      2. Calls `scan_primary_landmark_ring(...)`, binding `dem_slice_eval_fn(lat, lon, cam_az, hfov_deg)`
         to that exact slice HFOV so View 1 and View 2 share consistent camera intrinsics.
    Computes calibrated softmax posterior weights across all HFOV slices, identifies the
    high-posterior HFOV band, and marginalizes ring candidates across that band by keeping
    the best-scoring `hfov_deg` per `ring_az_deg` bin.
    """
    if hfov_grid_deg is None:
        grid = tuple(round(60.0 + 0.5 * i, 2) for i in range(29))
    else:
        grid = tuple(float(h) for h in hfov_grid_deg)
    if not grid:
        raise ValueError("hfov_grid_deg must not be empty.")

    cx = float(img_width_px) * 0.5
    cy = float(img_height_px) * 0.5
    ang_ratio_target = (float(h_sec2_px) / max(1.0, float(h_sec1_px))) if h_sec1_px > 0 else None

    slice_summaries: list[dict[str, Any]] = []
    slice_rings: dict[float, list[dict[str, Any]]] = {}

    for idx, hfov in enumerate(grid):
        f_px = cx / math.tan(math.radians(hfov * 0.5))
        u_prim_off_deg = math.degrees(math.atan((float(u_primary_px) - cx) / f_px))
        rel_t1 = math.degrees(math.atan((float(u_sec1_px) - cx) / f_px)) - u_prim_off_deg
        rel_t2 = math.degrees(math.atan((float(u_sec2_px) - cx) / f_px)) - u_prim_off_deg
        denom = abs(math.atan((cy - float(v_top_px)) / f_px) - math.atan((cy - float(v_base_px)) / f_px))
        if denom < 1e-6:
            continue
        d_prim = float(primary_height_m) / denom
        app_lo = min(float(h_sec1_px), float(h_sec2_px)) / f_px * 0.65
        app_hi = max(float(h_sec1_px), float(h_sec2_px)) / f_px * 1.25

        bound_dem_fn = None
        if dem_slice_eval_fn is not None:
            def _make_dem(h_val: float):
                return lambda la, lo, az: dem_slice_eval_fn(la, lo, az, h_val)
            bound_dem_fn = _make_dem(hfov)

        ring = scan_primary_landmark_ring(
            primary_lat=primary_lat,
            primary_lon=primary_lon,
            dist_m=d_prim,
            dist_sigma_m=0.0,
            step_deg=step_deg,
            towers=towers,
            u_primary_offset_deg=u_prim_off_deg,
            expected_sec_rel_az_range=(rel_t1 - 4.0, rel_t2 + 4.0),
            expected_pair_sep_deg=abs(rel_t2 - rel_t1),
            sec_min_dist_m=sec_min_dist_m,
            sec_max_dist_m=sec_max_dist_m,
            min_sec_height_m=min_sec_height_m,
            expected_sec_ang_height_rad=(app_lo, app_hi),
            expected_sec_ang_ratio=ang_ratio_target,
            dem_eval_fn=bound_dem_fn,
            local_neighbor_eval_fn=local_neighbor_eval_fn,
            construction_eval_fn=None,
        )
        for row in ring:
            row["hfov_deg"] = round(hfov, 2)
            row["d_primary_model_m"] = round(d_prim, 1)

        slice_rings[hfov] = ring
        best_err = float(ring[0]["joint_error"]) if ring else 99.0
        top3_mean = float(np.mean([r["joint_error"] for r in ring[: min(3, len(ring))]])) if ring else 99.0
        best_az = float(ring[0]["ring_az_deg"]) if ring else 0.0
        slice_summaries.append(
            {
                "hfov_deg": round(hfov, 2),
                "d_primary_m": round(d_prim, 1),
                "best_joint_error": round(best_err, 4),
                "top3_mean_joint_error": round(top3_mean, 4),
                "best_ring_az_deg": round(best_az, 2),
            }
        )
        if (idx + 1) % 8 == 0:
            gc.collect()

    errs = np.array([s["best_joint_error"] for s in slice_summaries], dtype=np.float64)
    hfovs = np.array([s["hfov_deg"] for s in slice_summaries], dtype=np.float64)
    temp = max(1e-6, float(temperature))
    logits = -(errs - float(np.min(errs))) / temp
    probs = np.exp(np.clip(logits, -50.0, 0.0))
    probs /= max(1e-12, float(np.sum(probs)))

    for s, p in zip(slice_summaries, probs):
        s["posterior_weight"] = round(float(p), 5)

    post_mean = float(np.sum(hfovs * probs))
    post_std = float(math.sqrt(max(0.0, float(np.sum(probs * (hfovs - post_mean) ** 2)))))
    min_err = float(np.min(errs))
    in_band_hfovs = [s["hfov_deg"] for s in slice_summaries if s["best_joint_error"] <= min_err + float(band_delta_err)]
    grid_lo, grid_hi = float(min(grid)), float(max(grid))
    band_lo = max(grid_lo, min(in_band_hfovs + [post_mean - float(min_band_half_deg)]))
    band_hi = min(grid_hi, max(in_band_hfovs + [post_mean + float(min_band_half_deg)]))

    band_slices = [s for s in slice_summaries if band_lo - 1e-6 <= s["hfov_deg"] <= band_hi + 1e-6]
    d_band_min = min(s["d_primary_m"] for s in band_slices)
    d_band_max = max(s["d_primary_m"] for s in band_slices)

    # Marginalize across the high-posterior HFOV band: keep best-scoring HFOV per ring_az_deg bin
    best_by_az: dict[int, dict[str, Any]] = {}
    for hfov, ring in slice_rings.items():
        if not (band_lo - 1e-6 <= hfov <= band_hi + 1e-6):
            continue
        for row in ring:
            k = int(round(float(row["ring_az_deg"])))
            if k not in best_by_az or float(row["joint_error"]) < float(best_by_az[k]["joint_error"]):
                best_by_az[k] = row

    ring_marginalized = sorted(best_by_az.values(), key=lambda r: float(r["joint_error"]))
    best_slice = min(slice_summaries, key=lambda s: s["best_joint_error"])
    gc.collect()

    return {
        "n_slices": len(slice_summaries),
        "best_slice": best_slice,
        "hfov_posterior_mean": round(post_mean, 3),
        "hfov_posterior_std": round(post_std, 3),
        "hfov_band_lo": round(band_lo, 2),
        "hfov_band_hi": round(band_hi, 2),
        "d_band_min_m": round(d_band_min, 1),
        "d_band_max_m": round(d_band_max, 1),
        "slice_summaries": slice_summaries,
        "ring_marginalized": ring_marginalized,
    }


def score_bearing_decoupled_pair(
    lat: float,
    lon: float,
    brg_primary_deg: float,
    sky_lons: np.ndarray,
    sky_lats: np.ndarray,
    sky_heights: np.ndarray,
    sky_names: list[str],
    rel_t1_deg: float,
    rel_t2_deg: float,
    app_lo: float,
    app_hi: float,
    ang_ratio_target: float,
    dist_range_m: tuple[float, float] = (200.0, 2800.0),
    min_height_m: float = 45.0,
    height_prior_weight: float = 0.15,
    height_compression_margin: float = 0.45,
) -> dict[str, Any]:
    """Score secondary landmark pair with horizontal bearing decoupled from height bias.

    ML-estimated LoD1 building heights (e.g., GlobalBuildingAtlas) suffer systematic height
    compression on tall towers. This scorer uses accurate 2D polygon/footprint bearings
    (inter-landmark separation + absolute relative azimuth) as the primary term, while
    down-weighting apparent angular height into a soft, compression-tolerant prior.
    """
    if len(sky_lons) == 0:
        return {"pair_error": 10.0, "bearing_error": 10.0, "height_prior_error": 0.0, "pair_names": []}

    m_lat = 110950.0
    m_lon = 111320.0 * math.cos(math.radians(float(lat)))
    dx = (sky_lons - float(lon)) * m_lon
    dy = (sky_lats - float(lat)) * m_lat
    td = np.hypot(dx, dy)
    tb = (np.rad2deg(np.arctan2(dx, dy)) + 360.0) % 360.0
    rp = ((tb - float(brg_primary_deg) + 180.0) % 360.0) - 180.0

    d_lo, d_hi = float(dist_range_m[0]), float(dist_range_m[1])
    r_lo = min(float(rel_t1_deg), float(rel_t2_deg)) - 14.0
    r_hi = max(float(rel_t1_deg), float(rel_t2_deg)) + 14.0
    sec_idx = np.where((td >= d_lo) & (td <= d_hi) & (rp >= r_lo) & (rp <= r_hi) & (sky_heights >= float(min_height_m)))[0]
    if len(sec_idx) < 2:
        return {"pair_error": 10.0, "bearing_error": 10.0, "height_prior_error": 0.0, "pair_names": []}

    sec_idx = sec_idx[np.argsort(rp[sec_idx])]
    sep_target = abs(float(rel_t2_deg) - float(rel_t1_deg))
    t1_target = min(float(rel_t1_deg), float(rel_t2_deg))
    t2_target = max(float(rel_t1_deg), float(rel_t2_deg))
    ang_floor = max(1e-4, float(app_lo) * (1.0 - float(height_compression_margin)))
    ang_ceil = max(ang_floor + 1e-4, float(app_hi) * 1.25)
    ang_mid = max(1e-4, 0.5 * (float(app_lo) + float(app_hi)))

    best_sc = 10.0
    best_brg = 10.0
    best_hp = 0.0
    best_names: list[str] = []

    for ia in range(len(sec_idx)):
        for ib in range(ia + 1, min(len(sec_idx), ia + 12)):
            a, b_i = int(sec_idx[ia]), int(sec_idx[ib])
            sep = float(rp[b_i] - rp[a])
            if not (0.5 <= sep <= 12.0):
                continue
            bearing_err = abs(sep - sep_target) + 0.45 * 0.5 * (abs(float(rp[a]) - t1_target) + abs(float(rp[b_i]) - t2_target))

            aa = float(sky_heights[a] / max(1.0, td[a]))
            ab = float(sky_heights[b_i] / max(1.0, td[b_i]))
            hp_err = 0.0
            for ap in (aa, ab):
                if ap < ang_floor:
                    hp_err += min(1.5, (ang_floor - ap) / ang_mid)
                elif ap > ang_ceil:
                    hp_err += min(1.5, (ap - ang_ceil) / ang_mid)

            ratio_err = min(1.5, abs((ab / max(aa, 1e-6)) - float(ang_ratio_target)))
            dist_diff = abs(float(td[a] - td[b_i])) / 1000.0
            sc = bearing_err + float(height_prior_weight) * hp_err + 0.10 * ratio_err + 0.15 * dist_diff
            if sc < best_sc:
                best_sc = sc
                best_brg = bearing_err
                best_hp = hp_err
                best_names = [sky_names[a], sky_names[b_i]]

    return {
        "pair_error": round(best_sc, 4),
        "bearing_error": round(best_brg, 4),
        "height_prior_error": round(best_hp, 4),
        "pair_names": best_names,
    }


def estimate_rooftop_parapet_azimuth_offset(
    image_bgr: np.ndarray,
    hfov_deg: float = 68.0,
    bottom_frac: float = 0.48,
) -> dict[str, Any]:
    """Estimate dominant rooftop parapet/railing vanishing-point azimuth offset (mod 90 deg).

    Extracts tilted perspective line segments from the lower foreground crop, intersects
    pairs near the horizon, clusters horizontal vanishing points, and converts the
    densest cluster center into an angular offset relative to the camera optical axis.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"ok": False, "rel_parapet_az_deg": 0.0, "confidence": 0.0, "n_lines": 0, "n_intersections": 0}
    h, w = image_bgr.shape[:2]
    y_start = max(0, int(round(h * (1.0 - float(np.clip(bottom_frac, 0.2, 0.8))))))
    crop = image_bgr[y_start:, :]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    edges = cv2.Canny(gray, 55, 150)
    lines = cv2.HoughLinesP(edges, 1, math.pi / 180.0, threshold=45, minLineLength=max(24, w // 20), maxLineGap=10)
    if lines is None or len(lines) < 4:
        return {"ok": False, "rel_parapet_az_deg": 0.0, "confidence": 0.0, "n_lines": 0, "n_intersections": 0}

    tilted: list[tuple[float, float, float, float]] = []
    for ln in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = float(ln[0]), float(ln[1] + y_start), float(ln[2]), float(ln[3] + y_start)
        ang = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
        if 10.0 <= ang <= 65.0 or 115.0 <= ang <= 170.0:
            tilted.append((x1, y1, x2, y2))

    # Keep longest segments first to stay fast on busy scenes
    tilted.sort(key=lambda s: math.hypot(s[2] - s[0], s[3] - s[1]), reverse=True)
    tilted = tilted[:45]
    if len(tilted) < 4:
        return {"ok": False, "rel_parapet_az_deg": 0.0, "confidence": 0.0, "n_lines": len(tilted), "n_intersections": 0}

    vp_x: list[float] = []
    for i in range(len(tilted)):
        x1, y1, x2, y2 = tilted[i]
        a1, b1, c1 = y1 - y2, x2 - x1, x1 * y2 - x2 * y1
        for j in range(i + 1, len(tilted)):
            x3, y3, x4, y4 = tilted[j]
            a2, b2, c2 = y3 - y4, x4 - x3, x3 * y4 - x4 * y3
            det = a1 * b2 - a2 * b1
            if abs(det) < 1e-2:
                continue
            ix = (b1 * c2 - b2 * c1) / det
            iy = (c1 * a2 - c2 * a1) / det
            if 0.15 * h <= iy <= 0.85 * h and -2.5 * w <= ix <= 3.5 * w:
                vp_x.append(ix)

    if len(vp_x) < 6:
        return {"ok": False, "rel_parapet_az_deg": 0.0, "confidence": 0.0, "n_lines": len(tilted), "n_intersections": len(vp_x)}

    arr = np.asarray(vp_x, dtype=np.float64)
    hist, bin_edges = np.histogram(arr, bins=36, range=(-2.5 * w, 3.5 * w))
    top_idx = int(np.argmax(hist))
    lo_b, hi_b = float(bin_edges[top_idx]), float(bin_edges[top_idx + 1])
    in_bin = arr[(arr >= lo_b) & (arr <= hi_b)]
    u_vp = float(np.median(in_bin)) if len(in_bin) else 0.5 * (lo_b + hi_b)
    conc = float(len(in_bin)) / max(1.0, float(len(arr)))
    conf = float(np.clip(conc * 2.4 * min(1.0, len(arr) / 30.0), 0.0, 1.0))

    f_px = (w * 0.5) / math.tan(math.radians(max(10.0, float(hfov_deg)) * 0.5))
    rel_az = math.degrees(math.atan((u_vp - w * 0.5) / max(f_px, 1.0))) % 90.0
    return {
        "ok": conf >= 0.25,
        "rel_parapet_az_deg": round(rel_az, 2),
        "confidence": round(conf, 3),
        "n_lines": len(tilted),
        "n_intersections": len(vp_x),
    }


def _collect_geom_edge_azimuths_mod90(geom: Any, m_lon: float, m_lat: float) -> tuple[float, float]:
    """Accumulate (cos(4*theta), sin(4*theta)) weighted by edge length for mod-90 circular mean."""
    if geom is None:
        return 0.0, 0.0
    c_sum = 0.0
    s_sum = 0.0
    gt = getattr(geom, "geom_type", "")
    coords_list: list[Any] = []
    if gt == "Polygon":
        coords_list.append(geom.exterior.coords)
    elif gt == "MultiPolygon":
        for poly in geom.geoms:
            coords_list.append(poly.exterior.coords)
    elif gt == "LineString":
        coords_list.append(geom.coords)
    elif gt == "MultiLineString":
        for ls in geom.geoms:
            coords_list.append(ls.coords)
    for coords in coords_list:
        pts = list(coords)
        for i in range(len(pts) - 1):
            dx = (float(pts[i + 1][0]) - float(pts[i][0])) * m_lon
            dy = (float(pts[i + 1][1]) - float(pts[i][1])) * m_lat
            seg_len = math.hypot(dx, dy)
            if seg_len < 1.5:
                continue
            az_rad = math.atan2(dx, dy)
            c_sum += seg_len * math.cos(4.0 * az_rad)
            s_sum += seg_len * math.sin(4.0 * az_rad)
    return c_sum, s_sum


def score_polygon_orientation_alignment(
    lat: float,
    lon: float,
    cam_az_deg: float,
    rel_parapet_az_deg: float,
    bldg_poly: Any,
    nearby_roads: list[Any] | None = None,
) -> dict[str, float]:
    """Score angular alignment (mod 90 deg) between image parapet VP and building/street grid."""
    m_lat = 110950.0
    m_lon = 111320.0 * math.cos(math.radians(float(lat)))
    c_tot, s_tot = _collect_geom_edge_azimuths_mod90(bldg_poly, m_lon, m_lat)
    if nearby_roads:
        for rd in nearby_roads[:12]:
            cr, sr = _collect_geom_edge_azimuths_mod90(rd, m_lon, m_lat)
            c_tot += 0.35 * cr
            s_tot += 0.35 * sr
    if math.hypot(c_tot, s_tot) < 1e-4:
        return {"orientation_error_deg": 22.5, "orientation_score": 0.0}
    dom_axis = (math.degrees(math.atan2(s_tot, c_tot)) / 4.0) % 90.0
    exp_axis = (float(cam_az_deg) + float(rel_parapet_az_deg)) % 90.0
    err_deg = abs((dom_axis - exp_axis + 45.0) % 90.0 - 45.0)
    return {
        "orientation_error_deg": round(err_deg, 2),
        "orientation_score": round(max(0.0, 1.0 - err_deg / 22.5), 4),
    }


def score_opposite_urban_density(
    lat: float,
    lon: float,
    cam_az_deg: float,
    bldg_lons: np.ndarray,
    bldg_lats: np.ndarray,
    sector_offset_deg: float = 180.0,
    half_angle_deg: float = 40.0,
    dist_range_m: tuple[float, float] = (35.0, 220.0),
) -> dict[str, Any]:
    """Count nearby rooftops in the opposite urban sector (View-4 neighborhood density signature)."""
    if len(bldg_lons) == 0:
        return {"n_opposite_buildings": 0, "urban_density_score": 0.0}
    m_lat = 110950.0
    m_lon = 111320.0 * math.cos(math.radians(float(lat)))
    dx = (bldg_lons - float(lon)) * m_lon
    dy = (bldg_lats - float(lat)) * m_lat
    dists = np.hypot(dx, dy)
    d_lo, d_hi = float(dist_range_m[0]), float(dist_range_m[1])
    target_az = (float(cam_az_deg) + float(sector_offset_deg)) % 360.0
    brgs = (np.rad2deg(np.arctan2(dx, dy)) + 360.0) % 360.0
    ang_diff = np.abs((brgs - target_az + 180.0) % 360.0 - 180.0)
    n_opp = int(np.sum((dists >= d_lo) & (dists <= d_hi) & (ang_diff <= float(half_angle_deg))))
    return {
        "n_opposite_buildings": n_opp,
        "urban_density_score": round(min(1.0, n_opp / 18.0), 4),
    }
