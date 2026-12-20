"""Automated Self-Debugging QA Gates & Repair Loop for SinaOSINT v2.

100% global core module (zero region hardcoding).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import pandas as pd

from sina_osint.core.evidential_board import haversine_m
from sina_osint.core.outdoor_classifier import classify_outdoor_exterior


@dataclass
class QACheckResult:
    name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QAReport:
    stage: str
    passed: bool
    checks: list[QACheckResult] = field(default_factory=list)
    repair_hints: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "passed": self.passed,
            "checks": [c.to_dict() for c in self.checks],
            "repair_hints": self.repair_hints,
        }


def audit_terrain_candidates(df: pd.DataFrame, min_sep_m: float = 150.0) -> QAReport:
    """Audit terrain candidates for stratified grade coverage, bilateral canyon, and deduplication."""
    checks: list[QACheckResult] = []
    hints: list[str] = []

    ok_nonempty = df is not None and not df.empty and len(df) >= 15
    checks.append(QACheckResult("min_candidates>=15", ok_nonempty, f"count={0 if df is None else len(df)}"))
    if not ok_nonempty:
        hints.append("Increase search bbox or relax min_grade_pct to retain >= 15 candidates.")
        return QAReport("terrain", False, checks, hints)

    # 1. Stratified grade-band check: [3.0, 6.0) must be > 0%
    grades = df["mean_grade_pct"].astype(float)
    mod_count = int(((grades >= 3.0) & (grades < 6.0)).sum())
    mod_frac = mod_count / len(df)
    ok_strat = mod_count > 0
    checks.append(QACheckResult("moderate_grade_band_3_to_6pct>0", ok_strat, f"{mod_count}/{len(df)} ({mod_frac:.1%})"))
    if not ok_strat:
        hints.append("Enable stratified grade-band quotas across [3.0-5.5), [5.5-8.0), [8.0-12.5].")

    # 2. Bilateral residential canyon enclosure: buildings_left >= 2 AND buildings_right >= 2
    has_bilat_cols = "buildings_left" in df.columns and "buildings_right" in df.columns
    if not has_bilat_cols:
        checks.append(QACheckResult("bilateral_canyon_columns", False, "Missing buildings_left/buildings_right columns"))
        hints.append("Pass buildings_parquet to score_terrain_candidates so bilateral enclosure is computed.")
    else:
        bad_bilat = int(((df["buildings_left"] < 2) | (df["buildings_right"] < 2)).sum())
        ok_bilat = bad_bilat == 0
        checks.append(QACheckResult("bilateral_canyon_>=2_each_side", ok_bilat, f"violations={bad_bilat}/{len(df)}"))
        if not ok_bilat:
            hints.append("Enforce require_bilateral=True (buildings_left>=2 and buildings_right>=2 within 6-22m).")

    # 3. Spatial deduplication (>= min_sep_m)
    coords = list(zip(df["lat"].astype(float), df["lon"].astype(float)))
    dup_pairs = 0
    min_obs_m = float("inf")
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            d = haversine_m(coords[i][0], coords[i][1], coords[j][0], coords[j][1])
            if d < min_obs_m:
                min_obs_m = d
            if d < min_sep_m:
                dup_pairs += 1
    ok_dedup = dup_pairs == 0
    checks.append(
        QACheckResult(
            f"spatial_dedup>={min_sep_m:.0f}m",
            ok_dedup,
            f"violations={dup_pairs}, min_sep_m={min_obs_m if min_obs_m < 1e12 else 0:.1f}",
        )
    )
    if not ok_dedup:
        hints.append(f"Apply greedy spatial deduplication with min_sep_m={min_sep_m}.")

    passed = all(c.passed for c in checks)
    return QAReport("terrain", passed, checks, hints)


def audit_multitemporal_diff(df: pd.DataFrame, sat_meta: dict[str, Any]) -> QAReport:
    """Audit multi-temporal results for real Esri SRC_DATE, shadow masking, and Sentinel-2 NDBI/BSI."""
    checks: list[QACheckResult] = []
    hints: list[str] = []

    src_date = (sat_meta or {}).get("esri_src_date", {}).get("src_date")
    ok_src = src_date is not None and str(src_date).strip() not in ("", "None", "null")
    checks.append(QACheckResult("esri_src_date_logged", ok_src, f"src_date={src_date}"))
    if not ok_src:
        hints.append("Fix query_esri_src_date() to parse DATE (YYYYMMDD) / SRC_DATE2 case-insensitively.")

    has_shadow = df is not None and not df.empty and "shadow_masked_frac" in df.columns
    checks.append(QACheckResult("shadow_masking_present", has_shadow, "shadow_masked_frac in columns" if has_shadow else "missing"))
    if not has_shadow:
        hints.append("Use shadow-free structural diff masking HSV V<65 cast shadows.")

    has_s2 = df is not None and not df.empty and "s2_ndbi_bsi_change" in df.columns
    checks.append(QACheckResult("sentinel2_ndbi_bsi_present", has_s2, "s2_ndbi_bsi_change in columns" if has_s2 else "missing"))
    if not has_s2:
        hints.append("Compute s2_ndbi_bsi_change fused with CDSE Sentinel-2 L2A.")

    ok_var = False
    if df is not None and not df.empty and "right_change_score" in df.columns:
        ok_var = float(df["right_change_score"].std()) > 0.01
    checks.append(QACheckResult("nonzero_change_variance", ok_var, f"std={0.0 if df is None or 'right_change_score' not in df.columns else round(float(df['right_change_score'].std()), 3)}"))
    if not ok_var:
        hints.append("Verify satellite tile fetches succeeded and right_change_score varies across candidates.")

    return QAReport("multitemporal", all(c.passed for c in checks), checks, hints)


def inspect_street_image_quality(image_path: str | Path) -> dict[str, Any]:
    """Compute Laplacian variance, Canny edge density, and uniform-gradient spinner detection."""
    p = Path(image_path)
    if not p.is_file():
        return {"ok": False, "laplacian_var": 0.0, "edge_density": 0.0, "is_uniform_spinner": True, "reason": "missing_file"}
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return {"ok": False, "laplacian_var": 0.0, "edge_density": 0.0, "is_uniform_spinner": True, "reason": "unreadable_image"}

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    edges = cv2.Canny(gray, 60, 150)
    edge_density = float(np.mean(edges > 0))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat_std = float(np.std(hsv[:, :, 1]))

    # Uniform blue/purple loading screen or blank placeholder has very low Laplacian variance & edge density
    is_spinner = (lap_var < 25.0 and edge_density < 0.020) or (edge_density < 0.008 and sat_std < 28.0)
    return {
        "ok": not is_spinner,
        "laplacian_var": round(lap_var, 2),
        "edge_density": round(edge_density, 4),
        "is_uniform_spinner": is_spinner,
        "reason": "uniform_spinner_or_blank" if is_spinner else "textured_street_or_map",
    }


def audit_street_captures(
    peek_results: list[Any],
    facade_results: list[Any],
) -> QAReport:
    """Audit street-level captures and exterior facades with zero-tolerance quality gates.

    Fails if 0 live street captures succeeded (e.g., 403 blackout), if any loading
    spinner is present, if any facade uses a generic city-wide query, or if any
    facade is classified as an indoor room or stock/toy-house graphic.
    """
    checks: list[QACheckResult] = []
    hints: list[str] = []

    if not peek_results:
        checks.append(QACheckResult("has_peek_results", False, "0 peek results"))
        hints.append("Run NeshanJunctionPeeker / multi_provider_street_peek on top candidates.")
        return QAReport("street_captures", False, checks, hints)

    spinner_fails = 0
    snap_fails = 0
    n_ok_360 = 0
    n_missing_360 = 0
    n_403 = 0

    for pr in peek_results:
        d = pr.to_dict() if hasattr(pr, "to_dict") else dict(pr)
        img_p = d.get("crop_path") or d.get("image_path") or ""
        loading_flag = bool(d.get("loading_detected", False))
        q = inspect_street_image_quality(img_p) if img_p else {"ok": False, "is_uniform_spinner": True}

        if d.get("ok"):
            n_ok_360 += 1
            if loading_flag or q["is_uniform_spinner"]:
                spinner_fails += 1
            s_dist = d.get("snapped_dist_m")
            reb = d.get("recomputed_bearing_deg")
            if s_dist is None or float(s_dist) > 150.0 or reb is None:
                snap_fails += 1
        else:
            n_missing_360 += 1
            if "403" in str(d.get("source", "")) or "403" in str(d.get("note", "")):
                n_403 += 1
            if loading_flag:
                spinner_fails += 1

    ok_live_street = n_ok_360 > 0
    checks.append(
        QACheckResult(
            "has_live_street_capture",
            ok_live_street,
            f"ok_street={n_ok_360}/{len(peek_results)}, blocked_403={n_403}",
        )
    )
    if not ok_live_street:
        hints.append(
            "0 live street captures loaded (Sotoon/Neshan 403 or no 360 coverage); "
            "run multi_provider_street_peek (KartaView/Panoramax/Mapillary) and cap board at SHORTLIST."
        )

    ok_spin = spinner_fails == 0
    checks.append(QACheckResult("anti_spinner_gate", ok_spin, f"spinner_failures={spinner_fails}/{len(peek_results)}"))
    if not ok_spin:
        hints.append("Wait for panorama tiles + loading overlay dismissal, or fall back cleanly.")

    ok_snap = snap_fails == 0
    checks.append(QACheckResult("snapped_coord_bearing_valid", ok_snap, f"snap_failures={snap_fails}, ok_360={n_ok_360}"))
    if not ok_snap:
        hints.append("Read back actual snapped (pano_lat, pano_lon) and recompute bearing <= 150m.")

    # Audit exterior facades: reject generic city queries AND indoor/stock images
    facade_dicts = [f.to_dict() if hasattr(f, "to_dict") else dict(f) for f in (facade_results or [])]
    valid_facades = [f for f in facade_dicts if Path(f.get("local_path", "")).is_file()]

    ok_fallback = (n_missing_360 == 0) or (len(valid_facades) > 0)
    checks.append(
        QACheckResult(
            "facade_fallback_when_360_missing",
            ok_fallback,
            f"missing_360={n_missing_360}, valid_facades={len(valid_facades)}",
        )
    )
    if not ok_fallback:
        hints.append("Run divar_neighborhood_photos() with specific neighborhood & require_outdoor=True.")

    if valid_facades:
        generic_names = {"", "تهران", "tehran", "ایران", "iran", "unknown"}
        bad_nb = [
            f.get("neighborhood", "")
            for f in valid_facades
            if str(f.get("neighborhood", "")).strip().lower() in generic_names
        ]
        ok_nb = len(bad_nb) == 0
        checks.append(
            QACheckResult(
                "facade_neighborhood_specific",
                ok_nb,
                f"generic_neighborhood_count={len(bad_nb)}/{len(valid_facades)}",
            )
        )
        if not ok_nb:
            hints.append("Reject generic city-wide queries; require specific district/neighborhood slug.")

        indoor_or_stock = 0
        for f in valid_facades:
            audit = classify_outdoor_exterior(f["local_path"])
            if not audit["is_outdoor_exterior"]:
                indoor_or_stock += 1
        ok_outdoor = indoor_or_stock == 0
        checks.append(
            QACheckResult(
                "facade_outdoor_exterior_gate",
                ok_outdoor,
                f"indoor_or_stock_failures={indoor_or_stock}/{len(valid_facades)}",
            )
        )
        if not ok_outdoor:
            hints.append("Enable require_outdoor=True in divar_neighborhood_photos() to reject indoor/stock photos.")

    return QAReport("street_captures", all(c.passed for c in checks), checks, hints)


def check_and_neutralize_5d_collapse(
    df: pd.DataFrame,
    min_inliers: int = 18,
    min_inlier_ratio: float = 0.25,
    min_std: float = 0.02,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Oracle-free QA guard: neutralize Stage 5D if unverified or collapsed (std < 0.02)."""
    if df is None or df.empty or "llr_5d" not in df.columns:
        return df, {"collapsed": False, "reason": "no_llr_5d"}

    out = df.copy()
    llr_5d = out["llr_5d"].astype(float)
    nz = llr_5d[llr_5d.abs() > 1e-6]
    if nz.empty:
        return out, {"collapsed": False, "reason": "already_neutral"}

    inliers = out["best_geom_inliers"].astype(int) if "best_geom_inliers" in out.columns else pd.Series(0, index=out.index)
    ratios = out["best_inlier_ratio"].astype(float) if "best_inlier_ratio" in out.columns else pd.Series(0.0, index=out.index)
    unverified_mask = (llr_5d > 0.0) & ((inliers < min_inliers) | (ratios < min_inlier_ratio))
    low_var_collapse = len(nz) >= 3 and float(nz.std(ddof=0)) < min_std

    if bool(unverified_mask.any()) or low_var_collapse:
        reason = (
            f"low_var_collapse(std={float(nz.std(ddof=0)):.4f}<{min_std})"
            if low_var_collapse
            else f"unverified_5d_rows={int(unverified_mask.sum())}"
        )
        if low_var_collapse:
            out["llr_5d"] = 0.0
        else:
            out.loc[unverified_mask, "llr_5d"] = 0.0

        if "stage5_total_llr" in out.columns:
            llr_cols = [c for c in ("llr_prior", "llr_5a", "llr_5b", "llr_5c", "llr_5d", "llr_5e") if c in out.columns]
            if llr_cols:
                tot = out[llr_cols].astype(float).sum(axis=1)
                out["stage5_total_llr"] = np.round(tot, 4)
                out["stage5_score"] = np.round(1.0 / (1.0 + np.exp(-np.clip(tot, -20.0, 20.0))), 4)
                out = out.sort_values("stage5_score", ascending=False).reset_index(drop=True)
                out["stage5_rank"] = np.arange(1, len(out) + 1)
                if "pre_stage5_rank" in out.columns:
                    out["rank_delta"] = out["pre_stage5_rank"].astype(int) - out["stage5_rank"].astype(int)
        return out, {"collapsed": True, "reason": reason}

    return out, {"collapsed": False, "reason": "verified_and_discriminating"}


def audit_stage5_finalists(
    finalists_df: pd.DataFrame,
    pivot_results: dict[str, dict[str, Any]] | None = None,
    board_verdict: dict[str, Any] | None = None,
) -> QAReport:
    """Audit Stage 5 Top-10 finalists: parcel footprints, summer ExG strips, 0 indoor leaks, honest PINPOINT."""
    checks: list[QACheckResult] = []
    hints: list[str] = []

    if finalists_df is None or finalists_df.empty:
        checks.append(QACheckResult("stage5_nonempty", False, "0 finalists"))
        hints.append("Run rank_stage5_finalists on non-empty Stage 4 Top-10.")
        return QAReport("stage5_finalists", False, checks, hints)

    # 1. Non-empty parcel footprints across finalists
    has_parcel_cols = "n_right_parcels" in finalists_df.columns and "n_left_parcels" in finalists_df.columns
    if has_parcel_cols:
        total_parcels = int(finalists_df["n_right_parcels"].sum() + finalists_df["n_left_parcels"].sum())
        ok_parcels = total_parcels > 0
        checks.append(QACheckResult("non_empty_parcel_footprints", ok_parcels, f"total_parcels={total_parcels}"))
    else:
        ok_parcels = False
        checks.append(QACheckResult("non_empty_parcel_footprints", False, "missing n_right_parcels/n_left_parcels"))
    if not ok_parcels:
        hints.append("Ensure buildings_parquet is passed to score_parcel_level_construction.")

    # 2. Valid summer ExG canopy strips (finite & non-negative)
    has_exg = "canopy_left_edge" in finalists_df.columns and "canopy_right_edge" in finalists_df.columns
    if has_exg:
        cl = finalists_df["canopy_left_edge"].astype(float)
        cr = finalists_df["canopy_right_edge"].astype(float)
        ok_exg = bool(np.all(np.isfinite(cl)) and np.all(np.isfinite(cr)) and (cl.max() > 0 or cr.max() > 0))
        checks.append(QACheckResult("valid_summer_exg_strips", ok_exg, f"max_L={cl.max():.3f}, max_R={cr.max():.3f}"))
    else:
        ok_exg = False
        checks.append(QACheckResult("valid_summer_exg_strips", False, "missing canopy_left_edge/canopy_right_edge"))
    if not ok_exg:
        hints.append("Check leaf-on satellite patch fetching for 3-10m ExG strips.")

    # 3. Zero indoor/stock classifier leaks across all Stage 5 pivot photos
    indoor_leaks = 0
    checked_photos = 0
    for fid_info in (pivot_results or {}).values():
        for ph in fid_info.get("matched_photos") or []:
            lp = ph.get("local_path", "")
            if lp and Path(lp).is_file():
                checked_photos += 1
                if not classify_outdoor_exterior(lp)["is_outdoor_exterior"]:
                    indoor_leaks += 1
    ok_no_leaks = indoor_leaks == 0
    checks.append(QACheckResult("zero_indoor_classifier_leaks", ok_no_leaks, f"leaks={indoor_leaks}/{checked_photos}"))
    if not ok_no_leaks:
        hints.append("Filter all Stage 5 Divar/Balad/street photos through classify_outdoor_exterior().")

    # 4. Anti-collapse 5D geometric RANSAC gate
    ok_5d = True
    detail_5d = "llr_5d=0.0 (honest neutral)"
    if "llr_5d" in finalists_df.columns:
        nz = finalists_df[finalists_df["llr_5d"].astype(float).abs() > 1e-6]
        if not nz.empty:
            inliers = nz["best_geom_inliers"].astype(int) if "best_geom_inliers" in nz.columns else pd.Series(0, index=nz.index)
            ratios = nz["best_inlier_ratio"].astype(float) if "best_inlier_ratio" in nz.columns else pd.Series(0.0, index=nz.index)
            bad_geom = int(((inliers < 18) | (ratios < 0.25)).sum())
            low_std = len(nz) >= 3 and float(nz["llr_5d"].astype(float).std(ddof=0)) < 0.02
            ok_5d = (bad_geom == 0) and (not low_std)
            detail_5d = f"nonzero={len(nz)}, bad_geom={bad_geom}, std={float(nz['llr_5d'].astype(float).std(ddof=0)):.4f}"
    checks.append(QACheckResult("anti_collapse_5d_gate", ok_5d, detail_5d))
    if not ok_5d:
        hints.append("Run check_and_neutralize_5d_collapse() and require inliers>=18 and inlier_ratio>=0.25.")

    # 5. Honest EvidentialBoard PINPOINT gating
    ok_board = True
    board_detail = "no_board_supplied"
    if board_verdict is not None:
        dec = str(board_verdict.get("decision", ""))
        n_sv = int(board_verdict.get("n_street_verified", 0))
        road_tier = str((board_verdict.get("confidence_tiers") or {}).get("Road", "Low"))
        if dec == "PINPOINT" and (n_sv == 0 or road_tier in ("Low", "Abstain")):
            ok_board = False
        board_detail = f"decision={dec}, n_street_verified={n_sv}, Road={road_tier}"
    checks.append(QACheckResult("honest_pinpoint_gating", ok_board, board_detail))
    if not ok_board:
        hints.append("Never emit PINPOINT when n_street_verified==0 or Road==Low.")

    return QAReport("stage5_finalists", all(c.passed for c in checks), checks, hints)


def run_with_qa_repair(
    stage_fn: Callable[[int, list[str]], Any],
    audit_fn: Callable[[Any], QAReport],
    max_cycles: int = 3,
) -> tuple[Any, QAReport, list[dict[str, Any]]]:
    """Run a pipeline stage with up to max_cycles self-healing QA repair iterations."""
    history: list[dict[str, Any]] = []
    hints: list[str] = []
    result = None
    report = QAReport("unknown", False)
    for cycle in range(1, max_cycles + 1):
        result = stage_fn(cycle, hints)
        report = audit_fn(result)
        history.append({"cycle": cycle, **report.to_dict()})
        if report.passed:
            return result, report, history
        hints = list(report.repair_hints)
    return result, report, history
