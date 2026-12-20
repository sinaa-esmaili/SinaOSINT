"""Unified end-to-end auto geolocation pipeline for SinaOSINT v6.4.0.

100% global core module:
- ZERO oracle / ground-truth reads or imports.
- ZERO hardcoded city coordinates.
- Resilient HTTP helper with exponential backoff & certifi SSL.
- Always emits calibrated `result.json` and `top3.csv` (with GMaps/Neshan/Balad URLs).
"""

from __future__ import annotations

import csv
import gc
import math
import os
from pathlib import Path
import time
from typing import Any

import certifi
import requests

import sina_osint
from sina_osint.adapters import get_region_adapter
from sina_osint.core.board_verdict import (
    _annotate_cross_modal_agreement,
    _compute_degradation_penalty,
    _estimate_mc_radius_m,
    _evaluate_board_verdict as _bv_evaluate_board_verdict,
    _sanitize_decision_label,
    _visual_prior_to_candidates,
    _visual_v2v_to_candidates,
    make_map_links,
)
from sina_osint.core.camera_metrology import detect_horizon_from_verticals  # noqa: F401
from sina_osint.core.evidential_board import EvidentialBoard, haversine_m  # noqa: F401
from sina_osint.core.ranker import spatial_nms_top_k  # noqa: F401
from sina_osint.core.scene_router import route_scene
from sina_osint.core.urban_basin_dem import run_urban_basin_dem_v2  # noqa: F401


def _evaluate_board_verdict(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Facade wrapper preserving monkeypatching of `auto_pipeline.EvidentialBoard`."""
    kwargs.setdefault("board_cls", EvidentialBoard)
    return _bv_evaluate_board_verdict(*args, **kwargs)

os.environ.setdefault("GEO_DEVICE", "cpu")
os.environ.setdefault("SSL_CERT_FILE", certifi.where())


_IMAGE_EXTS: set[str] = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_SKIP_DIR_PREFIXES: tuple[str, ...] = ("auto_", "run_out", "checkpoints", "logs", "scripts")
_ARTIFACT_SUFFIXES: tuple[str, ...] = (
    "_resection.png",
    "_horizon.png",
    "_fusion_map.png",
    "_pregate.png",
    "_contact_sheet.png",
    "_overlay.png",
    "_heatmap.png",
    "_debug.png",
)
_ARTIFACT_NAMES: set[str] = {
    "00_city_pregate.png",
    "top3.csv",
    "result.json",
    "chain_of_custody.json",
}


def is_generated_artifact(path: Path) -> bool:
    """Return True if `path` looks like a generated diagnostic/contact-sheet output."""
    name_l = path.name.lower()
    if name_l in _ARTIFACT_NAMES:
        return True
    if any(name_l.endswith(suf) for suf in _ARTIFACT_SUFFIXES):
        return True
    return False


def filter_input_media_paths(inputs: list[Path]) -> list[Path]:
    """Expand directories and keep ONLY genuine input images, skipping generated artifacts."""
    out: list[Path] = []
    seen: set[Path] = set()
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            root_resolved = p.resolve()
            for child in sorted(p.iterdir()):
                if child.is_dir():
                    if any(child.name.lower().startswith(pref) for pref in _SKIP_DIR_PREFIXES):
                        continue
                    continue
                if child.suffix.lower() not in _IMAGE_EXTS:
                    continue
                if is_generated_artifact(child):
                    continue
                rp = child.resolve()
                if child.is_symlink() and not rp.is_relative_to(root_resolved):
                    continue
                if not rp.is_file():
                    continue
                if rp not in seen:
                    seen.add(rp)
                    out.append(child)
        elif p.is_file():
            if p.suffix.lower() not in _IMAGE_EXTS:
                continue
            if is_generated_artifact(p):
                continue
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                out.append(p)
    return out


def http_get_with_retry(
    url: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 12.0,
    max_retries: int = 3,
    backoff_s: float = 1.0,
) -> requests.Response:
    """Resilient HTTP GET using certifi CA bundle and exponential backoff on 429/5xx."""
    hdrs = {"User-Agent": f"SinaOSINT/{sina_osint.__version__} (+https://github.com/sina-osint/sina-osint; research geolocation)"}
    if headers:
        hdrs.update(headers)
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(
                url,
                params=params,
                headers=hdrs,
                timeout=timeout,
                verify=certifi.where(),
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                if attempt < max_retries:
                    time.sleep(backoff_s * (2 ** (attempt - 1)))
                    continue
            return resp
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(backoff_s * (2 ** (attempt - 1)))
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"HTTP GET failed for {url}")


def _collect_ocr_items(routing: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in routing.get("results", []):
        sig = r.get("signage") or {}
        if not sig.get("ok"):
            continue
        for it in sig.get("items", []):
            norm = str(it.get("normalized", "")).strip()
            if not norm or norm.lower() in seen:
                continue
            seen.add(norm.lower())
            items.append(it)
    return items


def _format_bbox_around(lat: float, lon: float, half_deg: float = 0.45) -> str:
    """Format a valid west,south,east,north bbox around (lat, lon) without antimeridian inversion."""
    lon_w = ((float(lon) + 180.0) % 360.0) - 180.0
    lat_c = max(-90.0, min(90.0, float(lat)))
    hd = max(0.01, float(half_deg))
    s = max(-90.0, lat_c - hd)
    n = min(90.0, lat_c + hd)
    if lon_w - hd < -180.0:
        w = -180.0
        e = min(180.0, lon_w + hd)
    elif lon_w + hd > 180.0:
        w = max(-180.0, lon_w - hd)
        e = 180.0
    else:
        w = lon_w - hd
        e = lon_w + hd
    if w >= e:
        w, e = max(-180.0, lon_w - 0.1), min(180.0, lon_w + 0.1)
    return f"{w:.4f},{s:.4f},{e:.4f},{n:.4f}"


def _sanitize_json_value(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def _write_outputs(out_dir: Path, result: dict[str, Any]) -> None:
    import json

    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "result.json"
    safe = _sanitize_json_value(result)
    res_path.write_text(
        json.dumps(safe, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    csv_path = out_dir / "top3.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "lat", "lon", "posterior_prob", "label", "source", "gmaps", "neshan", "balad"])
        for i, h in enumerate(result.get("top3", []), start=1):
            links = h.get("links") or make_map_links(float(h["lat"]), float(h["lon"]))
            w.writerow([
                i,
                f"{float(h['lat']):.6f}",
                f"{float(h['lon']):.6f}",
                f"{float(h.get('posterior_prob', 0.0)):.4f}",
                h.get("label", ""),
                h.get("source", ""),
                links["gmaps"],
                links["neshan"],
                links["balad"],
            ])


def run_auto_geolocation(
    inputs: list[Path],
    out_dir: Path,
    region: str = "global",
    city: str | None = None,
    bbox: str | None = None,
    run_ocr: bool = True,
    top_k: int = 300,
    enable_network: bool = True,
    enable_visual_prior: bool = True,
    enable_synthetic_grid: bool = False,
) -> dict[str, Any]:
    """Execute the full blind `--mode auto` geolocation pipeline end-to-end."""
    t0 = time.monotonic()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    case_id = out_dir.name

    inputs = filter_input_media_paths([Path(p) for p in inputs])
    media_paths = [str(p) for p in inputs if Path(p).is_file()]
    if not media_paths:
        res = {
            "version": sina_osint.__version__,
            "case_id": case_id,
            "region": region,
            "scene_type": "low_signal_unsolvable",
            "verdict": "ABSTAIN",
            "abstain_reason": "no_valid_input_media",
            "n_ocr_hits": 0,
            "ocr_texts": [],
            "visual_prior": {"ok": False, "backend": "skipped"},
            "self_diagnostics": {"flags": [], "recovery_actions": [], "recovered": False},
            "top3": [],
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
        _write_outputs(out_dir, res)
        return res

    routing = route_scene(inputs, run_ocr=run_ocr)
    primary = str(routing.get("primary_scene_type", "low_signal_unsolvable"))
    ocr_items = _collect_ocr_items(routing)
    degradation = _compute_degradation_penalty(routing)
    adapter = get_region_adapter(region)

    # Select best valid non-decoy image & matching mask for single-photo prior/recovery/horizon (RT-13)
    valid_entries = [
        r
        for r in routing.get("results", [])
        if r.get("ok") and r.get("scene_type") != "low_signal_unsolvable" and Path(str(r["source"])).is_file()
    ]
    best_entry = valid_entries[0] if valid_entries else (routing["results"][0] if routing.get("results") else None)
    primary_img_path = Path(str(best_entry["source"])) if best_entry else Path(inputs[0])
    primary_bg_mask = best_entry.get("background_mask") if best_entry else None

    # Strip large ndarray masks before serialization
    scene_summaries = []
    for r in routing.get("results", []):
        cs = r.get("clip_scene") or {}
        scene_summaries.append(
            {
                "source": Path(str(r.get("source", ""))).name,
                "scene_type": r.get("scene_type"),
                "clip_top_class": cs.get("top_class"),
                "clip_top_prob": cs.get("top_prob"),
                "is_outdoor_exterior": r.get("is_outdoor_exterior"),
                "sky_frac_bg": r.get("sky_frac_bg"),
                "bg_edge_density": r.get("bg_edge_density"),
                "quality": r.get("quality"),
                "selfie": r.get("selfie"),
                "cue_weights": r.get("cue_weights"),
                "horizon_ok": bool((r.get("horizon") or {}).get("ok", False)),
            }
        )

    candidates: list[dict[str, Any]] = []
    ocr_candidates: list[dict[str, Any]] = []
    abstain_override: str | None = None
    diagnostics: dict[str, Any] = {
        "network_enabled": enable_network,
        "region_adapter": {
            "requested": region,
            "resolved": getattr(adapter, "region_code", "global"),
            "top_k": int(top_k),
        },
    }
    visual_prior: dict[str, Any] = {"ok": False, "backend": "skipped", "is_high_entropy": True, "clusters": []}
    visual_v2v: dict[str, Any] = {"ok": False, "n_indexed": 0, "confident": False, "top1_sim": 0.0, "v2v_margin": 0.0, "clusters": []}
    self_diag_out: dict[str, Any] = {"flags": [], "recovery_actions": [], "recovered": False}
    conflict_penalty = False
    terrain_veto = False

    if primary == "low_signal_unsolvable":
        abstain_override = "low_signal_unsolvable_scene"
    else:
        # Stage 0: Global Visual Geolocation Prior (GeoCLIP ViT-L/14 ONNX, CPU-only)
        if enable_visual_prior:
            try:
                from sina_osint.core.visual_prior import (
                    predict_visual_prior,
                    predict_visual_prior_ensemble,
                )

                valid_paths = [Path(str(r["source"])) for r in valid_entries]
                if len(valid_paths) >= 2:
                    vp_weights = [
                        max(0.25, 1.0 - float((r.get("selfie") or {}).get("occlusion_fraction", 0.0)))
                        for r in valid_entries
                    ]
                    visual_prior = predict_visual_prior_ensemble(
                        valid_paths,
                        weights=vp_weights,
                        top_k=5,
                        enable_synthetic_grid=enable_synthetic_grid,
                        return_embedding=True,
                    )
                else:
                    visual_prior = predict_visual_prior(
                        primary_img_path,
                        top_k=5,
                        background_mask=primary_bg_mask,
                        enable_synthetic_grid=enable_synthetic_grid,
                        return_embedding=True,
                    )
            except Exception as exc:
                visual_prior = {"ok": False, "backend": f"error:{type(exc).__name__}", "is_high_entropy": True, "clusters": []}

        # Stage 0b: Vision-to-Vision Geotagged Reference Index lookup (reuses Stage 0 GeoCLIP embedding)
        vp_emb = visual_prior.pop("_embedding", None)
        if vp_emb is not None and enable_visual_prior:
            try:
                from sina_osint.core.visual_index import query_visual_reference_index

                visual_v2v = query_visual_reference_index(vp_emb, top_k=20, cluster_radius_km=1.0)
                diagnostics["visual_v2v"] = {
                    k: v for k, v in visual_v2v.items() if k not in ("clusters", "top_matches")
                }
            except Exception as exc:
                visual_v2v = {
                    "ok": False,
                    "error": type(exc).__name__,
                    "confident": False,
                    "top1_sim": 0.0,
                    "v2v_margin": 0.0,
                    "clusters": [],
                }

        # Hook 1: Multi-script OCR entity grounding via Nominatim (scoped to tight VP bbox if available)
        vp_derived_bbox = False
        if ocr_items and enable_network:
            try:
                from sina_osint.core.entity_grounder import ground_ocr_entities

                eff_bbox = bbox
                rc_info: dict[str, Any] = {"ok": False}
                if not eff_bbox and not city:
                    try:
                        from sina_osint.core.regional_cues import extract_regional_cues

                        rc_info = extract_regional_cues(ocr_items)
                        diagnostics["regional_cues"] = rc_info
                        if rc_info.get("ok") and rc_info.get("bbox"):
                            eff_bbox = str(rc_info["bbox"])
                    except Exception:
                        pass
                vp_c = (visual_prior or {}).get("clusters") or []
                if (
                    not eff_bbox
                    and not city
                    and vp_c
                    and not bool((visual_prior or {}).get("is_high_entropy", True))
                    and float((visual_prior or {}).get("spatial_dispersion_km", 9999.0)) <= 50.0
                    and float((visual_prior or {}).get("top1_cluster_prob", 0.0)) >= 0.50
                    and float((visual_prior or {}).get("peak_sim", 0.0)) >= 0.30
                ):
                    c_la, c_lo = float(vp_c[0]["lat"]), float(vp_c[0]["lon"])
                    eff_bbox = _format_bbox_around(c_la, c_lo, half_deg=0.45)
                    vp_derived_bbox = True

                g_out = ground_ocr_entities(ocr_items, city=city, bbox=eff_bbox, max_queries=5)
                ocr_candidates = [dict(c) for c in g_out.get("candidates", [])]
                if vp_derived_bbox:
                    for c in ocr_candidates:
                        c["vp_derived_bbox"] = True
                diagnostics["entity_grounding"] = {
                    "n_queries": g_out.get("n_queries", 0),
                    "n_raw_hits": g_out.get("n_raw_hits", 0),
                    "n_clusters": g_out.get("n_clusters", 0),
                    "errors": g_out.get("errors", [])[:3],
                }
            except ImportError:
                diagnostics["entity_grounding"] = {"status": "not_installed_yet"}
            except Exception as exc:
                diagnostics["entity_grounding"] = {"status": "error", "error": str(exc)[:120]}

        # Runtime Self-Diagnostics & Bounded Adaptive Recovery
        try:
            from sina_osint.core.self_diagnostics import diagnose_pipeline_state, run_adaptive_recovery

            flags = diagnose_pipeline_state(
                scene_type=primary,
                ocr_items=ocr_items,
                degradation=degradation,
                visual_prior=visual_prior,
                entity_diag=diagnostics.get("entity_grounding"),
                ocr_candidates=ocr_candidates,
                visual_v2v=visual_v2v,
            )
            rec_out = run_adaptive_recovery(
                img_path=primary_img_path,
                scene_type=primary,
                flags=flags,
                ocr_items=ocr_items,
                visual_prior=visual_prior,
                ocr_candidates=ocr_candidates,
                background_mask=primary_bg_mask,
                city=city,
                bbox=bbox,
                enable_network=enable_network,
                enable_visual_prior=enable_visual_prior,
                run_ocr=run_ocr,
            )
            ocr_items = rec_out["ocr_items"]
            if rec_out["visual_prior"] is not None:
                visual_prior = rec_out["visual_prior"]
            ocr_candidates = rec_out["ocr_candidates"]
            conflict_penalty = bool(rec_out.get("conflict_penalty", False))
            self_diag_out = {
                "flags": rec_out["flags"],
                "recovery_actions": rec_out["recovery_actions"],
                "recovered": bool(rec_out["recovered"]),
            }
        except Exception as exc:
            self_diag_out = {"flags": [], "recovery_actions": [f"diag_err:{type(exc).__name__}"], "recovered": False}

        # Cross-modal agreement boost (OCR within 35 km of independent low-entropy Visual Prior)
        _annotate_cross_modal_agreement(
            ocr_candidates, visual_prior, agree_km=35.0, vp_derived_bbox=vp_derived_bbox
        )
        candidates.extend(ocr_candidates)

        # Hook 2: Horizon profile + regional FABDEM relief consistency
        if primary in ("mountain_rural_horizon", "rooftop_panoramic"):
            try:
                from sina_osint.core.horizon_matcher import analyze_horizon_scene

                h_out = analyze_horizon_scene(
                    primary_img_path,
                    city=city,
                    bbox=bbox,
                    ocr_candidates=ocr_candidates,
                    visual_prior=visual_prior,
                    enable_network=enable_network,
                )
                h_summary = h_out.get("summary", {}) or {}
                diagnostics["horizon"] = h_summary
                if h_summary.get("terrain_consistent") is False:
                    terrain_veto = True
                if h_out.get("candidates"):
                    candidates.extend(h_out["candidates"])
            except ImportError:
                diagnostics["horizon"] = {"status": "not_installed_yet"}
            except Exception as exc:
                diagnostics["horizon"] = {"status": "error", "error": str(exc)[:120]}

        # Hook 2b: Automated Mode B rooftop DEM resection bridge (RT-16 / v6.1.0)
        if primary == "rooftop_panoramic" and valid_entries:
            try:
                from sina_osint.core.mode_b_auto import run_auto_mode_b_rooftop_resection

                mb_out = run_auto_mode_b_rooftop_resection(
                    valid_entries=valid_entries,
                    visual_prior=visual_prior,
                    out_dir=out_dir,
                    bbox=bbox,
                    top_k=top_k,
                    enable_network=enable_network,
                )
                diagnostics["mode_b_metrology"] = {
                    k: v for k, v in mb_out.items() if k != "candidates"
                }
                if mb_out.get("candidates"):
                    candidates.extend(mb_out["candidates"])
            except Exception as exc:
                diagnostics["mode_b_metrology"] = {"ok": False, "error": type(exc).__name__}

        # Hook 3: Visual-prior-guided regional OSM landmark snap (when no OCR hit)
        landmark_snap: list[dict[str, Any]] = []
        if (
            not ocr_candidates
            and enable_network
            and visual_prior.get("ok")
            and not visual_prior.get("is_high_entropy", True)
            and float(visual_prior.get("spatial_dispersion_km", 9999.0)) <= 120.0
            and primary in ("street_level", "rooftop_panoramic", "selfie_with_background")
        ):
            try:
                from sina_osint.core.entity_grounder import query_regional_landmarks

                c0 = visual_prior["clusters"][0]
                landmark_snap = query_regional_landmarks(float(c0["lat"]), float(c0["lon"]), radius_m=3000, limit=3)
                diagnostics["regional_landmarks"] = {"count": len(landmark_snap)}
            except Exception as exc:
                diagnostics["regional_landmarks"] = {"error": type(exc).__name__}

        # Add visual-prior and verified V2V reference-index candidates and rank by non-ambiguity, score, and clue count
        vp_cands = _visual_prior_to_candidates(visual_prior, landmark_snap=landmark_snap)
        v2v_cands = _visual_v2v_to_candidates(visual_v2v, degradation=degradation, scene_type=primary)
        candidates = candidates + v2v_cands + vp_cands
        candidates.sort(
            key=lambda c: (
                not bool(c.get("ambiguous", False)),
                float(c.get("score", 0.0)),
                int(c.get("n_clues", 1)),
            ),
            reverse=True,
        )

        if not candidates and abstain_override is None:
            if primary == "mountain_rural_horizon" and not city and not bbox:
                abstain_override = "unconstrained_global_horizon"
            else:
                abstain_override = "no_unique_geographic_anchor"

    verdict_pack = _evaluate_board_verdict(
        case_id=case_id,
        media_paths=media_paths,
        candidates=candidates,
        degradation=degradation,
        scene_type=primary,
        abstain_override=abstain_override,
        visual_prior=visual_prior,
        visual_v2v=visual_v2v,
        conflict_penalty=conflict_penalty,
        terrain_veto=terrain_veto,
    )

    vp_summary = {
        "ok": bool(visual_prior.get("ok", False)),
        "backend": str(visual_prior.get("backend", "skipped")),
        "top1_cluster_prob": visual_prior.get("top1_cluster_prob", 0.0),
        "top1_density_norm_prob": visual_prior.get("top1_density_norm_prob", 0.0),
        "top1_local_gallery_density": visual_prior.get("top1_local_gallery_density", 0),
        "peak_sim": visual_prior.get("peak_sim", 0.0),
        "entropy_norm": visual_prior.get("entropy_norm", 1.0),
        "spatial_dispersion_km": visual_prior.get("spatial_dispersion_km", 9999.0),
        "confidence": visual_prior.get("confidence", 0.0),
        "is_high_entropy": bool(visual_prior.get("is_high_entropy", True)),
        "n_clusters": len(visual_prior.get("clusters") or []),
    }

    result = {
        "version": sina_osint.__version__,
        "case_id": case_id,
        "region": region,
        "primary_scene_type": primary,
        "scene_type": primary,
        "recommended_extractors": routing.get("recommended_extractors", []),
        "degradation": degradation,
        "n_ocr_hits": len(ocr_items),
        "ocr_texts": [
            {
                "text": it.get("text", ""),
                "normalized": it.get("normalized", ""),
                "score": it.get("score", 0.0),
                "engine": it.get("engine", ""),
            }
            for it in ocr_items[:20]
        ],
        "visual_prior": vp_summary,
        "visual_v2v": {
            "ok": bool(visual_v2v.get("ok", False)),
            "n_indexed": int(visual_v2v.get("n_indexed", 0)),
            "packs": list(visual_v2v.get("packs") or []),
            "top1_sim": float(visual_v2v.get("top1_sim", 0.0)),
            "runner_up_sim": float(visual_v2v.get("runner_up_sim", 0.0)),
            "v2v_margin": float(visual_v2v.get("v2v_margin", 0.0)),
            "cluster_size": int(visual_v2v.get("cluster_size", 0)),
            "cluster_spread_m": float(visual_v2v.get("cluster_spread_m", 9999.0)),
            "confident": bool(visual_v2v.get("confident", False)),
        },
        "self_diagnostics": self_diag_out,
        "scenes": scene_summaries,
        "diagnostics": diagnostics,
        "elapsed_s": round(time.monotonic() - t0, 2),
        **verdict_pack,
    }
    _write_outputs(out_dir, result)
    gc.collect()
    return result
