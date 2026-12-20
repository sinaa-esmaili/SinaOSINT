"""Board verdict, candidate conversion, and cross-modal calibration helpers (100% global core module).

Extracted from `auto_pipeline.py` for clean stage boundaries while preserving full
backward compatibility via Facade re-exports.
"""

from __future__ import annotations

import math
from typing import Any

from sina_osint.core.evidential_board import EvidentialBoard, haversine_m
from sina_osint.core.ranker import spatial_nms_top_k


def make_map_links(lat: float, lon: float) -> dict[str, str]:
    """Generate clickable Google Maps, Neshan, and Balad verification links."""
    la, lo = float(lat), float(lon)
    return {
        "gmaps": f"https://www.google.com/maps?q={la:.6f},{lo:.6f}",
        "neshan": f"https://neshan.org/maps/@{la:.6f},{lo:.6f},18z",
        "balad": f"https://balad.ir/maps?latitude={la:.6f}&longitude={lo:.6f}#18/{la:.6f}/{lo:.6f}",
    }


def _estimate_mc_radius_m(candidates: list[dict[str, Any]]) -> float:
    """Estimate spatial uncertainty (m) as member spread of the winning cluster (never competitor distance)."""
    if not candidates:
        return 99999.0
    p0 = candidates[0]
    for key in ("member_spread_m", "sub_radius_m"):
        val = p0.get(key)
        if val is not None:
            try:
                f = float(val)
                if math.isfinite(f) and f > 0.0:
                    return round(f, 1)
            except (TypeError, ValueError):
                pass
    # Posterior-weighted spread of co-located members within 1.5 km of winning peak
    p0_la, p0_lo = float(p0["lat"]), float(p0["lon"])
    member_dists: list[tuple[float, float]] = []
    for c in candidates[1:]:
        d = haversine_m(p0_la, p0_lo, float(c["lat"]), float(c["lon"]))
        if d <= 1500.0:
            w = max(0.05, float(c.get("score", 0.1)))
            member_dists.append((d, w))
    if member_dists:
        w_sum = sum(w for _, w in member_dists) or 1.0
        spread = sum(d * w for d, w in member_dists) / w_sum
        return round(max(120.0, float(spread)), 1)
    n_clues = int(p0.get("n_clues", 1))
    if p0.get("ambiguous", False):
        return 2500.0
    if n_clues >= 2 or p0.get("cross_modal_agreed"):
        return 120.0
    if p0.get("source") in ("nominatim", "overpass", "overpass_landmark"):
        return 250.0
    return 1200.0


def _sanitize_decision_label(raw_decision: str) -> str:
    d = (raw_decision or "ABSTAIN").strip().upper()
    if d in ("PINPOINT", "EXACT", "SHORTLIST", "ABSTAIN"):
        return d
    return "ABSTAIN"


def _compute_degradation_penalty(routing: dict[str, Any]) -> dict[str, Any]:
    """Summarize blur, JPEG blockiness, and occlusion penalties across inputs."""
    max_occ = 0.0
    max_block = 1.0
    heavy_blur = False
    mod_blur = False
    for r in routing.get("results", []):
        if not r.get("ok", True):
            continue
        q = r.get("quality") or {}
        sf = r.get("selfie") or {}
        max_occ = max(max_occ, float(sf.get("occlusion_fraction", 0.0)))
        max_block = max(max_block, float(q.get("jpeg_blockiness", 1.0)))
        bl = str(q.get("blur_level", "sharp"))
        if bl == "heavy_blur":
            heavy_blur = True
        elif bl == "moderate_blur":
            mod_blur = True

    lr_scale = 1.0
    if heavy_blur:
        lr_scale *= 0.45
    elif mod_blur:
        lr_scale *= 0.72
    if max_block >= 1.35:
        lr_scale *= 0.70
    if max_occ >= 0.45:
        lr_scale *= 0.60
    elif max_occ >= 0.20:
        lr_scale *= 0.80

    return {
        "lr_scale": round(max(0.20, lr_scale), 3),
        "heavy_blur": heavy_blur,
        "moderate_blur": mod_blur,
        "max_blockiness": round(max_block, 3),
        "max_occlusion": round(max_occ, 4),
    }


def _evaluate_board_verdict(
    case_id: str,
    media_paths: list[str],
    candidates: list[dict[str, Any]],
    degradation: dict[str, Any],
    scene_type: str,
    abstain_override: str | None = None,
    visual_prior: dict[str, Any] | None = None,
    visual_v2v: dict[str, Any] | None = None,
    conflict_penalty: bool = False,
    terrain_veto: bool = False,
    board_cls: type[EvidentialBoard] | None = None,
) -> dict[str, Any]:
    if abstain_override or not candidates:
        return {
            "verdict": "ABSTAIN",
            "abstain_reason": abstain_override or "no_grounded_candidates",
            "max_share": 0.0,
            "mc_radius_m": 99999.0,
            "n_landmark_verified": 0,
            "n_street_verified": 0,
            "top3": [],
        }

    # Unified candidate ordering so max_share, top3, and EvidentialBoard winner agree (RTO-05)
    def _safe_score(c: dict[str, Any]) -> float:
        try:
            v = float(c.get("score", 0.0))
            return v if math.isfinite(v) else -1.0
        except (TypeError, ValueError):
            return -1.0

    ordered = sorted(
        candidates,
        key=lambda c: (not bool(c.get("ambiguous", False)), _safe_score(c), int(c.get("n_clues", 1))),
        reverse=True,
    )
    top_cands = ordered[:10]
    mc_radius_m = _estimate_mc_radius_m(top_cands)

    # Softmax normalized probabilities from raw scores (calibrated inverse temperature)
    scores = [max(0.0, _safe_score(c)) for c in top_cands]
    mx = max(scores) if scores else 0.0
    exps = [math.exp(min(30.0, (s - mx) * 6.0)) for s in scores]
    z = sum(exps) or 1.0
    probs = [e / z for e in exps]
    max_share = float(probs[0]) if probs else 0.0

    # Spatially distinct Top-3 hypotheses via greedy spatial NMS (RT-20)
    nms_top3 = spatial_nms_top_k(
        top_cands,
        k=3,
        min_sep_m=150.0,
        score_key="score",
        higher_is_better=True,
        temperature=1.0 / 6.0,
    )
    top3: list[dict[str, Any]] = []
    for h in nms_top3:
        la, lo = float(h["lat"]), float(h["lon"])
        meta = h.get("meta") or {}
        top3.append(
            {
                "lat": round(la, 6),
                "lon": round(lo, 6),
                "posterior_prob": round(float(h.get("posterior_prob", 0.0)), 4),
                "label": str(meta.get("label", "")),
                "source": str(meta.get("source", "")),
                "n_clues": int(meta.get("n_clues", 1)),
                "links": make_map_links(la, lo),
            }
        )

    best = top_cands[0]
    best_score = float(best.get("score", 0.0))
    best_ambig = bool(best.get("ambiguous", False))
    best_n_clues = int(best.get("n_clues", 1))
    best_src = str(best.get("source", ""))

    # Strict calibration rule: unanchored single generic match must ABSTAIN
    if len(top_cands) == 1 and best_ambig:
        return {
            "verdict": "ABSTAIN",
            "abstain_reason": "single_ambiguous_match",
            "max_share": 0.0,
            "mc_radius_m": mc_radius_m,
            "n_landmark_verified": 0,
            "n_street_verified": 0,
            "top3": top3,
        }

    vp_ok = bool((visual_prior or {}).get("ok", False))
    vp_high_ent = bool((visual_prior or {}).get("is_high_entropy", True))
    vp_disp = float((visual_prior or {}).get("spatial_dispersion_km", 9999.0))
    vp_prob1 = float((visual_prior or {}).get("top1_cluster_prob", 0.0))
    vp_peak_sim = float((visual_prior or {}).get("peak_sim", 0.0))
    vp_density = int((visual_prior or {}).get("top1_local_gallery_density", 9999))
    vp_density_norm_prob = float((visual_prior or {}).get("top1_density_norm_prob", 0.0))

    # Truthful verification eligibility (single source of truth via EvidentialBoard — RT-06)
    street_eligible = (
        not best_ambig
        and best_src not in ("visual_v2v_index", "geoclip_visual_prior", "overpass_landmark", "mode_b_dem")
        and not (conflict_penalty and best_n_clues < 2)
        and not (degradation["heavy_blur"] and best_n_clues < 2)
        and (
            (best_n_clues >= 2 and best_score >= 0.72 and mc_radius_m <= 1500.0 and not degradation["heavy_blur"])
            or (bool(best.get("cross_modal_agreed")) and best_score >= 0.70 and not degradation["heavy_blur"])
            or (best_score >= 0.88 and max_share >= 0.55 and mc_radius_m <= 1500.0 and not degradation["heavy_blur"])
        )
    )
    sparse_vp_eligible = (
        vp_density < 150
        and vp_density_norm_prob >= 0.65
        and vp_peak_sim >= 0.45
        and vp_disp <= 5.0
        and not degradation.get("moderate_blur", False)
    )
    v2v_confident = bool((visual_v2v or {}).get("ok", False)) and bool((visual_v2v or {}).get("confident", False))
    v2v_clusters = (visual_v2v or {}).get("clusters") or []
    v2v_corroborated = False
    if v2v_confident and v2v_clusters:
        try:
            d_v2v_m = haversine_m(
                float(best["lat"]),
                float(best["lon"]),
                float(v2v_clusters[0]["lat"]),
                float(v2v_clusters[0]["lon"]),
            )
            v2v_corroborated = d_v2v_m <= 1500.0
        except Exception:
            v2v_corroborated = False
    v2v_eligible = (
        not best_ambig
        and not terrain_veto
        and (best_src == "visual_v2v_index" or v2v_corroborated)
        and v2v_confident
        and not degradation["heavy_blur"]
        and scene_type not in ("low_signal_unsolvable", "mountain_rural_horizon")
    )
    max_vp_disp = 1.5 if (scene_type == "rooftop_panoramic" and best_src == "geoclip_visual_prior" and not v2v_eligible) else 5.0
    landmark_eligible = (
        v2v_eligible
        or (
            not best_ambig
            and not terrain_veto
            and best_src in ("geoclip_visual_prior", "overpass_landmark", "mode_b_dem")
            and vp_ok
            and not vp_high_ent
            and vp_disp <= max_vp_disp
            and (
                (vp_prob1 >= 0.65 and vp_peak_sim >= 0.35 and not degradation.get("moderate_blur", False))
                or (vp_prob1 >= 0.90 and vp_disp <= 2.0 and vp_peak_sim >= 0.34)
                or sparse_vp_eligible
            )
            and not degradation["heavy_blur"]
            and scene_type not in ("low_signal_unsolvable", "mountain_rural_horizon")
        )
    )

    vp_clusters = (visual_prior or {}).get("clusters") or []
    vp_confident_low_ent = bool(
        vp_ok and not vp_high_ent and vp_clusters and vp_prob1 >= 0.65 and vp_peak_sim >= 0.34
    )
    has_contradicting_confident_vp = False
    if v2v_confident and v2v_clusters and vp_confident_low_ent:
        try:
            d_vp_v2v_km = haversine_m(
                float(v2v_clusters[0]["lat"]),
                float(v2v_clusters[0]["lon"]),
                float(vp_clusters[0]["lat"]),
                float(vp_clusters[0]["lon"]),
            ) / 1000.0
            if d_vp_v2v_km > 50.0:
                has_contradicting_confident_vp = True
        except Exception:
            pass

    if v2v_eligible and has_contradicting_confident_vp:
        return {
            "verdict": "ABSTAIN",
            "abstain_reason": "unresolved_cross_modal_conflict",
            "max_share": round(max_share, 4),
            "mc_radius_m": mc_radius_m,
            "n_landmark_verified": 0,
            "n_street_verified": 0,
            "top3": top3,
        }

    has_strong_competing_ocr = False
    v2v_contradicts_best = False
    b_lat, b_lon = float(best["lat"]), float(best["lon"])
    if v2v_eligible:
        distant_ocr: list[dict[str, Any]] = []
        for c in top_cands[1:]:
            if str(c.get("source", "")) in ("visual_v2v_index", "geoclip_visual_prior", "overpass_landmark", "mode_b_dem"):
                continue
            if bool(c.get("ambiguous", False)):
                continue
            try:
                d_km = haversine_m(b_lat, b_lon, float(c["lat"]), float(c["lon"])) / 1000.0
            except Exception:
                continue
            if d_km <= 50.0:
                continue
            if int(c.get("n_clues", 1)) >= 2 or bool(c.get("cross_modal_agreed")):
                has_strong_competing_ocr = True
                break
            distant_ocr.append(c)
        if not has_strong_competing_ocr and len(distant_ocr) >= 2:
            high_score_hits = sum(1 for c in distant_ocr if _safe_score(c) >= 0.85)
            if high_score_hits >= 2:
                has_strong_competing_ocr = True
            else:
                for ii in range(len(distant_ocr)):
                    for jj in range(ii + 1, len(distant_ocr)):
                        try:
                            d_pair_km = haversine_m(
                                float(distant_ocr[ii]["lat"]),
                                float(distant_ocr[ii]["lon"]),
                                float(distant_ocr[jj]["lat"]),
                                float(distant_ocr[jj]["lon"]),
                            ) / 1000.0
                            if d_pair_km <= 25.0:
                                has_strong_competing_ocr = True
                                break
                        except Exception:
                            continue
                    if has_strong_competing_ocr:
                        break
    elif v2v_confident and v2v_clusters:
        try:
            d_best_v2v_km = haversine_m(
                b_lat,
                b_lon,
                float(v2v_clusters[0]["lat"]),
                float(v2v_clusters[0]["lon"]),
            ) / 1000.0
            if d_best_v2v_km > 50.0:
                v2v_contradicts_best = True
        except Exception:
            pass

    effective_conflict = bool(
        (conflict_penalty if (not v2v_eligible or has_strong_competing_ocr) else False)
        or v2v_contradicts_best
        or has_contradicting_confident_vp
    )
    if v2v_eligible and has_strong_competing_ocr:
        return {
            "verdict": "ABSTAIN",
            "abstain_reason": "unresolved_cross_modal_conflict",
            "max_share": round(max_share, 4),
            "mc_radius_m": mc_radius_m,
            "n_landmark_verified": 0,
            "n_street_verified": 0,
            "top3": top3,
        }

    _Board = board_cls if board_cls is not None else EvidentialBoard
    board = _Board(case_id=case_id, media_paths=media_paths)
    for i, c in enumerate(top_cands):
        cid = f"c{i+1}"
        board.add_candidate(
            cid,
            level="point",
            lat=float(c["lat"]),
            lon=float(c["lon"]),
            meta={"label": str(c.get("label", ""))},
        )

    vp_landmark_gate_ok = bool(
        vp_ok
        and not vp_high_ent
        and vp_disp <= max_vp_disp
        and (
            (vp_prob1 >= 0.65 and vp_peak_sim >= 0.35 and not degradation.get("moderate_blur", False))
            or (vp_prob1 >= 0.90 and vp_disp <= 2.0 and vp_peak_sim >= 0.34)
            or sparse_vp_eligible
        )
        and not degradation["heavy_blur"]
        and scene_type not in ("low_signal_unsolvable", "mountain_rural_horizon")
    )

    n_verified_street = 0
    n_verified_landmark = 0
    lr_scale = float(degradation["lr_scale"]) * (0.55 if effective_conflict else 1.0)
    c1_board_lr: float | None = None
    for i, c in enumerate(top_cands):
        cid = f"c{i+1}"
        clue_id = f"auto_grounding_{cid}"
        c_src = str(c.get("source", ""))
        c_vkind = str(c.get("verified_kind", ""))
        c_ambig = bool(c.get("ambiguous", False))
        c_n_clues = int(c.get("n_clues", 1))
        c_score = _safe_score(c)

        # Record per-candidate clues with each candidate's TRUE kind/status (never launder c1's anchor onto c2 — RTO-05)
        c_is_street = (
            not c_ambig
            and c_src not in ("visual_v2v_index", "geoclip_visual_prior", "overpass_landmark", "mode_b_dem")
            and c_vkind not in ("visual_prior", "landmark", "overpass_landmark")
            and not (conflict_penalty and c_n_clues < 2)
            and not (degradation["heavy_blur"] and c_n_clues < 2)
            and (
                (c_n_clues >= 2 and c_score >= 0.72 and mc_radius_m <= 1500.0 and not degradation["heavy_blur"])
                or (bool(c.get("cross_modal_agreed")) and c_score >= 0.70 and not degradation["heavy_blur"])
                or (i == 0 and c_score >= 0.88 and max_share >= 0.55 and mc_radius_m <= 1500.0 and not degradation["heavy_blur"])
            )
        )
        c_is_v2v_lm = (
            not c_ambig
            and not terrain_veto
            and (c_src == "visual_v2v_index" or (i == 0 and v2v_corroborated))
            and v2v_confident
            and not degradation["heavy_blur"]
            and scene_type not in ("low_signal_unsolvable", "mountain_rural_horizon")
        )
        c_is_vp_lm = (
            not c_ambig
            and not terrain_veto
            and c_src in ("geoclip_visual_prior", "overpass_landmark", "mode_b_dem")
            and vp_landmark_gate_ok
            and (
                i == 0
                or (
                    bool(vp_clusters)
                    and haversine_m(float(c["lat"]), float(c["lon"]), float(vp_clusters[0]["lat"]), float(vp_clusters[0]["lon"])) <= 5000.0
                )
            )
        )
        if c_is_street:
            c_kind, c_status = "sign_ocr", "read"
        elif c_is_v2v_lm or c_is_vp_lm:
            c_kind, c_status = "landmark", "computed"
        else:
            c_kind, c_status = "visual_prior", "inferred"

        board.add_clue(
            clue_id,
            kind=c_kind,
            status=c_status,
            text=f"cand={cid}, src={c_src}, scene={scene_type}, lr_scale={degradation['lr_scale']}",
        )

        # Guard non-finite raw_lr BEFORE clamping so NaN is neutral (1.0), never maximal (50.0) (RTO-06)
        raw_lr_val = c.get("raw_lr", 1.5)
        try:
            raw_lr_f = float(raw_lr_val)
        except (TypeError, ValueError):
            raw_lr_f = float("nan")
        if not math.isfinite(raw_lr_f):
            eff_lr = 1.0
        else:
            eff_lr = raw_lr_f * lr_scale
            if (
                v2v_eligible
                and not has_strong_competing_ocr
                and not has_contradicting_confident_vp
                and i > 0
                and c_n_clues < 2
                and not (c_src == "geoclip_visual_prior" and vp_confident_low_ent)
            ):
                try:
                    if haversine_m(b_lat, b_lon, float(c["lat"]), float(c["lon"])) / 1000.0 > 50.0:
                        eff_lr = min(eff_lr, 1.2)
                except Exception:
                    pass
            eff_lr = max(0.5, min(50.0, eff_lr))
            # Enforce monotone alignment between score-ranked top1 (c1) and board winner (RTO-05)
            if i > 0 and c1_board_lr is not None:
                score_decay = math.exp(min(0.0, (c_score - best_score) * 6.0)) * (1.0 - 1e-3 * i)
                eff_lr = min(eff_lr, max(0.34, c1_board_lr * score_decay))

        rec_ev = board.record_evidence(clue_id, cid, eff_lr, why=c.get("why", "entity_match"))
        if i == 0:
            c1_board_lr = float(rec_ev["lr"])
        if c_vkind == "sign_ocr":
            n_verified_street += 1
        elif c_vkind in ("landmark", "overpass_landmark"):
            n_verified_landmark += 1

    board_dec = board.evaluate_decision(
        level="point",
        mc_radius_m=mc_radius_m,
        cross_modal_conflict=effective_conflict,
    )
    verdict = _sanitize_decision_label(str(board_dec.get("decision", "ABSTAIN")))

    reason = ""
    if verdict == "ABSTAIN":
        if best_ambig:
            reason = "ambiguous_entity_hits"
        elif terrain_veto:
            reason = "terrain_inconsistent_horizon_veto"
        elif effective_conflict and best_n_clues < 2:
            reason = "unresolved_cross_modal_conflict"
        elif degradation["heavy_blur"] and best_n_clues < 2:
            reason = "heavy_blur_insufficient_corroboration"
        elif vp_ok and vp_high_ent:
            reason = "high_visual_entropy"
        else:
            reason = "insufficient_verified_confidence"

    return {
        "verdict": verdict,
        "abstain_reason": reason,
        "max_share": round(max_share, 4),
        "mc_radius_m": mc_radius_m,
        "n_landmark_verified": n_verified_landmark,
        "n_street_verified": n_verified_street,
        "top3": top3,
    }


def _visual_v2v_to_candidates(
    visual_v2v: dict[str, Any] | None,
    degradation: dict[str, Any],
    scene_type: str,
) -> list[dict[str, Any]]:
    if not visual_v2v or not visual_v2v.get("ok"):
        return []
    if not bool(visual_v2v.get("confident", False)):
        return []
    if bool(degradation.get("heavy_blur", False)):
        return []
    if scene_type in ("low_signal_unsolvable", "mountain_rural_horizon"):
        return []
    clusters = visual_v2v.get("clusters") or []
    if not clusters:
        return []
    c0 = clusters[0]
    sim = float(c0.get("sim", 0.0))
    margin = float(visual_v2v.get("v2v_margin", 0.0))
    n_mem = int(c0.get("n_members", 1))
    spread_m = float(c0.get("spread_m", 250.0))
    city_lbl = str(c0.get("city_label", "") or "").strip()
    sc = round(min(0.95, 0.55 + 0.45 * sim), 4)
    raw_lr = round(min(30.0, 8.0 + 25.0 * max(0.0, sim - 0.60)), 2)
    return [
        {
            "lat": float(c0["lat"]),
            "lon": float(c0["lon"]),
            "label": f"V2V Ref Match ({city_lbl or 'landmark'}, sim={sim:.2f}, n={n_mem})",
            "source": "visual_v2v_index",
            "verified_kind": "landmark",
            "n_clues": max(1, min(3, n_mem)),
            "member_spread_m": round(spread_m, 1),
            "score": sc,
            "raw_lr": raw_lr,
            "ambiguous": False,
            "why": f"v2v_match(sim={sim:.3f}, margin={margin:.3f}, n={n_mem}, spread={spread_m:.0f}m)",
        }
    ]


def _visual_prior_to_candidates(
    visual_prior: dict[str, Any] | None,
    landmark_snap: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    if not visual_prior or not visual_prior.get("ok"):
        return []
    clusters = visual_prior.get("clusters") or []
    if not clusters:
        return []
    high_ent = bool(visual_prior.get("is_high_entropy", True))
    disp_km = float(visual_prior.get("spatial_dispersion_km", 9999.0))
    out: list[dict[str, Any]] = []

    # Optional snapped notable OSM landmark around Top-1 visual-prior peak
    if landmark_snap and not high_ent and disp_km <= 120.0:
        lm = landmark_snap[0]
        c0 = clusters[0]
        prob0 = float(c0.get("cluster_prob", 0.0))
        cluster0_sc = min(0.86, 0.35 + 0.55 * min(1.0, prob0 * 1.4))
        sc = min(0.88, max(cluster0_sc + 0.01, 0.45 + 0.45 * prob0))
        out.append(
            {
                "lat": float(lm["lat"]),
                "lon": float(lm["lon"]),
                "label": str(lm.get("label", "OSM landmark")),
                "source": "overpass_landmark",
                "verified_kind": "overpass_landmark",
                "n_clues": 1,
                "score": round(sc, 4),
                "raw_lr": round(min(18.0, 4.0 + 12.0 * prob0), 2),
                "ambiguous": False,
                "why": f"geoclip_landmark_snap(d={lm.get('dist_to_prior_m', 0)}m, disp={disp_km:.0f}km)",
            }
        )

    for idx, cl in enumerate(clusters[:3]):
        prob = float(cl.get("cluster_prob", 0.0))
        # High-entropy visual priors are stored for diagnostics only with low score
        base_sc = (0.35 + 0.55 * min(1.0, prob * 1.4)) if not high_ent else (0.15 + 0.25 * prob)
        out.append(
            {
                "lat": float(cl["lat"]),
                "lon": float(cl["lon"]),
                "label": f"GeoCLIP cluster #{idx+1} (p={prob:.2f}, disp={disp_km:.0f}km)",
                "source": "geoclip_visual_prior",
                "verified_kind": "visual_prior",
                "n_clues": 1,
                "score": round(min(0.86, base_sc), 4),
                "raw_lr": round(1.5 if high_ent else min(16.0, 3.0 + 14.0 * prob), 2),
                "ambiguous": high_ent,
                "why": f"geoclip_cluster(p={prob:.3f}, high_ent={high_ent})",
            }
        )
    return out


def _annotate_cross_modal_agreement(
    ocr_candidates: list[dict[str, Any]],
    visual_prior: dict[str, Any] | None,
    agree_km: float = 35.0,
    vp_derived_bbox: bool = False,
) -> None:
    """Boost OCR candidates corroborated by an independent, low-entropy GeoCLIP visual-prior cluster."""
    if vp_derived_bbox:
        return
    if not visual_prior or not visual_prior.get("ok"):
        return
    if bool(visual_prior.get("is_high_entropy", True)):
        return
    if float(visual_prior.get("top1_cluster_prob", 0.0)) < 0.50:
        return
    if float(visual_prior.get("peak_sim", 0.0)) < 0.30:
        return
    vp_clusters = visual_prior.get("clusters") or []
    if not vp_clusters or not ocr_candidates:
        return
    for cand in ocr_candidates:
        if cand.get("vp_derived_bbox", False):
            continue
        if cand.get("ambiguous", False) or float(cand.get("score", 0.0)) < 0.55:
            continue
        best_d_km = min(
            haversine_m(float(cand["lat"]), float(cand["lon"]), float(vp["lat"]), float(vp["lon"])) / 1000.0
            for vp in vp_clusters[:3]
        )
        if best_d_km <= agree_km:
            cand["cross_modal_agreed"] = True
            cand["n_clues"] = max(2, int(cand.get("n_clues", 1)) + 1)
            cand["score"] = round(min(0.98, float(cand.get("score", 0.0)) + 0.18), 4)
            cand["raw_lr"] = round(min(45.0, float(cand.get("raw_lr", 4.0)) * 2.0), 2)
            cand["why"] = f"{cand.get('why', '')}+vp_agree({best_d_km:.1f}km)"


__all__ = [
    "make_map_links",
    "_estimate_mc_radius_m",
    "_sanitize_decision_label",
    "_compute_degradation_penalty",
    "_evaluate_board_verdict",
    "_visual_v2v_to_candidates",
    "_visual_prior_to_candidates",
    "_annotate_cross_modal_agreement",
]
