"""Spatial NMS Top-3 hypothesis ranker, map links, and non-overlapping label placement.

100% global core module (zero region hardcoding). Produces genuinely distinct,
spatially separated Top-K hypotheses via greedy spatial Non-Maximum Suppression
(NMS) with calibrated softmax posterior probabilities.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Callable

import numpy as np

from sina_osint.core.evidential_board import haversine_m


def build_map_links(lat: float, lon: float, zoom: int = 18) -> dict[str, str]:
    """Generate clickable Google Maps, Neshan, and Balad deep links for a WGS84 point."""
    lat_s = f"{float(lat):.6f}"
    lon_s = f"{float(lon):.6f}"
    return {
        "google_maps": f"https://maps.google.com/?q={lat_s},{lon_s}",
        "neshan": f"https://neshan.org/maps/@{lat_s},{lon_s},{int(zoom)}z",
        "balad": f"https://balad.ir/#{int(zoom)}/{lat_s}/{lon_s}",
    }


@dataclass
class RankedHypothesis:
    """Single spatially distinct ranked geolocation hypothesis."""

    rank: int
    lat: float
    lon: float
    posterior_prob: float
    evidence_score: float
    cluster_radius_m: float
    n_members: int
    verified_cues: list[str] = field(default_factory=list)
    links: dict[str, str] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def spatial_nms_top_k(
    candidates: list[dict[str, Any]],
    k: int = 3,
    min_sep_m: float = 150.0,
    score_key: str = "total_error",
    higher_is_better: bool = False,
    temperature: float = 1.0,
    lat_key: str = "lat",
    lon_key: str = "lon",
    verified_cues_fn: Callable[[dict[str, Any]], list[str]] | None = None,
) -> list[dict[str, Any]]:
    """Select up to `k` spatially distinct hypotheses using greedy spatial NMS.

    Args:
        candidates: List of candidate dicts containing latitude, longitude, and score.
        k: Maximum number of distinct spatial clusters to return (default 3).
        min_sep_m: Minimum great-circle separation in meters between returned peaks.
        score_key: Dict key holding the ranking score (error or similarity).
        higher_is_better: If False, lower `score_key` is better (e.g., error).
        temperature: Positive softmax temperature for posterior probability calibration.
        lat_key: Key name for latitude in candidate dicts.
        lon_key: Key name for longitude in candidate dicts.
        verified_cues_fn: Optional callback returning explicit cue strings per cluster peak.

    Returns:
        List of dicts (serialized `RankedHypothesis`), strictly ordered Rank #1..#k.
        Never fabricates duplicate placeholder entries if fewer than `k` distinct
        clusters exist.
    """
    valid: list[dict[str, Any]] = []
    for c in candidates:
        la = c.get(lat_key)
        lo = c.get(lon_key)
        sc = c.get(score_key)
        if la is None or lo is None or sc is None:
            continue
        try:
            la_f, lo_f, sc_f = float(la), float(lo), float(sc)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(la_f) and math.isfinite(lo_f) and math.isfinite(sc_f)):
            continue
        valid.append({**c, "_lat": la_f, "_lon": lo_f, "_sc": sc_f})

    if not valid or k <= 0:
        return []

    valid.sort(key=lambda r: (-r["_sc"] if higher_is_better else r["_sc"]))
    sep = max(0.0, float(min_sep_m))
    temp = max(1e-6, float(temperature))

    all_clusters: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    suppressed = [False] * len(valid)

    for i, peak in enumerate(valid):
        if suppressed[i]:
            continue
        members = [peak]
        suppressed[i] = True
        for j in range(i + 1, len(valid)):
            if suppressed[j]:
                continue
            d_m = haversine_m(peak["_lat"], peak["_lon"], valid[j]["_lat"], valid[j]["_lon"])
            if d_m < sep:
                suppressed[j] = True
                members.append(valid[j])
        all_clusters.append((peak, members))

    # Calibrated softmax posterior probabilities across ALL distinct NMS clusters (RTO-10)
    # so truncating to top-k never inflates survivor probabilities.
    logits = np.array(
        [(p["_sc"] if higher_is_better else -p["_sc"]) / temp for p, _ in all_clusters],
        dtype=np.float64,
    )
    logits -= float(np.max(logits))
    exp_l = np.exp(np.clip(logits, -50.0, 0.0))
    all_probs = exp_l / max(1e-12, float(np.sum(exp_l)))
    selected_clusters = all_clusters[: int(k)]
    probs = all_probs[: int(k)]

    out: list[dict[str, Any]] = []
    for idx, ((peak, members), prob) in enumerate(zip(selected_clusters, probs), start=1):
        if len(members) >= 2:
            dists = [
                haversine_m(peak["_lat"], peak["_lon"], m["_lat"], m["_lon"])
                for m in members[1:]
            ]
            cluster_radius_m = round(float(max(dists)), 1)
        else:
            cluster_radius_m = round(max(15.0, sep * 0.5), 1)

        clean_meta = {
            mk: mv
            for mk, mv in peak.items()
            if not mk.startswith("_") and mk not in (lat_key, lon_key)
        }
        cues = verified_cues_fn(peak) if verified_cues_fn is not None else []
        hyp = RankedHypothesis(
            rank=idx,
            lat=round(peak["_lat"], 6),
            lon=round(peak["_lon"], 6),
            posterior_prob=round(float(prob), 4),
            evidence_score=round(float(peak["_sc"]), 4),
            cluster_radius_m=cluster_radius_m,
            n_members=len(members),
            verified_cues=[str(c) for c in cues],
            links=build_map_links(peak["_lat"], peak["_lon"]),
            meta=clean_meta,
        )
        out.append(hyp.to_dict())

    return out


def place_non_overlapping_labels(
    canvas_w: int,
    canvas_h: int,
    points: list[tuple[int, int, str]],
    font_scale: float = 0.5,
    pad_px: int = 4,
    margin_px: int = 8,
    marker_radius_px: int = 10,
    obstacle_boxes: list[tuple[int, int, int, int]] | None = None,
) -> list[dict[str, Any]]:
    """Compute collision-free 2D label coordinates for OpenCV contact sheets.

    Tries 12 radial candidate offsets (expanding outward on dense clusters) and
    clamps boxes inside `[margin_px, canvas_w - margin_px]` × `[margin_px, canvas_h - margin_px]`.
    Avoids overlapping previously placed labels, all point markers, and any extra `obstacle_boxes`.
    """
    placed_boxes: list[tuple[int, int, int, int]] = []
    results: list[dict[str, Any]] = []

    obstacles: list[tuple[int, int, int, int]] = []
    mr = max(0, int(marker_radius_px))
    if mr > 0:
        for px, py, _ in points:
            obstacles.append((int(px) - mr, int(py) - mr, int(px) + mr, int(py) + mr))
    if obstacle_boxes:
        for ob in obstacle_boxes:
            ox0, oy0, ox1, oy1 = int(ob[0]), int(ob[1]), int(ob[2]), int(ob[3])
            obstacles.append((min(ox0, ox1), min(oy0, oy1), max(ox0, ox1), max(oy0, oy1)))

    char_w = max(6.0, 11.5 * float(font_scale))
    box_h = max(12, int(round(26.0 * float(font_scale))))

    # Base radial offset directions (dx, dy) in pixels; dx < 0 means left of anchor
    dirs = [
        (12, -8),
        (12, 18),
        (-1, -10),
        (-1, 20),
        (0, -18),
        (0, 28),
        (22, 4),
        (-2, 4),
        (14, -26),
        (14, 34),
        (-1, -28),
        (-1, 36),
    ]

    def _overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
        return not (a[2] + pad_px <= b[0] or b[2] + pad_px <= a[0] or a[3] + pad_px <= b[1] or b[3] + pad_px <= a[1])

    def _overlap_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        return (ix + pad_px) * (iy + pad_px)

    for px, py, text in points:
        tw = max(20, int(round(len(text) * char_w)))
        best_box: tuple[int, int, int, int] | None = None
        best_penalty = 1e12

        for ring in (1.0, 1.6, 2.3, 3.1, 4.0):
            for dx, dy in dirs:
                if dx > 0:
                    ox = int(round(dx * ring))
                elif dx == 0:
                    ox = -tw // 2
                else:
                    ox = -tw - int(round(12 * ring))
                oy = int(round(dy * ring))
                x0 = max(margin_px, min(max(margin_px, canvas_w - margin_px - tw), int(px) + ox))
                y_base = max(margin_px + box_h, min(max(margin_px + box_h, canvas_h - margin_px), int(py) + oy))
                box = (x0, y_base - box_h, x0 + tw, y_base)
                label_overlap = 0
                for pb in placed_boxes:
                    if _overlaps(box, pb):
                        label_overlap += _overlap_area(box, pb)
                obs_overlap = 0
                for ob in obstacles:
                    if _overlaps(box, ob):
                        obs_overlap += _overlap_area(box, ob)
                dist_pen = math.hypot((box[0] + box[2]) * 0.5 - px, (box[1] + box[3]) * 0.5 - py) * 0.05
                penalty = label_overlap * 100.0 + obs_overlap * 80.0 + dist_pen
                if label_overlap == 0 and obs_overlap == 0:
                    best_box = box
                    best_penalty = 0.0
                    break
                if penalty < best_penalty:
                    best_penalty = penalty
                    best_box = box
            if best_penalty == 0.0:
                break

        assert best_box is not None
        placed_boxes.append(best_box)
        results.append(
            {
                "text": text,
                "anchor_x": int(px),
                "anchor_y": int(py),
                "text_x": int(best_box[0]),
                "text_y": int(best_box[3]),
                "box": [int(v) for v in best_box],
            }
        )

    return results


def format_top3_markdown(hypotheses: list[dict[str, Any]]) -> str:
    """Format ranked spatial-NMS hypotheses as a clean Markdown table."""
    if not hypotheses:
        return "_No spatially distinct candidate hypotheses available._"
    lines = [
        "| Rank | Coordinates (`lat, lon`) | Posterior Prob | Score | Cluster Radius (m) | Members | Map Links | Verified Cues |",
        "| :---: | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    for h in hypotheses:
        lk = h.get("links") or build_map_links(h["lat"], h["lon"])
        links_md = (
            f"[GMaps]({lk['google_maps']}) · "
            f"[Neshan]({lk['neshan']}) · "
            f"[Balad]({lk['balad']})"
        )
        cues = ", ".join(h.get("verified_cues") or []) or "—"
        lines.append(
            f"| **#{h['rank']}** | `{h['lat']:.6f}, {h['lon']:.6f}` | "
            f"`{h['posterior_prob']:.4f}` | `{h['evidence_score']:.3f}` | "
            f"`{h['cluster_radius_m']:.1f}` | `{h.get('n_members', 1)}` | "
            f"{links_md} | {cues} |"
        )
    return "\n".join(lines)
