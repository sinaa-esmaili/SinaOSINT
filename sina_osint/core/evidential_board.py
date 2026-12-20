"""Bayesian evidential state machine with GeoPAVE Hard-Veto and ABSTAIN gate.

100% global core module (zero region hardcoding).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from sina_osint.core.ethics import sha256_file, utc_now_iso

LEVELS = ["country", "admin1", "admin2", "city", "district", "area", "road", "point"]
EXTENDED_LEVELS = {"district", "area", "road"}
COVERS_MIN = 0.5
STATUS_TYPES = ("observed", "read", "inferred", "computed")
LR_CAP = {
    "inferred": 3.0,
    "observed": 5.0,
    "read": 50.0,
    "computed": 50.0,
}
ABSTAIN_SHARE_THRESHOLD = 0.35
CONFIDENCE_TIERS = ("City", "Area", "Road", "Building", "Floor")
STREET_VERIFIED_KINDS = {
    "street_view",
    "street_360",
    "facade_match",
    "plate_ocr",
    "sign_ocr",
    "ground_truth_visual",
}
LANDMARK_VERIFIED_KINDS = {
    "landmark",
    "pose_resection",
}
DEFAULT_MAX_PINPOINT_RADIUS_M = 75.0
DEFAULT_MAX_SHORTLIST_RADIUS_M = 1500.0


class BoardValidationError(ValueError):
    """Raised when an invalid candidate, clue, or likelihood ratio is supplied."""


class ExclusionGateError(ValueError):
    """Raised when an exclusion violates evidence-status, artifact, or --covers>=0.5 rules."""


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters between two WGS84 points."""
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(min(1.0, max(0.0, a))))


def _bbox_km2(bbox: list[float]) -> float:
    s, w, n, e = bbox
    return abs(n - s) * 110.574 * abs(e - w) * 111.320 * math.cos(math.radians((s + n) / 2.0))


def _parse_covers_arg(covers: float | str | None, bbox: list[float] | None) -> float | None:
    """Convert float ratio or 'lat,lon[:lat,lon]' span into a coverage ratio in [0, 1]."""
    if covers is None:
        return None
    if isinstance(covers, (int, float)):
        return float(covers)
    raw = str(covers).strip()
    try:
        return float(raw)
    except ValueError:
        pass
    pts: list[tuple[float, float]] = []
    for part in raw.split(":"):
        coords = [p.strip() for p in part.split(",")]
        if len(coords) != 2:
            return None
        pts.append((float(coords[0]), float(coords[1])))
    if not pts or not bbox or len(bbox) != 4:
        return 0.0 if len(pts) <= 1 else None
    s, w, n, e = bbox
    diag_m = haversine_m(s, w, n, e)
    if diag_m <= 1.0:
        return 1.0
    if len(pts) == 1:
        return 0.0
    cov_m = haversine_m(pts[0][0], pts[0][1], pts[-1][0], pts[-1][1])
    return min(1.0, cov_m / diag_m)


@dataclass
class EvidenceRecord:
    id: str
    clue: str
    candidate: str
    lr: float
    raw_lr: float
    clamped: bool
    why: str
    artifact_path: str
    recorded_utc: str


class EvidentialBoard:
    """Anti-hallucination Bayesian evidential board for visual geolocation."""

    def __init__(self, case_id: str, media_paths: list[str] | None = None) -> None:
        self.data: dict[str, Any] = {
            "case": case_id,
            "media": list(media_paths or []),
            "created_utc": utc_now_iso(),
            "updated_utc": utc_now_iso(),
            "candidates": {},
            "clues": {},
            "evidence": [],
            "vetoes": [],
            "log": [],
        }

    def _log(self, msg: str) -> None:
        self.data["log"].append(f"{utc_now_iso()} {msg}")
        self.data["updated_utc"] = utc_now_iso()

    def add_candidate(
        self,
        name: str,
        level: str = "road",
        lat: float | None = None,
        lon: float | None = None,
        bbox: list[float] | None = None,
        parent: str | None = None,
        prior: float = 1.0,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if level not in LEVELS:
            raise BoardValidationError(f"Invalid level '{level}'; expected one of {LEVELS}")
        if prior <= 0:
            raise BoardValidationError("Candidate prior must be > 0")
        if parent and parent not in self.data["candidates"]:
            raise BoardValidationError(f"Parent candidate '{parent}' does not exist")
        if bbox is None and lat is not None and lon is not None and level in EXTENDED_LEVELS:
            dy = 150.0 / 110574.0
            dx = 150.0 / (111320.0 * max(0.1, math.cos(math.radians(lat))))
            bbox = [lat - dy, lon - dx, lat + dy, lon + dx]
        rec = {
            "level": level,
            "lat": lat,
            "lon": lon,
            "bbox": bbox,
            "parent": parent,
            "prior": float(prior),
            "status": "open",
            "meta": dict(meta or {}),
        }
        self.data["candidates"][name] = rec
        self._log(f"add_candidate {name} ({level})")
        return rec

    def add_clue(
        self,
        clue_id: str,
        kind: str,
        status: str,
        text: str,
        artifact_path: str | Path | None = None,
    ) -> dict[str, Any]:
        if status not in STATUS_TYPES:
            raise BoardValidationError(f"Invalid clue status '{status}'; expected {STATUS_TYPES}")
        art_str = ""
        art_sha = ""
        if artifact_path is not None:
            p = Path(artifact_path)
            art_str = str(p.as_posix())
            if p.is_file():
                art_sha = sha256_file(p)
        rec = {
            "kind": kind,
            "status": status,
            "text": text,
            "artifact_path": art_str,
            "sha256": art_sha,
            "used": False,
            "recorded_utc": utc_now_iso(),
        }
        self.data["clues"][clue_id] = rec
        self._log(f"add_clue {clue_id} ({status}:{kind})")
        return rec

    def record_evidence(
        self,
        clue_id: str,
        candidate: str,
        lr: float,
        why: str = "",
        artifact_path: str | Path | None = None,
    ) -> dict[str, Any]:
        if clue_id not in self.data["clues"]:
            raise BoardValidationError(f"Unknown clue '{clue_id}'")
        if candidate not in self.data["candidates"]:
            raise BoardValidationError(f"Unknown candidate '{candidate}'")
        if lr <= 0:
            raise BoardValidationError("Likelihood ratio must be > 0; use exclude_candidate or hard_veto")

        cl = self.data["clues"][clue_id]
        cap = LR_CAP[cl["status"]]
        clamped_lr = min(max(float(lr), 1.0 / cap), cap)
        was_clamped = abs(clamped_lr - float(lr)) > 1e-9

        art_str = str(Path(artifact_path).as_posix()) if artifact_path else ""
        existing = next(
            (e for e in self.data["evidence"] if e["clue"] == clue_id and e["candidate"] == candidate),
            None,
        )
        if existing is not None:
            existing.update(
                {
                    "lr": clamped_lr,
                    "raw_lr": float(lr),
                    "clamped": was_clamped,
                    "why": why,
                    "artifact_path": art_str,
                    "recorded_utc": utc_now_iso(),
                }
            )
            rec = existing
        else:
            next_id = len(self.data["evidence"]) + 1
            rec = {
                "id": f"E{next_id}",
                "clue": clue_id,
                "candidate": candidate,
                "lr": clamped_lr,
                "raw_lr": float(lr),
                "clamped": was_clamped,
                "why": why,
                "artifact_path": art_str,
                "recorded_utc": utc_now_iso(),
            }
            self.data["evidence"].append(rec)

        cl["used"] = True
        self._log(f"evidence {clue_id} -> {candidate} lr={clamped_lr:.3f} (raw={lr:.3f})")
        return rec

    def exclude_candidate(
        self,
        candidate: str,
        clue_id: str,
        computed_path: str | Path,
        covers: float | str | None = None,
        why: str = "",
    ) -> dict[str, Any]:
        if candidate not in self.data["candidates"]:
            raise BoardValidationError(f"Unknown candidate '{candidate}'")
        if clue_id not in self.data["clues"]:
            raise BoardValidationError(f"Unknown clue '{clue_id}'")

        cl = self.data["clues"][clue_id]
        if cl["status"] not in ("read", "computed"):
            raise ExclusionGateError(
                f"Clue '{clue_id}' has status '{cl['status']}'; only 'read' or 'computed' clues can exclude."
            )

        comp_p = Path(computed_path)
        if not comp_p.is_file():
            raise ExclusionGateError(f"Missing computed evidence artifact: {comp_p}")

        cand = self.data["candidates"][candidate]
        covers_ratio: float | None = None
        if cand["level"] in EXTENDED_LEVELS:
            covers_ratio = _parse_covers_arg(covers, cand.get("bbox"))
            if covers_ratio is None:
                raise ExclusionGateError(
                    f"Extended-level candidate '{candidate}' ({cand['level']}) requires --covers >= {COVERS_MIN}."
                )
            if covers_ratio < COVERS_MIN:
                raise ExclusionGateError(
                    f"Coverage ratio {covers_ratio:.2f} < {COVERS_MIN} for '{candidate}'; down-weight instead of excluding."
                )

        cand["status"] = "excluded"
        cand["excluded_by"] = {
            "clue": clue_id,
            "computed": str(comp_p.as_posix()),
            "sha256": sha256_file(comp_p),
            "covers": covers_ratio,
            "why": why,
            "recorded_utc": utc_now_iso(),
        }
        cl["used"] = True
        self._log(f"exclude {candidate} via {clue_id} (covers={covers_ratio})")
        return cand

    def hard_veto(
        self,
        candidate: str,
        reason: str,
        source: str,
        artifact_path: str | Path | None = None,
        metric: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """GeoPAVE deterministic Hard-Veto on GIS/topography/landuse/geometry contradiction."""
        if candidate not in self.data["candidates"]:
            raise BoardValidationError(f"Unknown candidate '{candidate}'")
        cand = self.data["candidates"][candidate]
        veto_rec = {
            "candidate": candidate,
            "reason": reason,
            "source": source,
            "artifact_path": str(Path(artifact_path).as_posix()) if artifact_path else "",
            "metric": dict(metric or {}),
            "recorded_utc": utc_now_iso(),
        }
        cand["status"] = "vetoed"
        cand["vetoed_by"] = veto_rec
        self.data["vetoes"].append(veto_rec)
        self._log(f"HARD_VETO {candidate} ({source}): {reason}")
        return veto_rec

    def _inherited(self, name: str, own_clues: set[str]) -> list[dict[str, Any]]:
        """Support flows up from open descendants; refutation does NOT flow up."""
        kids: dict[str, list[str]] = {}
        for cname, c in self.data["candidates"].items():
            if c.get("parent") and c.get("status") == "open":
                kids.setdefault(c["parent"], []).append(cname)
        seen = {name}
        todo = list(kids.get(name, []))
        best: dict[str, dict[str, Any]] = {}
        while todo:
            cur = todo.pop()
            if cur in seen:
                continue
            seen.add(cur)
            todo.extend(kids.get(cur, []))
            for e in self.data["evidence"]:
                if (
                    e["candidate"] == cur
                    and e["lr"] > 1.0
                    and e["clue"] not in own_clues
                    and e["lr"] > best.get(e["clue"], {}).get("lr", 1.0)
                ):
                    best[e["clue"]] = {**e, "via": cur}
        return list(best.values())

    def score_level(self, level: str, prior_by: str = "uniform") -> list[dict[str, Any]]:
        if level not in LEVELS:
            raise BoardValidationError(f"Invalid level '{level}'")
        rows: list[dict[str, Any]] = []
        for name, c in self.data["candidates"].items():
            if c["level"] != level:
                continue
            prior = 1.0
            if prior_by == "area" and c.get("bbox"):
                prior = max(_bbox_km2(c["bbox"]), 1.0)
            logit = math.log(prior) + math.log(max(c.get("prior", 1.0), 1e-9))
            ev = [e for e in self.data["evidence"] if e["candidate"] == name]
            ev = ev + self._inherited(name, {e["clue"] for e in ev})
            for e in ev:
                logit += math.log(max(e["lr"], 1e-9))
            n_verified = sum(
                1 for e in ev if self.data["clues"][e["clue"]]["status"] in ("read", "computed")
            )
            n_street_verified = sum(
                1
                for e in ev
                if self.data["clues"][e["clue"]]["status"] in ("read", "computed")
                and self.data["clues"][e["clue"]]["kind"] in STREET_VERIFIED_KINDS
                and e["lr"] > 1.0
            )
            n_landmark_verified = sum(
                1
                for e in ev
                if self.data["clues"][e["clue"]]["status"] in ("read", "computed")
                and self.data["clues"][e["clue"]]["kind"] in LANDMARK_VERIFIED_KINDS
                and e["lr"] > 1.0
            )
            rows.append(
                {
                    "name": name,
                    "logit": logit,
                    "n_ev": len(ev),
                    "n_verified": n_verified,
                    "n_street_verified": n_street_verified,
                    "n_landmark_verified": n_landmark_verified,
                    "status": c.get("status", "open"),
                    "excluded": c.get("status") != "open",
                    "lat": c.get("lat"),
                    "lon": c.get("lon"),
                    "meta": c.get("meta", {}),
                    "ev": ev,
                }
            )

        open_rows = [r for r in rows if not r["excluded"]]
        if open_rows:
            m = max(r["logit"] for r in open_rows)
            z = sum(math.exp(r["logit"] - m) for r in open_rows)
            for r in open_rows:
                r["share"] = math.exp(r["logit"] - m) / z
        for r in rows:
            r.setdefault("share", 0.0)
        rows.sort(key=lambda r: (r["excluded"], -r["share"], -r["logit"]))
        return rows

    def _active_level(self) -> str | None:
        for lv in reversed(LEVELS):
            if sum(1 for c in self.data["candidates"].values() if c["level"] == lv and c["status"] == "open") >= 2:
                return lv
        for lv in reversed(LEVELS):
            if any(c["level"] == lv and c["status"] == "open" for c in self.data["candidates"].values()):
                return lv
        return None

    def detect_conflicts(self, level: str | None = None) -> dict[str, Any]:
        lv = level or self._active_level()
        if not lv:
            return {"conflicting_cues": False, "reasons": ["no_open_candidates"]}

        rows = [r for r in self.score_level(lv) if not r["excluded"]]
        if not rows:
            return {"conflicting_cues": False, "reasons": ["no_open_candidates"]}

        reasons: list[str] = []
        top = rows[0]
        strong_for = [e for e in top["ev"] if e["lr"] >= 3.0]
        strong_against = [e for e in top["ev"] if e["lr"] <= (1.0 / 3.0)]
        if strong_for and strong_against:
            reasons.append(
                f"Candidate '{top['name']}' has both strong supporting ({len(strong_for)}) and opposing ({len(strong_against)}) clues."
            )

        if len(rows) >= 2 and top["share"] < ABSTAIN_SHARE_THRESHOLD:
            # Check spatial spread among top competing clusters
            pts = [(r["lat"], r["lon"]) for r in rows[:5] if r["lat"] is not None and r["lon"] is not None]
            far_pairs = 0
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    if haversine_m(pts[i][0], pts[i][1], pts[j][0], pts[j][1]) > 500.0:
                        far_pairs += 1
            if far_pairs > 0:
                reasons.append(
                    f"Unresolved spatial tie across {len(pts)} distant clusters (>500 m) with max_share={top['share']:.3f} < {ABSTAIN_SHARE_THRESHOLD}."
                )

        return {"conflicting_cues": bool(reasons), "reasons": reasons}

    def evaluate_decision(
        self,
        level: str | None = None,
        tier_overrides: dict[str, str] | None = None,
        mc_radius_m: float | None = None,
        max_pinpoint_radius_m: float = DEFAULT_MAX_PINPOINT_RADIUS_M,
        max_shortlist_radius_m: float = DEFAULT_MAX_SHORTLIST_RADIUS_M,
        cross_modal_conflict: bool = False,
    ) -> dict[str, Any]:
        lv = level or self._active_level()
        if not lv:
            return {
                "decision": "ABSTAIN",
                "verdict_class": "ABSTAIN",
                "abstain_reason": "No open candidates remain after exclusions/vetoes.",
                "CONFLICTING_CUES": False,
                "conflict_reasons": [],
                "cross_modal_conflict": bool(cross_modal_conflict),
                "mc_radius_m": mc_radius_m,
                "level": None,
                "top_candidate": None,
                "max_share": 0.0,
                "n_verified": 0,
                "n_street_verified": 0,
                "n_landmark_verified": 0,
                "cap_reason": "",
                "confidence_tiers": {t: "Abstain" for t in CONFIDENCE_TIERS},
                "rankings": [],
            }

        rows = self.score_level(lv)
        open_rows = [r for r in rows if not r["excluded"]]
        conflict_info = self.detect_conflicts(lv)

        if not open_rows:
            return {
                "decision": "ABSTAIN",
                "verdict_class": "ABSTAIN",
                "abstain_reason": "All candidates at active level were excluded or vetoed.",
                "CONFLICTING_CUES": conflict_info["conflicting_cues"],
                "conflict_reasons": conflict_info["reasons"],
                "cross_modal_conflict": bool(cross_modal_conflict),
                "mc_radius_m": mc_radius_m,
                "level": lv,
                "top_candidate": None,
                "max_share": 0.0,
                "n_verified": 0,
                "n_street_verified": 0,
                "n_landmark_verified": 0,
                "cap_reason": "",
                "confidence_tiers": {t: "Abstain" for t in CONFIDENCE_TIERS},
                "rankings": rows,
            }

        top = open_rows[0]
        max_share = float(top["share"])
        n_verified = int(top["n_verified"])
        n_street_verified = int(top.get("n_street_verified", 0))
        n_landmark_verified = int(top.get("n_landmark_verified", 0))
        conflicting = bool(conflict_info["conflicting_cues"]) or bool(cross_modal_conflict)

        abstain_reason = ""
        if n_landmark_verified == 0 and n_street_verified == 0:
            abstain_reason = (
                "ABSTAIN: zero verified landmark or street anchors "
                "(n_landmark_verified=0, n_street_verified=0)."
            )
        elif mc_radius_m is not None and float(mc_radius_m) > float(max_shortlist_radius_m):
            abstain_reason = (
                f"ABSTAIN: spatial dispersion mc_radius_m={float(mc_radius_m):.1f} m "
                f"exceeds shortlist ceiling {float(max_shortlist_radius_m):.1f} m."
            )
        elif max_share < ABSTAIN_SHARE_THRESHOLD and n_verified == 0:
            abstain_reason = (
                f"ABSTAIN: max_share={max_share:.3f} < {ABSTAIN_SHARE_THRESHOLD} with 0 verified (read/computed) anchors."
            )
        elif conflicting and max_share < ABSTAIN_SHARE_THRESHOLD:
            abstain_reason = (
                f"ABSTAIN: unresolved CONFLICTING_CUES with max_share={max_share:.3f} < {ABSTAIN_SHARE_THRESHOLD}."
            )

        if abstain_reason:
            tiers = {
                "City": "Medium" if max_share >= 0.20 else "Low",
                "Area": "Low",
                "Road": "Abstain",
                "Building": "Abstain",
                "Floor": "Abstain",
            }
        else:
            tiers = {
                "City": "High",
                "Area": "High" if max_share >= 0.55 else "Medium",
                "Road": "High" if (max_share >= 0.70 and n_street_verified >= 1 and n_verified >= 2) else ("Medium" if (max_share >= 0.45 and n_street_verified >= 1) else "Low"),
                "Building": "High" if (max_share >= 0.85 and n_street_verified >= 2) else ("Medium" if n_street_verified >= 1 else "Low"),
                "Floor": "Low",
            }
        if tier_overrides:
            for k, v in tier_overrides.items():
                if k in tiers:
                    tiers[k] = v

        if not abstain_reason and n_street_verified == 0:
            if tiers.get("Road") not in ("Low", "Abstain"):
                tiers["Road"] = "Low"
            if tiers.get("Building") not in ("Low", "Abstain"):
                tiers["Building"] = "Low"

        radius_exceeded = mc_radius_m is not None and float(mc_radius_m) > float(max_pinpoint_radius_m)
        cap_reasons: list[str] = []
        if not abstain_reason:
            if tiers.get("Road") in ("Low", "Abstain") or n_street_verified == 0:
                cap_reasons.append(
                    f"Road={tiers.get('Road')}, n_street_verified={n_street_verified}, n_landmark_verified={n_landmark_verified} "
                    "(PINPOINT requires Road>=Medium and n_street_verified>=1)"
                )
            if radius_exceeded:
                cap_reasons.append(
                    f"mc_radius_m={float(mc_radius_m):.1f} m > {float(max_pinpoint_radius_m):.1f} m"
                )
            if cross_modal_conflict:
                cap_reasons.append("cross_modal_conflict=True (independent modalities disagree)")

        cap_reason = ""
        if abstain_reason:
            decision = "ABSTAIN"
        elif cap_reasons:
            decision = "SHORTLIST"
            cap_reason = "Capped at SHORTLIST: " + "; ".join(cap_reasons) + "."
        else:
            decision = "PINPOINT"

        return {
            "decision": decision,
            "verdict_class": "EXACT" if decision == "PINPOINT" else decision,
            "abstain_reason": abstain_reason,
            "cap_reason": cap_reason,
            "CONFLICTING_CUES": conflicting,
            "cross_modal_conflict": bool(cross_modal_conflict),
            "mc_radius_m": mc_radius_m,
            "conflict_reasons": conflict_info["reasons"],
            "level": lv,
            "top_candidate": top["name"],
            "max_share": round(max_share, 4),
            "n_verified": n_verified,
            "n_street_verified": n_street_verified,
            "n_landmark_verified": n_landmark_verified,
            "confidence_tiers": tiers,
            "rankings": rows,
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "EvidentialBoard":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        board = cls(case_id=raw.get("case", "unknown"), media_paths=raw.get("media", []))
        board.data = raw
        return board
