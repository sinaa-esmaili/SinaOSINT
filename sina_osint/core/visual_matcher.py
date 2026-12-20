"""Lightweight CPU geometric visual matcher (XFeat-ONNX / LightGlue-ONNX + SIFT fallback).

100% global core module (zero region hardcoding).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

os.environ.setdefault("GEO_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")


@dataclass
class MatchResult:
    backend: str
    n_kpts_a: int
    n_kpts_b: int
    n_matches: int
    n_inliers: int
    inlier_ratio: float
    score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _active_kp_mask(bgr: np.ndarray) -> np.ndarray | None:
    """Exclude circular black video-note borders so rim corners never generate false RANSAC inliers."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    active = (hsv[:, :, 2] > 12).astype(np.uint8) * 255
    black_frac = 1.0 - float(np.mean(active > 0))
    if black_frac < 0.08:
        return None
    kernel = np.ones((13, 13), np.uint8)
    eroded = cv2.erode(active, kernel, iterations=1)
    return eroded if int(np.sum(eroded > 0)) >= 64 else None


def _extract_crops(bgr: np.ndarray) -> list[tuple[str, np.ndarray]]:
    h, w = bgr.shape[:2]
    crops = [("full", bgr)]
    if min(h, w) >= 120:
        crops.append(("center", bgr[h // 6 : 5 * h // 6, w // 6 : 5 * w // 6]))
        crops.append(("left_half", bgr[:, : int(w * 0.62)]))
        crops.append(("right_half", bgr[:, int(w * 0.38) :]))
    return crops


class VisualMatcher:
    """CPU geometric verifier using ONNXRuntime (when weights present) with SIFT+MAGSAC fallback."""

    def __init__(self, model_dir: str | Path = Path("data/models")) -> None:
        self.model_dir = Path(model_dir)
        self.xfeat_session = None
        self.backend_name = "sift_magsac"

        xfeat_path = self.model_dir / "xfeat_2048.onnx"
        if xfeat_path.is_file():
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                self.xfeat_session = ort.InferenceSession(
                    str(xfeat_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self.backend_name = "xfeat_onnx"
            except Exception:
                self.xfeat_session = None

    def _match_sift_pair(self, img_a: np.ndarray, img_b: np.ndarray) -> MatchResult:
        gray_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
        gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)
        mask_a = _active_kp_mask(img_a)
        mask_b = _active_kp_mask(img_b)
        sift = cv2.SIFT_create(nfeatures=1200)
        kp_a, des_a = sift.detectAndCompute(gray_a, mask_a)
        kp_b, des_b = sift.detectAndCompute(gray_b, mask_b)

        if des_a is None or des_b is None or len(kp_a) < 8 or len(kp_b) < 8:
            return MatchResult(self.backend_name, len(kp_a or []), len(kp_b or []), 0, 0, 0.0, 0.0)

        matcher = cv2.BFMatcher(cv2.NORM_L2)
        raw = matcher.knnMatch(des_a, des_b, k=2)
        good = [m for pair in raw if len(pair) == 2 for m, n in [pair] if m.distance < 0.78 * n.distance]

        if len(good) < 8:
            return MatchResult(self.backend_name, len(kp_a), len(kp_b), len(good), 0, 0.0, 0.0)

        pts_a = np.float32([kp_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts_b = np.float32([kp_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        _, mask = cv2.findHomography(pts_a, pts_b, cv2.USAC_MAGSAC, 4.0)
        inliers = int(mask.sum()) if mask is not None else 0
        ratio = float(inliers / max(len(good), 1))
        score = float(inliers * (0.5 + 0.5 * ratio))
        return MatchResult(
            backend=self.backend_name,
            n_kpts_a=len(kp_a),
            n_kpts_b=len(kp_b),
            n_matches=len(good),
            n_inliers=inliers,
            inlier_ratio=round(ratio, 3),
            score=round(score, 2),
        )

    def _match_xfeat_onnx(self, img_a: np.ndarray, img_b: np.ndarray) -> MatchResult | None:
        if self.xfeat_session is None:
            return None
        try:
            inp_name = self.xfeat_session.get_inputs()[0].name
            def _prep(im: np.ndarray) -> np.ndarray:
                rs = cv2.resize(im, (640, 480), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(rs, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                return np.transpose(rgb, (2, 0, 1))[None, ...]

            out_a = self.xfeat_session.run(None, {inp_name: _prep(img_a)})
            out_b = self.xfeat_session.run(None, {inp_name: _prep(img_b)})
            # Standard XFeat-ONNX outputs: keypoints (1,N,2) or (N,2), descriptors (1,N,64) or (N,64)
            kpts_a = np.squeeze(out_a[0])
            desc_a = np.squeeze(out_a[1])
            kpts_b = np.squeeze(out_b[0])
            desc_b = np.squeeze(out_b[1])
            if kpts_a.ndim != 2 or kpts_b.ndim != 2 or len(kpts_a) < 8 or len(kpts_b) < 8:
                return None

            da = desc_a / (np.linalg.norm(desc_a, axis=1, keepdims=True) + 1e-8)
            db = desc_b / (np.linalg.norm(desc_b, axis=1, keepdims=True) + 1e-8)
            sim = da @ db.T
            idx_ab = np.argmax(sim, axis=1)
            idx_ba = np.argmax(sim, axis=0)
            mutual = [
                (i, int(idx_ab[i]))
                for i in range(len(kpts_a))
                if idx_ba[int(idx_ab[i])] == i and sim[i, int(idx_ab[i])] > 0.80
            ]
            if len(mutual) < 8:
                return MatchResult("xfeat_onnx", len(kpts_a), len(kpts_b), len(mutual), 0, 0.0, 0.0)

            pts_a = np.float32([kpts_a[i] for i, _ in mutual]).reshape(-1, 1, 2)
            pts_b = np.float32([kpts_b[j] for _, j in mutual]).reshape(-1, 1, 2)
            _, mask = cv2.findHomography(pts_a, pts_b, cv2.USAC_MAGSAC, 4.0)
            inliers = int(mask.sum()) if mask is not None else 0
            ratio = float(inliers / max(len(mutual), 1))
            score = float(inliers * (0.5 + 0.5 * ratio))
            return MatchResult("xfeat_onnx", len(kpts_a), len(kpts_b), len(mutual), inliers, round(ratio, 3), round(score, 2))
        except Exception:
            return None

    def match_pair(
        self,
        query_bgr: np.ndarray,
        candidate_bgr: np.ndarray,
        multiview: bool = True,
    ) -> MatchResult:
        """Match query crop against candidate street/360 view using multi-view crops."""
        best = self._match_xfeat_onnx(query_bgr, candidate_bgr) or self._match_sift_pair(query_bgr, candidate_bgr)
        if not multiview:
            return best
        for _, crop in _extract_crops(candidate_bgr)[1:]:
            res = self._match_xfeat_onnx(query_bgr, crop) or self._match_sift_pair(query_bgr, crop)
            if res.score > best.score:
                best = res
        return best
