"""Stage 0 Global Visual Geolocation Prior using ONNX GeoCLIP ViT-L/14 (CPU-only).

100% global core module:
- ZERO oracle / ground-truth reads or imports.
- ZERO hardcoded city coordinates.
- Pure `onnxruntime` CPU execution (zero PyTorch dependency).
- Clean offline fallback (`ok=False, backend="offline_fallback"`) when model files are absent.
"""

from __future__ import annotations

import csv
import gc
import math
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from sina_osint.core.evidential_board import haversine_m

os.environ.setdefault("GEO_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

DEFAULT_GEOCLIP_DIR = Path("data/models/geoclip")
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

# Global singleton cache keyed by (resolved model directory, enable_synthetic_grid)
_PRIOR_CACHE: dict[tuple[str, bool], "GeoCLIPVisualPrior"] = {}


def _resolve_enable_synthetic_grid(enable_synthetic_grid: bool | None) -> bool:
    if enable_synthetic_grid is not None:
        return bool(enable_synthetic_grid)
    return os.environ.get("SINA_ENABLE_SYNTHETIC_GRID", "0").strip().lower() in ("1", "true", "yes")


def _load_rgb_pil(image_or_path: str | Path | np.ndarray | Image.Image) -> Image.Image | None:
    if isinstance(image_or_path, Image.Image):
        return image_or_path.convert("RGB")
    if isinstance(image_or_path, np.ndarray):
        if image_or_path.size == 0 or image_or_path.ndim != 3:
            return None
        # Assume OpenCV BGR ndarray
        rgb = cv2.cvtColor(image_or_path, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb, mode="RGB")
    p = Path(image_or_path)
    if not p.is_file():
        return None
    try:
        with Image.open(p) as im:
            transposed = ImageOps.exif_transpose(im)
            return transposed.convert("RGB")
    except Exception:
        return None


def _preprocess_clip_image(im: Image.Image, size: int = 224) -> np.ndarray:
    """CLIP ViT preprocessing: shortest-edge bicubic resize, center crop, mean/std normalize."""
    w, h = im.size
    if w <= 0 or h <= 0:
        raise ValueError("Invalid image dimensions")
    if w < h:
        new_w = size
        new_h = max(size, int(round(h * size / float(w))))
    else:
        new_h = size
        new_w = max(size, int(round(w * size / float(h))))
    resized = im.resize((new_w, new_h), Image.Resampling.BICUBIC)
    left = max(0, (new_w - size) // 2)
    top = max(0, (new_h - size) // 2)
    cropped = resized.crop((left, top, left + size, top + size))
    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    arr = (arr - CLIP_MEAN) / CLIP_STD
    chw = np.transpose(arr, (2, 0, 1))
    return chw[None, ...].astype(np.float32)


def _l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, eps)


def _load_coordinates_csv(csv_path: Path) -> np.ndarray:
    """Load 100K GPS gallery CSV -> float32 ndarray of shape (N, 2) preserving 1:1 row alignment."""
    coords: list[tuple[float, float]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_lat = row.get("LAT") if "LAT" in row else row.get("lat")
            raw_lon = row.get("LON") if "LON" in row else row.get("lon")
            lat_s = (raw_lat or "").strip()
            lon_s = (raw_lon or "").strip()
            if not lat_s or not lon_s:
                coords.append((math.nan, math.nan))
                continue
            try:
                lat = float(lat_s)
                lon = float(lon_s)
                if not (math.isfinite(lat) and math.isfinite(lon) and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                    coords.append((math.nan, math.nan))
                else:
                    coords.append((lat, lon))
            except Exception:
                coords.append((math.nan, math.nan))
    return np.asarray(coords, dtype=np.float32)


def _haversine_km_vec(lat0: float, lon0: float, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    r = 6371.0
    p1 = math.radians(lat0)
    p2 = np.radians(lats)
    dp = p2 - p1
    dl = np.radians(lons - lon0)
    a = np.sin(dp * 0.5) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(dl * 0.5) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _circular_lon_mean(lons_deg: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Compute weighted circular mean longitude in degrees (antimeridian-safe)."""
    lons = np.asarray(lons_deg, dtype=np.float64).reshape(-1)
    if lons.size == 0:
        return 0.0
    if weights is None:
        w = np.ones(lons.size, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.size != lons.size:
            w = np.ones(lons.size, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        w = np.ones(lons.size, dtype=np.float64)
        w_sum = float(lons.size)
    rad = np.radians(lons)
    sin_m = float(np.sum(w * np.sin(rad)) / w_sum)
    cos_m = float(np.sum(w * np.cos(rad)) / w_sum)
    if math.hypot(sin_m, cos_m) < 1e-12:
        return float(lons[0])
    return math.degrees(math.atan2(sin_m, cos_m))


def _count_local_gallery_density(
    coords: np.ndarray,
    valid_mask: np.ndarray,
    lat: float,
    lon: float,
    radius_km: float = 50.0,
) -> int:
    """Count valid gallery pins within `radius_km` of (lat, lon) (fast bbox prefilter)."""
    dlat = radius_km / 110.574
    cos_lat = max(0.05, abs(math.cos(math.radians(lat))))
    dlon = min(180.0, radius_km / (111.320 * cos_lat))
    lats = coords[:, 0]
    lons = coords[:, 1]
    lat_ok = valid_mask & (np.abs(lats - lat) <= dlat)
    if lon - dlon < -180.0 or lon + dlon > 180.0:
        lon_diff = np.abs(((lons - lon + 180.0) % 360.0) - 180.0)
        cand = lat_ok & (lon_diff <= dlon)
    else:
        cand = lat_ok & (np.abs(lons - lon) <= dlon)
    if not np.any(cand):
        return 0
    d_km = _haversine_km_vec(lat, lon, lats[cand], lons[cand])
    return int(np.sum(d_km <= float(radius_km)))


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    if values.size == 0:
        return 9999.0
    order = np.argsort(values)
    v_s = values[order]
    w_s = weights[order]
    cdf = np.cumsum(w_s)
    total = float(cdf[-1]) if cdf.size > 0 else 0.0
    if total <= 0.0:
        return float(np.median(values))
    idx = int(np.searchsorted(cdf, 0.5 * total))
    idx = min(idx, v_s.size - 1)
    return float(v_s[idx])


def precompute_gallery_embeddings(
    model_dir: str | Path = DEFAULT_GEOCLIP_DIR,
    batch_size: int = 4096,
    force: bool = False,
) -> Path:
    """Compute and cache L2-normalized float16 location embeddings for the 100K GPS gallery."""
    md = Path(model_dir)
    out_path = md / "gallery_embeds.npy"
    if out_path.is_file() and not force:
        return out_path

    loc_model = md / "location_model.onnx"
    csv_path = md / "coordinates_100K.csv"
    if not loc_model.is_file() or not csv_path.is_file():
        raise FileNotFoundError(f"Missing GeoCLIP files in {md}")

    coords = _load_coordinates_csv(csv_path)
    n = coords.shape[0]
    if n == 0:
        raise ValueError("Empty coordinates_100K.csv")

    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(loc_model), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    embeds: list[np.ndarray] = []
    for start in range(0, n, batch_size):
        batch = coords[start : start + batch_size].astype(np.float32)
        out = np.asarray(sess.run([out_name], {in_name: batch})[0], dtype=np.float32)
        out = _l2_normalize(out, axis=1)
        embeds.append(out.astype(np.float16))

    all_emb = np.vstack(embeds)
    np.save(out_path, all_emb)
    del sess, embeds
    gc.collect()
    return out_path


class GeoCLIPVisualPrior:
    """Singleton CPU ONNX GeoCLIP ViT-L/14 visual geolocation prior."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_GEOCLIP_DIR,
        enable_synthetic_grid: bool | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.enable_synthetic_grid = _resolve_enable_synthetic_grid(enable_synthetic_grid)
        self.vision_path = self.model_dir / "vision_model_int8.onnx"
        self.loc_path = self.model_dir / "location_model.onnx"
        self.csv_path = self.model_dir / "coordinates_100K.csv"
        self.embeds_path = self.model_dir / "gallery_embeds.npy"
        self.packs_dir = self.model_dir / "augmented_packs"
        self._loaded_packs: list[str] = []
        self._base_gallery_size: int = 0
        self._sess: Any = None
        self._in_name: str = "pixel_values"
        self._out_name: str = "image_embeds"
        self._coords: np.ndarray | None = None
        self._gallery_embeds: np.ndarray | None = None
        self._ready = False

    def is_available(self) -> bool:
        return (
            self.vision_path.is_file()
            and self.csv_path.is_file()
            and (self.embeds_path.is_file() or self.loc_path.is_file())
        )

    def _ensure_loaded(self) -> bool:
        if self._ready:
            return True
        if not self.is_available():
            return False
        if not self.embeds_path.is_file():
            precompute_gallery_embeddings(self.model_dir)

        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(
            str(self.vision_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._in_name = self._sess.get_inputs()[0].name
        self._out_name = self._sess.get_outputs()[0].name
        base_coords = _load_coordinates_csv(self.csv_path)
        base_embeds = np.load(self.embeds_path, mmap_mode="r", allow_pickle=False)
        if base_coords.shape[0] != base_embeds.shape[0]:
            raise ValueError(
                f"Gallery row mismatch: coords={base_coords.shape[0]} vs embeds={base_embeds.shape[0]}"
            )
        self._base_gallery_size = int(base_coords.shape[0])
        self._loaded_packs = []
        coord_parts: list[np.ndarray] = [base_coords]
        embed_parts: list[np.ndarray] = [np.asarray(base_embeds)]

        # Seamlessly load any pluggable sparse-region overlay packs (RT-15 aligned).
        # Uniform synthetic `--no-osm` grid packs are strictly opt-in (`enable_synthetic_grid=True`).
        if self.packs_dir.is_dir():
            import json
            import logging

            log = logging.getLogger(__name__)
            expected_dim = int(base_embeds.shape[1]) if base_embeds.ndim == 2 else 0
            for csv_p in sorted(self.packs_dir.glob("*_coords.csv")):
                pack_name = csv_p.name[: -len("_coords.csv")]
                emb_p = self.packs_dir / f"{pack_name}_embeds.npy"
                meta_p = self.packs_dir / f"{pack_name}_meta.json"
                if meta_p.is_file():
                    try:
                        p_meta = json.loads(meta_p.read_text(encoding="utf-8"))
                        is_synth = bool(
                            p_meta.get(
                                "synthetic_grid",
                                p_meta.get("source") == "public_urban_grid" and int(p_meta.get("n_osm_raw", 0)) == 0,
                            )
                        )
                        if is_synth and not self.enable_synthetic_grid:
                            log.info("Skipping synthetic grid pack %s (opt-in via --enable-synthetic-grid)", pack_name)
                            continue
                    except Exception:
                        pass
                if not emb_p.is_file():
                    log.warning("Skipping augmented pack %s: missing embeds file %s", pack_name, emb_p)
                    continue
                try:
                    p_coords = _load_coordinates_csv(csv_p)
                    p_embeds = np.load(emb_p, allow_pickle=False)
                    if (
                        p_coords.ndim != 2
                        or p_coords.shape[1] != 2
                        or p_embeds.ndim != 2
                        or p_coords.shape[0] != p_embeds.shape[0]
                        or (expected_dim > 0 and p_embeds.shape[1] != expected_dim)
                    ):
                        log.warning(
                            "Skipping augmented pack %s: shape mismatch coords=%s embeds=%s (expected_dim=%d)",
                            pack_name,
                            p_coords.shape,
                            p_embeds.shape,
                            expected_dim,
                        )
                        continue
                    coord_parts.append(p_coords.astype(np.float32))
                    embed_parts.append(p_embeds.astype(base_embeds.dtype, copy=False))
                    self._loaded_packs.append(pack_name)
                except Exception as exc:
                    log.warning("Skipping augmented pack %s due to load error: %s", pack_name, exc)

        if len(coord_parts) > 1:
            self._coords = np.vstack(coord_parts)
            self._gallery_embeds = np.vstack(embed_parts)
        else:
            self._coords = base_coords
            self._gallery_embeds = base_embeds
        if self._coords.shape[0] != self._gallery_embeds.shape[0]:
            raise ValueError(
                f"Merged gallery row mismatch: coords={self._coords.shape[0]} vs embeds={self._gallery_embeds.shape[0]}"
            )
        self._ready = True
        return True

    def encode_image(self, image_or_path: str | Path | np.ndarray | Image.Image) -> np.ndarray | None:
        if not self._ensure_loaded():
            return None
        im = _load_rgb_pil(image_or_path)
        if im is None:
            return None
        x = _preprocess_clip_image(im, size=224)
        raw = np.asarray(self._sess.run([self._out_name], {self._in_name: x})[0], dtype=np.float32).reshape(-1)
        if raw.size == 0 or not bool(np.isfinite(raw).all()) or float(np.linalg.norm(raw)) < 1e-6:
            return None
        emb = _l2_normalize(raw, axis=0)
        return emb

    def encode_images_batch(
        self,
        images: list[str | Path | np.ndarray | Image.Image],
        batch_size: int = 8,
    ) -> list[np.ndarray | None]:
        """Encode a list of images in ONNX batches with safe single-image fallback."""
        if not images:
            return []
        if not self._ensure_loaded():
            return [None] * len(images)

        results: list[np.ndarray | None] = [None] * len(images)
        bs = max(1, int(batch_size))
        for start in range(0, len(images), bs):
            chunk = images[start : start + bs]
            xs: list[np.ndarray] = []
            valid_pos: list[int] = []
            for j, item in enumerate(chunk):
                try:
                    im = _load_rgb_pil(item)
                    if im is None:
                        continue
                    xs.append(_preprocess_clip_image(im, size=224))
                    valid_pos.append(start + j)
                except Exception:
                    continue
            if not xs:
                continue
            try:
                batch_x = np.concatenate(xs, axis=0)
                raw = np.asarray(self._sess.run([self._out_name], {self._in_name: batch_x})[0], dtype=np.float32)
                if raw.ndim == 1 and len(valid_pos) == 1:
                    raw = raw.reshape(1, -1)
                if raw.shape[0] != len(valid_pos):
                    raise RuntimeError(f"Batch shape mismatch: {raw.shape} vs {len(valid_pos)}")
                for k, pos in enumerate(valid_pos):
                    raw_vec = raw[k]
                    if raw_vec.size == 0 or not bool(np.isfinite(raw_vec).all()) or float(np.linalg.norm(raw_vec)) < 1e-6:
                        continue
                    vec = _l2_normalize(raw_vec, axis=0)
                    if bool(np.isfinite(vec).all()) and float(np.linalg.norm(vec)) >= 1e-6:
                        results[pos] = vec
            except Exception:
                # Safe fallback to single-image inference if dynamic batch dim is unsupported
                for pos in valid_pos:
                    try:
                        results[pos] = self.encode_image(images[pos])
                    except Exception:
                        results[pos] = None
        return results

    def score_embedding(
        self,
        img_emb: np.ndarray,
        top_k: int = 5,
        cluster_radius_km: float = 50.0,
        logit_scale: float = 55.0,
    ) -> dict[str, Any]:
        def _fail_closed(backend: str) -> dict[str, Any]:
            return {
                "ok": False,
                "backend": backend,
                "top1_cluster_prob": 0.0,
                "peak_sim": 0.0,
                "entropy_norm": 1.0,
                "spatial_dispersion_km": 9999.0,
                "confidence": 0.0,
                "is_high_entropy": True,
                "clusters": [],
            }

        if not self._ensure_loaded() or self._coords is None or self._gallery_embeds is None:
            return _fail_closed("offline_fallback")

        raw_emb = np.asarray(img_emb, dtype=np.float32).reshape(-1)
        if raw_emb.size == 0 or not bool(np.isfinite(raw_emb).all()):
            return _fail_closed("invalid_embedding")
        if float(np.linalg.norm(raw_emb)) < 1e-12:
            return _fail_closed("invalid_embedding")

        emb = _l2_normalize(raw_emb, axis=0)
        if not bool(np.isfinite(emb).all()):
            return _fail_closed("invalid_embedding")

        # Compute cosine similarities in chunks to keep RAM footprint tiny
        n = int(self._gallery_embeds.shape[0])
        if n <= 0 or self._coords.shape[0] != n:
            return _fail_closed("gallery_mismatch")

        sims = np.empty(n, dtype=np.float32)
        chunk = 25000
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            sims[s:e] = np.asarray(self._gallery_embeds[s:e], dtype=np.float32) @ emb

        # Filter out any non-finite coordinates or similarities
        valid_coord_mask = np.isfinite(self._coords).all(axis=1) & np.isfinite(sims)
        n_valid = int(np.sum(valid_coord_mask))
        if n_valid == 0:
            return _fail_closed("no_valid_gallery_entries")
        sims = np.where(valid_coord_mask, sims, -np.inf)

        # Focus on Top-200 gallery candidates for clustering & calibrated entropy
        pool_n = min(200, n_valid)
        top_idx = np.argpartition(sims, -pool_n)[-pool_n:]
        top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
        top_sims = sims[top_idx]
        if not bool(np.isfinite(top_sims).all()):
            return _fail_closed("non_finite_similarity")
        top_lats = self._coords[top_idx, 0]
        top_lons = self._coords[top_idx, 1]

        # Temperature-scaled softmax over Top-200
        logits = (top_sims - float(np.max(top_sims))) * float(logit_scale)
        exp_l = np.exp(np.clip(logits, -40.0, 0.0))
        probs = exp_l / max(1e-12, float(np.sum(exp_l)))

        # Normalized Shannon entropy over Top-100
        p100 = probs[: min(100, probs.size)]
        p100 = p100 / max(1e-12, float(np.sum(p100)))
        ent = -float(np.sum(p100 * np.log(np.maximum(p100, 1e-12))))
        entropy_norm = ent / math.log(max(2, p100.size))

        # Spatial dispersion: probability-weighted median distance (km) of Top-50 from Top-1
        p50 = probs[: min(50, probs.size)]
        d50_km = _haversine_km_vec(
            float(top_lats[0]),
            float(top_lons[0]),
            top_lats[: min(50, top_lats.size)],
            top_lons[: min(50, top_lons.size)],
        )
        spatial_dispersion_km = _weighted_median(d50_km, p50)

        # Greedy regional clustering (50 km) with tight 5 km sub-cluster centroid refinement
        used = np.zeros(pool_n, dtype=bool)
        clusters: list[dict[str, Any]] = []
        for i in range(pool_n):
            if used[i]:
                continue
            lat_i = float(top_lats[i])
            lon_i = float(top_lons[i])
            d_km = _haversine_km_vec(lat_i, lon_i, top_lats, top_lons)
            members = (~used) & (d_km <= float(cluster_radius_km))
            used[members] = True
            m_probs = probs[members]
            m_lats = top_lats[members]
            m_lons = top_lons[members]
            mass = float(np.sum(m_probs))

            # Tight 5 km sub-cluster centroid around peak for sharper point estimate
            d_tight = _haversine_km_vec(lat_i, lon_i, m_lats, m_lons)
            tight = d_tight <= 5.0
            if np.any(tight):
                tw = m_probs[tight]
                tw_sum = max(1e-12, float(np.sum(tw)))
                c_lat = float(np.sum(m_lats[tight] * tw) / tw_sum)
                c_lon = _circular_lon_mean(m_lons[tight], tw)
                sub_radius_m = float(np.max(d_tight[tight]) * 1000.0) if int(np.sum(tight)) > 1 else 1200.0
            else:
                c_lat, c_lon = lat_i, lon_i
                sub_radius_m = 2500.0

            clusters.append(
                {
                    "lat": round(c_lat, 6),
                    "lon": round(c_lon, 6),
                    "cluster_prob": round(mass, 4),
                    "peak_sim": round(float(top_sims[i]), 4),
                    "n_points": int(np.sum(members)),
                    "sub_radius_m": round(sub_radius_m, 1),
                }
            )

        # BUG-V53-01 fix: sort regional clusters by total posterior mass, not single-point peak sim
        clusters.sort(key=lambda c: (c["cluster_prob"], c["peak_sim"]), reverse=True)
        # Preserve all Top-200 cluster masses BEFORE truncating to top_k so entropy_norm
        # never lumps residual mass into a single bin or shrinks log(K) as K increases (RTO-03).
        all_cluster_masses = np.asarray([max(0.0, float(c["cluster_prob"])) for c in clusters], dtype=np.float64)
        clusters = clusters[: max(1, int(top_k))]

        top1_cluster_prob = float(clusters[0]["cluster_prob"]) if clusters else 0.0
        peak_sim = float(top_sims[0]) if top_sims.size > 0 else 0.0

        # Recompute spatial dispersion relative to the winning cluster centroid
        if clusters:
            d50_km = _haversine_km_vec(
                float(clusters[0]["lat"]),
                float(clusters[0]["lon"]),
                top_lats[: min(50, top_lats.size)],
                top_lons[: min(50, top_lons.size)],
            )
            spatial_dispersion_km = _weighted_median(d50_km, p50)

        # Compute CLUSTER-level spatial Shannon entropy with a monotone fixed denominator
        # log(max(2, top_k + 1)) across all regional clusters (RTO-03).
        total_mass = float(np.sum(all_cluster_masses))
        if all_cluster_masses.size >= 2 and total_mass > 0.0:
            cp = all_cluster_masses / total_mass
            cp = cp[cp > 1e-12]
            c_ent = -float(np.sum(cp * np.log(cp))) if cp.size >= 2 else 0.0
            fixed_denom = math.log(max(2, int(top_k) + 1))
            entropy_norm = min(1.0, c_ent / fixed_denom)
        else:
            entropy_norm = 0.0

        # Local gallery-density normalization (RT-07) so sparse non-Western regions are not
        # mathematically starved relative to dense Paris/SF/NYC clusters.
        raw_cluster_masses: list[float] = []
        norm_weights: list[float] = []
        for c in clusters:
            d_local = _count_local_gallery_density(
                self._coords,
                valid_coord_mask,
                float(c["lat"]),
                float(c["lon"]),
                radius_km=float(cluster_radius_km),
            )
            c["local_gallery_density"] = d_local
            c["gallery_capture_ratio"] = round(float(c["n_points"]) / max(1, min(pool_n, d_local)), 4)
            m = max(0.0, float(c["cluster_prob"]))
            raw_cluster_masses.append(m)
            norm_weights.append(m / math.sqrt(max(8.0, float(d_local))))
        rem_raw = max(0.0, 1.0 - sum(raw_cluster_masses))
        rem_norm = rem_raw / math.sqrt(120.0)
        z_norm = sum(norm_weights) + rem_norm
        for c, nw in zip(clusters, norm_weights):
            c["density_norm_prob"] = round(float(nw / max(1e-12, z_norm)), 4)

        top1_local_density = int(clusters[0].get("local_gallery_density", 9999)) if clusters else 9999
        top1_density_norm_prob = float(clusters[0].get("density_norm_prob", 0.0)) if clusters else 0.0
        top1_n_points = int(clusters[0].get("n_points", 0)) if clusters else 0

        # Composite confidence in [0, 1] combining peak mass, inverse cluster entropy, and spatial tightness
        tight_score = max(0.0, min(1.0, 1.0 - (spatial_dispersion_km / 600.0)))
        ent_score = max(0.0, min(1.0, 1.0 - entropy_norm))
        sim_score = max(0.0, min(1.0, (peak_sim - 0.15) / 0.35))
        eff_prob = top1_cluster_prob
        sparse_calibrated_match = (
            top1_local_density < 150
            and top1_n_points >= 2
            and peak_sim >= 0.45
            and spatial_dispersion_km <= 25.0
            and top1_density_norm_prob >= 0.65
        )
        if sparse_calibrated_match:
            eff_prob = max(top1_cluster_prob, top1_density_norm_prob)
        confidence = round(
            float(0.40 * min(1.0, eff_prob) + 0.25 * tight_score + 0.20 * ent_score + 0.15 * sim_score),
            4,
        )

        if not all(
            math.isfinite(x)
            for x in (top1_cluster_prob, peak_sim, entropy_norm, spatial_dispersion_km, confidence, top1_density_norm_prob)
        ):
            return _fail_closed("non_finite_metrics")

        # Principled spatial-consensus gate (rejects flat/weak decoys while accepting tight landmarks)
        ent_fail = entropy_norm > 0.72 and not (sparse_calibrated_match and top1_density_norm_prob >= 0.70)
        is_high_entropy = (
            spatial_dispersion_km > 250.0
            or ent_fail
            or eff_prob < 0.65
            or peak_sim < 0.34
        )

        return {
            "ok": True,
            "backend": "geoclip_vitl14_onnx",
            "top1_cluster_prob": round(top1_cluster_prob, 4),
            "top1_density_norm_prob": round(top1_density_norm_prob, 4),
            "top1_local_gallery_density": top1_local_density,
            "peak_sim": round(peak_sim, 4),
            "entropy_norm": round(entropy_norm, 4),
            "spatial_dispersion_km": round(spatial_dispersion_km, 1),
            "confidence": confidence,
            "is_high_entropy": bool(is_high_entropy),
            "clusters": clusters,
        }


def get_visual_prior_engine(
    model_dir: str | Path = DEFAULT_GEOCLIP_DIR,
    enable_synthetic_grid: bool | None = None,
) -> GeoCLIPVisualPrior:
    eff_synth = _resolve_enable_synthetic_grid(enable_synthetic_grid)
    key = (str(Path(model_dir).resolve()), eff_synth)
    if key not in _PRIOR_CACHE:
        _PRIOR_CACHE[key] = GeoCLIPVisualPrior(model_dir=model_dir, enable_synthetic_grid=eff_synth)
    return _PRIOR_CACHE[key]


def _apply_bg_mask_for_pil(
    image_or_path: str | Path | np.ndarray | Image.Image,
    background_mask: np.ndarray | None,
) -> Image.Image | None:
    im = _load_rgb_pil(image_or_path)
    if im is None:
        return None
    if background_mask is None:
        return im
    arr = np.asarray(im, dtype=np.uint8).copy()
    if background_mask.shape[:2] == arr.shape[:2]:
        arr[background_mask == 0] = 127
    else:
        import logging

        logging.getLogger(__name__).warning(
            "background_mask shape %s does not match image shape %s; resizing mask",
            background_mask.shape[:2],
            arr.shape[:2],
        )
        resized = cv2.resize(
            background_mask.astype(np.uint8),
            (arr.shape[1], arr.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        arr[resized == 0] = 127
    return Image.fromarray(arr, mode="RGB")


def predict_visual_prior(
    image_or_path: str | Path | np.ndarray | Image.Image,
    top_k: int = 5,
    cluster_radius_km: float = 50.0,
    background_mask: np.ndarray | None = None,
    model_dir: str | Path = DEFAULT_GEOCLIP_DIR,
    enable_synthetic_grid: bool | None = None,
    return_embedding: bool = False,
) -> dict[str, Any]:
    """Run Stage 0 global visual geolocation prior on a single image."""
    engine = get_visual_prior_engine(model_dir=model_dir, enable_synthetic_grid=enable_synthetic_grid)
    if not engine.is_available():
        return {
            "ok": False,
            "backend": "offline_fallback",
            "top1_cluster_prob": 0.0,
            "peak_sim": 0.0,
            "entropy_norm": 1.0,
            "spatial_dispersion_km": 9999.0,
            "confidence": 0.0,
            "is_high_entropy": True,
            "clusters": [],
        }
    im = _apply_bg_mask_for_pil(image_or_path, background_mask)
    if im is None:
        return {
            "ok": False,
            "backend": "image_load_failed",
            "is_high_entropy": True,
            "clusters": [],
        }
    emb = engine.encode_image(im)
    if emb is None:
        return {
            "ok": False,
            "backend": "encode_failed",
            "is_high_entropy": True,
            "clusters": [],
        }
    out = engine.score_embedding(emb, top_k=top_k, cluster_radius_km=cluster_radius_km)
    if return_embedding:
        out["_embedding"] = emb
    return out


def predict_visual_prior_ensemble(
    images_or_paths: list[str | Path | np.ndarray | Image.Image],
    weights: list[float] | None = None,
    top_k: int = 5,
    cluster_radius_km: float = 50.0,
    model_dir: str | Path = DEFAULT_GEOCLIP_DIR,
    enable_synthetic_grid: bool | None = None,
    return_embedding: bool = False,
) -> dict[str, Any]:
    """Fuse multiple crops or multi-photo folder images via weighted L2-normalized embedding mean."""
    engine = get_visual_prior_engine(model_dir=model_dir, enable_synthetic_grid=enable_synthetic_grid)
    if not engine.is_available() or not images_or_paths:
        return {
            "ok": False,
            "backend": "offline_fallback",
            "top1_cluster_prob": 0.0,
            "peak_sim": 0.0,
            "entropy_norm": 1.0,
            "spatial_dispersion_km": 9999.0,
            "confidence": 0.0,
            "is_high_entropy": True,
            "clusters": [],
        }

    embs: list[np.ndarray] = []
    used_w: list[float] = []
    for i, item in enumerate(images_or_paths):
        emb = engine.encode_image(item)
        if emb is not None:
            embs.append(emb)
            w = float(weights[i]) if (weights and i < len(weights)) else 1.0
            used_w.append(max(0.05, w))

    if not embs:
        return {
            "ok": False,
            "backend": "encode_failed",
            "is_high_entropy": True,
            "clusters": [],
        }

    w_arr = np.asarray(used_w, dtype=np.float32)[:, None]
    mat = np.vstack(embs).astype(np.float32)
    mean_emb = np.sum(mat * w_arr, axis=0) / max(1e-8, float(np.sum(w_arr)))
    mean_emb = _l2_normalize(mean_emb.reshape(-1), axis=0)
    out = engine.score_embedding(mean_emb, top_k=top_k, cluster_radius_km=cluster_radius_km)
    out["n_views"] = len(embs)
    if return_embedding:
        out["_embedding"] = mean_emb
    return out


def predict_visual_prior_tta(
    image_or_path: str | Path | np.ndarray | Image.Image,
    top_k: int = 5,
    cluster_radius_km: float = 50.0,
    background_mask: np.ndarray | None = None,
    model_dir: str | Path = DEFAULT_GEOCLIP_DIR,
) -> dict[str, Any]:
    """3-view Test-Time Augmentation (full, center 85% crop, horizontal flip) for borderline images."""
    im = _apply_bg_mask_for_pil(image_or_path, background_mask)
    if im is None:
        return {"ok": False, "backend": "image_load_failed", "is_high_entropy": True, "clusters": []}
    w, h = im.size
    mx = max(0, int(round(w * 0.075)))
    my = max(0, int(round(h * 0.075)))
    center_crop = im.crop((mx, my, max(mx + 16, w - mx), max(my + 16, h - my)))
    hflip = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return predict_visual_prior_ensemble(
        [im, center_crop, hflip],
        weights=[1.2, 1.0, 0.8],
        top_k=top_k,
        cluster_radius_km=cluster_radius_km,
        model_dir=model_dir,
    )
