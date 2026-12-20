# SinaOSINT v6.4.0

**CPU-First, Street-View-Free, Oracle-Free Agentic Visual Geolocation Engine**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests: 176 Passed](https://img.shields.io/badge/Tests-176%20Passed-brightgreen.svg)](.github/workflows/ci.yml)
[![CPU-Only](https://img.shields.io/badge/Compute-CPU--Only%20(`GEO_DEVICE%3Dcpu`)-orange.svg)](#quickstart)

---

## Why This Exists

Most visual geolocation research assumes either **Google Street View (GSV)** coverage or **multi-GPU cloud clusters**. In GSV-free regions—where street-level imagery is sparse, outdated, or absent—standard cross-view retrieval collapses.

**SinaOSINT** is engineered from the ground up to solve urban visual geolocation on **CPU-only laptops** (`GEO_DEVICE=cpu`, `16 GB` RAM, zero PyTorch GPU runtime) using bare-earth terrain, OpenStreetMap micro-topology, multi-temporal satellite change detection, and calibrated Bayesian evidence fusion.

Equally important, SinaOSINT enforces **honest epistemic uncertainty**:
- **Anti-Hallucination Verdicts:** Never emits `PINPOINT` unless street-level verification (`n_street_verified > 0`) and road-level evidence converge; otherwise caps output at `SHORTLIST` or `ABSTAIN`.
- **Berkeley Protocol Chain of Custody:** Every evidence artifact is SHA-256 hashed (`sina_osint/core/ethics.py`) with tamper-verification logs.
- **Strict Oracle-Free Isolation:** Production inference (`sina_osint/`) has zero access to evaluation ground truth (`benchmark/oracle.py`).

---

## Core v6.4.0 Innovations

- **Pluggable Vision-to-Vision Reference Index (`visual_index.py`, `visual_index_math.py`, `sina_osint visual-index build/list`):** Compact `.npz` packs of public Wikimedia Commons geotagged thumbnails encoded with GeoCLIP `vision_model_int8.onnx` (zero raw images kept on disk). Current clean merged Iran index: **`1,215` deduplicated items (`1.36 MB`)** with thresholded non-local CSLS hubness suppression (`tau=0.73`), `<= 5.0 m` cross-pack dedup, full-gallery margin gating, and `exclude_source_ids` prefix filtering.
- **Pluggable Regional Cue Registry (`regional_cues.py`, `regional_cue_registry.py`, `entity_grounder.py`):** Extensible landline area-code & city-bbox registry supporting external `.json` / `.yaml` regional cue packs via `load_regional_cue_pack(path)` (no core regex edits needed), starting with Iran's complete table (Persian `۰۲۱`, Arabic-Indic `٠٢١`, and ASCII `021` digits), order-invariant multi-city/multi-country conflict handling, and foreign Arabic/Dari/Tajik toponym detection.
- **Multi-Cue Mode B Rooftop Bridge (`mode_b_auto.py`):** Top-anchored CIE LAB + vertical Sobel sky-boundary extractor, Parapet VP (`mod 90°`) building-orientation re-ranking, and refined multi-HFOV FABDEM skyline sweep fallback.
- **Opt-In Synthetic Grid Packs (`gallery_augment.py`, `visual_prior.py`, `cli.py`):** Uniform `--no-osm` synthetic urban grids are strictly opt-in via `--enable-synthetic-grid` to prevent uniform-grid attractors.

- **Stage 0 Global Visual Geolocation Prior (`visual_prior.py`):** Pure-ONNX **GeoCLIP ViT-L/14** (`100K` GPS gallery embeddings, `~1.7 s/image` CPU, `~526 MB` peak RAM) with cluster-level spatial Shannon entropy, dispersion calibration, 3-view TTA, multi-photo folder fusion, and deterministic offline fallback.
- **Zero-Shot Scene Router (`scene_router.py`):** **CLIP ViT-B/32 ONNX** fused with geometric CV cues, skin-tone verification for MediaPipe selfie masks, RTL visual-order correction for PaddleOCR Arabic/Persian tokens, bilateral JPEG deblocking, and mixed-script noise filtering.
- **Runtime Self-Diagnostic & Adaptive Recovery (`self_diagnostics.py`):** Detects `ZERO_OCR_TOKENS`, `LOW_SNR_BLUR`, `OVERPASS_TIMEOUT_OR_EMPTY`, `HIGH_VISUAL_ENTROPY`, and `HIGH_CROSS_MODAL_CONFLICT`, running bounded recovery passes (tiled CLAHE OCR, multi-crop/TTA visual prior, 3-mirror Overpass failover, and bbox-scoped cross-modal re-query).
- **Agentic IDE Playbooks:** See [AGENTS.md](AGENTS.md), [CLAUDE.md](CLAUDE.md), and [docs/AGENT_PLAYBOOK.md](docs/AGENT_PLAYBOOK.md) for zero-leakage agent operating workflows.
- **Stage 0 Zero-Prior City-Wide `FABDEM` Pre-Gate:** Prunes flat urban basins directly from a `--city` name using Bristol `FABDEM` bare-earth elevation tiles before querying street networks.
- **Micro-Topology Graph (`micro_topology_graph.py`):** Retains `residential`, `living_street`, `unclassified`, and `service` segments `>= 5.0 m` (capturing `5–10 m` dead-ends, cul-de-sacs, and recesses) and extracts node degrees, turn angles, recess counts, and mouth geometry.
- **6-Channel 1D Spatial Barcode + Subsequence DTW (`sequence_fingerprinter.py`):** Samples every `5 m` uphill along candidate alleys for `(L_setback, R_setback, L_canopy, R_canopy, R_parcel_delta, L_parcel_delta)` and aligns ordered video frames via subsequence Dynamic Time Warping (`4–12 ms/candidate`).
- **`RRF + Pareto Union` Zero-Starvation Funnel (`micro_resection.py`):** `build_pareto_rrf_finalist_pool()` prevents cluster-quota starvation by fusing top candidates across `s_micro`, `wb_right_change`, and `s_micro_topology` into a balanced `N <= 30` finalist pool.
- **Oracle-Free Self-Healing QA Gates (`qa_gate.py`):** Automated sanity checks (`audit_terrain_candidates`, `audit_multitemporal_diff`, `audit_street_captures`, `check_and_neutralize_5d_collapse`) plus `filter_street_facing_keyframes()` (`video_geometry.py`) and hardened indoor/UI/CGI rejection (`outdoor_classifier.py`).
- **Mode B Rooftop / Panoramic Resection (`camera_metrology.py`, `urban_basin_dem.py`):** Combines `GlobalBuildingAtlas LoD1` foreground building heights, `FABDEM` skyline matching, geostationary satellite-dish compasses, `ShadowFinder`/`suncalc` solar bearings, and 7-DOF Monte Carlo resection (`mc_radius`).

---

## Visual Showcase

### Stage 0 Zero-Prior City Pre-Gate (`FABDEM` Terrain Grid)
![Stage 0 City Pre-Gate](docs/assets/city_pregate_demo.png)

### 6-Channel 1D Spatial Barcode + Subsequence DTW Top-10 Alignment
![6-Channel 1D Spatial Barcode DTW Top-10](docs/assets/barcode_dtw_demo.png)

---

## Blind Benchmark Progression (`V4 -> V10`, Sanitized)

Evaluated end-to-end on an anonymized urban street-video benchmark starting from a **zero-prior city name** (`--city` only, no bounding box, no GSV):

| Version | Entry Prior | Funnel Stage | Pool `N` | `<= 50 m` Recall | `<= 400 m` Recall | Board Verdict | Key Engineering Milestone |
|---|---|---|---|---|---|---|---|
| **V4** | Regional bbox | `rank1` | `1` | `NO` | `NO` | `ABSTAIN` | Baseline; premature deduplication & elevation bias |
| **V7** | Regional bbox | `v7_rank1` | `1` | `NO` | **`YES`** | `ABSTAIN` | Zero-dedup Stage 1 + street morphometry |
| **V8** | Regional bbox | `v8_rank1` | `1` | `NO` | **`YES`** | `SHORTLIST` | Rank #1 within `400 m` |
| **V9** | Zero-Prior (`--city`) | `s4_micro_top10` | `10` | `NO` | **`YES`** | `ABSTAIN` | Cluster quota starved `<= 50 m`; indoor false-positive |
| **V10 (`v4.0`)** | **Zero-Prior (`--city`)** | `s0_city_pregate` | `43,797` | **`YES`** | **`YES`** | — | `28.9%` flat city pruned; `>= 5 m` ways retained |
| **V10 (`v4.0`)** | **Zero-Prior (`--city`)** | `s1_bilateral_all` | `6,635` | **`YES`** | **`YES`** | — | Bilateral sloped residential canyon sweep |
| **V10 (`v4.0`)** | **Zero-Prior (`--city`)** | `s4_finalist_pool` | `25` | **`YES`** | **`YES`** | — | `RRF + Pareto Union` eliminated Stage 4 starvation (`<= 50 m`) |
| **V10 (`v4.0`)** | **Zero-Prior (`--city`)** | `s5_rank1` | `1` | `NO` | **`YES`** | **`ABSTAIN`** | Rank #1 `<= 400 m`; honest `ABSTAIN` (`n_street_verified=0`, `QA=True`) |

---

## Quickstart

### 1. Install (CPU-Only)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

*(On Linux/macOS, use `.venv/bin/python -m pip install -e ".[dev]"`.)*

### 2. Run Environment & Network Diagnostics

```powershell
.\.venv\Scripts\python.exe -m sina_osint doctor --network
```

### 3. Run the Test Suite

```powershell
$env:GEO_DEVICE = "cpu"
.\.venv\Scripts\python.exe -m pytest -v
```

### 4. Solve a Case (Online or Offline)

```powershell
# Unified auto router (online Nominatim/Overpass + GeoCLIP ONNX + V2V index)
.\.venv\Scripts\python.exe -m sina_osint solve --mode auto --ocr --input path\to\image_or_folder --out-dir out_case

# Strict offline mode (no external network lookups)
.\.venv\Scripts\python.exe -m sina_osint solve --mode auto --offline --input path\to\image.jpg --out-dir out_case

# Zero-prior Mode A terrain sweep (requires --city or --bbox)
.\.venv\Scripts\python.exe -m sina_osint solve --mode A --city "Your City" --input path\to\video.mp4 --out-dir out_case
```

### 5. Local Model & V2V Reference Pack Setup (Not Committed to Git)

Large ONNX binaries and `.tif`/`.parquet` caches are excluded from Git via `.gitignore`. Place optional CPU ONNX models under `data/models/` and verify with `sina-osint doctor`:

- `data/models/geoclip/vision_model_int8.onnx` & `gallery_embeds.npy` (Stage 0 GeoCLIP ViT-L/14 prior)
- `data/models/clip_scene/model_int8.onnx` (zero-shot scene router)
- `data/models/paddleocr_arabic/rec.onnx` (Arabic/Persian OCR)
- `data/models/selfie_segmentation.onnx` (foreground occlusion masking)

Rebuild compact public V2V reference packs directly from Wikimedia Commons:

```powershell
.\.venv\Scripts\python.exe -m sina_osint visual-index build --preset iran-all-provinces --pack-name iran_v2v_national_v1
.\.venv\Scripts\python.exe -m sina_osint visual-index list
```

Clean `v6.4.0` V2V pack checksums (merged deduplicated: **`1,215` items / `1.36 MB`**):
- `iran_v2v_national_v1.npz` (`1,182` items, `1,166,514 B`): `a71fa559a72f4139712a4056bea62f29584ffd02c53cb87232972298c8dc6787`
- `iran_v2v_v1.npz` (`258` items, `256,205 B`): `bbbd6b79242099802d3f30cf54a878142d5790d2fc06e05f468128ccafd104e6`

---

## Honest `v6.4.0` Post-Hardening Benchmark Summary

Full 25-target blind audit and 28-defect double red-team closure table: [docs/audits/BENCHMARK_AUDIT_V64.md](docs/audits/BENCHMARK_AUDIT_V64.md).

| Metric | `v6.4.0` Result | Notes |
| :--- | :--- | :--- |
| **Decoy Integrity** | **`4 / 4` `ABSTAIN`** | `case_09`, `case_15`, `03_hard`, `04_extreme` |
| **Degenerate Hubness Probe** | **`0 / 20` false positives** | Max `top1_sim = 0.7537 < 0.76` post-CSLS (`tau=0.73`) |
| **`case_04` (Post-Leak Removal)** | **`ABSTAIN`** | Purged `wm:29165248`; `margin = 0.030 < 0.10` |
| **`case_24` (Amol Landmark)** | **`SHORTLIST` (`<= 50 m`, PASS)** | Clean real landmark match (`sim=0.830, margin=0.221`) |
| **`case_03` (4-Tier Mode A Funnel)** | **`<= 50 m: YES` (Top-10)** | Automated `--mode auto` emits honest `ABSTAIN` |
| **Global Suite Regression** | **`0.00 km` shift** | `case_13/14/21` `<= 400 m`, `case_19` `<= 100 m` |

---

## Architecture & Modular Extension Points

- **`sina_osint/core/` (100% Global, Zero Region Hardcoding):**
  - `auto_pipeline.py` & `board_verdict.py`: Clean orchestration separated from Bayesian verdict scoring, candidate conversion, and cross-modal calibration (full Facade re-exports preserved).
  - `visual_index.py` & `visual_index_math.py`: Wikimedia Commons V2V pack builder/query index separated from pure numpy CSLS hubness suppression, spatial dedup, and photo filtering.
  - `regional_cues.py` & `regional_cue_registry.py`: Order-invariant area-code/city-bbox extraction with pluggable `load_regional_cue_pack("path/to/country.json")` support (JSON zero-dependency; YAML optional via `pyyaml`).
  - Terrain & geometry: `bare_earth_terrain.py`, `street_morphometry.py`, `micro_topology_graph.py`, `sequence_fingerprinter.py`, `multitemporal_change.py`, `camera_metrology.py`, `urban_basin_dem.py`, `mode_b_auto.py`.
  - Calibration, safety & forensics: `evidential_board.py`, `qa_gate.py`, `ethics.py`, `self_diagnostics.py`, `scene_router.py`, `entity_grounder.py`.
- **`sina_osint/adapters/`:**
  - `global_fallback/`: Zero-dependency global adapter.
  - `ir_tehran/`: Regional street-level & exclusion adapter.
  - `_template/`: Ready-to-copy boilerplate ([adapter_template.py](sina_osint/adapters/_template/adapter_template.py)) for adding new cities or countries.

### Extending with a New Country Cue Pack (Zero Core Edits)

```python
import sina_osint

sina_osint.load_regional_cue_pack("my_country_cues.json")
print(sina_osint.list_registered_regions())
```

---

## Limitations & Roadmap (`v7.0`)

- **Sparse GSV-Free Coverage:** Real street-level imagery outside Iran's top cities remains limited; the V2V index intentionally abstains rather than hallucinating on unknown scenes.
- **CPU-Only Latency:** Pure-CPU ONNX inference targets laptops (`~1.7 s/image` GeoCLIP); GPU acceleration is out of scope for the default runtime.
- **Single-Frame Horizon Ambiguity:** Mountain/rural horizons without `--city`/`--bbox` or OCR emit `ABSTAIN` (`unconstrained_global_horizon`).
- **`v7.0` Roadmap:** Community-contributed regional cue JSON packs (Turkey, Iraq, Europe), expanded multi-country V2V presets, and automated checksum verification for downloaded ONNX model bundles.

See [ETHICS.md](ETHICS.md), [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md), and [LICENSE](LICENSE).

---

## Authorship & Transparent Engineering Note

- **Architect & Author:** **Sina Esmaeili**
- **Transparent Engineering Note:** Parts of the research synthesis, refactoring, and verification workflows were accelerated using AI-assisted engineering orchestration (Gemini / Antigravity IDE) under strict human architectural direction, oracle-free isolation tests, and automated QA gates.
