# Changelog

All notable changes to **SinaOSINT** are documented in this file.

## [6.4.0] — 2026-12-20

### Security & Forensics (`RTO-01` / `RTC-14`, `RTC-15`, `RTC-16`, `RTC-18`)
- **Parameterized DuckDB Parquet Queries (`mode_b_auto.py`, `urban_basin_dem.py`):** Replaced all f-string `read_parquet('{...}')` interpolations with parameterized `read_parquet(?)` calls and `_safe_parquet_path` rejecting `;`, `--`, `/*`, `*/`, and `\x00` in filenames while preserving apostrophe paths (`O'Brien_gis/buildings.parquet`).
- **Path Traversal Guards (`finalist_tiebreaker.py`, `street_fallbacks.py`):** Strictly sanitized remote Divar `token` and `candidate_id` slugs (`[^A-Za-z0-9_-]`) and enforced `dest.resolve().is_relative_to(out_dir.resolve())` before writing any file.
- **Fail-Closed `CustodyLedger` (`ethics.py`):** Unconditionally required valid 64-hex `prev_sha256` and `entry_sha256` matching the chained hash; blank/stripped chain fields now return `chain_ok=False, ok=False, status="CHAIN_BROKEN"`.
- **Release Hygiene & Symlink Guard (`video_superres_pivot.py`, `wikimapia_exclusions.py`, `visual_prior.py`, `scene_router.py`, `auto_pipeline.py`):** Removed hardcoded `cases/case_02` paths, upgraded Wikimapia URL to `https://`, passed explicit `allow_pickle=False` to all `np.load(...)` calls, and rejected directory symlinks resolving outside the input root.

### V2V Index Integrity & Hubness Defense (`RTC-01`, `RTO-02a/b`, `RTC-02`, `RTC-03`, `RTC-04`, `RTC-05`)
- **Cleaned Shipped V2V Packs (`iran_v2v_national_v1.npz`: `1,182` items; `iran_v2v_v1.npz`: `258` items; merged deduplicated: `1,215` items):** Purged exact benchmark source `wm:29165248`, all `ISS0*`/`STS*` orbital Earth photos, and all non-photographic `.png`/`.svg`/`.gif`/`.tif`/`.pdf` files (`wm:34387083`, `wm:12862043`, `wm:41987001`, `wm:39265222`). Added permanent filters to `visual_index.py`.
- **Thresholded Non-Local CSLS Hubness Suppression (`visual_index.py`):** Lazily computes non-local (`> 5 km`) top-10 cosine baselines and suppresses excess above `tau=0.73` — driving all 20/20 degenerate frames (solids, noise, gradients, tiny crops) to `sim <= 0.754 < 0.82` with `confident=False`, zero penalty on sharp real landmarks.
- **Cross-Pack `<= 5.0 m` Spatial Dedup, Full-Gallery Margin & Fuzzing Guards (`visual_index.py`, `visual_prior.py`):** Enforced `<= 5.0 m` spatial bucketing during cross-pack merge, computed `runner_up_sim` across the entire indexed gallery outside the top-1 cluster radius, validated WGS84 bounds + non-zero norm before latching `expected_dim`, and rejected zero-norm ONNX outputs in `encode_image`/`encode_images_batch`.

### Calibration, Board Alignment & Regional Cues (`RTC-06..13`, `RTC-17`, `RTO-03..10`)
- **Provenance & Cross-Modal Conflict Hardening (`self_diagnostics.py`, `auto_pipeline.py`):** Tagged VP-derived recovery bbox candidates (`vp_derived_bbox=True`) to block circular cross-modal agreement boosts; enforced `ABSTAIN` on V2V vs confident GeoCLIP (`> 50 km`) or competing distant OCR conflicts; blocked `PINPOINT` on confident distant V2V contradiction; aligned `EvidentialBoard` winner/clues per candidate (no anchor laundering); guarded `NaN` `raw_lr` to neutral `1.0`; skipped unreadable `ok=False` siblings in degradation scoring.
- **Monotone Cluster Entropy & Full-Cluster NMS (`visual_prior.py`, `ranker.py`):** Fixed variable-K entropy inversion via fixed-denominator `log(max(2, top_k + 1))` across all regional clusters, and computed `spatial_nms_top_k` softmax partition across all distinct NMS clusters.
- **Persian OCR, Regional Cues & Mode-B DEM (`regional_cues.py`, `entity_grounder.py`, `video_forensics_ocr.py`, `mode_b_auto.py`, `urban_basin_dem.py`):** Strict word-boundary city matching + street-prefix guard; 11-digit compact landline regex + ID/postal span exclusion; foreign Arabic/Dari/Tajik city detection; order-invariant conflicting area-code/city handling; generic-only query exclusion at all `max_queries` and `>= 1` non-generic clue requirement; canonical ZWNJ/ZWJ/tatweel dedup key; Caspian-safe `-430.0 m` elevation floor; empty 200 m cell guard in `run_urban_basin_dem_v2`.
- **Verification:** **176 passing tests** (`20/20` Red-Team Adversarial + `18/18` Red-Team Carbon + `12/12` Red-Team Opus + `10/10` v6.4.0 release hygiene + `116/116` prior tests, `0` warnings).

## [6.3.0] — 2026-12-19

### Added
- **Nationwide 31-Province + Rural/Village Iran Visual Index Preset (`sina_osint/core/visual_index.py`, `sina_osint visual-index build --preset iran-all-provinces`):** Extensible preset registry covering all 31 Iranian provincial capitals plus 28 major regional cities and notable historical/rural towns/villages, plus Wikimedia Commons category harvesting (`Villages in Iran`, `Towns in Iran`, `Cities in Iran`, `Historical villages in Iran`, `Landmarks in Iran`), resumable disk checkpoints (`--checkpoint`/`--resume`), global `source_id` and `<= 5 m` spatial near-duplicate filtering, and cross-pack deduplication in `VisualReferenceIndex._ensure_loaded()`.
- **Iranian Rural/Administrative Toponym Cues (`sina_osint/core/regional_cues.py`, `entity_grounder.py`):** Full 31-province `CITY_NAME_BBOXES` coverage and `extract_persian_admin_hierarchy()` parsing Persian rural/urban sign prefixes (`روستای`, `دهستان`, `بخش`, `شهرستان`, `استان`, `دهیاری`, `میدان`, `بلوار`, `خیابان`, `پل`, `مسجد`) into structured Nominatim queries.

### Fixed
- **Confident V2V Rooftop Gating Bug (`sina_osint/core/auto_pipeline.py`):** High-confidence Vision-to-Vision matches (`v2v.confident=True`, `sim >= 0.82`, `margin >= 0.10`) are no longer suppressed by pure-GeoCLIP `rooftop_panoramic` `max_vp_disp = 1.5 km` gating or diluted by spurious single-clue distant OCR noise (`case_24` Amol promotes to `SHORTLIST | <= 50 m | PASS`), while genuine multi-clue distant OCR conflicts and all decoys/lookalikes (`case_23`, `case_09`, `case_15`, `03_hard`, `04_extreme`) strictly remain `ABSTAIN`.
- **Auto Mode-B Rooftop Precision (`sina_osint/core/mode_b_auto.py`):** Fixed `_estimate_local_elev_range` to sample building-centroid elevations (avoiding clipping by neighboring mountain peaks), improved ridge view selection, relaxed `run_urban_basin_dem_v2` coarse RMS gate (`14.0 px`), and wired tall-building skyline bearing alignment alongside Parapet VP (`mod 90°`) orientation scoring.
- **Verification:** **136 passing tests** (`20/20` untouched Red-Team adversarial tests + `111` prior tests + `5` new v6.3.0 tests, `0` warnings).

## [6.2.0] — 2026-12-19

### Added
- **Vision-to-Vision Geotagged Reference Index (`sina_osint/core/visual_index.py`, `sina_osint visual-index build/list`):** Builds compact `< 5 MB` `.npz` packs from public Wikimedia Commons geotagged thumbnails (`256px` streamed in memory, zero raw images on disk) encoded with GeoCLIP `vision_model_int8.onnx`. Integrated into `auto_pipeline.py` with strict cosine-similarity, spatial-clustering (`<= 1 km`), and runner-up margin gating (`SHORTLIST`).
- **Regional Phone Area-Code & City-BBox Disambiguation (`sina_osint/core/regional_cues.py`, `entity_grounder.py`):** Complete Iranian landline area-code registry (`021` Tehran, `031` Isfahan, `071` Shiraz, `051` Mashhad, `025` Qom, `011` Amol/Mazandaran, `013` Rasht/Gilan, `041` Tabriz, `035` Yazd, `026` Karaj, `061` Ahvaz, etc. in both Persian and ASCII digits) with extensible `register_country_area_codes(...)` hook.
- **Blue/Dark Street-Plaque Contrast OCR Pass (`self_diagnostics.py`):** HSV blue-mask plaque detector + bicubic upscale + color-inverted CLAHE pass so white-on-blue Iranian street signs (`خیابان / بلوار / میدان / کوچه`) are read reliably.
- **Multi-Cue Mode B Sky-Ridge & Parapet VP (`mode_b_auto.py`):** Top-anchored CIE LAB + vertical Sobel sky-boundary extractor with median spike smoothing, Parapet VP (`mod 90°`) building-polygon orientation re-ranking, and refined multi-HFOV FABDEM skyline sweep fallback.

### Changed
- **Synthetic Grid Packs Opt-In (`gallery_augment.py`, `visual_prior.py`, `cli.py`):** Uniform `--no-osm` synthetic urban grid packs (`iran_dense_v1`) are now disabled by default (opt-in via `--enable-synthetic-grid`), eliminating the uniform-grid attractor that previously shifted `case_05` from Isfahan to Shiraz.
- **Verification:** **131 passing tests** (`20/20` untouched Red-Team adversarial tests + `105` prior tests + `6` new v6.2.0 tests, `0` warnings).

## [6.1.0] — 2026-12-19

### Added
- **Pluggable Sparse-Region GeoCLIP Gallery Augmentation (`sina_osint/core/gallery_augment.py`, `sina_osint gallery-augment`):** Optional overlay packs under `data/models/geoclip/augmented_packs/` using public multi-scale urban grids and public OSM notable landmarks (`iran_dense_v1` raises Tehran 50 km density dramatically while keeping the base 100K gallery untouched). Seamless 1:1 aligned loading in `visual_prior.py`.
- **Script-Aware Country Soft Prior (`entity_grounder.py`):** Detects script-exclusive characters and phone prefixes (Persian -> `ir`, Kana -> `jp`, Hangul -> `kr`, etc.) to softly bias Nominatim queries with automatic global fallback.
- **2x Upscaled Signage-Band OCR Recovery (`self_diagnostics.py`):** Bounded `2x` bicubic + CLAHE + unsharp pass on `street_level` scenes when initial OCR returns zero or weak/generic hits.
- **Automated Mode B Rooftop Resection Bridge (`sina_osint/core/mode_b_auto.py`):** Runs bounded global Mode B horizon/DEM fitting (`run_urban_basin_dem_v2` when a local building parquet overlaps, or lightweight FABDEM skyline sweep otherwise) on tight low-entropy `rooftop_panoramic` inputs.

### Fixed
- **Folder Artifact Filtering (`auto_pipeline.py`, `cli.py`):** `filter_input_media_paths()` skips generated contact-sheet PNGs (`*_RESECTION.png`, `*_HORIZON.png`, `*_FUSION_MAP.png`, etc.), `top3.csv`, `result.json`, and `auto_*/` subdirectories.
- **Verification:** **125 passing tests** (`20/20` untouched Red-Team adversarial tests + `98` prior tests + `7` new v6.1.0 regression tests).

## [6.0.0] — 2026-12-19

### Fixed (Red-Team Hardening Loop `RT-01` .. `RT-24`)
- **P0 Calibration & Math Safety (`RT-03`, `RT-04`, `RT-05`, `RT-18`, `RT-19`):** Fail-closed `NaN`/non-finite guards in `visual_prior.py`, independence/low-entropy gate on cross-modal corroboration, member-spread `mc_radius_m`, calibrated softmax inverse temperature (`6.0`), and antimeridian-safe circular longitude averaging + bbox wrapping.
- **Overpass & Nominatim Grounding (`RT-01`, `RT-02`, `RT-08`, `RT-09`, `RT-10`, `RT-11`, `RT-22`):** HTTP 200 `remark` timeout failover with `[timeout:25]` and bbox cap, honest `overpass_skipped(no_bbox)` logging, QL delimiter & control-char escaping, digit/script-tolerant Persian/Arabic regex classes, HTTP status propagation into `errors[]`, toponym-likelihood query ranking, and non-destructive Step 4/5 candidate merging.
- **Input Integrity & Face-Confirmed Occlusion (`RT-12`, `RT-13`, `RT-14`, `RT-15`):** YuNet/Haar face-confirmation gate preventing beige facades/bridges from being masked as selfies, valid-scene selection instead of `inputs[0]`, `ImageOps.exif_transpose` alignment, and strict 1:1 `coordinates_100K.csv` row alignment (`NaN` for malformed rows).
- **Single-Source-of-Truth Verdict & Spatial NMS (`RT-06`, `RT-20`):** Final verdict driven directly by `EvidentialBoard.evaluate_decision(...)`, and Top-3 hypotheses deduplicated via `spatial_nms_top_k(..., min_sep_m=150.0)`.
- **Density-Normalized Sparse-Gallery Visual Prior (`RT-07`):** Inverse-density weighting calibrated so sparse non-Western galleries are not mathematically starved while preserving decoy `ABSTAIN` calibration.
- **Mode B Bridge, Region Adapters & Horizon Veto (`RT-16`, `RT-17`):** Wired `get_region_adapter`, `detect_horizon_from_verticals`, `run_urban_basin_dem_v2`, and `terrain_consistent` horizon veto into `auto_pipeline.py`; removed stale v3.0 stub messaging in `cli.py`.
- **Forensics, Hygiene & Version Sync (`RT-21`, `RT-23`, `RT-24`):** Cryptographic `prev_sha256`/`entry_sha256` hash chaining in `CustodyLedger`, `allow_nan=False` JSON output, dead code cleanup, `urban_basin_dem` shim consolidation, majority/weighted folder scene routing, and consistent `6.0.0` version/User-Agent metadata.
- **Verification:** **118 passing tests** (98 existing + 20/20 Red-Team adversarial tests green).

## [5.3.0] — 2026-12-19

### Added
- **Stage 0 Global Visual Geolocation Prior (`sina_osint/core/visual_prior.py`):** Integrated pure-ONNX **GeoCLIP ViT-L/14** (`Xenova/geoclip-large-patch14` INT8, 100K GPS gallery, `gallery_embeds.npy` cached in `data/models/geoclip/`, CPU latency `1.66–1.81 s/image`, peak RAM `~526 MB`) with cluster-level spatial Shannon entropy, spatial dispersion calibration, 3-view TTA, multi-photo embedding fusion, and deterministic offline fallback.
- **Zero-Shot Scene Classification (`sina_osint/core/scene_router.py`):** Integrated **CLIP ViT-B/32 ONNX** zero-shot scene cues fused with geometric CV heuristics, skin-tone verification gate for MediaPipe selfie masks, RTL visual-order correction for PaddleOCR Arabic/Persian tokens, and short mixed-script noise filtering.
- **Runtime Self-Diagnostic & Adaptive Recovery Engine (`sina_osint/core/self_diagnostics.py`):** Detects `ZERO_OCR_TOKENS`, `LOW_SNR_BLUR`, `OVERPASS_TIMEOUT_OR_EMPTY`, `HIGH_VISUAL_ENTROPY`, and `HIGH_CROSS_MODAL_CONFLICT`, running bounded recovery passes (2x2 tiled CLAHE OCR, multi-crop/3-view TTA visual prior, Overpass mirror failover, and bbox-scoped re-query).
- **Agentic Coding-IDE Playbooks (`AGENTS.md`, `CLAUDE.md`, `docs/AGENT_PLAYBOOK.md`):** Zero-leakage operational playbooks for Antigravity, Claude Code, and Codex.
- **Verification & Torture Suites (`tests/test_v53_visual_prior_and_recovery.py`, `tests/test_fault_injection.py`):** Expanded offline-safe test suite to **97 passing tests** (`0` warnings), including corrupt/empty JPEGs & PNGs, extreme aspect ratios, rotations, Unicode paths, simulated 429/504/DNS outages, and 20-run sequential RAM leak checks.

### Changed
- **Visual-Prior-Guided Grounding & Horizon (`entity_grounder.py`, `horizon_matcher.py`, `auto_pipeline.py`):** Added 3-mirror Overpass failover, regional OSM landmark snapping, local FABDEM relief consistency check, visual-prior-scoped initial OCR grounding, generic French/global storefront filtering, blur-consensus gating, and fixed latent `EvidentialBoard` API calls (`add_candidate`/`add_clue`/`record_evidence`).
- **Preflight Doctor (`sina_osint/cli.py`):** Added ONNX model cache status checks for GeoCLIP, CLIP ViT-B/32, PaddleOCR Arabic, and Selfie Segmentation.

## [4.0.0] — 2026-12-18

### Added
- **Micro-Topology Graph (`sina_osint/core/micro_topology_graph.py`):** Retains `residential`, `living_street`, `unclassified`, and `service` segments `>= 5.0 m` (including `5–10 m` dead-ends/cul-de-sacs) and computes node degrees, turn angles, recess counts, and mouth geometry.
- **6-Channel 1D Spatial Barcode & Subsequence DTW (`sina_osint/core/sequence_fingerprinter.py`):** Samples every `5 m` uphill for `(L_setback, R_setback, L_canopy, R_canopy, R_parcel_delta, L_parcel_delta)` and aligns ordered video frames via subsequence DTW (`4–12 ms/candidate`).
- **RRF + Pareto Union Zero-Starvation Funnel (`sina_osint/core/micro_resection.py`):** Added `build_pareto_rrf_finalist_pool()` to fuse `s_micro`, `wb_right_change`, and `s_micro_topology` without cluster-quota starvation.
- **Selfie/Face & Motion-Blur Frame Gate (`sina_osint/core/video_geometry.py`):** Added `filter_street_facing_keyframes()` with circular border masking, Laplacian blur rejection, flare rejection, and face/skin filtering.
- **Oracle-Free 5D Collapse Guard (`sina_osint/core/qa_gate.py`):** Added `check_and_neutralize_5d_collapse()`.
- **Open-Source Packaging:** Added `LICENSE`, `CONTRIBUTING.md`, `CHANGELOG.md`, GitHub issue/PR templates, GitHub Actions CI, and `sina_osint/adapters/_template/`.

### Changed
- **Hardened Outdoor Classifier (`sina_osint/core/outdoor_classifier.py`):** Added mobile UI screenshot, indoor ceiling/curtain, dark floor/ceiling, and CGI render rejection gates.
- **Anti-Collapse Geometric RANSAC (`sina_osint/core/visual_matcher.py`, `sina_osint/core/finalist_tiebreaker.py`):** Removed uncalibrated color-histogram similarity from `llr_5d` and enforced `inliers >= 18` and `inlier_ratio >= 0.25`.

## [3.0.0]

### Added
- **Mode B Rooftop & Panoramic Resection (`urban_basin_dem.py`, `camera_metrology.py`):** Integrated `GlobalBuildingAtlas LoD1`, `FABDEM` skyline matching, `ShadowFinder`/`suncalc` solar bearings, geostationary satellite-dish compasses, and 7-DOF Monte Carlo resection.
- **Stage 0 Zero-Prior City Pre-Gate:** City-wide terrain tile pruning from `--city` alone.
- **Audio & Video Super-Resolution Forensics (`audio_osint.py`, `video_forensics_ocr.py`):** 50/60 Hz ENF Welch PSD analysis, CPU INT8 `faster-whisper` transcription, `findTransformECC` super-resolution, and `RapidOCR` DBNet deskew.

## [2.0.0]

### Added
- **Pluggable Regional Adapter Architecture (`sina_osint/adapters/`):** Added `RegionAdapter` protocol (`base.py`), `global_fallback/`, and `ir_tehran/`.
- **Bayesian EvidentialBoard (`evidential_board.py`) & QA Gates (`qa_gate.py`):** Clamped likelihood ratios, `GeoPAVE` hard-veto, `SHORTLIST`/`ABSTAIN` caps, and automated QA repair loops.
- **Berkeley Protocol Chain of Custody (`ethics.py`):** SHA-256 evidence hashing and tamper verification.

## [1.0.0]

### Added
- Initial CPU-first bare-earth terrain (`FABDEM`), DuckDB Spatial OSM morphometry, and multi-temporal shadow-free satellite change detection pipeline.
