# SinaOSINT Ethics & Responsible Investigation Policy

SinaOSINT is designed for **public-interest open-source verification, academic research, and defensive geolocation auditing** in alignment with the [UN / UC Berkeley Protocol on Digital Open Source Investigations](https://www.ohchr.org/en/publications/policy-and-methodological-publications/berkeley-protocol-digital-open-source-investigations).

## Core Principles

1. **Berkeley Protocol Chain of Custody (`sina_osint/core/ethics.py`):**
   - Every raw input media file and derived contact sheet / evidential board is hashed with `SHA-256` and logged with UTC timestamps in `chain_of_custody.json`.
   - `CustodyLedger.verify_all()` detects any missing or modified artifact.

2. **Anti-Hallucination & Honest Uncertainty (`sina_osint/core/evidential_board.py`):**
   - SinaOSINT enforces clamped likelihood ratios (`inferred <= 3.0`, `observed <= 5.0`, `read/computed <= 50.0`), `--covers >= 0.5` extent-checked exclusions, and `GeoPAVE` Hard-Vetoes.
   - The board **never** emits `PINPOINT` when `Road == Low` or `n_street_verified == 0`; without street-level or deterministic landmark confirmation, verdicts are capped at `SHORTLIST` or `ABSTAIN`.

3. **Privacy & Do No Harm:**
   - Do **not** use SinaOSINT to stalk, dox, or target private individuals, residences, or minors.
   - Regional adapters must respect public access boundaries and never bypass CAPTCHAs, authentication gates, or WAF blocks.

4. **Repository Hygiene:**
   - Raw case media (`*.mp4`, `*.wav`), private case folders (`cases/`), local spatial caches (`data/`), and benchmark ground-truth files (`*.dat`) are strictly excluded via `.gitignore` and must never be committed.
