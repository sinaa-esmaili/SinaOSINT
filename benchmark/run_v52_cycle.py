"""Standalone blind cycle runner for SinaOSINT v5.2.0 (`case_04..case_09`).

Runs the REAL production CLI (`python -m sina_osint solve --mode auto --ocr ...`)
on every blind case, redirects verbose stdout/stderr to `.agent/logs/v52_cycle_<N>.log`,
writes a manifest JSON, invokes `benchmark/oracle.py --audit-suite`, and prints ONLY
a compact <= 20-line summary table to stdout.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import certifi

os.environ.setdefault("GEO_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

REPO_ROOT = Path(__file__).resolve().parent.parent
CASES = ["case_04", "case_05", "case_06", "case_07", "case_08", "case_09"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycle", type=int, required=True, help="Cycle number (0..5)")
    ap.add_argument("--timeout", type=int, default=180, help="Per-case CLI timeout in seconds")
    args = ap.parse_args()

    cyc = args.cycle
    log_path = REPO_ROOT / ".agent" / "logs" / f"v52_cycle_{cyc}.log"
    ckpt_root = REPO_ROOT / ".agent" / "checkpoints" / "v52" / f"cycle_{cyc}"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    py_exe = sys.executable
    manifest: dict[str, Any] = {}
    rows: list[str] = []

    with log_path.open("w", encoding="utf-8") as log_f:
        log_f.write(f"=== SinaOSINT v5.2.0 Blind Cycle {cyc} ===\n")
        for cid in CASES:
            inp = REPO_ROOT / "cases" / cid / "input.jpg"
            out_dir = ckpt_root / cid
            out_dir.mkdir(parents=True, exist_ok=True)
            if not inp.is_file():
                rows.append(f"{cid} | MISSING_INPUT | 0.0s | N/A | NO_INPUT")
                manifest[cid] = {"verdict": "ABSTAIN", "top3": []}
                continue

            cmd = [
                py_exe,
                "-m",
                "sina_osint",
                "solve",
                "--mode",
                "auto",
                "--ocr",
                "--input",
                str(inp),
                "--out-dir",
                str(out_dir),
            ]
            t0 = time.monotonic()
            env = dict(os.environ)
            env["GEO_DEVICE"] = "cpu"
            env["SSL_CERT_FILE"] = certifi.where()
            env["PYTHONIOENCODING"] = "utf-8"

            log_f.write(f"\n--- {cid} ---\nCMD: {' '.join(cmd)}\n")
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=args.timeout,
                    env=env,
                    check=False,
                )
                elapsed = time.monotonic() - t0
                rc = proc.returncode
                log_f.write(f"RC={rc} TIME={elapsed:.2f}s\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}\n")
            except subprocess.TimeoutExpired as exc:
                elapsed = time.monotonic() - t0
                rc = -9
                log_f.write(f"TIMEOUT after {elapsed:.2f}s: {exc}\n")

            res_path = out_dir / "result.json"
            if res_path.is_file():
                try:
                    data = json.loads(res_path.read_text(encoding="utf-8"))
                    verdict = str(data.get("verdict", "ABSTAIN")).upper()
                    scene_type = str(data.get("scene_type", data.get("primary_scene_type", "?")))
                    top3 = data.get("top3") or []
                    n_ocr = int(data.get("n_ocr_hits", 0))
                    status = "OK" if rc == 0 else f"RC={rc}"
                    manifest[cid] = {"verdict": verdict, "top3": top3}
                    rows.append(f"{cid} | {status} | {elapsed:5.1f}s | {scene_type} | ocr={n_ocr} | {verdict}")
                except Exception as exc:
                    manifest[cid] = {"verdict": "ABSTAIN", "top3": []}
                    rows.append(f"{cid} | BAD_JSON | {elapsed:5.1f}s | ? | {type(exc).__name__}")
            else:
                manifest[cid] = {"verdict": "ABSTAIN", "top3": []}
                tag = "TIMEOUT" if rc == -9 else ("NO_RESULT_JSON" if rc == 0 else f"CRASH(rc={rc})")
                rows.append(f"{cid} | {tag} | {elapsed:5.1f}s | ? | ABSTAIN(fallback)")
            gc.collect()

    manifest_path = ckpt_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # External oracle suite grading
    orc = subprocess.run(
        [py_exe, str(REPO_ROOT / "benchmark" / "oracle.py"), "--audit-suite", str(manifest_path)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    print(f"=== CYCLE {cyc} SUMMARY (log: .agent/logs/v52_cycle_{cyc}.log) ===")
    for r in rows:
        print(r)
    print("--- ORACLE SUITE AUDIT ---")
    print(orc.stdout.strip())
    if orc.stderr.strip():
        print("ORACLE_STDERR:", orc.stderr.strip()[:200])


if __name__ == "__main__":
    main()
