"""Standalone blind cycle runner for SinaOSINT v5.3.0 (`case_03` + `case_04..case_18`).

Runs the REAL production CLI (`python -m sina_osint solve --mode auto --ocr ...`)
on every single-photo blind case (`case_04..case_18`, or extended up to `case_21`),
plus checks `case_03` regression funnel via `benchmark/oracle.py --audit-funnel`.
Redirects verbose stdout/stderr to `.agent/logs/v53_cycle_<N>.log`, writes a manifest
JSON, invokes `benchmark/oracle.py --audit-suite`, and prints ONLY a compact summary.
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
DEFAULT_CASES = [f"case_{i:02d}" for i in range(4, 19)]  # case_04..case_18


def _discover_cases(extra: bool) -> list[str]:
    cases = list(DEFAULT_CASES)
    if extra:
        for i in range(19, 22):
            cid = f"case_{i:02d}"
            if (REPO_ROOT / "cases" / cid / "input.jpg").is_file():
                cases.append(cid)
    return cases


def _check_case03_regression(py_exe: str) -> str:
    c3_dir = REPO_ROOT / "cases" / "case_03" / "scripts"
    stage = c3_dir / "stage_fusion_rank1.csv"
    if not stage.is_file():
        return "case_03 | MISSING_STAGE"
    proc = subprocess.run(
        [
            py_exe,
            str(REPO_ROOT / "benchmark" / "oracle.py"),
            "--audit-funnel",
            "--case",
            "case_03",
            "--stages",
            f"fusion_rank1={stage}",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    out = (proc.stdout or "").strip()
    ok = "Retained within 50 m? YES" in out
    return f"case_03 | {'PASS(<=50m)' if ok else 'REGRESSION'} | {out}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycle", type=str, required=True, help="Cycle label (e.g. 2, 6, A, D)")
    ap.add_argument("--timeout", type=int, default=180, help="Per-case CLI timeout in seconds")
    ap.add_argument("--cases", type=str, default="", help="Optional comma-separated subset")
    ap.add_argument("--include-extra", action="store_true", help="Include case_19..case_21 if present")
    args = ap.parse_args()

    cyc = args.cycle
    cases = (
        [c.strip() for c in args.cases.split(",") if c.strip()]
        if args.cases.strip()
        else _discover_cases(args.include_extra)
    )

    log_path = REPO_ROOT / ".agent" / "logs" / f"v53_cycle_{cyc}.log"
    ckpt_root = REPO_ROOT / ".agent" / "checkpoints" / "v53" / f"cycle_{cyc}"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    py_exe = sys.executable
    manifest: dict[str, Any] = {}
    rows: list[str] = []

    with log_path.open("w", encoding="utf-8") as log_f:
        log_f.write(f"=== SinaOSINT v5.3.0 Blind Cycle {cyc} ===\n")
        for cid in cases:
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
            env["OMP_NUM_THREADS"] = "2"
            env["OPENBLAS_NUM_THREADS"] = "2"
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
                    scene_type = str(data.get("scene_type", "?"))
                    top3 = data.get("top3") or []
                    n_ocr = int(data.get("n_ocr_hits", 0))
                    vp = data.get("visual_prior") or {}
                    vp_disp = vp.get("spatial_dispersion_km", "-")
                    vp_tag = f"vp_d={vp_disp}" if vp.get("ok") else "vp=off"
                    sd = data.get("self_diagnostics") or {}
                    rec = "rec" if sd.get("recovered") else "-"
                    status = "OK" if rc == 0 else f"RC={rc}"
                    manifest[cid] = {"verdict": verdict, "top3": top3}
                    rows.append(
                        f"{cid} | {status} | {elapsed:5.1f}s | {scene_type:22s} | ocr={n_ocr} | {vp_tag} | {rec} | {verdict}"
                    )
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

    c3_line = _check_case03_regression(py_exe)
    orc = subprocess.run(
        [py_exe, str(REPO_ROOT / "benchmark" / "oracle.py"), "--audit-suite", str(manifest_path)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    print(f"=== V5.3 CYCLE {cyc} SUMMARY (log: .agent/logs/v53_cycle_{cyc}.log) ===")
    print(c3_line)
    for r in rows:
        print(r)
    print("--- ORACLE SUITE AUDIT ---")
    print(orc.stdout.strip())
    if orc.stderr.strip():
        print("ORACLE_STDERR:", orc.stderr.strip()[:200])


if __name__ == "__main__":
    main()
