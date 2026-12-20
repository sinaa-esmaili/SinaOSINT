"""Standalone blind suite runner for SinaOSINT v6.3.0 (case_04..case_25 + Dual case_03 + decoys).

Zero reads inside sina_osint/. Writes checkpoints to .agent/checkpoints/v63/ and logs to .agent/logs/v63_wave_4.log.
Audits via benchmark/oracle.py --audit-suite and --audit-funnel.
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


def _case_input(cid: str) -> Path | None:
    d = REPO_ROOT / "cases" / cid
    for name in ("input.jpg", "photo.jpg", "input.png", "photo.png"):
        p = d / name
        if p.is_file():
            return p
    return None


def _run_cli(py_exe: str, inp: Path, out_dir: Path, timeout: int, log_f: Any) -> tuple[int, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        py_exe, "-m", "sina_osint", "solve",
        "--mode", "auto", "--ocr",
        "--input", str(inp),
        "--out-dir", str(out_dir),
    ]
    env = dict(os.environ)
    env["GEO_DEVICE"] = "cpu"
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["SSL_CERT_FILE"] = certifi.where()
    env["PYTHONIOENCODING"] = "utf-8"

    t0 = time.monotonic()
    log_f.write(f"\n--- {inp} ---\nCMD: {' '.join(cmd)}\n")
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
            check=False,
        )
        dt = time.monotonic() - t0
        log_f.write(f"RC={proc.returncode} TIME={dt:.2f}s\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}\n")
        return proc.returncode, dt
    except subprocess.TimeoutExpired as exc:
        dt = time.monotonic() - t0
        log_f.write(f"TIMEOUT after {dt:.2f}s: {exc}\n")
        return -9, dt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=str, default="", help="Optional comma-separated subset")
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--include-decoys", action="store_true", default=True)
    args = ap.parse_args()

    if args.cases.strip():
        cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    else:
        cases = [f"case_{i:02d}" for i in range(4, 26)]

    log_path = REPO_ROOT / ".agent" / "logs" / "v63_wave_4.log"
    ckpt_root = REPO_ROOT / ".agent" / "checkpoints" / "v63" / "suite"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    py_exe = sys.executable
    manifest: dict[str, Any] = {}
    summary_rows: list[str] = []

    with log_path.open("w", encoding="utf-8") as log_f:
        log_f.write("=== SinaOSINT v6.3.0 Blind Verification Suite ===\n")
        for cid in cases:
            inp = _case_input(cid)
            if inp is None:
                summary_rows.append(f"{cid} | MISSING")
                continue
            out_dir = REPO_ROOT / "cases" / cid / "auto_v63"
            rc, dt = _run_cli(py_exe, inp, out_dir, args.timeout, log_f)
            res_p = out_dir / "result.json"
            if res_p.is_file():
                data = json.loads(res_p.read_text(encoding="utf-8"))
                verdict = str(data.get("verdict", "ABSTAIN")).upper()
                scene = str(data.get("scene_type", "?"))
                v2v = data.get("visual_v2v") or {}
                top3 = data.get("top3") or []
                manifest[cid] = {"verdict": verdict, "top3": top3}
                summary_rows.append(
                    f"{cid} | rc={rc} | {dt:5.1f}s | {scene:22s} | "
                    f"v2v={v2v.get('top1_sim', 0.0):.3f}/{v2v.get('v2v_margin', 0.0):.3f}/{'T' if v2v.get('confident') else 'F'} | "
                    f"{verdict} | {data.get('abstain_reason', '')}"
                )
            else:
                manifest[cid] = {"verdict": "ABSTAIN", "top3": []}
                summary_rows.append(f"{cid} | rc={rc} | {dt:5.1f}s | NO_RESULT")
            gc.collect()

        # Also check individual case_03 decoys (03_hard.jpg, 04_extreme.jpg)
        decoy_rows: list[str] = []
        if args.include_decoys:
            for dname, tag in (("03_hard.jpg", "auto_v63_03hard"), ("04_extreme.jpg", "auto_v63_04ext")):
                dinp = REPO_ROOT / "cases" / "case_03" / dname
                if dinp.is_file():
                    dout = REPO_ROOT / "cases" / "case_03" / tag
                    rc, dt = _run_cli(py_exe, dinp, dout, args.timeout, log_f)
                    rp = dout / "result.json"
                    if rp.is_file():
                        dd = json.loads(rp.read_text(encoding="utf-8"))
                        dv = dd.get("visual_v2v") or {}
                        decoy_rows.append(
                            f"{dname} | rc={rc} | {dt:5.1f}s | "
                            f"v2v={dv.get('top1_sim', 0.0):.3f}/{dv.get('v2v_margin', 0.0):.3f}/{'T' if dv.get('confident') else 'F'} | "
                            f"{dd.get('verdict')} | {dd.get('abstain_reason', '')}"
                        )
                    gc.collect()

    manifest_path = ckpt_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Oracle audit
    orc = subprocess.run(
        [py_exe, str(REPO_ROOT / "benchmark" / "oracle.py"), "--audit-suite", str(manifest_path)],
        cwd=str(REPO_ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    # case_03 4-tier funnel regression
    c3_stage = REPO_ROOT / "cases" / "case_03" / "scripts" / "stage_fusion_rank1.csv"
    c3_fun = subprocess.run(
        [py_exe, str(REPO_ROOT / "benchmark" / "oracle.py"), "--audit-funnel", "--case", "case_03", "--stages", f"fusion_rank1={c3_stage}"],
        cwd=str(REPO_ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )

    print("=== V6.3 BLIND SUITE SUMMARY ===")
    for r in summary_rows:
        print(r)
    if decoy_rows:
        print("--- CASE_03 DECOYS ---")
        for r in decoy_rows:
            print(r)
    print("--- CASE_03 4-TIER FUNNEL ---")
    print(c3_fun.stdout.strip())
    print("--- ORACLE SUITE AUDIT ---")
    print(orc.stdout.strip())


if __name__ == "__main__":
    main()
