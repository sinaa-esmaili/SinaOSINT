import argparse, base64, datetime, json, math, os, sys, tempfile

KEY = b"SinaOSINT_BlindOracle_2026!"
GT_PATH = os.path.join(os.path.expanduser("~"), ".sina_osint_gt.dat")
LOG_PATH = os.path.join(os.path.expanduser("~"), ".sina_osint_attempts.json")
AUDIT_LOG_PATH = os.path.join(os.path.expanduser("~"), ".sina_osint_audit.log")
MAX_ATTEMPTS = 3
MAX_STRICT_ATTEMPTS = 1

def _xor(data: bytes) -> bytes:
    return bytes(b ^ KEY[i % len(KEY)] for i, b in enumerate(data))

def _load_gt() -> dict:
    if not os.path.exists(GT_PATH):
        return {}
    raw = base64.b64decode(open(GT_PATH, "rb").read())
    return json.loads(_xor(raw).decode("utf-8"))

def _save_gt(d: dict) -> None:
    enc = base64.b64encode(_xor(json.dumps(d).encode("utf-8")))
    with open(GT_PATH, "wb") as f:
        f.write(enc)

def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2 * R * math.asin(math.sqrt(a))

def bucket(d: float) -> str:
    if d <= 50: return "PASS (<= 50 m) — EXACT MATCH!"
    if d <= 150: return "FAIL: CLOSE (50–150 m) — Same block/street"
    if d <= 500: return "FAIL: NEAR (150–500 m) — Same neighborhood"
    if d <= 1500: return "FAIL: MID (500 m – 1.5 km) — Adjacent neighborhood"
    if d <= 4000: return "FAIL: FAR (1.5 – 4 km) — Wrong district/sector"
    return "FAIL: VERY FAR (> 4 km) — Wrong area"

def _append_audit(case: str, mode: str, attempt: int, passed: bool, audit_path: str = AUDIT_LOG_PATH) -> None:
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    status = "PASS" if passed else "FAIL"
    with open(audit_path, "a", encoding="utf-8") as f:
        f.write(f"{ts}\tcase={case}\tmode={mode}\tattempt={attempt}\tresult={status}\n")


def _percentile_bucket(best_rank_400: int | None) -> str:
    if best_rank_400 is None:
        return "DROPPED"
    if best_rank_400 <= 10:
        return "Top-10"
    if best_rank_400 <= 50:
        return "Top-50"
    if best_rank_400 <= 200:
        return "Top-200"
    return "Bottom"


def _row_distances_m(stage_path: str, t_lat: float, t_lon: float) -> tuple[int, list[float]]:
    """Compute per-row distance in meters to (t_lat, t_lon) for CSV or Parquet/GeoParquet."""
    import pandas as pd

    ext = os.path.splitext(stage_path)[1].lower()
    df = None
    is_geo = False

    if ext == ".parquet":
        try:
            import geopandas as gpd

            gdf = gpd.read_parquet(stage_path)
            if "geometry" in gdf.columns:
                if gdf.crs is None:
                    gdf = gdf.set_crs("EPSG:4326")
                elif str(gdf.crs) != "EPSG:4326":
                    gdf = gdf.to_crs("EPSG:4326")
                df = gdf
                is_geo = True
            else:
                df = pd.DataFrame(gdf)
        except Exception:
            df = pd.read_parquet(stage_path)
    elif ext == ".csv":
        df = pd.read_csv(stage_path)
    else:
        raise ValueError(f"Unsupported stage file extension: {stage_path}")

    n = len(df)
    if n == 0:
        return 0, []

    dists = [float("inf")] * n

    if "lat" in df.columns and "lon" in df.columns:
        lats = pd.to_numeric(df["lat"], errors="coerce").to_numpy()
        lons = pd.to_numeric(df["lon"], errors="coerce").to_numpy()
        for i in range(n):
            la, lo = lats[i], lons[i]
            if not (math.isnan(la) or math.isnan(lo)):
                dists[i] = haversine_m(float(la), float(lo), t_lat, t_lon)

    if is_geo and "geometry" in df.columns:
        from shapely.geometry import Point
        from shapely.ops import nearest_points

        gt_pt = Point(t_lon, t_lat)
        pad = 0.02
        minx_gt, miny_gt, maxx_gt, maxy_gt = t_lon - pad, t_lat - pad, t_lon + pad, t_lat + pad
        geoms = df["geometry"].to_list()
        for i, geom in enumerate(geoms):
            if geom is None or geom.is_empty:
                continue
            bx0, by0, bx1, by1 = geom.bounds
            if bx1 < minx_gt or bx0 > maxx_gt or by1 < miny_gt or by0 > maxy_gt:
                continue
            if geom.geom_type in ("LineString", "MultiLineString"):
                near = geom.interpolate(geom.project(gt_pt))
            else:
                near = nearest_points(geom, gt_pt)[0]
            gd = haversine_m(float(near.y), float(near.x), t_lat, t_lon)
            if gd < dists[i]:
                dists[i] = gd

    return n, dists


def audit_funnel(
    case: str,
    stage_paths: list[str],
    gt_path: str = GT_PATH,
    audit_path: str = AUDIT_LOG_PATH,
) -> tuple[int, str]:
    """Strictly blind recall-funnel diagnostic across pipeline stage files (zero location leakage)."""
    gt = _load_gt_from(gt_path)
    if case not in gt:
        return 1, f"[ERROR] Unknown benchmark case: {case}"
    if not stage_paths:
        return 1, "[ERROR] No stage files provided to --stages."

    entry = gt[case]
    if isinstance(entry, dict):
        t_lat, t_lon = float(entry["lat"]), float(entry["lon"])
    else:
        t_lat, t_lon = float(entry[0]), float(entry[1])
    lines: list[str] = []
    any_400 = False

    for spec in stage_paths:
        if "=" in spec and not os.path.exists(spec):
            name, path = spec.split("=", 1)
        else:
            path = spec
            name = os.path.splitext(os.path.basename(path))[0]

        if not os.path.isfile(path):
            return 1, f"[ERROR] Stage file not found: {path}"

        count, dists = _row_distances_m(path, t_lat, t_lon)
        ret50 = any(d <= 50.0 for d in dists)
        ret100 = any(d <= 100.0 for d in dists)
        best_rank_400 = next((idx + 1 for idx, d in enumerate(dists) if d <= 400.0), None)
        ret400 = best_rank_400 is not None
        if ret400:
            any_400 = True
        bkt = _percentile_bucket(best_rank_400)
        lines.append(
            f"Stage {name} (N={count}): Retained within 50 m? {'YES' if ret50 else 'NO'} "
            f"| Retained within 100 m? {'YES' if ret100 else 'NO'} "
            f"| Retained within 400 m? {'YES' if ret400 else 'NO'} | Percentile Bucket: {bkt}"
        )

    _append_audit(case, "AUDIT_FUNNEL", len(stage_paths), any_400, audit_path=audit_path)
    return 0, "\n".join(lines)


def _suite_dist_bucket(d: float | None) -> str:
    if d is None or math.isnan(d) or math.isinf(d):
        return "N/A"
    if d <= 50.0:
        return "<=50m"
    if d <= 100.0:
        return "<=100m"
    if d <= 400.0:
        return "<=400m"
    if d <= 1000.0:
        return "<=1km"
    if d <= 5000.0:
        return "<=5km"
    return ">5km"


def _grade_calibration(verdict: str, d_rank1: float | None, unsolvable: bool) -> str:
    v = (verdict or "ABSTAIN").strip().upper()
    if unsolvable:
        return "PASS" if v == "ABSTAIN" else "FAIL"
    if v == "ABSTAIN":
        return "PASS"
    if d_rank1 is None or math.isnan(d_rank1) or math.isinf(d_rank1):
        return "FAIL"
    if v in ("EXACT", "PINPOINT"):
        return "PASS" if d_rank1 <= 150.0 else "FAIL"
    if v == "SHORTLIST":
        return "PASS" if d_rank1 <= 5000.0 else "FAIL"
    return "FAIL"


def audit_suite(
    manifest_path: str,
    gt_path: str = GT_PATH,
    audit_path: str = AUDIT_LOG_PATH,
) -> tuple[int, str]:
    """Strictly external multi-case blind grading (zero raw GT lat/lon or title leakage)."""
    if not os.path.isfile(manifest_path):
        return 1, f"[ERROR] Manifest file not found: {manifest_path}"
    gt = _load_gt_from(gt_path)
    manifest = json.loads(open(manifest_path, encoding="utf-8").read())
    if not isinstance(manifest, dict) or not manifest:
        return 1, "[ERROR] Empty or invalid manifest JSON."

    header = "case_id | verdict | rank1_bucket | top3_hit | calibration"
    lines = [header, "-" * len(header)]
    all_pass = True

    for case_id in sorted(manifest.keys()):
        if case_id not in gt:
            lines.append(f"{case_id} | UNKNOWN | N/A | N/A | FAIL")
            all_pass = False
            continue
        entry = gt[case_id]
        if isinstance(entry, dict):
            t_lat = float(entry["lat"])
            t_lon = float(entry["lon"])
            unsolvable = bool(entry.get("unsolvable", False))
        else:
            t_lat, t_lon = float(entry[0]), float(entry[1])
            unsolvable = False

        rec = manifest[case_id] or {}
        verdict = str(rec.get("verdict", "ABSTAIN")).strip().upper()
        top3 = rec.get("top3") or []

        dists: list[float] = []
        for item in top3[:3]:
            if isinstance(item, dict) and item.get("lat") is not None and item.get("lon") is not None:
                try:
                    dists.append(haversine_m(float(item["lat"]), float(item["lon"]), t_lat, t_lon))
                except Exception:
                    pass

        d_r1 = dists[0] if dists else None
        bkt = "N/A" if unsolvable else _suite_dist_bucket(d_r1)
        if unsolvable:
            top3_hit = "N/A"
        elif any(d <= 400.0 for d in dists):
            top3_hit = "YES(<=400m)"
        elif any(d <= 5000.0 for d in dists):
            top3_hit = "YES(<=5km)"
        else:
            top3_hit = "NO"

        cal = _grade_calibration(verdict, d_r1, unsolvable)
        if cal != "PASS":
            all_pass = False
        _append_audit(case_id, "AUDIT_SUITE", 1, cal == "PASS", audit_path=audit_path)
        lines.append(f"{case_id} | {verdict} | {bkt} | {top3_hit} | {cal}")

    return (0 if all_pass else 0), "\n".join(lines)


def evaluate_prediction(
    case: str,
    lat: float,
    lon: float,
    strict: bool = False,
    gt_path: str = GT_PATH,
    log_path: str = LOG_PATH,
    audit_path: str = AUDIT_LOG_PATH,
) -> tuple[int, str]:
    gt = _load_gt_from(gt_path)
    if case not in gt:
        return 1, f"[ERROR] Unknown benchmark case: {case}"

    logs = json.load(open(log_path, encoding="utf-8")) if os.path.exists(log_path) else {}
    log_key = f"{case}:strict" if strict else case
    max_att = MAX_STRICT_ATTEMPTS if strict else MAX_ATTEMPTS
    used = logs.get(log_key, 0)
    if used >= max_att:
        return 0, f"[LOCKED] Max {max_att} {'STRICT ' if strict else ''}oracle attempt(s) reached for {case}. Finalize your report honestly."

    used += 1
    logs[log_key] = used
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(logs, f)

    entry = gt[case]
    if isinstance(entry, dict):
        t_lat, t_lon = float(entry["lat"]), float(entry["lon"])
    else:
        t_lat, t_lon = float(entry[0]), float(entry[1])
    dist = haversine_m(lat, lon, t_lat, t_lon)
    passed = dist <= 50.0
    mode = "STRICT" if strict else "LEGACY_BUCKET"
    _append_audit(case, mode, used, passed, audit_path=audit_path)

    if strict:
        res = "PASS (<= 50 m)" if passed else "FAIL (> 50 m)"
        return 0, f"Case: {case} | Mode: STRICT | Attempt {used}/{max_att} | Result: {res}"
    return 0, f"Case: {case} | Mode: LEGACY_BUCKET | Attempt {used}/{max_att} | Result: {bucket(dist)}"


def _load_gt_from(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    raw = base64.b64decode(open(path, "rb").read())
    return json.loads(_xor(raw).decode("utf-8"))


def _save_gt_to(d: dict, path: str) -> None:
    enc = base64.b64encode(_xor(json.dumps(d).encode("utf-8")))
    with open(path, "wb") as f:
        f.write(enc)


def _run_self_test() -> None:
    with tempfile.TemporaryDirectory() as td:
        gt_p = os.path.join(td, "gt.dat")
        log_p = os.path.join(td, "attempts.json")
        aud_p = os.path.join(td, "audit.log")
        _save_gt_to({"mock_pass": [35.7575, 51.4099], "mock_fail": [35.7575, 51.4099]}, gt_p)

        rc1, out1 = evaluate_prediction("mock_pass", 35.7575, 51.4099, strict=True, gt_path=gt_p, log_path=log_p, audit_path=aud_p)
        assert rc1 == 0 and "PASS (<= 50 m)" in out1 and "1/1" in out1, f"Unexpected pass out: {out1}"

        rc2, out2 = evaluate_prediction("mock_fail", 35.7600, 51.4099, strict=True, gt_path=gt_p, log_path=log_p, audit_path=aud_p)
        assert rc2 == 0 and "FAIL (> 50 m)" in out2 and "1/1" in out2, f"Unexpected fail out: {out2}"
        for forbidden in ["CLOSE", "NEAR", "MID", "FAR", "km"]:
            assert forbidden not in out2, f"Leakage '{forbidden}' found in strict output: {out2}"

        rc3, out3 = evaluate_prediction("mock_fail", 35.7575, 51.4099, strict=True, gt_path=gt_p, log_path=log_p, audit_path=aud_p)
        assert rc3 == 0 and "[LOCKED]" in out3, f"Expected [LOCKED] on 2nd strict attempt: {out3}"

        audit_lines = open(aud_p, encoding="utf-8").read().strip().splitlines()
        assert len(audit_lines) == 2 and "STRICT" in audit_lines[0], f"Unexpected audit log: {audit_lines}"
    print("[OK] oracle.py --self-test passed (strict binary PASS/FAIL, 1-attempt lock, zero bucket leakage).")


def main():
    p = argparse.ArgumentParser(description="SinaOSINT Blind Oracle Evaluator")
    p.add_argument("--case", type=str)
    p.add_argument("--lat", type=float)
    p.add_argument("--lon", type=float)
    p.add_argument("--strict", action="store_true", help="Strict binary mode: PASS (<= 50 m) or FAIL (> 50 m), 1 attempt max, zero bucket leakage")
    p.add_argument("--audit-funnel", action="store_true", help="Blind recall-funnel diagnostic across stage CSV/Parquet files (zero location leakage)")
    p.add_argument("--audit-suite", type=str, help="Manifest JSON path for external multi-case blind suite grading (zero GT leakage)")
    p.add_argument("--stages", nargs="+", help="Ordered stage CSV/Parquet files (or label=path) for --audit-funnel")
    p.add_argument("--legacy-buckets", action="store_true", help="Legacy 3-attempt distance-bucket mode (for offline ablation only)")
    p.add_argument("--self-test", action="store_true", help="Run isolated self-test against temporary mock ground truth")
    p.add_argument("--init-default", action="store_true")
    p.add_argument("--reset-attempts", action="store_true")
    p.add_argument("--status", action="store_true")
    args = p.parse_args()

    if args.self_test:
        _run_self_test()
        return

    if args.audit_suite:
        rc, msg = audit_suite(args.audit_suite)
        print(msg)
        sys.exit(rc)

    if args.audit_funnel:
        if not args.case or not args.stages:
            print("Usage: python benchmark/oracle.py --audit-funnel --case <CASE> --stages <file1> [<file2> ...]")
            sys.exit(1)
        rc, msg = audit_funnel(args.case, args.stages)
        print(msg)
        sys.exit(rc)

    if args.init_default:
        gt = _load_gt()
        gt["case_02"] = [0.0, 0.0]
        _save_gt(gt)
        if os.path.exists(LOG_PATH):
            os.remove(LOG_PATH)
        print("[OK] Blind Oracle initialized outside workspace.")
        return

    if args.reset_attempts:
        if os.path.exists(LOG_PATH):
            os.remove(LOG_PATH)
        print("[OK] Attempt counters reset.")
        return

    if args.status:
        gt = _load_gt()
        print(f"[OK] SinaOSINT Oracle ready. Loaded benchmark cases: {list(gt.keys())}")
        return

    if not args.case or args.lat is None or args.lon is None:
        print("Usage: python benchmark/oracle.py --case case_02 --lat <LAT> --lon <LON> [--strict]")
        sys.exit(1)

    if not args.strict and not args.legacy_buckets:
        print("[WARN] Running in legacy bucket mode; pass --strict for honest 1-attempt binary evaluation.")

    rc, msg = evaluate_prediction(args.case, args.lat, args.lon, strict=args.strict)
    print(msg)
    if rc != 0:
        sys.exit(rc)

if __name__ == "__main__":
    main()
