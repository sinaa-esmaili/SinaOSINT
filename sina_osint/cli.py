"""SinaOSINT v6.4.0 CLI (`doctor`, `solve`, `gallery-augment`, `visual-index`, `benchmark`)."""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from typing import Optional

import certifi
from rich.console import Console
from rich.table import Table
import typer

os.environ.setdefault("GEO_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

import sina_osint

app = typer.Typer(
    name="sina-osint",
    help=f"SinaOSINT v{sina_osint.__version__} — CPU-first, Street-View-free general-purpose visual geolocation engine.",
    add_completion=False,
)
console = Console()


def _find_chrome_binary() -> Path | None:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe")),
    ]
    for p in candidates:
        if p.is_file():
            return p
    found = shutil.which("chrome") or shutil.which("google-chrome")
    return Path(found) if found else None


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _check_chrome_devtools() -> tuple[bool, str]:
    chrome = _find_chrome_binary()
    if chrome is None:
        return False, "chrome.exe not found"
    port = _free_tcp_port()
    tmpdir = tempfile.mkdtemp(prefix="sina_chrome_doc_")
    proc: subprocess.Popen[bytes] | None = None
    try:
        proc = subprocess.Popen(
            [
                str(chrome),
                "--headless=new",
                f"--remote-debugging-port={port}",
                f"--user-data-dir={tmpdir}",
                "--disable-gpu",
                "--no-first-run",
                "--no-default-browser-check",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        import requests

        deadline = time.monotonic() + 12.0
        last_err = "timeout"
        while time.monotonic() < deadline:
            try:
                r = requests.get(f"http://127.0.0.1:{port}/json/version", timeout=1.5)
                if r.status_code == 200:
                    data = r.json()
                    browser = data.get("Browser", "Chrome")
                    ws = data.get("webSocketDebuggerUrl", "")
                    if ws:
                        return True, f"{browser} (ws ready)"
            except Exception as exc:
                last_err = str(exc)
            time.sleep(0.3)
        return False, f"CDP /json/version failed: {last_err}"
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        shutil.rmtree(tmpdir, ignore_errors=True)


def _http_probe(url: str, method: str = "GET", timeout: float = 10.0) -> tuple[bool, str]:
    import requests

    t0 = time.monotonic()
    try:
        resp = requests.request(
            method,
            url,
            timeout=timeout,
            allow_redirects=True,
            verify=certifi.where(),
            headers={"User-Agent": f"SinaOSINT/{sina_osint.__version__} (+https://github.com/sina-osint/sina-osint)"},
        )
        ms = int((time.monotonic() - t0) * 1000)
        ok = 200 <= resp.status_code < 400
        return ok, f"HTTP {resp.status_code} ({ms} ms)"
    except Exception as exc:
        ms = int((time.monotonic() - t0) * 1000)
        return False, f"{type(exc).__name__}: {str(exc)[:80]} ({ms} ms)"


@app.command()
def doctor(
    network: bool = typer.Option(False, "--network", help="Run live global, .ir, and Chrome DevTools probes."),
    fabdem_dir: Path = typer.Option(Path("data/fabdem"), "--fabdem-dir", help="FABDEM tile cache directory."),
) -> None:
    """Verify SinaOSINT v2 CPU environment, packages, spatial DB, FABDEM cache, and network."""
    table = Table(title=f"SinaOSINT v{sina_osint.__version__} Preflight Doctor")
    table.add_column("Check", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("Details")

    critical_failed = False

    def record(name: str, ok: bool, detail: str, critical: bool = True) -> None:
        nonlocal critical_failed
        if ok:
            status = "[green]PASS[/green]"
        elif critical:
            status = "[red]FAIL[/red]"
            critical_failed = True
        else:
            status = "[yellow]WARN[/yellow]"
        table.add_row(name, status, detail)

    # 1. Core packages
    pkgs = [
        "onnxruntime",
        "rapidocr_onnxruntime",
        "fabdem",
        "pystac_client",
        "duckdb",
        "osmnx",
        "cv2",
        "rasterio",
        "shapely",
        "pyproj",
    ]
    missing: list[str] = []
    versions: list[str] = []
    for mod in pkgs:
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "ok")
            versions.append(f"{mod}={ver}")
        except Exception as exc:
            missing.append(f"{mod} ({exc})")
    record(
        "Python .venv packages",
        len(missing) == 0,
        f"{len(pkgs) - len(missing)}/{len(pkgs)} imported" + (f" | missing: {', '.join(missing)}" if missing else ""),
    )

    # 2. SSL certifi
    ca_path = Path(os.environ.get("SSL_CERT_FILE", certifi.where()))
    record("SSL_CERT_FILE", ca_path.is_file(), str(ca_path))

    # 3. FABDEM cache
    tifs = sorted(fabdem_dir.glob("*.tif")) if fabdem_dir.exists() else []
    if tifs:
        record("FABDEM tile cache", True, f"{len(tifs)} tile(s) in {fabdem_dir}: {', '.join(t.name for t in tifs[:3])}")
    else:
        record("FABDEM tile cache", False, f"No .tif tiles cached yet in {fabdem_dir}", critical=False)

    # 4. DuckDB Spatial
    try:
        import duckdb

        con = duckdb.connect()
        con.execute("LOAD spatial;")
        wkt = con.execute("SELECT ST_AsText(ST_Point(51.4, 35.7));").fetchone()[0]
        record("DuckDB Spatial", True, f"LOAD spatial ok ({wkt})")
    except Exception as exc:
        record("DuckDB Spatial", False, str(exc))

    # 4b. v5.3.0 ONNX vision/OCR model cache status
    for label, mp in [
        ("GeoCLIP ViT-L/14 ONNX", Path("data/models/geoclip/vision_model_int8.onnx")),
        ("GeoCLIP 100K Gallery", Path("data/models/geoclip/gallery_embeds.npy")),
        ("CLIP ViT-B/32 Scene ONNX", Path("data/models/clip_scene/model_int8.onnx")),
        ("PaddleOCR Arabic ONNX", Path("data/models/paddleocr_arabic/rec.onnx")),
        ("Selfie Segmentation ONNX", Path("data/models/selfie_segmentation.onnx")),
    ]:
        ok_m = mp.is_file() and mp.stat().st_size > 0
        detail_m = f"{mp.as_posix()} ({mp.stat().st_size / 1e6:.1f} MB)" if ok_m else f"missing ({mp.as_posix()})"
        record(f"Model: {label}", ok_m, detail_m, critical=False)

    # 5. Network + Chrome DevTools
    if network:
        ok_gh, det_gh = _http_probe("https://api.github.com/zen", method="GET")
        record("Global Route (GitHub)", ok_gh, det_gh, critical=True)

        ok_bris, det_bris = _http_probe(
            "https://data.bris.ac.uk/datasets/s5hqmjcdj8yo2ibzi9b4ew3sn/FABDEM_v1-2_tiles.geojson",
            method="HEAD",
        )
        record("Global Route (Bristol FABDEM)", ok_bris, det_bris, critical=True)

        for label, url in [
            ("Direct .ir (neshan.org)", "https://neshan.org"),
            ("Direct .ir (balad.ir)", "https://balad.ir"),
            ("Direct .ir (divar.ir)", "https://divar.ir"),
        ]:
            ok_ir, det_ir = _http_probe(url, method="GET", timeout=10.0)
            record(label, ok_ir, det_ir, critical=False)

        ok_chr, det_chr = _check_chrome_devtools()
        record("Chrome DevTools (CDP)", ok_chr, det_chr, critical=True)

    console.print(table)
    if critical_failed:
        raise typer.Exit(code=1)


@app.command()
def solve(
    mode: str = typer.Option("auto", "--mode", help="Execution mode: auto (unified router), A (street/night), B (rooftop), C (audio), D (global)."),
    input_path: list[Path] = typer.Option(..., "--input", help="Input media file(s) or folder."),
    region: str = typer.Option("global", "--region", help="Adapter code: global | ir_tehran."),
    city: Optional[str] = typer.Option(None, "--city", help="Zero-prior city name (e.g. 'Tehran') for full-city DEM pre-gate."),
    bbox: Optional[str] = typer.Option(None, "--bbox", help="Search bbox 'west,south,east,north' in EPSG:4326."),
    out_dir: Path = typer.Option(Path("cases/run_out"), "--out-dir", help="Output working directory."),
    top_k: int = typer.Option(300, "--top-k", help="Zero-drop top-K terrain candidates."),
    run_ocr: bool = typer.Option(True, "--ocr/--no-ocr", help="Enable multi-script OCR during auto routing."),
    enable_synthetic_grid: bool = typer.Option(
        False,
        "--enable-synthetic-grid/--no-synthetic-grid",
        help="Opt-in loading of synthetic `--no-osm` GeoCLIP urban grid packs (disabled by default to avoid grid attractors).",
    ),
    offline: bool = typer.Option(
        False,
        "--offline/--online",
        help="Disable live network lookups (Nominatim/Overpass/FABDEM downloads).",
    ),
) -> None:
    """Run SinaOSINT geolocation pipeline (single photo or multi-photo folder)."""
    from sina_osint.core.ethics import CustodyLedger

    mode_u = mode.strip().upper()
    out_dir.mkdir(parents=True, exist_ok=True)
    from sina_osint.core.auto_pipeline import filter_input_media_paths

    expanded_inputs = filter_input_media_paths(input_path)

    ledger = CustodyLedger(case_id=out_dir.name)
    for p in expanded_inputs:
        if p.is_file():
            ledger.record_artifact(p, role="input_media")
    custody_path = ledger.save(out_dir / "chain_of_custody.json")
    console.print(f"[green]Recorded {len(expanded_inputs)} input(s) -> {custody_path}[/green]")

    if mode_u == "AUTO":
        from sina_osint.core.auto_pipeline import run_auto_geolocation

        res = run_auto_geolocation(
            inputs=expanded_inputs,
            out_dir=out_dir,
            region=region,
            city=city,
            bbox=bbox,
            run_ocr=run_ocr,
            top_k=top_k,
            enable_network=not offline,
            enable_synthetic_grid=enable_synthetic_grid,
        )
        console.print(
            f"[cyan]Auto Pipeline (v{sina_osint.__version__}):[/cyan] n={len(expanded_inputs)} | "
            f"scene={res['scene_type']} | "
            f"ocr={res['n_ocr_hits']} | "
            f"verdict={res['verdict']} | "
            f"elapsed={res['elapsed_s']}s"
        )
        if res.get("abstain_reason"):
            console.print(f"[yellow]Abstain reason: {res['abstain_reason']}[/yellow]")
        for i, h in enumerate(res.get("top3", []), start=1):
            console.print(
                f"  #{i}: {h['lat']:.6f}, {h['lon']:.6f} (p={h['posterior_prob']:.3f}) | {h.get('label', '')}"
            )
        return

    if mode_u == "B":
        from sina_osint.core.camera_metrology import detect_horizon_from_verticals
        import cv2

        if input_path and input_path[0].is_file():
            img = cv2.imread(str(input_path[0]))
            hor = detect_horizon_from_verticals(img) if img is not None else {"ok": False}
            console.print(f"[cyan]Mode B Camera Metrology:[/cyan] {hor}")
        console.print("[cyan]Mode B Urban Basin DEM v2 ready (`sina_osint.core.urban_basin_dem.run_urban_basin_dem_v2`).[/cyan]")
        return

    if mode_u != "A":
        console.print(
            f"[yellow]Mode {mode_u} is not yet implemented as a standalone command; "
            f"use --mode auto (unified router), --mode A (street/night), or --mode B (rooftop).[/yellow]"
        )
        return

    from sina_osint.core.bare_earth_terrain import ensure_fabdem

    if city and not bbox:
        if offline:
            console.print(
                "[red]Mode A --city resolution requires network access. "
                "Provide --bbox west,south,east,north when running with --offline.[/red]"
            )
            raise typer.Exit(code=2)
        from sina_osint.core.city_pregate import auto_pregate_sloped_zones, render_city_pregate_map, resolve_city_bbox

        city_info = resolve_city_bbox(city)
        city_bbox = tuple(city_info["bbox"])
        fabdem_tif = ensure_fabdem(city_bbox, out_dir / "fabdem_city.tif")
        pre = auto_pregate_sloped_zones(city_bbox, fabdem_tif, min_grade_pct=3.0)
        render_city_pregate_map(pre, out_dir / "00_CITY_PREGATE.png")
        console.print(
            f"[cyan]Stage 0 City Pre-Gate ({city}):[/cyan] {pre['pruned_pct']:.1f}% city area pruned "
            f"({pre['retained_area_km2']}/{pre['city_area_km2']} km2 retained in {pre['elapsed_s']}s), "
            f"active_bbox={pre['active_bbox']}"
        )
        return

    if not bbox:
        console.print("[red]Mode A terrain sweep requires --city <name> or --bbox west,south,east,north[/red]")
        raise typer.Exit(code=2)

    west, south, east, north = [float(x.strip()) for x in bbox.split(",")]
    fabdem_tif = ensure_fabdem((west, south, east, north), out_dir / "fabdem_crop.tif")
    console.print(f"[cyan]Mode A initialized:[/cyan] region={region}, fabdem={fabdem_tif}, top_k={top_k}")


@app.command("gallery-augment")
def gallery_augment(
    preset: str = typer.Option("iran", "--preset", help="Preset sparse region (e.g. 'iran')."),
    pack_name: str = typer.Option("iran_dense_v1", "--pack-name", help="Overlay pack name under augmented_packs/."),
    model_dir: Path = typer.Option(Path("data/models/geoclip"), "--model-dir", help="GeoCLIP model directory."),
    include_osm: bool = typer.Option(True, "--include-osm/--no-osm", help="Include public OSM notable landmarks."),
) -> None:
    """Build a pluggable sparse-region GeoCLIP GPS gallery overlay pack."""
    from sina_osint.core.gallery_augment import augment_visual_gallery

    try:
        meta = augment_visual_gallery(
            pack_name=pack_name,
            preset=preset,
            model_dir=model_dir,
            include_osm_landmarks=include_osm,
        )
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        console.print(
            f"[red]Gallery augment failed:[/red] {exc}\n"
            f"[yellow]Hint: Run `sina-osint doctor` to verify GeoCLIP ONNX models in `{model_dir}`.[/yellow]"
        )
        raise typer.Exit(code=1)
    console.print(
        f"[green]Gallery pack '{meta['pack_name']}' ready:[/green] "
        f"pins={meta['n_pins']} (grid={meta['n_grid_pins']}, osm_raw={meta['n_osm_raw']}), "
        f"dim={meta['embed_dim']}, elapsed={meta['elapsed_s']}s"
    )


visual_index_app = typer.Typer(
    name="visual-index",
    help="Build and list compact Vision-to-Vision geotagged reference indices (.npz).",
    add_completion=False,
)
app.add_typer(visual_index_app, name="visual-index")


@visual_index_app.command("build")
def visual_index_build(
    cities: str = typer.Option(
        "",
        "--cities",
        help="Comma-separated list of cities to index from public Wikimedia Commons geotagged photos.",
    ),
    preset: Optional[str] = typer.Option(
        None,
        "--preset",
        help="Preset registry name (e.g. 'iran-all-provinces', 'iran-top10').",
    ),
    pack_name: str = typer.Option("iran_v2v_v1", "--pack-name", help="Output .npz pack name."),
    per_city: int = typer.Option(60, "--per-city", help="Target number of geotagged thumbnails per city."),
    per_category: int = typer.Option(120, "--per-category", help="Target number of geotagged thumbnails per Wikimedia category."),
    checkpoint: Optional[Path] = typer.Option(None, "--checkpoint", help="Checkpoint file prefix for resumable builds."),
    resume: bool = typer.Option(False, "--resume", help="Resume from an existing checkpoint prefix."),
    out_dir: Path = typer.Option(
        Path("data/models/geoclip/visual_indices"),
        "--out-dir",
        help="Directory to store compact .npz visual reference indices.",
    ),
    model_dir: Path = typer.Option(Path("data/models/geoclip"), "--model-dir", help="GeoCLIP model directory."),
) -> None:
    """Build a Vision-to-Vision reference index from public Wikimedia Commons thumbnails."""
    from sina_osint.core.visual_index import build_visual_index

    city_list = [c.strip() for c in cities.split(",") if c.strip()] if cities.strip() else []
    if not city_list and not preset:
        city_list = ["Tehran", "Isfahan", "Shiraz", "Mashhad", "Qom", "Amol", "Rasht", "Tabriz", "Yazd", "Karaj"]
    try:
        meta = build_visual_index(
            cities=city_list,
            pack_name=pack_name,
            per_city=per_city,
            out_dir=out_dir,
            model_dir=model_dir,
            verbose=True,
            preset=preset,
            per_category=per_category,
            checkpoint_path=checkpoint,
            resume=resume,
        )
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        console.print(
            f"[red]Visual index build failed:[/red] {exc}\n"
            f"[yellow]Hint: Run `sina-osint doctor` to verify GeoCLIP ONNX models in `{model_dir}`.[/yellow]"
        )
        raise typer.Exit(code=1)
    console.print(
        f"[green]Visual index '{meta['pack_name']}' ready:[/green] "
        f"items={meta['n_items']}, provinces={meta.get('n_provinces_covered', 0)}, "
        f"dim={meta['embed_dim']}, size={meta['size_mb']} MB, "
        f"elapsed={meta['elapsed_s']}s -> {meta['path']}"
    )


@visual_index_app.command("list")
def visual_index_list(
    indices_dir: Path = typer.Option(
        Path("data/models/geoclip/visual_indices"),
        "--indices-dir",
        help="Directory containing .npz visual reference indices.",
    ),
) -> None:
    """List installed Vision-to-Vision `.npz` reference packs."""
    from sina_osint.core.visual_index import list_visual_indices

    packs = list_visual_indices(indices_dir)
    if not packs:
        console.print(f"[yellow]No visual indices found in {indices_dir}[/yellow]")
        return
    table = Table(title="SinaOSINT Visual Reference Indices")
    table.add_column("Pack", style="cyan")
    table.add_column("Ready")
    table.add_column("Items", justify="right")
    table.add_column("Dim", justify="right")
    table.add_column("Size (MB)", justify="right")
    for p in packs:
        table.add_row(
            str(p["pack_name"]),
            "[green]YES[/green]" if p["ready"] else "[red]NO[/red]",
            str(p["n_items"]),
            str(p["embed_dim"]),
            f"{p['size_mb']:.3f}",
        )
    console.print(table)


@app.command()
def benchmark(
    case: Optional[str] = typer.Option(None, "--case", help="Benchmark case ID (e.g. case_02)."),
    lat: Optional[float] = typer.Option(None, "--lat", help="Predicted latitude."),
    lon: Optional[float] = typer.Option(None, "--lon", help="Predicted longitude."),
    strict: bool = typer.Option(True, "--strict/--legacy-buckets", help="Strict 1-attempt binary evaluation."),
    self_test: bool = typer.Option(False, "--self-test", help="Run isolated oracle self-test."),
    status: bool = typer.Option(False, "--status", help="Show loaded oracle benchmark cases."),
) -> None:
    """Delegate evaluation to benchmark/oracle.py."""
    cmd = [sys.executable, "benchmark/oracle.py"]
    if self_test:
        cmd.append("--self-test")
    elif status:
        cmd.append("--status")
    else:
        if not case or lat is None or lon is None:
            console.print("[red]Provide --case, --lat, and --lon (or --self-test / --status).[/red]")
            raise typer.Exit(code=2)
        cmd.extend(["--case", case, "--lat", str(lat), "--lon", str(lon)])
        cmd.append("--strict" if strict else "--legacy-buckets")
    res = subprocess.run(cmd, check=False)
    raise typer.Exit(code=res.returncode)


if __name__ == "__main__":
    app()
