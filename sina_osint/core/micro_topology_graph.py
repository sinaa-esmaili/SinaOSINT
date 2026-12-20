"""Micro-Topology Graph for 5-10 m Dead-Ends, Cul-de-Sacs & Setback Recesses (100% global core).

Retains short residential, living_street, unclassified, and service ways (>= 5.0 m)
and extracts topological node degrees, dead-end flags, internal turn angles,
building-setback recess counts (>= 2.5 m deep, >= 4.0 m wide), and mouth geometry.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
from scipy.spatial import cKDTree
from shapely.geometry import LineString

from sina_osint.core.bare_earth_terrain import local_utm_epsg


def _unit_vec(p0: tuple[float, float], p1: tuple[float, float]) -> tuple[float, float]:
    dx = float(p1[0] - p0[0])
    dy = float(p1[1] - p0[1])
    n = math.hypot(dx, dy)
    if n <= 1e-9:
        return (0.0, 0.0)
    return (dx / n, dy / n)


def _angle_between_deg(v1: tuple[float, float], v2: tuple[float, float]) -> float:
    dot = max(-1.0, min(1.0, v1[0] * v2[0] + v1[1] * v2[1]))
    return math.degrees(math.acos(dot))


def _acute_deg(v1: tuple[float, float], v2: tuple[float, float]) -> float:
    a = _angle_between_deg(v1, v2)
    return min(a, 180.0 - a)


def _max_internal_turn_deg(coords: list[tuple[float, float]]) -> float:
    if len(coords) < 3:
        return 0.0
    max_turn = 0.0
    for i in range(1, len(coords) - 1):
        v1 = _unit_vec(coords[i - 1], coords[i])
        v2 = _unit_vec(coords[i], coords[i + 1])
        if v1 == (0.0, 0.0) or v2 == (0.0, 0.0):
            continue
        ang = _angle_between_deg(v1, v2)
        if ang > max_turn:
            max_turn = ang
    return round(max_turn, 1)


def _count_setback_recesses_from_profile(setbacks_m: np.ndarray, step_m: float = 2.0) -> int:
    """Count building-setback indentations >= 2.5 m deep and >= 4.0 m wide."""
    if setbacks_m.size < 4:
        return 0
    baseline = float(np.percentile(setbacks_m, 30))
    deep = setbacks_m >= (baseline + 2.5)
    min_run = max(2, int(math.ceil(4.0 / max(step_m, 0.5))))
    count = 0
    run = 0
    for flag in deep:
        if flag:
            run += 1
        else:
            if run >= min_run:
                count += 1
            run = 0
    if run >= min_run:
        count += 1
    return count


def _load_building_centroids_utm(
    buildings_parquet: str | Path | None,
    bbox_wgs84: tuple[float, float, float, float],
    utm_epsg: int,
) -> tuple[np.ndarray, cKDTree | None]:
    if buildings_parquet is None or not Path(buildings_parquet).is_file():
        return np.empty((0, 2), dtype=np.float64), None
    w, s, e, n = bbox_wgs84
    bldg_p = str(Path(buildings_parquet).as_posix())
    con = duckdb.connect()
    try:
        con.execute("LOAD spatial;")
        rows = con.execute(
            f"""
            SELECT ST_X(ST_Centroid(geometry)) AS lon,
                   ST_Y(ST_Centroid(geometry)) AS lat
            FROM '{bldg_p}'
            WHERE bbox.xmax >= ? AND bbox.xmin <= ?
              AND bbox.ymax >= ? AND bbox.ymin <= ?
            """,
            [w - 0.002, e + 0.002, s - 0.002, n + 0.002],
        ).fetchall()
    except Exception:
        rows = []
    finally:
        con.close()

    if not rows:
        return np.empty((0, 2), dtype=np.float64), None
    arr = np.asarray(rows, dtype=np.float64)
    tf = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
    ux, uy = tf.transform(arr[:, 0], arr[:, 1])
    pts = np.column_stack([np.asarray(ux, dtype=np.float64), np.asarray(uy, dtype=np.float64)])
    return pts, cKDTree(pts)


def build_micro_topology_graph(
    roads_gdf: gpd.GeoDataFrame,
    buildings_parquet: str | Path | None = None,
    min_length_m: float = 5.0,
    snap_tol_m: float = 2.5,
    target_classes: Iterable[str] = ("residential", "living_street", "unclassified", "service"),
    recess_feature_ids: set[str] | None = None,
) -> pd.DataFrame:
    """Build a micro-topology feature table retaining >= 5 m dead-ends, cul-de-sacs, and recesses."""
    if roads_gdf is None or roads_gdf.empty:
        return pd.DataFrame()

    g = roads_gdf.copy()
    if g.crs is None:
        g = g.set_crs("EPSG:4326")
    elif str(g.crs) != "EPSG:4326":
        g = g.to_crs("EPSG:4326")

    if "highway" in g.columns and target_classes:
        allowed = set(target_classes)
        g = g[g["highway"].astype(str).isin(allowed)].copy()

    g = g.explode(index_parts=False).reset_index(drop=True)
    g = g[g.geometry.geom_type == "LineString"].reset_index(drop=True)
    if g.empty:
        return pd.DataFrame()

    minx, miny, maxx, maxy = g.total_bounds
    utm_epsg = local_utm_epsg((minx + maxx) / 2.0, (miny + maxy) / 2.0)
    g_utm = g.to_crs(f"EPSG:{utm_epsg}").reset_index(drop=True)

    # Snap endpoints into topological nodes
    cell_size = max(0.5, float(snap_tol_m))
    clusters: dict[tuple[int, int], list[tuple[int, float, float]]] = {}
    next_nid = 0

    def _get_node(pt: tuple[float, float]) -> int:
        nonlocal next_nid
        gx, gy = int(round(pt[0] / cell_size)), int(round(pt[1] / cell_size))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for nid, cx, cy in clusters.get((gx + dx, gy + dy), []):
                    if math.hypot(pt[0] - cx, pt[1] - cy) <= snap_tol_m:
                        return nid
        nid = next_nid
        next_nid += 1
        clusters.setdefault((gx, gy), []).append((nid, pt[0], pt[1]))
        return nid

    ways: list[dict[str, Any]] = []
    node_edges: dict[int, list[tuple[int, tuple[float, float]]]] = {}

    for idx, row in g_utm.iterrows():
        geom_utm = row.geometry
        coords = [(float(x), float(y)) for x, y in geom_utm.coords]
        if len(coords) < 2:
            continue
        length_m = float(geom_utm.length)
        if length_m < min_length_m:
            continue

        u = _get_node(coords[0])
        v = _get_node(coords[-1])
        du = _unit_vec(coords[0], coords[min(1, len(coords) - 1)])
        dv = _unit_vec(coords[-1], coords[max(0, len(coords) - 2)])

        w_idx = len(ways)
        geom_wgs = g.geometry.iloc[idx]
        mid_wgs = geom_wgs.interpolate(0.5, normalized=True)
        ways.append(
            {
                "feature_id": str(row.get("feature_id", f"way_{idx}")),
                "name": str(row.get("name", "") or "").strip(),
                "highway": str(row.get("highway", "residential")),
                "lat": round(float(mid_wgs.y), 6),
                "lon": round(float(mid_wgs.x), 6),
                "segment_length_m": round(length_m, 2),
                "u": u,
                "v": v,
                "du": du,
                "dv": dv,
                "coords": coords,
                "geom_utm": geom_utm,
            }
        )
        node_edges.setdefault(u, []).append((w_idx, du))
        node_edges.setdefault(v, []).append((w_idx, dv))

    if not ways:
        return pd.DataFrame()

    bldg_pts, bldg_tree = _load_building_centroids_utm(buildings_parquet, (minx, miny, maxx, maxy), utm_epsg)

    out_rows: list[dict[str, Any]] = []
    for w_idx, w in enumerate(ways):
        u_deg = len(node_edges.get(w["u"], []))
        v_deg = len(node_edges.get(w["v"], []))
        is_dead_end = (u_deg == 1) or (v_deg == 1)
        internal_turn = _max_internal_turn_deg(w["coords"])

        # Determine mouth geometry at the higher-degree junction (or L_bend if turned)
        best_deg_node = w["u"] if u_deg >= v_deg else w["v"]
        best_vec = w["du"] if u_deg >= v_deg else w["dv"]
        other_inc = [vec for (e_i, vec) in node_edges.get(best_deg_node, []) if e_i != w_idx]

        if not other_inc:
            mouth_geometry = "L_bend" if internal_turn >= 55.0 else "dead_end"
            junc_ang = internal_turn
        else:
            angs = [_acute_deg(best_vec, ov) for ov in other_inc]
            junc_ang = max(angs) if angs else 0.0
            if junc_ang >= 70.0:
                mouth_geometry = "X_cross" if len(other_inc) >= 2 else "T_perp"
            elif junc_ang >= 35.0:
                mouth_geometry = "Y_oblique"
            elif internal_turn >= 55.0:
                mouth_geometry = "L_bend"
            else:
                mouth_geometry = "dead_end" if is_dead_end else "T_perp"

        # Compute 2 m along-track building-setback profile to detect >= 2.5 m x >= 4 m recesses
        recess_count = 0
        if bldg_tree is not None and (recess_feature_ids is None or w["feature_id"] in recess_feature_ids):
            geom_u: LineString = w["geom_utm"]
            n_samples = max(3, min(60, int(round(w["segment_length_m"] / 2.0)) + 1))
            dists = np.linspace(0.0, w["segment_length_m"], n_samples)
            left_sb = []
            right_sb = []
            for s in dists:
                p0 = geom_u.interpolate(float(s))
                s_next = min(w["segment_length_m"], float(s) + 1.0)
                s_prev = max(0.0, float(s) - 1.0)
                p_prev = geom_u.interpolate(s_prev)
                p_next = geom_u.interpolate(s_next)
                tx, ty = _unit_vec((p_prev.x, p_prev.y), (p_next.x, p_next.y))
                # Right normal = (ty, -tx)
                idxs = bldg_tree.query_ball_point([p0.x, p0.y], r=26.0)
                l_min, r_min = 24.0, 24.0
                for bi in idxs:
                    dx = bldg_pts[bi, 0] - p0.x
                    dy = bldg_pts[bi, 1] - p0.y
                    across = dx * ty - dy * tx
                    along = dx * tx + dy * ty
                    if abs(along) <= 4.0:
                        if across < -2.0:
                            l_min = min(l_min, abs(across))
                        elif across > 2.0:
                            r_min = min(r_min, abs(across))
                left_sb.append(l_min)
                right_sb.append(r_min)
            recess_count = _count_setback_recesses_from_profile(np.asarray(left_sb), step_m=2.0) + _count_setback_recesses_from_profile(
                np.asarray(right_sb), step_m=2.0
            )

        s_mouth = 1.0 if mouth_geometry in ("T_perp", "X_cross") else (0.65 if mouth_geometry == "Y_oblique" else 0.45)
        s_len = math.exp(-((min(w["segment_length_m"], 250.0) - 90.0) ** 2) / (2.0 * 75.0 ** 2))
        s_recess = min(1.0, 0.25 + 0.25 * recess_count)
        s_topo = round(0.45 * s_mouth + 0.30 * s_len + 0.25 * s_recess, 4)

        out_rows.append(
            {
                "feature_id": w["feature_id"],
                "name": w["name"],
                "highway": w["highway"],
                "lat": w["lat"],
                "lon": w["lon"],
                "segment_length_m": w["segment_length_m"],
                "start_node_degree": u_deg,
                "end_node_degree": v_deg,
                "is_dead_end": bool(is_dead_end),
                "turn_angle_deg": round(max(internal_turn, junc_ang), 1),
                "recess_count": int(recess_count),
                "mouth_geometry": mouth_geometry,
                "s_micro_topology": s_topo,
            }
        )

    return pd.DataFrame(out_rows)


def attach_micro_topology_features(
    df: pd.DataFrame,
    roads_gdf: gpd.GeoDataFrame | None,
    buildings_parquet: str | Path | None = None,
) -> pd.DataFrame:
    """Attach micro-topology features to an existing candidate DataFrame."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if roads_gdf is None or roads_gdf.empty:
        out["segment_length_m"] = out.get("length_m", 60.0)
        out["start_node_degree"] = 2
        out["end_node_degree"] = 2
        out["is_dead_end"] = False
        out["turn_angle_deg"] = 0.0
        out["recess_count"] = 0
        out["mouth_geometry"] = out.get("uphill_junc_type", "T_perp")
        out["s_micro_topology"] = 0.5
        return out

    # Spatially clip roads_gdf to candidate bounding box (+ 150 m) so city-wide graphs don't bottleneck
    pad = 0.0025
    min_lon = float(out["lon"].min()) - pad
    max_lon = float(out["lon"].max()) + pad
    min_lat = float(out["lat"].min()) - pad
    max_lat = float(out["lat"].max()) + pad
    r_clip = roads_gdf.cx[min_lon:max_lon, min_lat:max_lat]
    if r_clip.empty:
        r_clip = roads_gdf

    target_fids = set(out["feature_id"].astype(str)) if "feature_id" in out.columns else None
    topo_df = build_micro_topology_graph(
        r_clip,
        buildings_parquet=buildings_parquet,
        min_length_m=5.0,
        recess_feature_ids=target_fids,
    )
    if topo_df.empty:
        return attach_micro_topology_features(df, None, None)

    topo_map = topo_df.drop_duplicates("feature_id").set_index("feature_id").to_dict(orient="index")
    cols = [
        "segment_length_m",
        "start_node_degree",
        "end_node_degree",
        "is_dead_end",
        "turn_angle_deg",
        "recess_count",
        "mouth_geometry",
        "s_micro_topology",
    ]
    for c in cols:
        vals = []
        for _, r in out.iterrows():
            fid = str(r.get("feature_id", ""))
            if fid in topo_map:
                vals.append(topo_map[fid][c])
            else:
                if c == "segment_length_m":
                    vals.append(float(r.get("length_m", 60.0)))
                elif c in ("start_node_degree", "end_node_degree"):
                    vals.append(2)
                elif c == "is_dead_end":
                    vals.append(False)
                elif c in ("turn_angle_deg", "recess_count"):
                    vals.append(0)
                elif c == "mouth_geometry":
                    vals.append(str(r.get("uphill_junc_type", "T_perp")))
                else:
                    vals.append(0.5)
        out[c] = vals
    return out
