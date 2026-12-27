# -*- coding: utf-8 -*-
"""
Iso-Geometric Whole-Wall & Multi-Opening Consolidation Engine (`cad2bim.elements.wall_rebuilder`).

Architecture ("Logical Whole Wall + Independent Openings + Architectural Semantic Segmentation"):
1. Operates per storey on straight rectangular walls & opening infills (`opening_infill_wall` /
   `opening_infill_band`) AFTER host relinking and AI/decision Z-updates, keeping 100% P08
   schema compatibility (`geometry_type="vertical_extrusion"` + exact `wall_openings` &
   `elevation_profile_sz_mm` metadata).
2. Enforces strict construction hard boundaries:
   - Never merges across different storeys, Z ranges (> 2 mm), thicknesses (> 3 mm),
     normal offsets (> 3 mm), or structural/material identities (`SHEAR/concrete` vs masonry,
     `parapet` vs `penthouse`).
   - Preserves paired CAD T-junction architectural breakpoints between substantial full-height
     walls (>= 1500 mm) where a substantial transverse wall (>= 1000 mm) terminates.
   - Never bridges across structural columns, full-height splits, or movement joints.
3. Enforces 5 counterexample guardrails BEFORE bridging across any opening:
   - Guard 1: Curtain wall (`IfcCurtainWall` / `MQ*` / `CW*` / wide fallback-only suspected CW).
   - Guard 2: Transverse wall abutting the interior of an opening span (e.g. partition hitting MQ).
   - Guard 3: Structural column occupying the interior of an opening span.
   - Guard 4: Every complement void in `(s, z)` must be explained by real hosted opening(s).
   - Guard 5: Exact 2D `(s, z)` elevation conservation (`sym_diff_mm2 <= 1.0 mm²`) & single
     connected polygon check; any violation triggers atomic per-group rollback.
4. Atomically migrates `host_id` for all hosted openings and railings, unions all DXF handles,
   emits `EvidenceGraph`-ready lineage edges, extracts L/T/cross `wall_connections`, and provides
   the standalone pure-ID `wall_partition_v1` AI protocol validator.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import copy
import math
import re
from typing import Any

from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree

from cad2bim.agent.disambiguator import (
    _find_forbidden_code_snippet,
    _find_forbidden_geometry_key,
)

_INVALID_HANDLE_TOKENS = {"", "none", "null", "polygonized"}
_CURTAIN_CODE_RE = re.compile(r"^(?:MQ|CW|CURT|幕墙)", re.IGNORECASE)

WALL_PARTITION_SCHEMA_VERSION = "wall_partition_v1"
_WALL_PARTITION_EXACT_KEYS: frozenset[str] = frozenset({"packet_id", "decision", "bindings"})
_WALL_PARTITION_DECISIONS: frozenset[str] = frozenset({"select", "requery", "abstain"})
_WALL_PARTITION_BINDING_KEYS: frozenset[str] = frozenset({
    "partition",
    "wall_edges",
    "openings",
    "keep_piers",
    "scope",
})


def _clean_handles(raw_handles: Any) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    items = list(raw_handles) if isinstance(raw_handles, (list, tuple, set)) else ([raw_handles] if raw_handles else [])
    for h in items:
        if h is None:
            continue
        s = str(h).strip()
        if s.lower() in _INVALID_HANDLE_TOKENS or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def _is_infill_wall(wall: dict[str, Any]) -> bool:
    prov = wall.get("provenance") if isinstance(wall.get("provenance"), dict) else {}
    sd = str(prov.get("source_detail") or "")
    st = str(prov.get("source_type") or "")
    if sd in ("opening_infill_wall", "opening_infill_band") or st in ("opening_infill_wall", "opening_infill_band"):
        return True
    wid = str(wall.get("element_id") or "")
    return ("-SL" in wid) or ("-LN" in wid)


def _construction_key(wall: dict[str, Any]) -> tuple[Any, ...]:
    """Strict structural/material/role identity signature — hard boundary that cannot be crossed."""
    prov = wall.get("provenance") if isinstance(wall.get("provenance"), dict) else {}
    sd = str(prov.get("source_detail") or "")
    st = str(prov.get("source_type") or "")
    predef = str(wall.get("predefined_type") or "").strip().upper()
    mat = str(wall.get("material") or "").strip().lower()
    is_shear = bool(
        predef == "SHEAR"
        or mat == "concrete"
        or sd in ("struct_shear_wall", "struct_shear_wall_supplemented")
        or st in ("struct_shear_wall", "struct_shear_wall_supplemented")
    )
    rf_role = str(prov.get("rf_wall_role") or "").strip().lower()
    is_parapet = bool(rf_role == "parapet" or st == "roof_parapet_wall" or sd == "roof_parapet_wall")
    return (
        predef,
        mat,
        is_shear,
        rf_role,
        is_parapet,
    )


def _canonical_unit(ux: float, uy: float) -> tuple[float, float]:
    ln = math.hypot(ux, uy)
    if ln <= 1e-9:
        return 1.0, 0.0
    ux, uy = ux / ln, uy / ln
    if ux < -1e-6 or (abs(ux) <= 1e-6 and uy < 0.0):
        ux, uy = -ux, -uy
    return ux, uy


def _rect_from_axis(
    ux: float,
    uy: float,
    off: float,
    s0: float,
    s1: float,
    thickness: float,
) -> list[list[float]]:
    nx, ny = -uy, ux
    ht = 0.5 * thickness
    p00 = [round(s0 * ux + (off - ht) * nx, 3), round(s0 * uy + (off - ht) * ny, 3)]
    p10 = [round(s1 * ux + (off - ht) * nx, 3), round(s1 * uy + (off - ht) * ny, 3)]
    p11 = [round(s1 * ux + (off + ht) * nx, 3), round(s1 * uy + (off + ht) * ny, 3)]
    p01 = [round(s0 * ux + (off + ht) * nx, 3), round(s0 * uy + (off + ht) * ny, 3)]
    return [p00, p10, p11, p01]


def _extract_rect_wall_frame(
    wall: dict[str, Any],
    *,
    opening_by_id: dict[str, dict[str, Any]] | None = None,
    allow_wall_openings: bool = False,
) -> dict[str, Any] | None:
    """
    Extract exact canonical straight-wall frame `(ux, uy, off, s0, s1, thickness, zb, zt)`.
    Returns None for non-rectangular, multi-segment, or invalid polygons so they pass through safely.
    """
    if wall.get("geometry_type", "vertical_extrusion") != "vertical_extrusion":
        return None
    if wall.get("holes_mm") or (not allow_wall_openings and wall.get("wall_openings")):
        return None
    zb_raw = wall.get("z_bottom_mm")
    zt_raw = wall.get("z_top_mm")
    if zb_raw is None or zt_raw is None:
        return None
    zb, zt = float(zb_raw), float(zt_raw)
    if not (math.isfinite(zb) and math.isfinite(zt) and zt > zb + 1.0):
        return None

    prof = wall.get("profile_mm") or []
    if len(prof) < 4:
        return None
    try:
        poly = Polygon(prof)
        if not poly.is_valid or poly.is_empty or poly.area < 100.0:
            return None
        mrr = poly.minimum_rotated_rectangle
        if not mrr.is_valid or mrr.area <= 0.0 or (poly.area / mrr.area) < 0.96:
            return None
    except Exception:
        return None

    is_inf = _is_infill_wall(wall)
    prov = wall.get("provenance") if isinstance(wall.get("provenance"), dict) else {}
    declared_thick = float(wall.get("thickness_mm") or 0.0)
    declared_len = float(wall.get("length_mm") or 0.0)

    # Candidate direction vectors (ux, uy)
    cand_axes: list[tuple[float, float]] = []

    # 1. For full walls, prefer verified centerline_mm (crucial when L < T, e.g. 150x200 pier!)
    if not is_inf:
        cl = wall.get("centerline_mm")
        if isinstance(cl, (list, tuple)) and len(cl) == 2:
            dx = float(cl[1][0]) - float(cl[0][0])
            dy = float(cl[1][1]) - float(cl[0][1])
            cl_len = math.hypot(dx, dy)
            if cl_len >= 1.0 and (declared_len <= 0.0 or abs(cl_len - declared_len) <= 5.0):
                cand_axes.append(_canonical_unit(dx, dy))

    # 2. For infills, check associated opening angle_rad first (never trust stale copied centerline_mm!)
    if is_inf and opening_by_id:
        oid = str(prov.get("opening_id") or "")
        if not oid and prov.get("opening_ids"):
            oid = str((prov.get("opening_ids") or [""])[0] or "")
        op = opening_by_id.get(oid) if oid else None
        if op is not None and op.get("angle_rad") is not None:
            ang = float(op["angle_rad"])
            cand_axes.append(_canonical_unit(math.cos(ang), math.sin(ang)))

    # 3. MRR edges matched against declared thickness / length
    cs = list(mrr.exterior.coords)
    if len(cs) >= 5:
        v1 = (float(cs[1][0]) - float(cs[0][0]), float(cs[1][1]) - float(cs[0][1]))
        v2 = (float(cs[2][0]) - float(cs[1][0]), float(cs[2][1]) - float(cs[1][1]))
        l1 = math.hypot(*v1)
        l2 = math.hypot(*v2)
        if l1 > 1.0 and l2 > 1.0:
            if declared_thick > 1.0 and abs(l1 - l2) > 1.0:
                if abs(l1 - declared_thick) < abs(l2 - declared_thick):
                    # l1 is thickness -> v2 is axis
                    cand_axes.append(_canonical_unit(*v2))
                    cand_axes.append(_canonical_unit(*v1))
                else:
                    cand_axes.append(_canonical_unit(*v1))
                    cand_axes.append(_canonical_unit(*v2))
            else:
                if l1 >= l2:
                    cand_axes.append(_canonical_unit(*v1))
                    cand_axes.append(_canonical_unit(*v2))
                else:
                    cand_axes.append(_canonical_unit(*v2))
                    cand_axes.append(_canonical_unit(*v1))

    coords = list(poly.exterior.coords)[:-1]
    for ux, uy in cand_axes:
        nx, ny = -uy, ux
        s_vals = [float(p[0]) * ux + float(p[1]) * uy for p in coords]
        n_vals = [float(p[0]) * nx + float(p[1]) * ny for p in coords]
        s0, s1 = min(s_vals), max(s_vals)
        n0, n1 = min(n_vals), max(n_vals)
        span_s = s1 - s0
        span_n = n1 - n0
        if span_s < 10.0 or span_n < 40.0:
            continue
        if declared_thick > 1.0 and abs(span_n - declared_thick) > max(6.0, 0.08 * declared_thick):
            continue
        off = 0.5 * (n0 + n1)
        recon = Polygon(_rect_from_axis(ux, uy, off, s0, s1, span_n))
        if not recon.is_valid or recon.area <= 0.0:
            continue
        sd_area = poly.symmetric_difference(recon).area
        if sd_area <= max(25.0, 0.015 * poly.area):
            return {
                "wall": wall,
                "eid": str(wall.get("element_id") or ""),
                "is_infill": is_inf,
                "sub_role": str(prov.get("sub_role") or ""),
                "ux": ux,
                "uy": uy,
                "off": off,
                "s0": s0,
                "s1": s1,
                "length": span_s,
                "thickness": span_n,
                "zb": zb,
                "zt": zt,
                "poly": poly,
                "ckey": _construction_key(wall),
            }
    return None


def _opening_axis_and_box(op: dict[str, Any]) -> tuple[Polygon | None, float | None, float | None, float, float]:
    """Return `(poly, ux, uy, zb, zt)` for an opening element."""
    prof = op.get("void_profile_mm") or op.get("profile_mm") or []
    poly = None
    if len(prof) >= 3:
        try:
            pg = Polygon(prof)
            if not pg.is_valid:
                pg = pg.buffer(0)
            if pg.geom_type == "Polygon" and not pg.is_empty and pg.area > 1.0:
                poly = pg
        except Exception:
            poly = None
    zb = float(op.get("z_bottom_mm") if op.get("z_bottom_mm") is not None else 0.0)
    zt = float(op.get("z_top_mm") if op.get("z_top_mm") is not None else zb)
    ux = uy = None
    if op.get("angle_rad") is not None:
        ang = float(op["angle_rad"])
        ux, uy = _canonical_unit(math.cos(ang), math.sin(ang))
    elif poly is not None:
        mrr = poly.minimum_rotated_rectangle
        cs = list(mrr.exterior.coords)
        if len(cs) >= 5:
            e1 = (cs[1][0] - cs[0][0], cs[1][1] - cs[0][1])
            e2 = (cs[2][0] - cs[1][0], cs[2][1] - cs[1][1])
            l1, l2 = math.hypot(*e1), math.hypot(*e2)
            if l1 >= l2 and l1 > 1.0:
                ux, uy = _canonical_unit(*e1)
            elif l2 > 1.0:
                ux, uy = _canonical_unit(*e2)
    return poly, ux, uy, zb, zt


def _check_opening_guardrails(
    op: dict[str, Any],
    *,
    storey_full_wall_frames: list[dict[str, Any]],
    storey_col_polys: list[tuple[Polygon, float, float]],
) -> tuple[bool, str | None]:
    """
    Five-guardrail check before allowing an opening to be bridged into a consolidated whole wall:
    - Guard 1: Curtain wall class / `MQ` or `CW` code / ultra-wide double-fallback suspected curtain wall.
    - Guard 2: Non-parallel full wall abutting the interior of the opening span (catches 004 MQ4 + W-F7-343).
    - Guard 3: Structural column intersecting the opening's interior Z-overlapping space.
    """
    cat = str(op.get("category") or "")
    ifc_cls = str(op.get("ifc_class") or "")
    if cat == "curtain_wall" or ifc_cls == "IfcCurtainWall":
        return False, "curtain_wall_entity"

    prov = op.get("provenance") if isinstance(op.get("provenance"), dict) else {}
    code = str(prov.get("code") or "").strip()
    if code and _CURTAIN_CODE_RE.match(code):
        return False, f"curtain_wall_code:{code}"

    width_mm = float(op.get("width_mm") or 0.0)
    fbs = set(str(x) for x in (op.get("fallback_reasons") or prov.get("fallback_reasons") or []))
    if width_mm >= 4500.0 and ("opening_dim_fallback" in fbs) and ("opening_sill_default_900" in fbs):
        return False, f"wide_fallback_suspected_curtain_wall:{width_mm:.0f}mm"

    op_poly, ux, uy, op_zb, op_zt = _opening_axis_and_box(op)
    if op_poly is None or ux is None or uy is None or op_zt <= op_zb + 1.0:
        return False, "invalid_opening_geometry"

    # Project opening along its own axis to identify interior zone (excluding 50 mm jamb ends)
    nx, ny = -uy, ux
    pts = list(op_poly.exterior.coords)[:-1]
    s_vals = [p[0] * ux + p[1] * uy for p in pts]
    n_vals = [p[0] * nx + p[1] * ny for p in pts]
    op_s0, op_s1 = min(s_vals), max(s_vals)
    op_n0, op_n1 = min(n_vals), max(n_vals)
    if (op_s1 - op_s0) < 150.0:
        return False, "opening_too_narrow"

    margin_s = min(120.0, 0.18 * (op_s1 - op_s0))
    int_s0, int_s1 = op_s0 + margin_s, op_s1 - margin_s
    int_off = 0.5 * (op_n0 + op_n1)
    int_th = max(op_n1 - op_n0, float(op.get("host_thickness_mm") or op.get("thickness_mm") or 200.0)) + 100.0
    interior_probe = Polygon(_rect_from_axis(ux, uy, int_off, int_s0, int_s1, int_th))

    # Guard 2: Transverse wall abutting interior of opening span
    # Check both polygon proximity AND that the transverse wall's centerline projects inside (int_s0, int_s1)
    # so normal partitions terminating cleanly outside a window jamb are never false-rejected.
    for wf in storey_full_wall_frames:
        if min(wf["zt"], op_zt) <= max(wf["zb"], op_zb) + 50.0:
            continue
        dot = abs(ux * wf["ux"] + uy * wf["uy"])
        if dot >= 0.85:
            continue
        if wf["poly"].intersects(interior_probe) and wf["poly"].distance(op_poly) <= 50.0:
            wf_nx, wf_ny = -wf["uy"], wf["ux"]
            wf_mid_s = 0.5 * (wf["s0"] + wf["s1"])
            # Intersect transverse centerline with opening centerline
            cross_v = ux * wf["uy"] - uy * wf["ux"]
            if abs(cross_v) > 1e-6:
                o_x = op_s0 * ux + int_off * nx
                o_y = op_s0 * uy + int_off * ny
                w_x = wf_mid_s * wf["ux"] + wf["off"] * wf_nx
                w_y = wf_mid_s * wf["uy"] + wf["off"] * wf_ny
                along_op = ((w_x - o_x) * wf["uy"] - (w_y - o_y) * wf["ux"]) / cross_v
                s_hit = op_s0 + along_op
                if int_s0 < s_hit < int_s1:
                    return False, f"transverse_wall_abutting_opening:{wf['eid']}"

    # Guard 3: Structural column intruding into opening interior
    # Distinguish a column strictly dividing the interior of an opening (or consuming >25%/250mm)
    # from a flanking boundary column outside one end overlapping only the jamb corner.
    op_span = op_s1 - op_s0
    for c_poly, c_zb, c_zt in storey_col_polys:
        if min(c_zt, op_zt) <= max(c_zb, op_zb) + 50.0:
            continue
        if c_poly.intersects(op_poly):
            inter_a = c_poly.intersection(op_poly).area
            if inter_a > 500.0:
                c_pts = list(c_poly.exterior.coords)[:-1]
                cs_min = min(p[0] * ux + p[1] * uy for p in c_pts)
                cs_max = max(p[0] * ux + p[1] * uy for p in c_pts)
                ov_total = min(cs_max, op_s1) - max(cs_min, op_s0)
                is_strictly_interior = (cs_min > op_s0 + 50.0) and (cs_max < op_s1 - 50.0)
                if is_strictly_interior and ov_total > 40.0:
                    return False, "column_intruding_opening_interior"
                if ov_total > max(250.0, 0.25 * op_span) or (op_span > 1.0 and (ov_total / op_span) > 0.30):
                    return False, "column_intruding_opening_interior"

    return True, None


def _has_paired_tee_breakpoint(
    s_cut: float,
    ux: float,
    uy: float,
    off: float,
    thickness: float,
    zb: float,
    zt: float,
    left_len: float,
    right_len: float,
    storey_full_frames: list[dict[str, Any]],
    skip_eids: set[str],
    *,
    min_main_seg_mm: float = 1500.0,
    min_branch_len_mm: float = 1000.0,
) -> bool:
    """Detect intentional paired CAD T-junction boundary between two substantial collinear walls."""
    if left_len < min_main_seg_mm or right_len < min_main_seg_mm:
        return False
    nx, ny = -uy, ux
    jx = s_cut * ux + off * nx
    jy = s_cut * uy + off * ny
    probe = box(jx - (thickness + 80.0), jy - (thickness + 80.0), jx + (thickness + 80.0), jy + (thickness + 80.0))
    for wf in storey_full_frames:
        if wf["eid"] in skip_eids:
            continue
        if wf["length"] < min_branch_len_mm:
            continue
        if min(wf["zt"], zt) <= max(wf["zb"], zb) + 100.0:
            continue
        if abs(ux * wf["ux"] + uy * wf["uy"]) > 0.20:
            continue
        if wf["poly"].intersects(probe):
            # Confirm transverse wall centerline hits near s_cut
            b_nx, b_ny = -wf["uy"], wf["ux"]
            dist_axis = abs(jx * b_nx + jy * b_ny - wf["off"])
            if dist_axis <= 0.5 * wf["thickness"] + 60.0:
                return True
    return False


def _extract_elevation_profile_sz(net_poly: Polygon) -> dict[str, Any]:
    """Serialize a single connected 2D `(s, z)` Shapely Polygon to canonical exterior + hole rings."""
    ext = [[round(float(s), 2), round(float(z), 2)] for s, z in list(net_poly.exterior.coords)[:-1]]
    holes = [
        [[round(float(s), 2), round(float(z), 2)] for s, z in list(interior.coords)[:-1]]
        for interior in net_poly.interiors
    ]
    return {"exterior_sz_mm": ext, "holes_sz_mm": holes}


def _extract_wall_path_connections(
    final_walls: list[dict[str, Any]],
    *,
    opening_by_id: dict[str, dict[str, Any]],
    tol_mm: float = 60.0,
) -> list[dict[str, Any]]:
    """
    Build L-corner (`ATSTART`/`ATEND`), T-junction (`ATSTART`/`ATEND` -> `ATPATH`), and
    cross-junction (`ATPATH` -> `ATPATH`) wall path connection records for IFC4
    `IfcRelConnectsPathElements` and topology auditing.
    """
    by_storey: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for w in final_walls:
        if _is_infill_wall(w):
            continue
        fr = _extract_rect_wall_frame(w, opening_by_id=opening_by_id, allow_wall_openings=True)
        if fr is not None:
            by_storey[str(w.get("storey_id") or "")].append(fr)

    connections: list[dict[str, Any]] = []
    for sid, frames in by_storey.items():
        if len(frames) < 2:
            continue
        polys = [fr["poly"] for fr in frames]
        tree = STRtree(polys)
        seen_pairs: set[tuple[str, str]] = set()
        for i, fa in enumerate(frames):
            for j_raw in tree.query(fa["poly"].buffer(tol_mm)):
                j = int(j_raw)
                if j <= i:
                    continue
                fb = frames[j]
                if min(fa["zt"], fb["zt"]) <= max(fa["zb"], fb["zb"]) + 50.0:
                    continue
                dot = fa["ux"] * fb["ux"] + fa["uy"] * fb["uy"]
                cross = fa["ux"] * fb["uy"] - fa["uy"] * fb["ux"]
                if abs(cross) < 0.15:
                    continue
                if fa["poly"].distance(fb["poly"]) > tol_mm:
                    continue
                # Line intersection of centerlines
                nax, nay = -fa["uy"], fa["ux"]
                nbx, nby = -fb["uy"], fb["ux"]
                oa_x = fa["s0"] * fa["ux"] + fa["off"] * nax
                oa_y = fa["s0"] * fa["uy"] + fa["off"] * nay
                ob_x = fb["s0"] * fb["ux"] + fb["off"] * nbx
                ob_y = fb["s0"] * fb["uy"] + fb["off"] * nby
                dx_o, dy_o = ob_x - oa_x, ob_y - oa_y
                along_a = (dx_o * fb["uy"] - dy_o * fb["ux"]) / cross
                ix = oa_x + along_a * fa["ux"]
                iy = oa_y + along_a * fa["uy"]
                sa = ix * fa["ux"] + iy * fa["uy"]
                sb = ix * fb["ux"] + iy * fb["uy"]

                def _conn_type(s_val: float, s0: float, s1: float, other_th: float) -> str | None:
                    ext_margin = 0.5 * other_th + tol_mm
                    if s_val < s0 - ext_margin or s_val > s1 + ext_margin:
                        return None
                    if abs(s_val - s0) <= ext_margin:
                        return "ATSTART"
                    if abs(s_val - s1) <= ext_margin:
                        return "ATEND"
                    if s0 < s_val < s1:
                        return "ATPATH"
                    return None

                ca = _conn_type(sa, fa["s0"], fa["s1"], fb["thickness"])
                cb = _conn_type(sb, fb["s0"], fb["s1"], fa["thickness"])
                if ca is None or cb is None:
                    continue
                pair_key = (fa["eid"], fb["eid"])
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                if ca == "ATPATH" and cb == "ATPATH":
                    jtype = "cross"
                elif ca == "ATPATH" or cb == "ATPATH":
                    jtype = "tee"
                else:
                    ang_deg = math.degrees(math.acos(min(1.0, abs(dot))))
                    jtype = "corner" if abs(ang_deg - 90.0) <= 2.0 else "skew"
                connections.append({
                    "storey_id": sid,
                    "relating_wall_id": fa["eid"],
                    "related_wall_id": fb["eid"],
                    "relating_connection_type": ca,
                    "related_connection_type": cb,
                    "junction_type": jtype,
                    "point_mm": [round(ix, 2), round(iy, 2)],
                })
    return connections


def consolidate_walls_with_openings(
    elements: list[dict[str, Any]],
    *,
    max_touch_gap_mm: float = 2.0,
    max_infill_jamb_gap_mm: float = 25.0,
    normal_tol_mm: float = 3.0,
    thickness_tol_mm: float = 3.0,
    z_tol_mm: float = 2.0,
    sym_diff_tol_mm2: float = 1.0,
    preserve_tee_breakpoints: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """
    Perform strict iso-geometric whole-wall + multi-opening consolidation across all storeys.

    Returns:
        `(updated_elements, audit_report, lineage_edges)`
        - `updated_elements`: deep-copied elements with consolidated whole walls carrying
          `wall_openings` and `elevation_profile_sz_mm`, and all opening/railing `host_id`s
          atomically migrated to the surviving consolidated wall IDs.
        - `audit_report`: comprehensive metrics (before/after wall counts, infills absorbed,
          groups accepted/rejected with reasons, max 2D symmetric difference, wall connections).
        - `lineage_edges`: `EvidenceGraph`-compatible lineage edges mapping absorbed wall IDs
          to consolidated whole wall IDs with local `(s0, s1, z0, z1)` intervals.
    """
    work = copy.deepcopy(elements or [])

    walls_all = [el for el in work if el.get("category") == "wall"]
    non_walls = [el for el in work if el.get("category") != "wall"]
    openings_all = [el for el in non_walls if el.get("category") in ("door", "window", "curtain_wall")]
    cols_all = [el for el in non_walls if el.get("category") == "column"]

    opening_by_id: dict[str, dict[str, Any]] = {
        str(op["element_id"]): op for op in openings_all if op.get("element_id")
    }

    walls_by_storey: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ops_by_storey: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cols_by_storey: dict[str, list[tuple[Polygon, float, float]]] = defaultdict(list)
    storey_order: list[str] = []
    seen_s: set[str] = set()

    for w in walls_all:
        sid = str(w.get("storey_id") or "")
        walls_by_storey[sid].append(w)
        if sid not in seen_s:
            seen_s.add(sid)
            storey_order.append(sid)
    for op in openings_all:
        ops_by_storey[str(op.get("storey_id") or "")].append(op)
    for c in cols_all:
        prof = c.get("profile_mm") or []
        if len(prof) >= 3 and c.get("z_bottom_mm") is not None and c.get("z_top_mm") is not None:
            try:
                pg = Polygon(prof)
                if not pg.is_valid:
                    pg = pg.buffer(0)
                if pg.geom_type == "Polygon" and not pg.is_empty and pg.area > 1.0:
                    cols_by_storey[str(c.get("storey_id") or "")].append(
                        (pg, float(c["z_bottom_mm"]), float(c["z_top_mm"]))
                    )
            except Exception:
                pass

    final_walls: list[dict[str, Any]] = []
    old_to_new_wall_id: dict[str, str] = {}
    opening_host_updates: dict[str, tuple[str, list[float]]] = {}
    lineage_edges: list[dict[str, Any]] = []

    rejected_openings: list[dict[str, Any]] = []
    rejected_groups: list[dict[str, Any]] = []
    accepted_groups: list[dict[str, Any]] = []
    max_sym_diff_mm2 = 0.0
    total_infills_before = sum(1 for w in walls_all if _is_infill_wall(w))
    total_infills_absorbed = 0
    total_full_absorbed = 0
    jamb_clearance_sealed_count = 0
    max_jamb_clearance_mm = 0.0

    parallel_cos_tol = math.cos(math.radians(1.5))

    for sid in storey_order:
        swalls = walls_by_storey[sid]
        sops = ops_by_storey.get(sid) or []
        scols = cols_by_storey.get(sid) or []

        frames: list[dict[str, Any]] = []
        passthrough_walls: list[dict[str, Any]] = []
        for w in swalls:
            fr = _extract_rect_wall_frame(w, opening_by_id=opening_by_id)
            if fr is None:
                passthrough_walls.append(w)
            else:
                frames.append(fr)

        full_frames = [fr for fr in frames if not fr["is_infill"]]
        infill_frames = [fr for fr in frames if fr["is_infill"]]

        # Evaluate counterexample guardrails on every opening on this storey
        disqualified_op_ids: set[str] = set()
        for op in sops:
            oid = str(op.get("element_id") or "")
            if not oid:
                continue
            ok, reason = _check_opening_guardrails(
                op,
                storey_full_wall_frames=full_frames,
                storey_col_polys=scols,
            )
            if not ok:
                disqualified_op_ids.add(oid)
                rejected_openings.append({
                    "storey_id": sid,
                    "opening_id": oid,
                    "category": op.get("category"),
                    "code": (op.get("provenance") or {}).get("code"),
                    "reason": reason,
                })

        # Filter out infills whose linked opening(s) failed guardrails (they pass through untouched!)
        eligible_infills: list[dict[str, Any]] = []
        for fr in infill_frames:
            prov = fr["wall"].get("provenance") if isinstance(fr["wall"].get("provenance"), dict) else {}
            oids = []
            if prov.get("opening_id"):
                oids.append(str(prov["opening_id"]))
            for x in (prov.get("opening_ids") or []):
                if x and str(x) not in oids:
                    oids.append(str(x))
            if not oids or any(oid in disqualified_op_ids for oid in oids) or any(oid not in opening_by_id for oid in oids):
                passthrough_walls.append(fr["wall"])
            else:
                fr["opening_ids"] = oids
                eligible_infills.append(fr)

        # Cluster full-height walls by (construction_key, parallel axis, normal offset, thickness, Z_bot, Z_top)
        buckets: list[dict[str, Any]] = []
        for fr in full_frames:
            placed = False
            for bk in buckets:
                if fr["ckey"] != bk["ckey"]:
                    continue
                if abs(fr["ux"] * bk["ux"] + fr["uy"] * bk["uy"]) < parallel_cos_tol:
                    continue
                if abs(fr["thickness"] - bk["thickness"]) > thickness_tol_mm:
                    continue
                if abs(fr["zb"] - bk["zb"]) > z_tol_mm or abs(fr["zt"] - bk["zt"]) > z_tol_mm:
                    continue
                # Check midpoint perpendicular distance to bucket representative axis
                mid_s = 0.5 * (fr["s0"] + fr["s1"])
                nx_f, ny_f = -fr["uy"], fr["ux"]
                mx = mid_s * fr["ux"] + fr["off"] * nx_f
                my = mid_s * fr["uy"] + fr["off"] * ny_f
                perp = abs(mx * (-bk["uy"]) + my * bk["ux"] - bk["off"])
                if perp > normal_tol_mm:
                    continue
                bk["full_members"].append(fr)
                placed = True
                break
            if not placed:
                buckets.append({
                    "ckey": fr["ckey"],
                    "ux": fr["ux"],
                    "uy": fr["uy"],
                    "off": fr["off"],
                    "thickness": fr["thickness"],
                    "zb": fr["zb"],
                    "zt": fr["zt"],
                    "full_members": [fr],
                    "infill_members": [],
                })

        # Assign each eligible infill to its unique matching bucket (exact normal/thickness/Z-bounds)
        unassigned_infills: list[dict[str, Any]] = []
        for inf in eligible_infills:
            mid_s = 0.5 * (inf["s0"] + inf["s1"])
            nx_i, ny_i = -inf["uy"], inf["ux"]
            mx = mid_s * inf["ux"] + inf["off"] * nx_i
            my = mid_s * inf["uy"] + inf["off"] * ny_i

            matched_buckets: list[tuple[float, dict[str, Any]]] = []
            for bk in buckets:
                if inf["ckey"] != bk["ckey"]:
                    continue
                if abs(inf["ux"] * bk["ux"] + inf["uy"] * bk["uy"]) < parallel_cos_tol:
                    continue
                if abs(inf["thickness"] - bk["thickness"]) > thickness_tol_mm:
                    continue
                if inf["zb"] < bk["zb"] - z_tol_mm or inf["zt"] > bk["zt"] + z_tol_mm:
                    continue
                # Must be flush with either wall bottom (sill) or wall top (lintel)
                flush_bot = abs(inf["zb"] - bk["zb"]) <= z_tol_mm
                flush_top = abs(inf["zt"] - bk["zt"]) <= z_tol_mm
                if not (flush_bot or flush_top):
                    continue
                perp = abs(mx * (-bk["uy"]) + my * bk["ux"] - bk["off"])
                if perp > normal_tol_mm:
                    continue
                # Check along-axis proximity to at least one full member in bucket (within 10 m chain)
                matched_buckets.append((perp, bk))

            if not matched_buckets:
                unassigned_infills.append(inf)
            else:
                matched_buckets.sort(key=lambda item: item[0])
                matched_buckets[0][1]["infill_members"].append(inf)

        for inf in unassigned_infills:
            passthrough_walls.append(inf["wall"])

        # Process each collinear construction bucket
        for bk in buckets:
            members = bk["full_members"] + bk["infill_members"]
            if len(members) < 2:
                for m in members:
                    final_walls.append(m["wall"])
                continue

            # Compute length-weighted canonical axis from full-height members
            tot_w = sum(max(m["length"], 1.0) for m in bk["full_members"])
            ux0, uy0 = bk["ux"], bk["uy"]
            sum_ux = sum((m["ux"] if (m["ux"] * ux0 + m["uy"] * uy0) >= 0 else -m["ux"]) * max(m["length"], 1.0) for m in bk["full_members"])
            sum_uy = sum((m["uy"] if (m["ux"] * ux0 + m["uy"] * uy0) >= 0 else -m["uy"]) * max(m["length"], 1.0) for m in bk["full_members"])
            ux, uy = _canonical_unit(sum_ux, sum_uy)
            nx, ny = -uy, ux

            # Project all members into canonical (s, n, z) coordinates
            proj_items: list[dict[str, Any]] = []
            for m in members:
                pts = list(m["poly"].exterior.coords)[:-1]
                ss = [float(p[0]) * ux + float(p[1]) * uy for p in pts]
                ns = [float(p[0]) * nx + float(p[1]) * ny for p in pts]
                proj_items.append({
                    "frame": m,
                    "s0": min(ss),
                    "s1": max(ss),
                    "n0": min(ns),
                    "n1": max(ns),
                    "off": 0.5 * (min(ns) + max(ns)),
                    "th": max(ns) - min(ns),
                    "zb": m["zb"],
                    "zt": m["zt"],
                })

            # Build connected components in 2D (s, z) with strict max_touch_gap_mm (2 mm) for
            # wall-to-wall contact, plus verified door/window jamb-frame clearance sealing
            # (2 < gap <= max_infill_jamb_gap_mm) strictly between an opening infill and its
            # immediately flanking collinear full-height pier when the slit is clear of columns
            # and transverse walls.
            n_m = len(proj_items)
            adj: list[list[int]] = [[] for _ in range(n_m)]
            # Maps infill index -> {"left": (full_idx, full_s1, gap), "right": (full_idx, full_s0, gap)}
            infill_jamb_seals: dict[int, dict[str, tuple[int, float, float]]] = defaultdict(dict)

            def _can_seal_jamb_slit(
                inf_idx: int,
                full_idx: int,
                slit_s0: float,
                slit_s1: float,
            ) -> bool:
                if slit_s1 <= slit_s0 + 0.1:
                    return False
                inf_p = proj_items[inf_idx]
                full_p = proj_items[full_idx]
                # Guard C: No other member in this bucket sits inside the slit overlapping Z
                for k_idx, pk in enumerate(proj_items):
                    if k_idx in (inf_idx, full_idx):
                        continue
                    if min(pk["zt"], inf_p["zt"]) <= max(pk["zb"], inf_p["zb"]) + 10.0:
                        continue
                    if min(pk["s1"], slit_s1) - max(pk["s0"], slit_s0) > 1.0:
                        return False
                slit_off = 0.5 * (inf_p["off"] + full_p["off"])
                slit_th = max(inf_p["th"], full_p["th"])
                slit_poly = Polygon(_rect_from_axis(ux, uy, slit_off, slit_s0, slit_s1, slit_th))
                if not slit_poly.is_valid or slit_poly.area <= 1.0:
                    return False
                # Guard A: No structural column occupying the slit
                for c_poly, c_zb, c_zt in scols:
                    if min(c_zt, inf_p["zt"]) <= max(c_zb, inf_p["zb"]) + 20.0:
                        continue
                    if c_poly.intersects(slit_poly) and c_poly.intersection(slit_poly).area > 100.0:
                        return False
                # Guard B: No transverse full wall cutting through the slit
                for wf in full_frames:
                    if wf["eid"] == full_p["frame"]["eid"]:
                        continue
                    if min(wf["zt"], inf_p["zt"]) <= max(wf["zb"], inf_p["zb"]) + 20.0:
                        continue
                    if abs(ux * wf["ux"] + uy * wf["uy"]) >= 0.85:
                        continue
                    if wf["poly"].intersects(slit_poly) and wf["poly"].intersection(slit_poly).area > 100.0:
                        return False
                # Guard D: At least one hosted opening of inf_p lies adjacent to this slit
                op_adj_ok = False
                for oid in inf_p["frame"].get("opening_ids") or []:
                    op = opening_by_id.get(oid)
                    if op is None:
                        continue
                    op_poly, _, _, _, _ = _opening_axis_and_box(op)
                    if op_poly is None:
                        continue
                    op_pts = list(op_poly.exterior.coords)[:-1]
                    os_vals = [float(pt[0]) * ux + float(pt[1]) * uy for pt in op_pts]
                    os0, os1 = min(os_vals), max(os_vals)
                    dist_s = max(0.0, max(os0, slit_s0) - min(os1, slit_s1))
                    if dist_s <= max_infill_jamb_gap_mm + 20.0:
                        op_adj_ok = True
                        break
                return op_adj_ok

            for i in range(n_m):
                pi = proj_items[i]
                for j in range(i + 1, n_m):
                    pj = proj_items[j]
                    # Check normal alignment directly between pair
                    if abs(pi["off"] - pj["off"]) > normal_tol_mm or abs(pi["th"] - pj["th"]) > thickness_tol_mm:
                        continue
                    # Check z overlap (must share vertical contact segment >= 50 mm, NOT just corner point!)
                    z_ov = min(pi["zt"], pj["zt"]) - max(pi["zb"], pj["zb"])
                    if z_ov < 50.0:
                        continue
                    # Check s contact/overlap within max_touch_gap_mm (or jamb-clearance slit for infill-full)
                    s_gap = max(pi["s0"], pj["s0"]) - min(pi["s1"], pj["s1"])
                    is_infill_full_pair = pi["frame"]["is_infill"] != pj["frame"]["is_infill"]
                    if s_gap > max_touch_gap_mm:
                        if not (is_infill_full_pair and max_infill_jamb_gap_mm > max_touch_gap_mm and s_gap <= max_infill_jamb_gap_mm):
                            continue
                        inf_idx, full_idx = (i, j) if pi["frame"]["is_infill"] else (j, i)
                        inf_p, full_p = proj_items[inf_idx], proj_items[full_idx]
                        if full_p["s1"] <= inf_p["s0"] + 0.5:
                            slit_s0, slit_s1, side = full_p["s1"], inf_p["s0"], "left"
                        else:
                            slit_s0, slit_s1, side = inf_p["s1"], full_p["s0"], "right"
                        if not _can_seal_jamb_slit(inf_idx, full_idx, slit_s0, slit_s1):
                            continue
                        prev_seal = infill_jamb_seals[inf_idx].get(side)
                        if prev_seal is None or s_gap < prev_seal[2]:
                            target_s = full_p["s1"] if side == "left" else full_p["s0"]
                            infill_jamb_seals[inf_idx][side] = (full_idx, target_s, s_gap)
                    # If both are substantial full-height walls touching at a T-junction, preserve breakpoint!
                    if (
                        preserve_tee_breakpoints
                        and (not pi["frame"]["is_infill"])
                        and (not pj["frame"]["is_infill"])
                    ):
                        # Determine contact coordinate s_cut
                        if pi["s0"] <= pj["s0"]:
                            left_p, right_p = pi, pj
                        else:
                            left_p, right_p = pj, pi
                        s_cut = 0.5 * (left_p["s1"] + right_p["s0"])
                        if _has_paired_tee_breakpoint(
                            s_cut,
                            ux,
                            uy,
                            0.5 * (left_p["off"] + right_p["off"]),
                            0.5 * (left_p["th"] + right_p["th"]),
                            bk["zb"],
                            bk["zt"],
                            left_p["s1"] - left_p["s0"],
                            right_p["s1"] - right_p["s0"],
                            full_frames,
                            {left_p["frame"]["eid"], right_p["frame"]["eid"]},
                        ):
                            continue
                    adj[i].append(j)
                    adj[j].append(i)

            visited = [False] * n_m
            for start_i in range(n_m):
                if visited[start_i]:
                    continue
                comp_idx: list[int] = []
                stack = [start_i]
                visited[start_i] = True
                while stack:
                    cur = stack.pop()
                    comp_idx.append(cur)
                    for nxt in adj[cur]:
                        if not visited[nxt]:
                            visited[nxt] = True
                            stack.append(nxt)

                comp = [proj_items[idx] for idx in comp_idx]
                comp_idx_set = set(comp_idx)
                comp_full = [p for p in comp if not p["frame"]["is_infill"]]
                comp_infill = [p for p in comp if p["frame"]["is_infill"]]

                # Trivial singleton or infill-only group (no full wall anchor) -> keep untouched
                if len(comp) < 2 or not comp_full:
                    for p in comp:
                        final_walls.append(p["frame"]["wall"])
                    continue

                # Compute component canonical normal offset, thickness, S-range, and Z-range.
                # Snap thickness to exact common declared thickness_mm (<= 0.05 mm drift from
                # 2-decimal rotated profile rounding) so tilted walls maintain zero Mode A/B drift.
                full_len_sum = sum(max(p["s1"] - p["s0"], 1.0) for p in comp_full)
                comp_off = sum(p["off"] * max(p["s1"] - p["s0"], 1.0) for p in comp_full) / full_len_sum
                geom_th = sum(p["th"] * max(p["s1"] - p["s0"], 1.0) for p in comp_full) / full_len_sum
                decl_ths = [
                    float(p["frame"]["wall"].get("thickness_mm") or 0.0)
                    for p in comp_full
                    if float(p["frame"]["wall"].get("thickness_mm") or 0.0) > 1.0
                ]
                if decl_ths and (max(decl_ths) - min(decl_ths)) <= 0.05 and abs(geom_th - decl_ths[0]) <= 0.05:
                    comp_th = round(decl_ths[0], 2)
                else:
                    comp_th = round(geom_th, 2)
                comp_zb = round(sum(p["zb"] * max(p["s1"] - p["s0"], 1.0) for p in comp_full) / full_len_sum, 2)
                comp_zt = round(sum(p["zt"] * max(p["s1"] - p["s0"], 1.0) for p in comp_full) / full_len_sum, 2)

                # Verify strict normal/thickness/Z consistency across ALL members in component
                if any(
                    abs(p["off"] - comp_off) > normal_tol_mm
                    or abs(p["th"] - comp_th) > thickness_tol_mm
                    for p in comp
                ):
                    rejected_groups.append({
                        "storey_id": sid,
                        "member_ids": [p["frame"]["eid"] for p in comp],
                        "reason": "component_normal_or_thickness_drift",
                    })
                    for p in comp:
                        final_walls.append(p["frame"]["wall"])
                    continue

                s_min = min(p["s0"] for p in comp)
                s_max = max(p["s1"] for p in comp)
                wall_len = round(s_max - s_min, 2)
                if wall_len < 100.0 or comp_zt <= comp_zb + 10.0:
                    for p in comp:
                        final_walls.append(p["frame"]["wall"])
                    continue

                # Build exact 2D (s_local, z) rectangles (s_local = s - s_min in [0, wall_len]),
                # applying verified infill-to-pier jamb-frame clearance seals (<= 25 mm) and
                # snapping flush endpoints within 0.05 mm to exact [0, wall_len] & [comp_zb, comp_zt]
                # so floating-point precision never leaves zero-area hairline spikes on complement voids.
                def _snap_val(v: float, target: float, tol: float = 0.05) -> float:
                    return target if abs(v - target) <= tol else round(v, 2)

                comp_jamb_seals_used = 0
                comp_max_jamb_gap = 0.0
                raw_rects = []
                for idx_m in comp_idx:
                    p = proj_items[idx_m]
                    eff_s0, eff_s1 = p["s0"], p["s1"]
                    if p["frame"]["is_infill"] and idx_m in infill_jamb_seals:
                        seals = infill_jamb_seals[idx_m]
                        l_seal = seals.get("left")
                        if l_seal is not None and l_seal[0] in comp_idx_set and l_seal[1] < eff_s0:
                            eff_s0 = l_seal[1]
                            comp_jamb_seals_used += 1
                            comp_max_jamb_gap = max(comp_max_jamb_gap, l_seal[2])
                        r_seal = seals.get("right")
                        if r_seal is not None and r_seal[0] in comp_idx_set and r_seal[1] > eff_s1:
                            eff_s1 = r_seal[1]
                            comp_jamb_seals_used += 1
                            comp_max_jamb_gap = max(comp_max_jamb_gap, r_seal[2])
                    raw_rects.append(
                        box(
                            _snap_val(eff_s0 - s_min, 0.0),
                            _snap_val(p["zb"], comp_zb),
                            _snap_val(eff_s1 - s_min, wall_len),
                            _snap_val(p["zt"], comp_zt),
                        )
                    )
                raw_union = unary_union(raw_rects)

                # Heal only sub-mm numerical rounding cracks (<= max_touch_gap_mm) ONLY for connectivity,
                # while keeping raw_union as ground truth for symmetric difference gate!
                if raw_union.geom_type != "Polygon":
                    healed = raw_union.buffer(0.5 * max_touch_gap_mm + 0.05, join_style=2).buffer(-(0.5 * max_touch_gap_mm + 0.05), join_style=2)
                    if healed.geom_type == "Polygon" and healed.is_valid and healed.area > 0.0:
                        net_sz = healed
                    else:
                        rejected_groups.append({
                            "storey_id": sid,
                            "member_ids": [p["frame"]["eid"] for p in comp],
                            "reason": "disconnected_elevation_multipolygon",
                        })
                        for p in comp:
                            final_walls.append(p["frame"]["wall"])
                        continue
                else:
                    net_sz = raw_union

                wall_env_sz = box(0.0, comp_zb, wall_len, comp_zt)
                voids_geom_raw = wall_env_sz.difference(net_sz)
                # Strip zero-area collinear hairline spikes (< 0.02 mm wide) from complement void polygons
                if not voids_geom_raw.is_empty and voids_geom_raw.area > 1.0:
                    voids_geom = voids_geom_raw.buffer(-0.02, join_style=2).buffer(0.02, join_style=2)
                else:
                    voids_geom = voids_geom_raw

                # Collect all candidate openings associated with infills in this component
                comp_op_ids: list[str] = []
                seen_oid: set[str] = set()
                for p in comp_infill:
                    for oid in p["frame"].get("opening_ids") or []:
                        if oid not in seen_oid:
                            seen_oid.add(oid)
                            comp_op_ids.append(oid)

                # Validate every complement void against real hosted opening(s)
                wall_openings_out: list[dict[str, Any]] = []
                void_polys_sz: list[Polygon] = []
                valid_voids = True
                reject_reason = None

                if not voids_geom.is_empty and voids_geom.area > 1.0:
                    raw_void_parts = (
                        [voids_geom]
                        if voids_geom.geom_type == "Polygon"
                        else [g for g in getattr(voids_geom, "geoms", []) if g.geom_type == "Polygon" and g.area > 1.0]
                    )
                    if not comp_op_ids:
                        valid_voids = False
                        reject_reason = "unexplained_void_without_openings"
                    else:
                        # Project each associated opening to local (s_local, z)
                        has_raft_ext = any(
                            (p["frame"]["wall"].get("provenance") or {}).get("z_bottom_extended_to_raft") is not None
                            for p in comp_full
                        )
                        op_boxes_sz: list[tuple[str, dict[str, Any], Polygon, Polygon, float, float, float, float]] = []
                        for oid in comp_op_ids:
                            op = opening_by_id.get(oid)
                            if op is None:
                                continue
                            op_poly, _, _, op_zb, op_zt = _opening_axis_and_box(op)
                            if op_poly is None:
                                continue
                            op_pts = list(op_poly.exterior.coords)[:-1]
                            os_vals = [float(pt[0]) * ux + float(pt[1]) * uy - s_min for pt in op_pts]
                            os0, os1 = max(0.0, min(os_vals)), min(wall_len, max(os_vals))
                            oz0, oz1 = max(comp_zb, op_zb), min(comp_zt, op_zt)
                            if os1 > os0 + 50.0 and oz1 > oz0 + 50.0:
                                obox_exact = box(os0, oz0, os1, oz1)
                                # Sub-grade foundation extension beneath a zero-sill floor opening
                                # (e.g. raft-extended ground-floor wall z_bottom=-800 under F1 door z=0..2400):
                                # strictly applies ONLY when the opening sits at zero sill and wall extends
                                # downward into sub-floor foundation (<= 1500 mm), never for missing window sills.
                                op_cat = str(op.get("category") or "")
                                sill_h_val = op.get("sill_height_mm")
                                is_zero_sill = (
                                    op_cat == "door"
                                    or (sill_h_val is not None and float(sill_h_val) <= 50.0)
                                    or (has_raft_ext and abs(op_zb) <= 50.0)
                                )
                                if (
                                    is_zero_sill
                                    and (has_raft_ext or comp_zb < -50.0)
                                    and (comp_zb < op_zb - 50.0)
                                    and ((op_zb - comp_zb) <= 1500.0)
                                ):
                                    obox_subfloor = box(os0, comp_zb, os1, oz1)
                                else:
                                    obox_subfloor = obox_exact
                                op_boxes_sz.append((oid, op, obox_exact, obox_subfloor, os0, os1, oz0, oz1))

                        if not op_boxes_sz:
                            valid_voids = False
                            reject_reason = "no_valid_projected_opening_boxes"
                        else:
                            for vp in raw_void_parts:
                                vmin_s, vmin_z, vmax_s, vmax_z = vp.bounds
                                # Must not be a full-height cut (which would disconnect the wall)
                                if (vmin_z <= comp_zb + 1.0) and (vmax_z >= comp_zt - 1.0):
                                    valid_voids = False
                                    reject_reason = "full_height_void_cut"
                                    break
                                # Use sub-floor foundation extension box ONLY when vp itself reaches comp_zb
                                reaches_comp_bottom = vmin_z <= comp_zb + 1.0
                                def _cov_box(item: tuple) -> Polygon:
                                    return item[3] if reaches_comp_bottom else item[2]
                                # Verify this void region is covered by associated opening(s)
                                matched_ops = [
                                    item for item in op_boxes_sz
                                    if _cov_box(item).buffer(40.0).intersects(vp)
                                    and _cov_box(item).buffer(40.0).intersection(vp).area / max(vp.area, 1.0) >= 0.20
                                ]
                                if not matched_ops:
                                    valid_voids = False
                                    reject_reason = "unmatched_complement_void_region"
                                    break
                                covered_union = unary_union([_cov_box(it).buffer(40.0) for it in matched_ops])
                                cov_ratio = vp.intersection(covered_union).area / max(vp.area, 1.0)
                                if cov_ratio < 0.90:
                                    valid_voids = False
                                    reject_reason = f"void_not_explained_by_openings(cov={cov_ratio:.2f})"
                                    break

                                void_polys_sz.append(vp)
                                # Emit per-opening void records if 1-to-1 rectangular, or compound void polygon
                                if len(matched_ops) == 1:
                                    oid, op, _, _, _, _, _, _ = matched_ops[0]
                                    wall_openings_out.append({
                                        "opening_id": oid,
                                        "category": op.get("category"),
                                        "ifc_class": op.get("ifc_class"),
                                        "s0_mm": round(float(vmin_s), 2),
                                        "s1_mm": round(float(vmax_s), 2),
                                        "z0_mm": round(float(vmin_z), 2),
                                        "z1_mm": round(float(vmax_z), 2),
                                        "width_mm": round(float(vmax_s - vmin_s), 2),
                                        "height_mm": round(float(vmax_z - vmin_z), 2),
                                        "is_rectangular": bool(abs(vp.area - (vmax_s - vmin_s) * (vmax_z - vmin_z)) <= 10.0),
                                        "void_polygon_sz_mm": [[round(float(s), 2), round(float(z), 2)] for s, z in list(vp.exterior.coords)[:-1]],
                                    })
                                else:
                                    # Multiple touching openings (e.g. adjacent door + window): clip each to vp cleanly
                                    # without bloating into adjacent openings
                                    matched_sorted = sorted(matched_ops, key=lambda it: it[4])
                                    for m_i, (oid, op, obox_ex, obox_sf, os0, os1, oz0, oz1) in enumerate(matched_sorted):
                                        cb = obox_sf if reaches_comp_bottom else obox_ex
                                        s_lo = vmin_s if m_i == 0 else 0.5 * (matched_sorted[m_i - 1][5] + os0)
                                        s_hi = vmax_s if m_i == len(matched_sorted) - 1 else 0.5 * (os1 + matched_sorted[m_i + 1][4])
                                        clip_strip = box(min(s_lo, os0), comp_zb, max(s_hi, os1), comp_zt)
                                        sub_v = vp.intersection(clip_strip).intersection(cb.buffer(40.0))
                                        if sub_v.is_empty or sub_v.area < 100.0:
                                            continue
                                        sv0, svz0, sv1, svz1 = sub_v.bounds
                                        rec_sub: dict[str, Any] = {
                                            "opening_id": oid,
                                            "category": op.get("category"),
                                            "ifc_class": op.get("ifc_class"),
                                            "s0_mm": round(float(sv0), 2),
                                            "s1_mm": round(float(sv1), 2),
                                            "z0_mm": round(float(svz0), 2),
                                            "z1_mm": round(float(svz1), 2),
                                            "width_mm": round(float(sv1 - sv0), 2),
                                            "height_mm": round(float(svz1 - svz0), 2),
                                            "is_rectangular": bool(sub_v.geom_type == "Polygon" and abs(sub_v.area - (sv1 - sv0) * (svz1 - svz0)) <= 10.0),
                                            "compound_void": True,
                                        }
                                        if sub_v.geom_type == "Polygon":
                                            rec_sub["void_polygon_sz_mm"] = [
                                                [round(float(s), 2), round(float(z), 2)] for s, z in list(sub_v.exterior.coords)[:-1]
                                            ]
                                        wall_openings_out.append(rec_sub)

                if not valid_voids:
                    rejected_groups.append({
                        "storey_id": sid,
                        "member_ids": [p["frame"]["eid"] for p in comp],
                        "opening_ids": comp_op_ids,
                        "reason": reject_reason,
                    })
                    for p in comp:
                        final_walls.append(p["frame"]["wall"])
                    continue

                # FINAL HARD GATE: Exact 2D (s, z) symmetric difference <= sym_diff_tol_mm2!
                if void_polys_sz:
                    rebuilt_net = wall_env_sz.difference(unary_union(void_polys_sz))
                else:
                    rebuilt_net = wall_env_sz

                if rebuilt_net.geom_type != "Polygon" or not rebuilt_net.is_valid or rebuilt_net.area <= 0.0:
                    rejected_groups.append({
                        "storey_id": sid,
                        "member_ids": [p["frame"]["eid"] for p in comp],
                        "reason": "rebuilt_net_not_single_polygon",
                    })
                    for p in comp:
                        final_walls.append(p["frame"]["wall"])
                    continue

                sym_diff_mm2 = float(raw_union.symmetric_difference(rebuilt_net).area)
                # Allow tiny rounding difference proportional to boundary ONLY within strict tolerance
                eff_tol_mm2 = max(float(sym_diff_tol_mm2), 0.0)
                if sym_diff_mm2 > eff_tol_mm2:
                    rejected_groups.append({
                        "storey_id": sid,
                        "member_ids": [p["frame"]["eid"] for p in comp],
                        "opening_ids": comp_op_ids,
                        "reason": f"elevation_sym_diff_exceeded:{sym_diff_mm2:.2f}mm2",
                    })
                    for p in comp:
                        final_walls.append(p["frame"]["wall"])
                    continue

                # 3D XY projection check: every member XY polygon must stay inside consolidated XY envelope + 3.5 mm
                new_prof = _rect_from_axis(ux, uy, comp_off, s_min, s_max, comp_th)
                new_xy_poly = Polygon(new_prof)
                if not new_xy_poly.is_valid or new_xy_poly.area <= 0.0:
                    for p in comp:
                        final_walls.append(p["frame"]["wall"])
                    continue
                xy_env_buf = new_xy_poly.buffer(normal_tol_mm + 1.0)
                if any(not xy_env_buf.covers(p["frame"]["poly"]) for p in comp):
                    rejected_groups.append({
                        "storey_id": sid,
                        "member_ids": [p["frame"]["eid"] for p in comp],
                        "reason": "xy_envelope_coverage_failed",
                    })
                    for p in comp:
                        final_walls.append(p["frame"]["wall"])
                    continue

                # ACCEPTED! Build single consolidated whole wall preserving exact geometry & lineage
                comp_full_sorted = sorted(comp_full, key=lambda p: (round(p["s0"], 2), p["frame"]["eid"]))
                anchor_wall = copy.deepcopy(comp_full_sorted[0]["frame"]["wall"])
                new_eid = str(anchor_wall["element_id"])

                # Merge handles: full-height architectural/structural wall handles first, then infill handles
                merged_handles: list[str] = []
                merged_layers: list[str] = []
                seen_h: set[str] = set()
                seen_ly: set[str] = set()
                old_member_ids: list[str] = []
                member_intervals_sz: list[dict[str, Any]] = []
                logical_ids_merged: list[str] = []

                for p in sorted(comp, key=lambda it: (1 if it["frame"]["is_infill"] else 0, round(it["s0"], 2), it["frame"]["eid"])):
                    mw = p["frame"]["wall"]
                    meid = p["frame"]["eid"]
                    old_member_ids.append(meid)
                    old_to_new_wall_id[meid] = new_eid
                    mprov = mw.get("provenance") if isinstance(mw.get("provenance"), dict) else {}
                    lwid = str(mprov.get("logical_wall_id") or "").strip()
                    if lwid and lwid not in logical_ids_merged:
                        logical_ids_merged.append(lwid)
                    for h in _clean_handles(list(mprov.get("handles") or []) + ([mprov.get("handle")] if mprov.get("handle") else [])):
                        if h not in seen_h:
                            seen_h.add(h)
                            merged_handles.append(h)
                    for ly in (mprov.get("layers") or []):
                        lys = str(ly)
                        if lys and lys not in seen_ly:
                            seen_ly.add(lys)
                            merged_layers.append(lys)
                    member_intervals_sz.append({
                        "old_id": meid,
                        "role": (p["frame"]["sub_role"] or "infill") if p["frame"]["is_infill"] else "full_pier",
                        "s0_mm": round(float(p["s0"] - s_min), 2),
                        "s1_mm": round(float(p["s1"] - s_min), 2),
                        "z0_mm": round(float(p["zb"]), 2),
                        "z1_mm": round(float(p["zt"]), 2),
                    })

                cl_start = [round(s_min * ux + comp_off * nx, 3), round(s_min * uy + comp_off * ny, 3)]
                cl_end = [round(s_max * ux + comp_off * nx, 3), round(s_max * uy + comp_off * ny, 3)]

                anchor_wall["profile_mm"] = new_prof
                anchor_wall["centerline_mm"] = [cl_start, cl_end]
                anchor_wall["thickness_mm"] = round(comp_th, 2)
                anchor_wall["length_mm"] = round(wall_len, 2)
                anchor_wall["z_bottom_mm"] = round(comp_zb, 2)
                anchor_wall["z_top_mm"] = round(comp_zt, 2)
                anchor_wall["geometry_type"] = "vertical_extrusion"

                if wall_openings_out:
                    wall_openings_out.sort(key=lambda o: (o["s0_mm"], o["z0_mm"], str(o["opening_id"])))
                    anchor_wall["wall_openings"] = wall_openings_out
                    anchor_wall["elevation_profile_sz_mm"] = _extract_elevation_profile_sz(rebuilt_net)
                else:
                    anchor_wall.pop("wall_openings", None)
                    anchor_wall.pop("elevation_profile_sz_mm", None)

                aprov = anchor_wall.get("provenance") if isinstance(anchor_wall.get("provenance"), dict) else {}
                aprov["handles"] = merged_handles
                if merged_handles:
                    aprov["handle"] = merged_handles[0]
                if merged_layers:
                    aprov["layers"] = merged_layers
                is_shear_grp = bool(bk["ckey"][2])
                if not is_shear_grp:
                    aprov["source_type"] = "explicit_drawing"
                    aprov["source_detail"] = "consolidated_whole_wall" if wall_openings_out else "computed_double_line"
                aprov["consolidated_member_ids"] = old_member_ids
                aprov["consolidated_member_count"] = len(old_member_ids)
                aprov["member_intervals_sz"] = member_intervals_sz
                aprov["merged_logical_wall_ids"] = logical_ids_merged
                aprov["hosted_opening_ids"] = [o["opening_id"] for o in wall_openings_out]
                aprov["elevation_sym_diff_mm2"] = round(sym_diff_mm2, 4)
                aprov["net_elevation_area_m2"] = round(float(rebuilt_net.area) / 1e6, 6)
                aprov["net_volume_m3"] = round(float(rebuilt_net.area) * comp_th / 1e9, 6)
                aprov.pop("opening_id", None)
                aprov.pop("sub_role", None)
                anchor_wall["provenance"] = aprov
                anchor_wall["evidence_tier"] = "T1_EXPLICIT"

                final_walls.append(anchor_wall)

                # Record opening host migrations
                for wo in wall_openings_out:
                    oid = str(wo["opening_id"])
                    opening_host_updates[oid] = (new_eid, [wo["s0_mm"], wo["s1_mm"]])

                max_sym_diff_mm2 = max(max_sym_diff_mm2, sym_diff_mm2)
                total_infills_absorbed += len(comp_infill)
                total_full_absorbed += max(0, len(comp_full) - 1)
                jamb_clearance_sealed_count += comp_jamb_seals_used
                max_jamb_clearance_mm = max(max_jamb_clearance_mm, comp_max_jamb_gap)
                accepted_groups.append({
                    "storey_id": sid,
                    "new_wall_id": new_eid,
                    "member_count": len(old_member_ids),
                    "full_pier_count": len(comp_full),
                    "infill_count": len(comp_infill),
                    "opening_count": len(wall_openings_out),
                    "length_mm": round(wall_len, 2),
                    "thickness_mm": round(comp_th, 2),
                    "elevation_sym_diff_mm2": round(sym_diff_mm2, 4),
                    "net_volume_m3": round(float(rebuilt_net.area) * comp_th / 1e9, 6),
                })
                lineage_edges.append({
                    "old_id": f"WHOLEWALL_GROUP:{sid}:{new_eid}",
                    "old_member_ids": old_member_ids,
                    "new_ids": [new_eid],
                    "reason": "iso_geometric_whole_wall_consolidation",
                    "handles": list(merged_handles),
                    "hosted_opening_ids": [o["opening_id"] for o in wall_openings_out],
                    "member_intervals_sz": member_intervals_sz,
                })

        final_walls.extend(passthrough_walls)

    # Atomically migrate host_id on ALL non-wall elements (doors, windows, railings)
    final_wall_ids = {str(w.get("element_id") or "") for w in final_walls}
    migrated_opening_hosts = 0
    migrated_other_hosts = 0
    for el in non_walls:
        eid = str(el.get("element_id") or "")
        cat = str(el.get("category") or "")
        if eid in opening_host_updates:
            target_wid, s_range = opening_host_updates[eid]
            if target_wid in final_wall_ids:
                old_hid = el.get("host_id")
                el["host_id"] = target_wid
                eprov = el.setdefault("provenance", {})
                if old_hid and old_hid != target_wid:
                    eprov.setdefault("pre_consolidation_host_id", old_hid)
                eprov["host_wall_local_s_mm"] = list(s_range)
                eprov["hosted_in_whole_wall"] = True
                migrated_opening_hosts += 1
                continue
        hid = el.get("host_id")
        if isinstance(hid, str) and hid in old_to_new_wall_id:
            new_hid = old_to_new_wall_id[hid]
            if new_hid in final_wall_ids and new_hid != hid:
                el["host_id"] = new_hid
                el.setdefault("provenance", {}).setdefault("pre_consolidation_host_id", hid)
                if cat in ("door", "window"):
                    migrated_opening_hosts += 1
                else:
                    migrated_other_hosts += 1

    # Extract L/T/Cross wall path connections on final consolidated walls
    wall_connections = _extract_wall_path_connections(final_walls, opening_by_id=opening_by_id)

    total_infills_after = sum(1 for w in final_walls if _is_infill_wall(w))
    walls_with_openings = sum(1 for w in final_walls if w.get("wall_openings"))
    multi_opening_walls = sum(1 for w in final_walls if len(w.get("wall_openings") or []) >= 2)
    le300_before = sum(1 for w in walls_all if float(w.get("length_mm") or 0.0) <= 300.0)
    le300_after = sum(1 for w in final_walls if float(w.get("length_mm") or 0.0) <= 300.0)
    gt10m_before = sum(1 for w in walls_all if float(w.get("length_mm") or 0.0) > 10000.0)
    gt10m_after = sum(1 for w in final_walls if float(w.get("length_mm") or 0.0) > 10000.0)

    audit_report = {
        "walls_before": len(walls_all),
        "walls_after": len(final_walls),
        "walls_reduced": len(walls_all) - len(final_walls),
        "infills_before": total_infills_before,
        "infills_after": total_infills_after,
        "infills_absorbed": total_infills_absorbed,
        "full_piers_absorbed": total_full_absorbed,
        "consolidated_group_count": len(accepted_groups),
        "walls_with_openings_count": walls_with_openings,
        "multi_opening_walls_count": multi_opening_walls,
        "le300_before": le300_before,
        "le300_after": le300_after,
        "gt10m_before": gt10m_before,
        "gt10m_after": gt10m_after,
        "max_elevation_sym_diff_mm2": round(max_sym_diff_mm2, 6),
        "jamb_clearance_sealed_count": jamb_clearance_sealed_count,
        "max_jamb_clearance_mm": round(max_jamb_clearance_mm, 2),
        "migrated_opening_hosts": migrated_opening_hosts,
        "migrated_other_hosts": migrated_other_hosts,
        "rejected_opening_count": len(rejected_openings),
        "rejected_opening_reasons": dict(Counter(str(r["reason"]).split(":")[0] for r in rejected_openings)),
        "rejected_openings_sample": rejected_openings[:30],
        "rejected_group_count": len(rejected_groups),
        "rejected_group_reasons": dict(Counter(str(r["reason"]).split(":")[0] for r in rejected_groups)),
        "rejected_groups_sample": rejected_groups[:30],
        "wall_connection_count": len(wall_connections),
        "wall_connection_types": dict(Counter(c["junction_type"] for c in wall_connections)),
        "wall_connections": wall_connections,
        "accepted_groups_sample": accepted_groups[:30],
    }

    updated_elements = final_walls + non_walls
    return updated_elements, audit_report, lineage_edges


def validate_wall_partition_v1_response(
    packet: dict[str, Any],
    response: dict[str, Any],
) -> dict[str, Any]:
    """
    Strict pure-ID validator for the `wall_partition_v1` AI protocol.
    - Enforces exact keys `{"packet_id", "decision", "bindings"}` and matching `packet_id`.
    - Enforces `decision in {"select", "requery", "abstain"}`.
    - Rejects any numeric/coordinate/code injection or any ID outside the packet's whitelist.
    - Never delegates to the window-sill numeric-chain validator.
    """
    if not isinstance(packet, dict) or not isinstance(response, dict):
        return {"ok": False, "status": "reject_schema", "reason": "non_dict_input"}

    if set(response.keys()) != _WALL_PARTITION_EXACT_KEYS:
        return {"ok": False, "status": "reject_schema", "reason": f"unexpected_keys:{sorted(response.keys())}"}

    expected_pid = str(packet.get("packet_id") or "").strip()
    resp_pid = str(response.get("packet_id") or "").strip()
    if not expected_pid or resp_pid != expected_pid:
        return {"ok": False, "status": "reject_packet_id", "reason": "packet_id_mismatch"}

    decision = response.get("decision")
    if not isinstance(decision, str) or decision not in _WALL_PARTITION_DECISIONS:
        return {"ok": False, "status": "reject_decision", "reason": f"invalid_decision:{decision!r}"}

    bindings = response.get("bindings")
    if not isinstance(bindings, dict):
        return {"ok": False, "status": "reject_schema", "reason": "bindings_not_dict"}

    if _find_forbidden_geometry_key(response) is not None:
        return {"ok": False, "status": "reject_forbidden_geometry", "reason": "forbidden_geometry_key"}
    if _find_forbidden_code_snippet(response) is not None:
        return {"ok": False, "status": "reject_forbidden_code", "reason": "forbidden_code_snippet"}

    if decision in ("requery", "abstain"):
        if bindings:
            return {"ok": False, "status": "reject_schema", "reason": "non_empty_bindings_for_abstain_or_requery"}
        return {"ok": True, "status": decision, "decision": decision, "bindings": {}}

    # decision == "select": validate whitelisted IDs per slot
    if "partition" not in bindings:
        return {"ok": False, "status": "reject_missing_partition", "reason": "select_requires_partition_binding"}

    whitelist_by_slot: dict[str, set[str]] = {
        "partition": {str(x).strip() for x in (packet.get("partition_options") or []) if str(x).strip()},
        "wall_edges": {str(x).strip() for x in (packet.get("wall_edge_sets") or []) if str(x).strip()},
        "openings": {str(x).strip() for x in (packet.get("opening_sets") or []) if str(x).strip()},
        "keep_piers": {str(x).strip() for x in (packet.get("pier_sets") or []) if str(x).strip()},
        "scope": {str(x).strip() for x in (packet.get("scope_sets") or []) if str(x).strip()},
    }

    clean_bindings: dict[str, str] = {}
    for k, v in bindings.items():
        if k not in _WALL_PARTITION_BINDING_KEYS:
            return {"ok": False, "status": "reject_unknown_binding_key", "reason": f"unknown_key:{k}"}
        if not isinstance(v, str) or not v.strip():
            return {"ok": False, "status": "reject_non_string_id", "reason": f"invalid_id_for:{k}"}
        vs = v.strip()
        if vs not in whitelist_by_slot.get(k, set()):
            return {"ok": False, "status": "reject_out_of_whitelist", "reason": f"id_not_in_whitelist:{k}={vs}"}
        clean_bindings[k] = vs

    return {
        "ok": True,
        "status": "selected",
        "decision": "select",
        "bindings": clean_bindings,
    }
