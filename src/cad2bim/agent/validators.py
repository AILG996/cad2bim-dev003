# -*- coding: utf-8 -*-
"""
Four-Family Structural Validators (`C_axis`, `C_geo`, `C_anno`, `C_3D`) for `cad2bim.agent`.

100% deterministic, offline, O(N log N) via `shapely.STRtree`, zero `reference.ifc` reads.
Reuses `cad2bim.pipeline.cross_discipline_audit.audit_arch_struct_alignment` read-only for `C_3D`.
"""

from __future__ import annotations

from collections import defaultdict
import math
import re
from typing import Any

import numpy as np
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.strtree import STRtree

from cad2bim.agent.ledger import ConflictItem, is_opening_default_sill
from cad2bim.pipeline.cross_discipline_audit import audit_arch_struct_alignment

_SEVERITY_RANK = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
_FAMILY_RANK = {"C_axis": 0, "C_geo": 1, "C_anno": 2, "C_3D": 3}

# 3D codes forwarded from cross_discipline_audit (excluding C_geo-owned BEAM_FLOATING_END).
_C3D_AUDIT_CODES = frozenset({
    "COLUMN_VERTICAL_GAP",
    "COLUMN_VERTICAL_OVERLAP",
    "SLAB_BEAM_TOP_OFFSET",
    "SLAB_LEVEL_MISMATCH",
    "OPENING_COLUMN_CLASH",
    "SYSTEMATIC_XY_DRIFT",
})

_PINGFA_MARK_SPAN_RE = re.compile(
    r"(?<![A-Za-z0-9@%])((?:WKL|AKL|PTL|CTL|BKL|KZL|JKL|JZL|TCL|KL|LL|XL|DL|JL|TL|WL|L)-?\d+(?:-\d+)?[A-Za-z]?)"
    r"\s*\(\s*(\d+)([A-Za-z]?)\s*\)"
)
_PINGFA_MARK_ONLY_RE = re.compile(
    r"(?<![A-Za-z0-9@%])((?:WKL|AKL|PTL|CTL|BKL|KZL|JKL|JZL|TCL|KL|LL|XL|DL|JL|TL|WL|L)-?\d+(?:-\d+)?[A-Za-z]?)"
)
_PINGFA_SECTION_RE = re.compile(r"(\d{3,4})\s*[xX×\*]\s*(\d{3,4})(?!\d)")
_STOREY_RANK_RE = re.compile(r"^([BF])(\d+)$", re.IGNORECASE)


def _safe_finite_float(val: Any) -> float | None:
    """Safely coerce a value to a finite float, returning None for bools/strings/NaN/Inf."""
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _extract_poly(el: dict[str, Any]) -> Polygon | None:
    gtype = el.get("geometry_type", "vertical_extrusion")
    if gtype == "aggregate_container":
        return None
    if gtype == "triangulated_mesh":
        verts = el.get("vertices_mm") or []
        if len(verts) < 3:
            return None
        pts: list[tuple[float, float]] = []
        for v in verts:
            if not isinstance(v, (list, tuple)) or len(v) < 2:
                continue
            vx = _safe_finite_float(v[0])
            vy = _safe_finite_float(v[1])
            if vx is not None and vy is not None:
                pts.append((vx, vy))
        if len(pts) < 3:
            return None
        try:
            hull = MultiPoint(pts).convex_hull
            return hull if (hull.geom_type == "Polygon" and hull.is_valid and hull.area > 0.0) else None
        except Exception:
            return None
    prof = el.get("profile_mm") or []
    if len(prof) < 3:
        return None
    try:
        pg = Polygon(prof)
        if not pg.is_valid:
            pg = pg.buffer(0)
        if pg.geom_type == "MultiPolygon":
            pg = max(pg.geoms, key=lambda g: g.area, default=None)
        if pg is None or pg.is_empty or pg.geom_type != "Polygon" or pg.area <= 0.0:
            return None
        return pg
    except Exception:
        return None


def _bbox_of_elements(element_ids: list[str], poly_by_id: dict[str, Polygon]) -> list[float] | None:
    xs_min: list[float] = []
    ys_min: list[float] = []
    xs_max: list[float] = []
    ys_max: list[float] = []
    for eid in element_ids:
        pg = poly_by_id.get(eid)
        if pg is not None and not pg.is_empty:
            minx, miny, maxx, maxy = pg.bounds
            xs_min.append(float(minx))
            ys_min.append(float(miny))
            xs_max.append(float(maxx))
            ys_max.append(float(maxy))
    if not xs_min:
        return None
    return [
        round(min(xs_min), 2),
        round(min(ys_min), 2),
        round(max(xs_max), 2),
        round(max(ys_max), 2),
    ]


def _extract_mrr_dims(poly: Polygon) -> tuple[float, float] | None:
    """Return `(short_side_mm, long_side_mm)` of polygon minimum rotated rectangle."""
    mrr = poly.minimum_rotated_rectangle
    if not mrr.is_valid or mrr.area <= 0.0:
        return None
    cs = list(mrr.exterior.coords)
    if len(cs) < 5:
        return None
    e1 = math.hypot(cs[1][0] - cs[0][0], cs[1][1] - cs[0][1])
    e2 = math.hypot(cs[2][0] - cs[1][0], cs[2][1] - cs[1][1])
    return (min(e1, e2), max(e1, e2))


def _extract_beam_endpoints(
    el: dict[str, Any], poly: Polygon
) -> tuple[tuple[float, float], tuple[float, float], float, float] | None:
    cl = el.get("centerline_mm")
    w_raw = el.get("width_mm") or el.get("section_b_mm") or el.get("thickness_mm")
    w_val = _safe_finite_float(w_raw)
    if isinstance(cl, (list, tuple)) and len(cl) == 2:
        try:
            x0, y0 = _safe_finite_float(cl[0][0]), _safe_finite_float(cl[0][1])
            x1, y1 = _safe_finite_float(cl[1][0]), _safe_finite_float(cl[1][1])
        except (TypeError, IndexError):
            x0 = y0 = x1 = y1 = None
        if x0 is not None and y0 is not None and x1 is not None and y1 is not None:
            p0 = (x0, y0)
            p1 = (x1, y1)
            length = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            if length >= 1.0:
                w = w_val if (w_val is not None and w_val > 1.0) else (poly.area / length)
                return p0, p1, length, max(w, 100.0)
    mrr = poly.minimum_rotated_rectangle
    if not mrr.is_valid or mrr.area <= 0.0:
        return None
    cs = list(mrr.exterior.coords)
    if len(cs) < 5:
        return None
    e1 = math.hypot(cs[1][0] - cs[0][0], cs[1][1] - cs[0][1])
    e2 = math.hypot(cs[2][0] - cs[1][0], cs[2][1] - cs[1][1])
    if e1 <= e2:
        w, length = e1, e2
        p0 = (0.5 * (cs[0][0] + cs[1][0]), 0.5 * (cs[0][1] + cs[1][1]))
        p1 = (0.5 * (cs[2][0] + cs[3][0]), 0.5 * (cs[2][1] + cs[3][1]))
    else:
        w, length = e2, e1
        p0 = (0.5 * (cs[1][0] + cs[2][0]), 0.5 * (cs[1][1] + cs[2][1]))
        p1 = (0.5 * (cs[3][0] + cs[0][0]), 0.5 * (cs[3][1] + cs[0][1]))
    if length < 1.0:
        return None
    return p0, p1, length, max(w, 100.0)


def _check_axis_monotonicity(axes: dict[str, Any]) -> list[tuple[str, float, str]]:
    """
    Check strict monotonicity of primary numeric (`1, 2, 3...`) and single-letter (`A, B, C...`)
    grid axes. Returns list of `(code, metric_mm, detail_msg)`.
    """
    issues: list[tuple[str, float, str]] = []
    if not isinstance(axes, dict) or len(axes) < 2:
        return issues

    num_pairs: list[tuple[int, str, float]] = []
    alpha_pairs: list[tuple[int, str, float]] = []
    for raw_lbl, raw_coord in axes.items():
        lbl = str(raw_lbl).strip()
        try:
            coord = float(raw_coord)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(coord):
            continue
        if re.fullmatch(r"\d{1,2}", lbl):
            num_pairs.append((int(lbl), lbl, coord))
        elif re.fullmatch(r"[A-Za-z]", lbl):
            alpha_pairs.append((ord(lbl.upper()), lbl.upper(), coord))

    def _inspect_group(group: list[tuple[int, str, float]], kind: str) -> None:
        if len(group) < 2:
            return
        group.sort(key=lambda item: item[0])
        diffs = [group[i + 1][2] - group[i][2] for i in range(len(group) - 1)]
        # Duplicate primary axis coordinates (within 10 mm)
        for i, d in enumerate(diffs):
            if abs(d) <= 10.0:
                issues.append((
                    "AXIS_DUPLICATE_COORD",
                    abs(d),
                    f"{kind} axes {group[i][1]} and {group[i + 1][1]} share near-identical coordinate "
                    f"({group[i][2]:.1f} vs {group[i + 1][2]:.1f} mm)",
                ))
        nonzero = [d for d in diffs if abs(d) > 10.0]
        if len(nonzero) >= 2:
            has_pos = any(d > 0.0 for d in nonzero)
            has_neg = any(d < 0.0 for d in nonzero)
            if has_pos and has_neg:
                # Report the magnitude of the direction reversal
                pos_cnt = sum(1 for d in nonzero if d > 0.0)
                neg_cnt = sum(1 for d in nonzero if d < 0.0)
                minority_sign = -1.0 if pos_cnt >= neg_cnt else 1.0
                reversal_mag = max(abs(d) for d in nonzero if d * minority_sign > 0.0)
                seq_str = ", ".join(f"{lbl}={c:.0f}" for _, lbl, c in group)
                issues.append((
                    "AXIS_NON_MONOTONIC",
                    reversal_mag,
                    f"{kind} primary axes are non-monotonic ({seq_str})",
                ))

    _inspect_group(num_pairs, "numeric")
    _inspect_group(alpha_pairs, "alphabetic")
    return issues


def validate_c_axis(case_ctx: dict[str, Any] | None) -> list[ConflictItem]:
    """
    `C_axis`: Grid alignment & coordinate-frame validator.
    Checks spacing errors > 10 mm, reflection (`det_r <= 0`), non-rigid scaling,
    non-monotonic axis coordinates, and held unaligned views.
    """
    ctx = case_ctx if isinstance(case_ctx, dict) else {}
    conflicts: list[ConflictItem] = []
    seq = 0

    def _emit(
        code: str,
        severity: str,
        storey_id: str | None,
        metric_mm: float | None,
        message: str,
        req_id: str | None = None,
    ) -> None:
        nonlocal seq
        seq += 1
        conflicts.append(
            ConflictItem(
                conflict_id=f"C_axis-{code}-{storey_id or 'GLOBAL'}-{seq:04d}",
                validator_family="C_axis",
                code=code,
                severity=severity,
                storey_id=storey_id,
                element_ids=[],
                bbox_mm=None,
                metric_mm=metric_mm,
                message=message,
                req_id=req_id,
            )
        )

    alignment_summary = ctx.get("alignment_summary") or {}
    frames = ctx.get("frames") or {}
    all_vids = sorted(set(alignment_summary.keys()) | set(frames.keys()))

    for vid in all_vids:
        summ = alignment_summary.get(vid) if isinstance(alignment_summary, dict) else None
        fr = frames.get(vid) if isinstance(frames, dict) else None
        summ = summ if isinstance(summ, dict) else {}
        fr = fr if isinstance(fr, dict) else {}
        req_id = f"REQ-AXIS-{vid}"

        # 1. Determinant / reflection / non-rigid transform check
        det_r = summ.get("det_r")
        if det_r is None and isinstance(fr.get("p07_qc"), dict):
            det_r = fr["p07_qc"].get("det_r")
        if det_r is None and fr.get("transform_2d") is not None:
            try:
                m = np.asarray(fr["transform_2d"], dtype=float)
                if m.shape == (3, 3) and np.isfinite(m).all():
                    det_r = float(np.linalg.det(m[:2, :2]))
            except Exception:
                det_r = None
        if det_r is not None:
            det_f = float(det_r)
            if not math.isfinite(det_f) or det_f <= 0.0:
                _emit(
                    "AXIS_REFLECTION_TRANSFORM",
                    "HIGH",
                    vid,
                    None,
                    f"View {vid} has mirror/singular transform determinant det(R)={det_f:.6f} <= 0",
                    req_id=req_id,
                )
            elif abs(det_f - 1.0) > 1e-4:
                _emit(
                    "AXIS_NON_RIGID_SCALE",
                    "HIGH",
                    vid,
                    None,
                    f"View {vid} has non-rigid scaling det(R)={det_f:.6f} (expected 1.0)",
                    req_id=req_id,
                )

        # 2. Spacing error > 10 mm check
        max_spacing_err = 0.0
        bad_pairs: list[str] = []
        if summ.get("spacing_max_abs_err_mm") is not None:
            try:
                max_spacing_err = max(max_spacing_err, abs(float(summ["spacing_max_abs_err_mm"])))
            except (TypeError, ValueError):
                pass
        for sc in fr.get("spacing_checks") or []:
            if not isinstance(sc, dict):
                continue
            pair = str(sc.get("pair") or "?")
            if "/" in pair:
                continue  # secondary axis pair warnings do not fail primary alignment
            try:
                err = abs(float(sc.get("error_mm", 0.0) or 0.0))
            except (TypeError, ValueError):
                continue
            if err > 10.0 or not sc.get("ok_10mm", True):
                max_spacing_err = max(max_spacing_err, err)
                bad_pairs.append(f"{pair}({err:.1f}mm)")

        if max_spacing_err > 10.0 or summ.get("spacing_all_ok_10mm") is False:
            detail = f" [{', '.join(bad_pairs)}]" if bad_pairs else ""
            _emit(
                "AXIS_SPACING_ERROR",
                "HIGH",
                vid,
                max_spacing_err if max_spacing_err > 0.0 else None,
                f"View {vid} axis spacing error {max_spacing_err:.1f} mm exceeds 10.0 mm tolerance{detail}",
                req_id=req_id,
            )

        # 3. Shared axis residual > 10 mm check
        shared_err = summ.get("shared_axis_max_err_mm")
        if shared_err is None:
            shared_err = fr.get("shared_axis_max_err_mm")
        if shared_err is not None:
            try:
                sh_f = abs(float(shared_err))
            except (TypeError, ValueError):
                sh_f = 0.0
            if sh_f > 10.0:
                _emit(
                    "AXIS_SHARED_RESIDUAL_EXCEEDED",
                    "HIGH",
                    vid,
                    sh_f,
                    f"View {vid} shared axis alignment residual {sh_f:.1f} mm exceeds 10.0 mm",
                    req_id=req_id,
                )

        # 4. Monotonicity of axis coordinates (check global axes if present, else local DXF axes)
        x_axes = fr.get("global_x_axes_mm") or fr.get("v_axes_dxf_mm") or {}
        y_axes = fr.get("global_y_axes_mm") or fr.get("h_axes_dxf_mm") or {}
        for axis_dir, axis_map in (("X", x_axes), ("Y", y_axes)):
            for code, mag, detail in _check_axis_monotonicity(axis_map):
                sev = "HIGH" if code == "AXIS_NON_MONOTONIC" else "MEDIUM"
                _emit(
                    code,
                    sev,
                    vid,
                    mag,
                    f"View {vid} {axis_dir}-axis: {detail}",
                    req_id=req_id,
                )

    # 5. Held unaligned views
    seen_held: set[tuple[str, str]] = set()
    for hv in ctx.get("held_views") or []:
        if not isinstance(hv, dict):
            continue
        vid = str(hv.get("view_id") or hv.get("storey_id") or "UNKNOWN")
        reason = str(hv.get("reason_code") or hv.get("reason") or "unaligned_view")
        key = (vid, reason)
        if key in seen_held:
            continue
        seen_held.add(key)
        _emit(
            "HELD_UNALIGNED_VIEW",
            "HIGH",
            vid,
            None,
            f"View {vid} held as unaligned ({reason})",
            req_id=f"REQ-AXIS-{vid}",
        )

    for hi in ctx.get("held_items") or []:
        if not isinstance(hi, dict):
            continue
        cat = str(hi.get("category") or "").lower()
        reason = str(hi.get("reason_code") or "").lower()
        if cat in {"view", "grid"} and any(
            kw in reason for kw in ("align", "spacing", "grid", "unaligned", "p07")
        ):
            vid = str(hi.get("view_id") or hi.get("storey_id") or "UNKNOWN")
            key = (vid, reason)
            if key in seen_held:
                continue
            seen_held.add(key)
            _emit(
                "HELD_UNALIGNED_VIEW",
                "HIGH",
                vid,
                None,
                f"View {vid} held as unaligned ({reason})",
                req_id=f"REQ-AXIS-{vid}",
            )

    return conflicts


def validate_c_geo(elements: list[dict[str, Any]]) -> list[ConflictItem]:
    """
    `C_geo`: Geometric & topological integrity validator using `STRtree`.
    Checks detached floating main beams, orphan openings without a valid host wall on
    the same storey, and degenerate zero-area / inverted-Z elements.
    """
    conflicts: list[ConflictItem] = []
    seq = 0

    def _emit(
        code: str,
        severity: str,
        storey_id: str | None,
        element_ids: list[str],
        bbox_mm: list[float] | None,
        metric_mm: float | None,
        message: str,
        req_id: str | None = None,
    ) -> None:
        nonlocal seq
        seq += 1
        conflicts.append(
            ConflictItem(
                conflict_id=f"C_geo-{code}-{storey_id or 'GLOBAL'}-{seq:04d}",
                validator_family="C_geo",
                code=code,
                severity=severity,
                storey_id=storey_id,
                element_ids=element_ids,
                bbox_mm=bbox_mm,
                metric_mm=metric_mm,
                message=message,
                req_id=req_id,
            )
        )

    by_storey_cat: dict[
        str, dict[str, list[tuple[dict[str, Any], Polygon, float | None, float | None]]]
    ] = defaultdict(lambda: defaultdict(list))
    wall_ids_by_storey: dict[str, set[str]] = defaultdict(set)
    storey_min_z: dict[str, float] = {}

    for el in elements or []:
        if not isinstance(el, dict):
            continue
        if el.get("geometry_type") == "aggregate_container":
            continue
        eid = str(el.get("element_id") or "")
        sid = str(el.get("storey_id") or "")
        cat = str(el.get("category") or "")

        zb_raw = el.get("z_bottom_mm")
        zt_raw = el.get("z_top_mm")
        zb = _safe_finite_float(zb_raw)
        zt = _safe_finite_float(zt_raw)
        z_bad = (zb_raw is not None and zb is None) or (zt_raw is not None and zt is None)

        pg = _extract_poly(el)
        bbox = [round(float(v), 2) for v in pg.bounds] if pg is not None else None

        # 1. Degenerate inverted-Z or non-finite Z
        if z_bad or (zb is not None and zt is not None and zt <= zb):
            metric = abs(zt - zb) if (zb is not None and zt is not None and math.isfinite(zt - zb)) else None
            _emit(
                "DEGENERATE_INVERTED_Z",
                "HIGH",
                sid or None,
                [eid] if eid else [],
                bbox,
                metric,
                f"Element {eid} ({cat}) on {sid or '?'} has invalid/inverted Z extent "
                f"(z_bottom_mm={zb_raw}, z_top_mm={zt_raw})",
            )

        # 2. Degenerate zero-area / invalid geometry
        if pg is None or pg.area <= 1.0:
            area_val = float(pg.area) if pg is not None else 0.0
            _emit(
                "DEGENERATE_ZERO_AREA",
                "HIGH",
                sid or None,
                [eid] if eid else [],
                bbox,
                area_val,
                f"Element {eid} ({cat}) on {sid or '?'} has degenerate zero/invalid footprint area ({area_val:.2f} mm2)",
            )
            continue

        by_storey_cat[sid][cat].append((el, pg, zb, zt))
        if cat == "wall" and eid:
            wall_ids_by_storey[sid].add(eid)
        if sid and zb is not None:
            if sid not in storey_min_z or zb < storey_min_z[sid]:
                storey_min_z[sid] = zb

    ordered_sids = sorted(by_storey_cat.keys(), key=lambda s: storey_min_z.get(s, 0.0))

    # 3. Orphan openings without a valid host wall on the same storey
    for sid in ordered_sids:
        walls = by_storey_cat[sid].get("wall") or []
        wall_polys = [pg for _, pg, _, _ in walls]
        wall_tree = STRtree(wall_polys) if wall_polys else None
        same_wall_ids = wall_ids_by_storey[sid]
        openings = [
            entry
            for cat in ("door", "window")
            for entry in (by_storey_cat[sid].get(cat) or [])
            if entry[0].get("ifc_class") != "IfcCurtainWall"
        ]
        for op_el, op_pg, _op_zb, _op_zt in openings:
            eid = str(op_el.get("element_id") or "")
            host_id = op_el.get("host_id")
            host_valid = bool(host_id) and str(host_id) in same_wall_ids
            if host_valid:
                continue

            nearest_wall_d = math.inf
            if wall_tree is not None:
                ni = int(wall_tree.nearest(op_pg))
                nearest_wall_d = float(wall_polys[ni].distance(op_pg))

            if (host_id is not None and not host_valid) or nearest_wall_d > 150.0:
                sev = "HIGH" if nearest_wall_d > 150.0 else "MEDIUM"
                metric = nearest_wall_d if math.isfinite(nearest_wall_d) else None
                _emit(
                    "ORPHAN_OPENING",
                    sev,
                    sid or None,
                    [eid] if eid else [],
                    [round(float(v), 2) for v in op_pg.bounds],
                    metric,
                    f"Opening {eid} on {sid or '?'} lacks a valid same-storey host wall "
                    f"(host_id={host_id!r}, nearest_wall={nearest_wall_d:.1f} mm)",
                )

    # 4. Detached floating main beams (length >= 1000 mm, neither end near column/wall/beam)
    for s_idx, sid in enumerate(ordered_sids):
        beams = by_storey_cat[sid].get("beam") or []
        if not beams:
            continue
        cols = by_storey_cat[sid].get("column") or []
        walls = by_storey_cat[sid].get("wall") or []
        support_polys: list[Polygon] = [pg for _, pg, _, _ in cols] + [pg for _, pg, _, _ in walls]

        adj_polys: list[Polygon] = []
        adj_zs: list[tuple[float | None, float | None]] = []
        for delta in (-1, 1):
            a_idx = s_idx + delta
            if 0 <= a_idx < len(ordered_sids):
                asid = ordered_sids[a_idx]
                for _el_a, pg_a, azb, azt in (by_storey_cat[asid].get("column") or []) + (
                    by_storey_cat[asid].get("wall") or []
                ):
                    adj_polys.append(pg_a)
                    adj_zs.append((azb, azt))

        same_sup_tree = STRtree(support_polys) if support_polys else None
        adj_sup_tree = STRtree(adj_polys) if adj_polys else None
        beam_polys = [pg for _, pg, _, _ in beams]
        beam_tree = STRtree(beam_polys)

        for bi, (bm_el, bm_pg, bm_zb, bm_zt) in enumerate(beams):
            b_info = _extract_beam_endpoints(bm_el, bm_pg)
            if b_info is None:
                continue
            p0, p1, b_len, b_w = b_info
            if b_len < 1000.0:
                continue
            tol = max(200.0, 0.5 * b_w + 100.0)

            def _end_supported(pt_xy: tuple[float, float]) -> bool:
                pt = Point(pt_xy)
                probe = pt.buffer(tol)
                if same_sup_tree is not None:
                    for si in same_sup_tree.query(probe):
                        if support_polys[int(si)].distance(pt) <= tol:
                            return True
                if adj_sup_tree is not None and bm_zb is not None and bm_zt is not None:
                    for ai in adj_sup_tree.query(probe):
                        azb, azt = adj_zs[int(ai)]
                        z_touch = (
                            (azt is not None and abs(azt - bm_zt) <= 350.0)
                            or (azb is not None and abs(azb - bm_zb) <= 350.0)
                            or (
                                azt is not None
                                and azb is not None
                                and min(azt, bm_zt) >= max(azb, bm_zb) - 150.0
                            )
                        )
                        if z_touch and adj_polys[int(ai)].distance(pt) <= tol:
                            return True
                for ob_idx in beam_tree.query(probe):
                    oi = int(ob_idx)
                    if oi != bi and beam_polys[oi].distance(pt) <= tol:
                        return True
                return False

            if not _end_supported(p0) and not _end_supported(p1):
                pt0, pt1 = Point(p0), Point(p1)
                nearest_d = math.inf
                if same_sup_tree is not None:
                    for pt in (pt0, pt1):
                        ni = int(same_sup_tree.nearest(pt))
                        nearest_d = min(nearest_d, float(support_polys[ni].distance(pt)))
                for pt in (pt0, pt1):
                    for ob_idx in beam_tree.query(pt.buffer(10000.0)):
                        oi = int(ob_idx)
                        if oi != bi:
                            nearest_d = min(nearest_d, float(beam_polys[oi].distance(pt)))
                metric_d = nearest_d if math.isfinite(nearest_d) else b_len
                eid = str(bm_el.get("element_id") or "")
                _emit(
                    "BEAM_FLOATING_END",
                    "MEDIUM",
                    sid or None,
                    [eid] if eid else [],
                    [round(float(v), 2) for v in bm_pg.bounds],
                    metric_d,
                    f"Beam {eid} on {sid or '?'} (length={b_len:.0f} mm) has neither end supported "
                    f"within {tol:.0f} mm (nearest support {metric_d:.1f} mm)",
                    req_id=f"REQ-BEAM-CHECK-{eid}" if eid else None,
                )

    return conflicts


def _parse_beam_annotation(el: dict[str, Any]) -> tuple[str | None, int | None, float | None, float | None]:
    """Extract `(base_mark, annotated_span_count, annotated_b_mm, annotated_h_mm)` from beam fields."""
    prov = el.get("provenance") if isinstance(el.get("provenance"), dict) else {}
    label_candidates = [
        el.get("pingfa_label"),
        el.get("label"),
        prov.get("label"),
        el.get("mark"),
        prov.get("mark"),
    ]
    raw_label = next((str(s).strip() for s in label_candidates if s), "")

    base_mark: str | None = None
    span_count: int | None = None
    anno_b: float | None = None
    anno_h: float | None = None

    if raw_label:
        m_ms = _PINGFA_MARK_SPAN_RE.search(raw_label)
        if m_ms:
            base_mark = m_ms.group(1).upper()
            span_count = int(m_ms.group(2))
        else:
            m_m = _PINGFA_MARK_ONLY_RE.search(raw_label)
            if m_m:
                base_mark = m_m.group(1).upper()
        m_sec = _PINGFA_SECTION_RE.search(raw_label)
        if m_sec:
            anno_b = float(m_sec.group(1))
            anno_h = float(m_sec.group(2))

    if el.get("mark") and base_mark is None:
        base_mark = str(el["mark"]).split("(")[0].strip().upper()
    raw_span = (
        el.get("annotated_span_count")
        if el.get("annotated_span_count") is not None
        else prov.get("annotated_span_count")
    )
    if raw_span is not None and not isinstance(raw_span, bool):
        try:
            span_count = int(raw_span)
        except (TypeError, ValueError):
            pass
    raw_ab = el.get("annotated_b_mm") if el.get("annotated_b_mm") is not None else prov.get("annotated_b_mm")
    ab_f = _safe_finite_float(raw_ab)
    if ab_f is not None:
        anno_b = ab_f
    raw_ah = el.get("annotated_h_mm") if el.get("annotated_h_mm") is not None else prov.get("annotated_h_mm")
    ah_f = _safe_finite_float(raw_ah)
    if ah_f is not None:
        anno_h = ah_f

    return base_mark, span_count, anno_b, anno_h


def _parse_beam_cantilever_count(el: dict[str, Any]) -> int:
    """Extract declared Pingfa cantilever end count from `KL(2A)` -> 1, `KL(2B)` -> 2, else 0."""
    prov = el.get("provenance") if isinstance(el.get("provenance"), dict) else {}
    for cand in (
        el.get("pingfa_label"),
        el.get("label"),
        prov.get("label"),
        el.get("mark"),
        prov.get("mark"),
    ):
        if not cand:
            continue
        m_ms = _PINGFA_MARK_SPAN_RE.search(str(cand).strip())
        if m_ms:
            suf = (m_ms.group(3) or "").upper()
            if suf == "A":
                return 1
            if suf == "B":
                return 2
            return 0
    return 0


def _collect_geom_xy_coords(geom) -> list[tuple[float, float]]:
    """Recursively collect 2D XY coordinate tuples from a Shapely geometry."""
    if geom is None or geom.is_empty:
        return []
    gtype = geom.geom_type
    if gtype == "Point":
        return [(float(geom.x), float(geom.y))]
    if gtype in ("LineString", "LinearRing"):
        return [(float(x), float(y)) for x, y, *_ in geom.coords]
    if gtype == "Polygon":
        return [(float(x), float(y)) for x, y, *_ in geom.exterior.coords]
    if hasattr(geom, "geoms"):
        pts: list[tuple[float, float]] = []
        for sub in geom.geoms:
            pts.extend(_collect_geom_xy_coords(sub))
        return pts
    return []


def _project_beam_chain_supports(
    members: list[tuple[dict[str, Any], str | None, int | None, int]],
    sid: str,
    poly_by_id: dict[str, Polygon],
    support_entries: list[tuple[str, str, Polygon, float | None, float | None]],
    support_tree: STRtree | None,
    beam_entries: list[tuple[str, str, Polygon, float, float, float | None, float | None]],
    beam_tree: STRtree | None,
) -> dict[str, Any]:
    """
    Project same-storey and Z-touching adjacent-storey `column` & `wall` supports onto a beam
    chain's centerline axis, cluster nearby supports (<= 400 mm), derive physical span count
    `inferred_spans = max(1, n_supports - 1)`, and detect cantilevered ends (>= 600 mm overhang).
    """
    seg_records: list[tuple[tuple[float, float], tuple[float, float], float, float]] = []
    member_ids: set[str] = set()
    z_lows: list[float] = []
    z_highs: list[float] = []

    for el, _, _, _ in members:
        eid = str(el.get("element_id") or "")
        if eid:
            member_ids.add(eid)
        pg = poly_by_id.get(eid) if eid else _extract_poly(el)
        if pg is None:
            continue
        info = _extract_beam_endpoints(el, pg)
        if info is not None:
            seg_records.append(info)
        zb = _safe_finite_float(el.get("z_bottom_mm"))
        zt = _safe_finite_float(el.get("z_top_mm"))
        if zb is not None:
            z_lows.append(zb)
        if zt is not None:
            z_highs.append(zt)

    if not seg_records:
        return {
            "support_count": 0,
            "inferred_spans": 0,
            "cantilever_ends": 0,
            "chain_length_mm": 0.0,
            "cross_beam_count": 0,
        }

    # Dominant axis from the longest segment in the chain
    longest = max(seg_records, key=lambda r: r[2])
    ox, oy = longest[0]
    dx0, dy0 = longest[1][0] - ox, longest[1][1] - oy
    l0 = math.hypot(dx0, dy0)
    ux, uy = (dx0 / l0, dy0 / l0) if l0 > 1e-6 else (1.0, 0.0)
    nx, ny = -uy, ux

    t_vals: list[float] = []
    n_weighted_sum = 0.0
    len_sum = 0.0
    max_beam_w = 200.0
    for p0, p1, seg_len, seg_w in seg_records:
        t0 = (p0[0] - ox) * ux + (p0[1] - oy) * uy
        t1 = (p1[0] - ox) * ux + (p1[1] - oy) * uy
        n0 = (p0[0] - ox) * nx + (p0[1] - oy) * ny
        n1 = (p1[0] - ox) * nx + (p1[1] - oy) * ny
        t_vals.extend((t0, t1))
        n_weighted_sum += 0.5 * (n0 + n1) * seg_len
        len_sum += seg_len
        max_beam_w = max(max_beam_w, seg_w)

    chain_t_min = min(t_vals)
    chain_t_max = max(t_vals)
    chain_len = max(0.0, chain_t_max - chain_t_min)
    n_avg = (n_weighted_sum / len_sum) if len_sum > 1e-6 else 0.0

    start_xy = (ox + ux * chain_t_min + nx * n_avg, oy + uy * chain_t_min + ny * n_avg)
    end_xy = (ox + ux * chain_t_max + nx * n_avg, oy + uy * chain_t_max + ny * n_avg)
    chain_line = LineString([start_xy, end_xy])

    bm_zb = min(z_lows) if z_lows else None
    bm_zt = max(z_highs) if z_highs else None
    xy_tol = max(250.0, 0.5 * max_beam_w + 150.0)
    corridor = chain_line.buffer(xy_tol)

    raw_support_ts: list[float] = []
    if support_tree is not None:
        for s_idx in support_tree.query(corridor):
            sup_cat, sup_sid, sup_poly, sup_zb, sup_zt = support_entries[int(s_idx)]
            # Z contact or within 350 mm (falls back to same storey when Z absent)
            if bm_zb is not None and bm_zt is not None and sup_zb is not None and sup_zt is not None:
                if not (sup_zt >= bm_zb - 350.0 and sup_zb <= bm_zt + 350.0):
                    continue
            elif sid and sup_sid and sup_sid != sid:
                continue

            if float(sup_poly.distance(chain_line)) > xy_tol:
                continue

            if sup_cat == "column":
                c = sup_poly.centroid
                t_c = (float(c.x) - ox) * ux + (float(c.y) - oy) * uy
                if chain_t_min - xy_tol <= t_c <= chain_t_max + xy_tol:
                    raw_support_ts.append(min(chain_t_max, max(chain_t_min, t_c)))
            else:
                # Wall support: project corridor intersection onto chain axis
                inter = sup_poly.intersection(corridor)
                pts = _collect_geom_xy_coords(inter)
                if not pts:
                    c = sup_poly.centroid
                    pts = [(float(c.x), float(c.y))]
                ts_w = [
                    min(chain_t_max, max(chain_t_min, (px - ox) * ux + (py - oy) * uy))
                    for px, py in pts
                ]
                if not ts_w:
                    continue
                t_lo, t_hi = min(ts_w), max(ts_w)
                if (t_hi - t_lo) <= 800.0:
                    raw_support_ts.append(0.5 * (t_lo + t_hi))
                else:
                    raw_support_ts.append(t_lo)
                    raw_support_ts.append(t_hi)

    # Cluster nearby support projections (<= 400 mm -> single support node)
    raw_support_ts.sort()
    clusters: list[list[float]] = []
    for t_val in raw_support_ts:
        if not clusters or (t_val - clusters[-1][-1]) > 400.0:
            clusters.append([t_val])
        else:
            clusters[-1].append(t_val)
    cluster_centers = [sum(cl) / len(cl) for cl in clusters]
    n_supports = len(cluster_centers)

    cantilever_ends = 0
    inferred_spans = 0
    if n_supports >= 2:
        inferred_spans = max(1, n_supports - 1)
        left_overhang = cluster_centers[0] - chain_t_min
        right_overhang = chain_t_max - cluster_centers[-1]
        if left_overhang >= 600.0:
            cantilever_ends += 1
        if right_overhang >= 600.0:
            cantilever_ends += 1

    # Count intersecting non-collinear cross-beams (for secondary beam awareness)
    cross_beam_count = 0
    if beam_tree is not None:
        for b_idx in beam_tree.query(corridor):
            b_eid, b_sid, b_poly, b_ux, b_uy, b_zb, b_zt = beam_entries[int(b_idx)]
            if b_eid in member_ids:
                continue
            if bm_zb is not None and bm_zt is not None and b_zb is not None and b_zt is not None:
                if not (b_zt >= bm_zb - 350.0 and b_zb <= bm_zt + 350.0):
                    continue
            elif sid and b_sid and b_sid != sid:
                continue
            cross_sin = abs(ux * b_uy - uy * b_ux)
            if cross_sin >= math.sin(math.radians(20.0)) and float(b_poly.distance(chain_line)) <= xy_tol:
                cross_beam_count += 1

    return {
        "support_count": n_supports,
        "inferred_spans": inferred_spans,
        "cantilever_ends": cantilever_ends,
        "chain_length_mm": round(chain_len, 2),
        "cross_beam_count": cross_beam_count,
    }


def _normalize_schedule_index(schedule: Any) -> dict[str, tuple[float, float]]:
    """Pre-normalize dict or list schedule into uppercase key -> `(b_mm, h_mm)` map."""
    index: dict[str, tuple[float, float]] = {}
    if not schedule:
        return index

    def _extract_bh(entry: Any) -> tuple[float, float] | None:
        if isinstance(entry, dict):
            b_raw = entry.get("b_mm") if entry.get("b_mm") is not None else entry.get("width_mm")
            h_raw = entry.get("h_mm") if entry.get("h_mm") is not None else entry.get("height_mm")
            if h_raw is None:
                h_raw = entry.get("depth_mm")
            bf, hf = _safe_finite_float(b_raw), _safe_finite_float(h_raw)
            if bf is not None and hf is not None and bf > 0.0 and hf > 0.0:
                return (bf, hf)
        elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
            bf, hf = _safe_finite_float(entry[0]), _safe_finite_float(entry[1])
            if bf is not None and hf is not None and bf > 0.0 and hf > 0.0:
                return (bf, hf)
        return None

    if isinstance(schedule, dict):
        for raw_k, entry in schedule.items():
            pair = _extract_bh(entry)
            if pair is None:
                continue
            ks = str(raw_k).strip()
            if ":" in ks:
                sid_part, mark_part = ks.split(":", 1)
                norm_k = f"{sid_part.strip().upper()}:{mark_part.split('(')[0].strip().upper()}"
            else:
                norm_k = ks.split("(")[0].strip().upper()
            if norm_k:
                index[norm_k] = pair
    elif isinstance(schedule, list):
        for row in schedule:
            if not isinstance(row, dict):
                continue
            r_mark = str(row.get("mark") or "").split("(")[0].strip().upper()
            if not r_mark:
                continue
            pair = _extract_bh(row)
            if pair is None:
                continue
            r_sid = str(row.get("storey_id") or "").strip().upper()
            if r_sid:
                index[f"{r_sid}:{r_mark}"] = pair
            index.setdefault(r_mark, pair)
    return index


def _lookup_schedule_section(
    schedule: Any,
    mark: str,
    storey_id: str | None = None,
    *,
    _index: dict[str, tuple[float, float]] | None = None,
) -> tuple[float, float] | None:
    """Resolve `(b_mm, h_mm)` from dict or list schedule formats (supports pre-normalized `_index`)."""
    if not mark:
        return None
    idx = _index if _index is not None else _normalize_schedule_index(schedule)
    if not idx:
        return None
    norm_mark = mark.split("(")[0].strip().upper()
    if storey_id:
        sid_key = f"{str(storey_id).strip().upper()}:{norm_mark}"
        if sid_key in idx:
            return idx[sid_key]
    return idx.get(norm_mark)


def validate_c_anno(
    case_ctx: dict[str, Any] | None, elements: list[dict[str, Any]]
) -> list[ConflictItem]:
    """
    `C_anno`: Pingfa annotation & schedule consistency validator.
    Checks:
    1. `KL(N)` span-count discrepancy between annotation `span_count` and chain span count;
    2. Beam geometric width vs annotated `b_mm` mismatch > 45 mm;
    3. Beam height vs `beam_schedule` / `beam_family_sections` mismatch > 25 mm;
    4. Column footprint vs `column_schedule` mismatch > 45 mm.
    """
    ctx = case_ctx if isinstance(case_ctx, dict) else {}
    col_schedule = ctx.get("column_schedule")
    beam_schedule = ctx.get("beam_schedule") or ctx.get("beam_family_sections")
    col_schedule_idx = _normalize_schedule_index(col_schedule)
    beam_schedule_idx = _normalize_schedule_index(beam_schedule)

    conflicts: list[ConflictItem] = []
    seq = 0
    poly_by_id: dict[str, Polygon] = {}
    for el in elements or []:
        if isinstance(el, dict) and el.get("element_id"):
            pg = _extract_poly(el)
            if pg is not None:
                poly_by_id[str(el["element_id"])] = pg

    def _emit(
        code: str,
        severity: str,
        storey_id: str | None,
        element_ids: list[str],
        metric_mm: float | None,
        message: str,
        req_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        nonlocal seq
        seq += 1
        conflicts.append(
            ConflictItem(
                conflict_id=f"C_anno-{code}-{storey_id or 'GLOBAL'}-{seq:04d}",
                validator_family="C_anno",
                code=code,
                severity=severity,
                storey_id=storey_id,
                element_ids=element_ids,
                bbox_mm=_bbox_of_elements(element_ids, poly_by_id),
                metric_mm=metric_mm,
                message=message,
                req_id=req_id,
                details=dict(details) if details else {},
            )
        )

    # Pre-index column/wall supports & beams for real support-projected span verification
    support_entries: list[tuple[str, str, Polygon, float | None, float | None]] = []
    beam_entries: list[tuple[str, str, Polygon, float, float, float | None, float | None]] = []
    for el in elements or []:
        if not isinstance(el, dict):
            continue
        cat = str(el.get("category") or "")
        eid = str(el.get("element_id") or "")
        sid = str(el.get("storey_id") or "")
        pg = poly_by_id.get(eid) if eid else _extract_poly(el)
        if pg is None:
            continue
        zb = _safe_finite_float(el.get("z_bottom_mm"))
        zt = _safe_finite_float(el.get("z_top_mm"))
        if cat in ("column", "wall"):
            support_entries.append((cat, sid, pg, zb, zt))
        elif cat == "beam":
            b_info = _extract_beam_endpoints(el, pg)
            if b_info is not None:
                p0, p1, blen, _ = b_info
                if blen > 1.0:
                    beam_entries.append((eid, sid, pg, (p1[0] - p0[0]) / blen, (p1[1] - p0[1]) / blen, zb, zt))
    support_tree = STRtree([s[2] for s in support_entries]) if support_entries else None
    beam_tree = STRtree([b[2] for b in beam_entries]) if beam_entries else None

    # Group beams by (storey_id, chain_id) for KL(N) span-count verification
    chain_groups: dict[tuple[str, str], list[tuple[dict[str, Any], str | None, int | None, int]]] = defaultdict(list)

    for el in elements or []:
        if not isinstance(el, dict):
            continue
        cat = str(el.get("category") or "")
        eid = str(el.get("element_id") or "")
        sid = str(el.get("storey_id") or "")
        prov = el.get("provenance") if isinstance(el.get("provenance"), dict) else {}

        if cat == "beam":
            base_mark, span_cnt, anno_b, _anno_h = _parse_beam_annotation(el)
            cant_cnt = _parse_beam_cantilever_count(el)
            chain_id = el.get("chain_id") or prov.get("chain_id")
            if chain_id:
                chain_groups[(sid, str(chain_id))].append((el, base_mark, span_cnt, cant_cnt))
            elif span_cnt is not None:
                explicit_chain_spans = el.get("chain_span_count") or prov.get("chain_span_count")
                if explicit_chain_spans is not None:
                    if int(explicit_chain_spans) != int(span_cnt):
                        _emit(
                            "BEAM_SPAN_COUNT_MISMATCH",
                            "MEDIUM",
                            sid or None,
                            [eid] if eid else [],
                            None,
                            f"Beam {eid} ({base_mark or '?'}) annotated {span_cnt} span(s) "
                            f"vs detected chain count {int(explicit_chain_spans)}",
                            req_id=f"REQ-BEAM-CHECK-{eid}" if eid else None,
                            details={
                                "inferred_spans": int(explicit_chain_spans),
                                "declared_spans": int(span_cnt),
                                "support_count": int(explicit_chain_spans) + 1,
                                "cantilever_ends": cant_cnt,
                                "chain_record_count": 1,
                            },
                        )
                else:
                    chain_groups[(sid, f"__SINGLE__:{eid or id(el)}")].append(
                        (el, base_mark, span_cnt, cant_cnt)
                    )

            # Beam width vs annotated b_mm (> 45 mm)
            actual_b: float | None = None
            raw_w = el.get("width_mm") if el.get("width_mm") is not None else el.get("section_b_mm")
            actual_b = _safe_finite_float(raw_w)
            if actual_b is None and eid in poly_by_id:
                dims = _extract_mrr_dims(poly_by_id[eid])
                if dims is not None:
                    actual_b = dims[0]

            sched_sec = _lookup_schedule_section(
                beam_schedule, base_mark or "", sid or None, _index=beam_schedule_idx
            )
            ref_b = anno_b if anno_b is not None else (sched_sec[0] if sched_sec is not None else None)
            if actual_b is not None and ref_b is not None:
                diff_b = abs(actual_b - ref_b)
                if diff_b > 45.0:
                    _emit(
                        "BEAM_WIDTH_ANNOTATION_MISMATCH",
                        "HIGH" if diff_b > 100.0 else "MEDIUM",
                        sid or None,
                        [eid] if eid else [],
                        diff_b,
                        f"Beam {eid} ({base_mark or '?'}) geometric width {actual_b:.1f} mm differs "
                        f"from annotated b={ref_b:.1f} mm by {diff_b:.1f} mm (> 45 mm)",
                        req_id=f"REQ-FAMILY-BIND-{base_mark}" if base_mark else None,
                    )

            # Beam height vs verified schedule / family section (> 25 mm)
            if sched_sec is not None and base_mark:
                sched_h = sched_sec[1]
                actual_h: float | None = _safe_finite_float(el.get("section_h_mm"))
                if actual_h is None:
                    actual_h = _safe_finite_float(el.get("height_mm"))
                if actual_h is None:
                    zt_f = _safe_finite_float(el.get("z_top_mm"))
                    zb_f = _safe_finite_float(el.get("z_bottom_mm"))
                    if zt_f is not None and zb_f is not None:
                        actual_h = zt_f - zb_f
                if actual_h is not None and abs(actual_h - sched_h) > 25.0:
                    diff_h = abs(actual_h - sched_h)
                    _emit(
                        "BEAM_HEIGHT_SCHEDULE_MISMATCH",
                        "MEDIUM",
                        sid or None,
                        [eid] if eid else [],
                        diff_h,
                        f"Beam {eid} ({base_mark}) height {actual_h:.1f} mm differs from "
                        f"schedule h={sched_h:.1f} mm by {diff_h:.1f} mm",
                        req_id=f"REQ-FAMILY-BIND-{base_mark}",
                    )

        elif cat == "column" and col_schedule_idx:
            raw_mark = (
                el.get("mark")
                or el.get("column_mark")
                or prov.get("mark")
                or prov.get("label")
            )
            if not raw_mark:
                continue
            mark_str = str(raw_mark).split("(")[0].strip().upper()
            sched_col = _lookup_schedule_section(
                col_schedule, mark_str, sid or None, _index=col_schedule_idx
            )
            if sched_col is None:
                continue
            actual_dims: tuple[float, float] | None = None
            if eid in poly_by_id:
                actual_dims = _extract_mrr_dims(poly_by_id[eid])
            else:
                wf = _safe_finite_float(el.get("width_mm"))
                df = _safe_finite_float(el.get("depth_mm"))
                if wf is not None and df is not None:
                    actual_dims = (min(wf, df), max(wf, df))
            if actual_dims is None:
                continue
            sched_sorted = (min(sched_col[0], sched_col[1]), max(sched_col[0], sched_col[1]))
            max_diff = max(abs(actual_dims[0] - sched_sorted[0]), abs(actual_dims[1] - sched_sorted[1]))
            if max_diff > 45.0:
                _emit(
                    "COLUMN_SCHEDULE_FOOTPRINT_MISMATCH",
                    "HIGH" if max_diff > 100.0 else "MEDIUM",
                    sid or None,
                    [eid] if eid else [],
                    max_diff,
                    f"Column {eid} ({mark_str}) footprint {actual_dims[0]:.0f}x{actual_dims[1]:.0f} mm "
                    f"differs from schedule {sched_sorted[0]:.0f}x{sched_sorted[1]:.0f} mm (max diff {max_diff:.1f} mm)",
                    req_id=f"REQ-FAMILY-BIND-{mark_str}",
                )

    # Chain-level KL(N) / KL(NA) / KL(NB) span-count verification via real support projection
    for (sid, chain_id), members in sorted(chain_groups.items()):
        annotated_counts = [sc for _, _, sc, _ in members if sc is not None and sc > 0]
        if not annotated_counts:
            continue
        declared_spans = max(sorted(set(annotated_counts)), key=annotated_counts.count)
        cant_counts = [cc for _, _, sc, cc in members if sc is not None and sc > 0]
        declared_cantilevers = max(sorted(set(cant_counts)), key=cant_counts.count) if cant_counts else 0

        proj = _project_beam_chain_supports(
            members,
            sid,
            poly_by_id,
            support_entries,
            support_tree,
            beam_entries,
            beam_tree,
        )
        n_supports = int(proj["support_count"])
        inferred_spans = int(proj["inferred_spans"])
        cantilever_ends = int(proj["cantilever_ends"])
        chain_len = float(proj["chain_length_mm"])
        cross_beams = int(proj["cross_beam_count"])
        chain_record_count = len(members)

        marks = [m for _, m, _, _ in members if m]
        mark_lbl = marks[0] if marks else chain_id
        m_ids = [str(el.get("element_id") or "") for el, _, _, _ in members if el.get("element_id")]

        if n_supports >= 2:
            if inferred_spans != declared_spans:
                _emit(
                    "BEAM_SPAN_COUNT_MISMATCH",
                    "MEDIUM",
                    sid or None,
                    m_ids,
                    None,
                    f"Beam chain {chain_id} ({mark_lbl}) on {sid or '?'} inferred {inferred_spans} span(s) "
                    f"from {n_supports} support(s) (cantilever_ends={cantilever_ends}, records={chain_record_count}) "
                    f"vs Pingfa annotation ({declared_spans})",
                    req_id=f"REQ-BEAM-CHECK-{m_ids[0]}" if m_ids else None,
                    details={
                        "inferred_spans": inferred_spans,
                        "declared_spans": declared_spans,
                        "support_count": n_supports,
                        "cantilever_ends": cantilever_ends,
                        "declared_cantilevers": declared_cantilevers,
                        "chain_record_count": chain_record_count,
                    },
                )
        elif (
            n_supports == 0
            and cross_beams == 0
            and declared_spans >= 2
            and chain_record_count != declared_spans
            and 0.0 < chain_len < declared_spans * 1500.0
        ):
            # Isolated floating stub shorter than plausible multi-span length with zero supports
            _emit(
                "BEAM_SPAN_COUNT_MISMATCH",
                "MEDIUM",
                sid or None,
                m_ids,
                None,
                f"Beam chain {chain_id} ({mark_lbl}) on {sid or '?'} has 0 detected supports and "
                f"{chain_record_count} short segment ({chain_len:.0f} mm) vs Pingfa annotation ({declared_spans})",
                req_id=f"REQ-BEAM-CHECK-{m_ids[0]}" if m_ids else None,
                details={
                    "inferred_spans": chain_record_count,
                    "declared_spans": declared_spans,
                    "support_count": 0,
                    "cantilever_ends": 0,
                    "declared_cantilevers": declared_cantilevers,
                    "chain_record_count": chain_record_count,
                },
            )

    return conflicts


def _storey_canonical_order(storey_id: str) -> tuple[int, int] | None:
    s = str(storey_id or "").strip().upper()
    if s in {"RF", "ROOF"}:
        return (2, 0)
    if s == "ATTIC":
        return (1, 999)
    m = _STOREY_RANK_RE.match(s)
    if not m:
        return None
    prefix, num = m.group(1), int(m.group(2))
    if prefix == "B":
        return (0, -num)
    return (1, num)


def validate_c_3d(
    case_ctx: dict[str, Any] | None,
    elements: list[dict[str, Any]],
    storeys: list[dict[str, Any]],
) -> list[ConflictItem]:
    """
    `C_3D`: 3D inter-storey & volumetric integrity validator.
    Reuses `audit_arch_struct_alignment` read-only for column vertical continuity,
    slab-beam top offset, slab dual-level consistency, and opening-column 3D clashes,
    plus enforces strict monotonicity of storey elevations.
    """
    ctx = case_ctx if isinstance(case_ctx, dict) else {}
    conflicts: list[ConflictItem] = []
    seq = 0

    poly_by_id: dict[str, Polygon] = {}
    for el in elements or []:
        if isinstance(el, dict) and el.get("element_id"):
            pg = _extract_poly(el)
            if pg is not None:
                poly_by_id[str(el["element_id"])] = pg

    def _emit(
        code: str,
        severity: str,
        storey_id: str | None,
        element_ids: list[str],
        metric_mm: float | None,
        message: str,
        req_id: str | None = None,
    ) -> None:
        nonlocal seq
        seq += 1
        conflicts.append(
            ConflictItem(
                conflict_id=f"C_3D-{code}-{storey_id or 'GLOBAL'}-{seq:04d}",
                validator_family="C_3D",
                code=code,
                severity=severity,
                storey_id=storey_id,
                element_ids=element_ids,
                bbox_mm=_bbox_of_elements(element_ids, poly_by_id),
                metric_mm=metric_mm,
                message=message,
                req_id=req_id,
            )
        )

    # 1. Storey elevation strict monotonicity check
    seen_sids: set[str] = set()
    parsed_storeys: list[tuple[str, float]] = []
    for st in storeys or []:
        if not isinstance(st, dict):
            continue
        sid = str(st.get("storey_id") or "").strip()
        elev_raw = st.get("elevation_mm")
        if not sid or elev_raw is None:
            _emit(
                "STOREY_ELEVATION_INVALID",
                "HIGH",
                sid or None,
                [],
                None,
                f"Storey entry missing valid storey_id or elevation_mm: {st!r}",
                req_id=f"REQ-LEVEL-{sid}" if sid else None,
            )
            continue
        try:
            elev = float(elev_raw)
        except (TypeError, ValueError):
            _emit(
                "STOREY_ELEVATION_INVALID",
                "HIGH",
                sid,
                [],
                None,
                f"Storey {sid} has non-numeric elevation_mm={elev_raw!r}",
                req_id=f"REQ-LEVEL-{sid}",
            )
            continue
        if not math.isfinite(elev):
            _emit(
                "STOREY_ELEVATION_INVALID",
                "HIGH",
                sid,
                [],
                None,
                f"Storey {sid} has non-finite elevation_mm={elev_raw!r}",
                req_id=f"REQ-LEVEL-{sid}",
            )
            continue
        if sid in seen_sids:
            _emit(
                "STOREY_ELEVATION_INVALID",
                "HIGH",
                sid,
                [],
                None,
                f"Duplicate storey_id {sid} in storeys table",
                req_id=f"REQ-LEVEL-{sid}",
            )
            continue
        seen_sids.add(sid)
        parsed_storeys.append((sid, elev))

    # Check declared sequence monotonicity (and canonical floor order monotonicity)
    reported_mono_pairs: set[tuple[str, str]] = set()
    for i in range(len(parsed_storeys) - 1):
        s_lo, z_lo = parsed_storeys[i]
        s_hi, z_hi = parsed_storeys[i + 1]
        if z_hi <= z_lo:
            reported_mono_pairs.add((s_lo, s_hi))
            _emit(
                "STOREY_ELEVATION_NON_MONOTONIC",
                "HIGH",
                s_hi,
                [],
                abs(z_hi - z_lo),
                f"Storey elevation non-monotonic: {s_hi} ({z_hi:.1f} mm) <= {s_lo} ({z_lo:.1f} mm)",
                req_id=f"REQ-LEVEL-{s_hi}",
            )

    canonical_ranked = [
        (rank, sid, z)
        for sid, z in parsed_storeys
        if (rank := _storey_canonical_order(sid)) is not None
    ]
    canonical_ranked.sort(key=lambda item: item[0])
    for i in range(len(canonical_ranked) - 1):
        _, s_lo, z_lo = canonical_ranked[i]
        _, s_hi, z_hi = canonical_ranked[i + 1]
        if z_hi <= z_lo and (s_lo, s_hi) not in reported_mono_pairs:
            _emit(
                "STOREY_ELEVATION_NON_MONOTONIC",
                "HIGH",
                s_hi,
                [],
                abs(z_hi - z_lo),
                f"Canonical storey elevation non-monotonic: {s_hi} ({z_hi:.1f} mm) <= {s_lo} ({z_lo:.1f} mm)",
                req_id=f"REQ-LEVEL-{s_hi}",
            )

    # 2. Reuse read-only cross_discipline_audit for 3D inter-storey & volumetric integrity
    # Pass only sanitized storeys & elements with valid finite numeric Z extents so
    # malformed inputs never crash downstream float() conversions.
    sanitized_storeys = [
        {"storey_id": sid, "elevation_mm": elev}
        for sid, elev in parsed_storeys
    ]
    sanitized_elements: list[dict[str, Any]] = []
    for el in elements or []:
        if not isinstance(el, dict):
            continue
        zb_raw = el.get("z_bottom_mm")
        zt_raw = el.get("z_top_mm")
        if zb_raw is not None and _safe_finite_float(zb_raw) is None:
            continue
        if zt_raw is not None and _safe_finite_float(zt_raw) is None:
            continue
        if el.get("geometry_type") == "triangulated_mesh":
            raw_verts = el.get("vertices_mm") or []
            clean_verts = []
            for v in raw_verts:
                if not isinstance(v, (list, tuple)) or len(v) < 2:
                    continue
                vx, vy = _safe_finite_float(v[0]), _safe_finite_float(v[1])
                if vx is not None and vy is not None:
                    clean_verts.append([vx, vy, *v[2:]])
            if len(clean_verts) < 3:
                continue
            el = {**el, "vertices_mm": clean_verts}
        if el.get("geometry_type") != "aggregate_container":
            eid_key = str(el.get("element_id") or "")
            pg = poly_by_id.get(eid_key) if eid_key else _extract_poly(el)
            if pg is None:
                continue
        sanitized_elements.append(el)

    raw_dual_levels = ctx.get("dual_levels")
    sanitized_dual_levels: dict[str, Any] | None = None
    if isinstance(raw_dual_levels, dict):
        inner_dl = (
            raw_dual_levels["dual_levels"]
            if isinstance(raw_dual_levels.get("dual_levels"), dict)
            else raw_dual_levels
        )
        sanitized_dual_levels = {}
        for dl_sid, dl_row in inner_dl.items():
            if not isinstance(dl_row, dict):
                continue
            row_copy = dict(dl_row)
            st_z = _safe_finite_float(row_copy.get("struct_top_z_mm"))
            af_z = _safe_finite_float(row_copy.get("arch_finish_z_mm"))
            if row_copy.get("struct_top_z_mm") is not None and st_z is None:
                row_copy["struct_top_z_mm"] = None
            if row_copy.get("arch_finish_z_mm") is not None and af_z is None:
                row_copy["arch_finish_z_mm"] = None
            # Respect `struct_fill_to_arch_applied`: expected slab top is arch_finish_z_mm (filled level)
            if row_copy.get("struct_fill_to_arch_applied") and af_z is not None:
                row_copy["struct_top_z_mm"] = af_z
            sanitized_dual_levels[str(dl_sid)] = row_copy

    xy_tol = _safe_finite_float(ctx.get("xy_tol_mm"))
    z_tol = _safe_finite_float(ctx.get("z_tol_mm"))
    eff_z_tol = z_tol if (z_tol is not None and z_tol > 0.0) else 50.0
    audit_res = audit_arch_struct_alignment(
        sanitized_elements,
        sanitized_storeys,
        dual_levels=sanitized_dual_levels,
        xy_tol_mm=xy_tol if (xy_tol is not None and xy_tol > 0.0) else 50.0,
        z_tol_mm=eff_z_tol,
        max_review_items=max(5000, len(elements or []) * 2),
    )
    elem_z_top_by_id: dict[str, float] = {}
    for el in sanitized_elements:
        eid_k = str(el.get("element_id") or "")
        zt_v = _safe_finite_float(el.get("z_top_mm"))
        if eid_k and zt_v is not None:
            elem_z_top_by_id[eid_k] = zt_v

    for item in audit_res.get("review_queue") or []:
        code = str(item.get("code") or "")
        if code not in _C3D_AUDIT_CODES:
            continue
        sid = str(item.get("storey_id") or "") or None
        eids = [str(e) for e in (item.get("element_ids") or []) if e]
        # Defense-in-depth: suppress false SLAB_LEVEL_MISMATCH when struct_fill_to_arch_applied matches arch_finish_z_mm
        if code == "SLAB_LEVEL_MISMATCH" and sid and isinstance(sanitized_dual_levels, dict):
            dl_row = sanitized_dual_levels.get(sid)
            if isinstance(dl_row, dict) and dl_row.get("struct_fill_to_arch_applied"):
                expected_z = _safe_finite_float(dl_row.get("arch_finish_z_mm"))
                if expected_z is None:
                    expected_z = _safe_finite_float(dl_row.get("struct_top_z_mm"))
                actual_z = _safe_finite_float(item.get("actual_slab_top_z_mm"))
                if actual_z is None and eids and eids[0] in elem_z_top_by_id:
                    actual_z = elem_z_top_by_id[eids[0]]
                if expected_z is not None and actual_z is not None and abs(actual_z - expected_z) <= eff_z_tol:
                    continue
        sev = str(item.get("severity") or "MEDIUM")
        if sev not in _SEVERITY_RANK:
            sev = "MEDIUM"
        metric = item.get("metric_mm")
        metric_f = float(metric) if metric is not None else None

        req_id: str | None = None
        if code in {"COLUMN_VERTICAL_GAP", "COLUMN_VERTICAL_OVERLAP"}:
            lo_s = item.get("lower_storey") or "?"
            hi_s = item.get("upper_storey") or (sid or "?")
            req_id = f"REQ-COL-CONTINUITY-{lo_s}-{hi_s}"
        elif code in {"SLAB_LEVEL_MISMATCH", "SLAB_BEAM_TOP_OFFSET"} and sid:
            req_id = f"REQ-LEVEL-{sid}"

        _emit(
            code,
            sev,
            sid,
            eids,
            metric_f,
            str(item.get("message") or code),
            req_id=req_id,
        )

    return conflicts


def run_four_family_validators(
    case_ctx: dict[str, Any] | None,
    elements: list[dict[str, Any]],
    storeys: list[dict[str, Any]],
) -> list[ConflictItem]:
    """Run all 4 validator families (`C_axis`, `C_geo`, `C_anno`, `C_3D`) and return sorted conflicts."""
    all_items: list[ConflictItem] = []
    all_items.extend(validate_c_axis(case_ctx))
    all_items.extend(validate_c_geo(elements))
    all_items.extend(validate_c_anno(case_ctx, elements))
    all_items.extend(validate_c_3d(case_ctx, elements, storeys))
    all_items.sort(
        key=lambda c: (
            _SEVERITY_RANK.get(c.severity, 9),
            _FAMILY_RANK.get(c.validator_family, 9),
            c.code,
            str(c.storey_id or ""),
            c.conflict_id,
        )
    )
    return all_items


REQUIRED_BIM_CATEGORIES: tuple[str, ...] = (
    "wall",
    "column",
    "beam",
    "slab",
    "door",
    "window",
    "stair",
    "railing",
)
_CORE_REQUIRED_CATEGORIES: tuple[str, ...] = ("wall", "column", "beam", "slab", "door", "window")


def build_coverage_checklist(
    case_ctx: dict[str, Any] | None,
    elements: list[dict[str, Any]],
    storeys: list[dict[str, Any]],
    held_items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Build symmetric "drawing_expected" vs "model_actual" coverage checklist plus ranked `gaps`
    (`MISSING_STOREY`, `MISSING_CATEGORY`, `HIGH_DEFAULT_SILL_CLUSTER`) and compact `summary`.
    100% deterministic, offline, zero `reference.ifc` access.
    """
    ctx = case_ctx if isinstance(case_ctx, dict) else {}
    views = [v for v in (ctx.get("views") or []) if isinstance(v, dict)]
    frames = ctx.get("frames") if isinstance(ctx.get("frames"), dict) else {}
    struct_info = ctx.get("struct_info") if isinstance(ctx.get("struct_info"), dict) else {}
    opening_schedule = ctx.get("opening_schedule") or {}
    beam_schedule = ctx.get("beam_schedule") or ctx.get("beam_family_sections") or {}
    column_schedule = ctx.get("column_schedule") or {}
    effective_held = list(held_items) if held_items is not None else list(ctx.get("held_items") or [])

    # 1. Determine expected storeys from registered views/frames and storeys table
    storey_order_map: dict[str, int] = {}
    ordered_storey_ids_from_table: list[str] = []
    for idx, st in enumerate(storeys or []):
        if not isinstance(st, dict):
            continue
        sid = str(st.get("storey_id") or "").strip()
        if sid and sid not in storey_order_map:
            storey_order_map[sid] = idx
            ordered_storey_ids_from_table.append(sid)

    registered_storey_ids: list[str] = []
    seen_reg: set[str] = set()
    aligned_view_ids_in_views: set[str] = set()
    floor_views_summary: list[dict[str, Any]] = []
    for v in views:
        vid = str(v.get("view_id") or "").strip()
        is_aligned = bool(vid and vid in frames)
        v_sids = [str(s).strip() for s in (v.get("storey_ids") or ([vid] if vid else [])) if str(s).strip()]
        floor_views_summary.append({
            "view_id": vid,
            "storey_ids": v_sids,
            "is_roof": bool(v.get("is_roof") or vid == "RF"),
            "aligned": is_aligned,
        })
        if is_aligned:
            aligned_view_ids_in_views.add(vid)
            for sid in v_sids:
                if sid not in seen_reg:
                    seen_reg.add(sid)
                    registered_storey_ids.append(sid)

    for vid in frames.keys():
        vid_s = str(vid).strip()
        if vid_s and vid_s not in aligned_view_ids_in_views and vid_s not in seen_reg:
            seen_reg.add(vid_s)
            registered_storey_ids.append(vid_s)

    if registered_storey_ids:
        expected_storey_ids = list(registered_storey_ids)
        for sid in ordered_storey_ids_from_table:
            if sid != "RF" and sid not in seen_reg:
                seen_reg.add(sid)
                expected_storey_ids.append(sid)
    else:
        expected_storey_ids = list(ordered_storey_ids_from_table)

    expected_storey_ids.sort(
        key=lambda s: (
            storey_order_map.get(s, 10_000),
            _storey_canonical_order(s) or (9, 0),
            s,
        )
    )

    beam_plans = [p for p in (struct_info.get("beam_plans") or []) if isinstance(p, dict)]
    col_plans = [p for p in (struct_info.get("column_plans") or []) if isinstance(p, dict)]
    found_plans = [p for p in (struct_info.get("foundation_plans") or []) if isinstance(p, dict)]

    drawing_expected = {
        "case_id": ctx.get("case_id"),
        "expected_storey_ids": expected_storey_ids,
        "floor_views": floor_views_summary,
        "aligned_view_ids": sorted(str(k) for k in frames.keys()),
        "struct_views": {
            "beam_plan_count": len(beam_plans),
            "column_plan_count": len(col_plans),
            "foundation_plan_count": len(found_plans),
            "beam_plan_storeys": sorted({
                str(s) for p in beam_plans for s in (p.get("target_storey_ids") or []) if s
            }),
            "column_plan_storeys": sorted({
                str(s) for p in col_plans for s in (p.get("target_storey_ids") or []) if s
            }),
        },
        "opening_schedule_count": len(opening_schedule) if isinstance(opening_schedule, (dict, list)) else 0,
        "beam_schedule_count": len(beam_schedule) if isinstance(beam_schedule, (dict, list)) else 0,
        "column_schedule_count": len(column_schedule) if isinstance(column_schedule, (dict, list)) else 0,
        "required_categories": list(REQUIRED_BIM_CATEGORIES),
    }

    # 2. Aggregate model_actual across storey x 8 categories + default sill clusters
    by_storey_counts: dict[str, dict[str, int]] = {
        sid: {cat: 0 for cat in REQUIRED_BIM_CATEGORIES} | {"total": 0, "default_sill_count": 0}
        for sid in expected_storey_ids
    }
    by_category_counts: dict[str, int] = {cat: 0 for cat in REQUIRED_BIM_CATEGORIES}
    default_sill_clusters: dict[tuple[str, str], list[str]] = defaultdict(list)
    default_sill_total = 0

    for el in elements or []:
        if not isinstance(el, dict):
            continue
        sid = str(el.get("storey_id") or "UNKNOWN").strip() or "UNKNOWN"
        cat = str(el.get("category") or "").strip().lower()
        eid = str(el.get("element_id") or "")
        row = by_storey_counts.setdefault(
            sid,
            {c: 0 for c in REQUIRED_BIM_CATEGORIES} | {"total": 0, "default_sill_count": 0},
        )
        row["total"] += 1
        if cat in by_category_counts:
            row[cat] += 1
            by_category_counts[cat] += 1
        if is_opening_default_sill(el):
            default_sill_total += 1
            row["default_sill_count"] += 1
            prov = el.get("provenance") if isinstance(el.get("provenance"), dict) else {}
            raw_mark = el.get("code") or prov.get("code") or el.get("mark") or prov.get("mark") or "UNMARKED"
            mark = str(raw_mark).replace(" ", "").strip().upper() or "UNMARKED"
            default_sill_clusters[(sid, mark)].append(eid or f"anon-{default_sill_total}")

    actual_storey_ids = sorted(
        [sid for sid, row in by_storey_counts.items() if row["total"] > 0],
        key=lambda s: (storey_order_map.get(s, 10_000), _storey_canonical_order(s) or (9, 0), s),
    )

    model_actual = {
        "total_elements": sum(row["total"] for row in by_storey_counts.values()),
        "actual_storey_ids": actual_storey_ids,
        "by_category": by_category_counts,
        "by_storey": by_storey_counts,
        "default_sill_count": default_sill_total,
        "default_sill_clusters": [
            {
                "storey_id": sid,
                "mark": mark,
                "count": len(eids),
                "element_ids": sorted(eids),
            }
            for (sid, mark), eids in sorted(
                default_sill_clusters.items(),
                key=lambda kv: (-len(kv[1]), kv[0][0], kv[0][1]),
            )
        ],
        "held_count": len(effective_held),
    }

    # 3. Compute ranked gaps
    gaps: list[dict[str, Any]] = []
    missing_storey_ids: list[str] = []
    nonempty_avg = (
        max(1, int(round(model_actual["total_elements"] / max(1, len(actual_storey_ids)))))
        if actual_storey_ids
        else 1
    )

    for sid in expected_storey_ids:
        if by_storey_counts.get(sid, {}).get("total", 0) == 0:
            missing_storey_ids.append(sid)
            gaps.append({
                "gap_type": "MISSING_STOREY",
                "severity": "HIGH",
                "storey_id": sid,
                "category": None,
                "affected_count": nonempty_avg,
                "element_ids": [],
                "message": f"Expected/registered storey {sid} has 0 exported elements in model_actual",
            })

    non_roof_expected = [s for s in expected_storey_ids if s.upper() not in {"RF", "ROOF"}]
    cats_to_check = list(_CORE_REQUIRED_CATEGORIES)
    if len(non_roof_expected) >= 2:
        cats_to_check.extend(["stair", "railing"])

    missing_cat_names: list[str] = []
    for cat in cats_to_check:
        if by_category_counts.get(cat, 0) == 0:
            missing_cat_names.append(cat)
            sev = "HIGH" if cat in {"wall", "column", "beam", "slab"} else ("MEDIUM" if cat in {"door", "window"} else "LOW")
            gaps.append({
                "gap_type": "MISSING_CATEGORY",
                "severity": sev,
                "storey_id": None,
                "category": cat,
                "affected_count": max(1, len(non_roof_expected) or len(expected_storey_ids)),
                "element_ids": [],
                "message": f"Category '{cat}' has 0 exported elements across the model",
            })

    for (sid, mark), eids in default_sill_clusters.items():
        if not eids:
            continue
        gaps.append({
            "gap_type": "HIGH_DEFAULT_SILL_CLUSTER",
            "severity": "HIGH" if len(eids) >= 5 else "MEDIUM",
            "storey_id": sid,
            "category": "window",
            "mark": mark,
            "affected_count": len(eids),
            "element_ids": sorted(eids),
            "message": f"Storey {sid} mark {mark} has {len(eids)} window(s) relying on default 900 mm sill",
        })

    gaps.sort(
        key=lambda g: (
            -int(g.get("affected_count", 0)),
            str(g.get("gap_type") or ""),
            str(g.get("storey_id") or ""),
            str(g.get("category") or ""),
            str(g.get("mark") or ""),
        )
    )

    summary = {
        "expected_storeys": len(expected_storey_ids),
        "actual_storeys": len(actual_storey_ids),
        "missing_storeys": len(missing_storey_ids),
        "missing_categories": len(missing_cat_names),
        "default_sill_count": default_sill_total,
        "gap_count": len(gaps),
    }

    return {
        "case_id": ctx.get("case_id"),
        "drawing_expected": drawing_expected,
        "model_actual": model_actual,
        "missing_storey_ids": missing_storey_ids,
        "missing_category_names": missing_cat_names,
        "gaps": gaps,
        "summary": summary,
    }


_FOUNDATION_LAYER_RE = re.compile(
    r"(基础|承台|独基|条基|筏板|FOOT|FOUND|PILECAP|(?:^|[-_])(?:CT|DJ|JC|TJ|ZCT)(?:$|[-_]))",
    re.IGNORECASE,
)
_FOUNDATION_LAYER_SKIP_RE = re.compile(
    r"(TEXT|DIM|REIN|LABEL|HATCH|文字|标注|说明|填充|垫层|图签|图框|目录|基础梁|承台梁|地梁|插筋|拉梁)",
    re.IGNORECASE,
)
_FOUNDATION_BEAM_OR_REBAR_TEXT_RE = re.compile(r"(基础梁|承台梁|地梁|插筋|拉梁)")
_FOUNDATION_NOTE_OR_INDEX_LAYER_RE = re.compile(
    r"(图签|目录|图框|说明|详图)",
    re.IGNORECASE,
)
_COLUMN_RANGE_LABEL_RE = re.compile(r"(?:承台顶|基础顶)\s*[~～\-至]")
_FOUNDATION_MARK_LABEL_RE = re.compile(
    r"(?<![A-Za-z0-9])((?:ZCT|CT|DJ|JC|TJ)-?\d+[A-Za-z]?)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_FOUNDATION_SHORT_KW_RE = re.compile(r"(承台|独基|独立基础|条基|条形基础|筏板)")
_FOUNDATION_NAME_HINT_RE = re.compile(
    r"(?:^FT[-_]|BASESLAB|RAFT|FOOTING|FOUNDATION|基础|筏板|承台|独基|条基)",
    re.IGNORECASE,
)
_FOUNDATION_SOURCE_TYPES = frozenset({
    "struct_foundation_poly",
    "struct_stepped_foundation",
    "struct_raft_foundation",
    "column_pad_footing_auto",
})
_FOUNDATION_GEOM_TYPES = frozenset({"LWPOLYLINE", "POLYLINE", "LINE", "CIRCLE", "INSERT", "HATCH"})


def _resolve_storey_elev_map(storey_elev_map: Any) -> dict[str, float]:
    """Normalize dict-of-dicts, dict-of-floats, or list-of-dicts to `{storey_id: elev_mm}`."""
    elev_by_sid: dict[str, float] = {}
    if isinstance(storey_elev_map, dict):
        for raw_sid, val in storey_elev_map.items():
            sid = str(raw_sid or "").strip()
            if not sid:
                continue
            elev = _safe_finite_float(val.get("z_bottom_mm")) if isinstance(val, dict) else _safe_finite_float(val)
            if isinstance(val, dict) and elev is None:
                elev = _safe_finite_float(val.get("elevation_mm"))
            if elev is not None:
                elev_by_sid[sid] = float(elev)
    elif isinstance(storey_elev_map, list):
        for row in storey_elev_map:
            if not isinstance(row, dict):
                continue
            sid = str(row.get("storey_id") or "").strip()
            elev = _safe_finite_float(row.get("z_bottom_mm"))
            if elev is None:
                elev = _safe_finite_float(row.get("elevation_mm"))
            if sid and elev is not None:
                elev_by_sid[sid] = float(elev)
    return elev_by_sid


def _resolve_lowest_storey(storey_elev_map: Any) -> tuple[str | None, float | None]:
    """Extract `(lowest_storey_id, lowest_elev_mm)` from dict-of-dicts, dict-of-floats, or list-of-dicts."""
    elev_by_sid = _resolve_storey_elev_map(storey_elev_map)
    if not elev_by_sid:
        return None, None
    candidates = [(elev, sid) for sid, elev in elev_by_sid.items()]
    candidates.sort(key=lambda item: (item[0], _storey_canonical_order(item[1]) or (9, 0), item[1]))
    return candidates[0][1], float(candidates[0][0])


def _is_foundation_element(el: dict[str, Any]) -> bool:
    ifc_cls = str(el.get("ifc_class") or "").strip().upper()
    predef = str(el.get("predefined_type") or "").strip().upper()
    cat = str(el.get("category") or "").strip().lower()
    return ifc_cls == "IFCFOOTING" or predef == "BASESLAB" or cat == "footing"


def _storey_rel_to_lowest(storey_id: str, lowest_storey_id: str) -> int | None:
    """Return `-1` if strictly below lowest, `0` if same, `+1` if strictly above, else `None`."""
    su = str(storey_id or "").strip().upper()
    lu = str(lowest_storey_id or "").strip().upper()
    if not su or not lu:
        return None
    if su == lu:
        return 0
    if su in {"FDN", "FOUND", "FOUNDATION", "BASE"} and lu not in {"FDN", "FOUND", "FOUNDATION", "BASE"}:
        return -1
    if lu in {"FDN", "FOUND", "FOUNDATION", "BASE"} and su not in {"FDN", "FOUND", "FOUNDATION", "BASE"}:
        return 1
    sr = _storey_canonical_order(su)
    lr = _storey_canonical_order(lu)
    if sr is not None and lr is not None:
        return -1 if sr < lr else (1 if sr > lr else 0)
    return None


def _entity_xy_with_xf(ent, ox: float, oy: float, sx: float, sy: float, cos_a: float, sin_a: float) -> tuple[float, float] | None:
    """Best-effort 2D world anchor for foundation geometry/text spatial co-occurrence."""
    et = ent.dxftype()
    lx: float | None = None
    ly: float | None = None
    try:
        if et in ("TEXT", "MTEXT"):
            from cad2bim.views.dxf_utils import get_text_anchor_xy
            lx, ly = get_text_anchor_xy(ent)
        elif et == "LWPOLYLINE":
            pts = list(ent.get_points("xy"))
            if pts:
                lx = sum(float(p[0]) for p in pts) / len(pts)
                ly = sum(float(p[1]) for p in pts) / len(pts)
        elif et == "POLYLINE":
            pts = [(float(v.dxf.location.x), float(v.dxf.location.y)) for v in ent.vertices]
            if pts:
                lx = sum(p[0] for p in pts) / len(pts)
                ly = sum(p[1] for p in pts) / len(pts)
        elif et == "LINE":
            s, e = ent.dxf.start, ent.dxf.end
            lx = 0.5 * (float(s.x) + float(e.x))
            ly = 0.5 * (float(s.y) + float(e.y))
        elif et == "CIRCLE":
            c = ent.dxf.center
            lx, ly = float(c.x), float(c.y)
        elif et == "INSERT":
            ins = ent.dxf.insert
            lx, ly = float(ins.x), float(ins.y)
        elif et == "HATCH":
            xs: list[float] = []
            ys: list[float] = []
            for path in ent.paths:
                if hasattr(path, "vertices") and path.vertices:
                    for v in path.vertices:
                        xs.append(float(v[0]))
                        ys.append(float(v[1]))
                elif hasattr(path, "edges") and path.edges:
                    for ed in path.edges:
                        if hasattr(ed, "start"):
                            xs.append(float(ed.start[0]))
                            ys.append(float(ed.start[1]))
                        elif hasattr(ed, "center"):
                            xs.append(float(ed.center[0]))
                            ys.append(float(ed.center[1]))
            if xs and ys:
                lx = sum(xs) / len(xs)
                ly = sum(ys) / len(ys)
    except Exception:
        return None
    if lx is None or ly is None or not (math.isfinite(lx) and math.isfinite(ly)):
        return None
    rx = lx * sx
    ry = ly * sy
    wx = ox + rx * cos_a - ry * sin_a
    wy = oy + rx * sin_a + ry * cos_a
    return (wx, wy) if (math.isfinite(wx) and math.isfinite(wy)) else None


def _is_closed_or_insert_geom(ent) -> bool:
    et = ent.dxftype()
    if et in ("INSERT", "CIRCLE", "HATCH"):
        return True
    if et == "LWPOLYLINE":
        try:
            if bool(ent.closed):
                return True
            pts = list(ent.get_points("xy"))
            return len(pts) >= 4 and math.hypot(float(pts[0][0]) - float(pts[-1][0]), float(pts[0][1]) - float(pts[-1][1])) <= 10.0
        except Exception:
            return False
    if et == "POLYLINE":
        try:
            if bool(getattr(ent, "is_closed", False)):
                return True
            pts = [(float(v.dxf.location.x), float(v.dxf.location.y)) for v in ent.vertices]
            return len(pts) >= 4 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 10.0
        except Exception:
            return False
    return False


def _scan_dxf_foundation_evidence(doc_struct) -> tuple[int, int, int, int, bool]:
    """
    Scan `doc_struct` modelspace + non-anonymous referenced INSERT blocks (depth <= 3)
    for genuine foundation geometry layers and footing labels/marks, inheriting parent
    INSERT layer onto child entities on layer `"0"` and requiring spatial co-occurrence
    within `15000 mm` before flagging `has_spatial_pair=True`.
    Returns `(layer_hits, mark_hits, short_kw_hits, note_kw_hits, has_spatial_pair)`.
    """
    if doc_struct is None:
        return 0, 0, 0, 0, False
    from cad2bim.views.dxf_utils import decode_layer_name, get_text_content

    layer_hits = 0
    mark_hits = 0
    short_kw_hits = 0
    note_kw_hits = 0
    geom_pts: list[tuple[float, float, bool]] = []
    kw_pts: list[tuple[float, float]] = []
    visited_blocks: set[str] = set()

    def _walk(
        container,
        depth: int,
        inherited_layer: str,
        ox: float,
        oy: float,
        sx: float,
        sy: float,
        cos_a: float,
        sin_a: float,
    ) -> None:
        nonlocal layer_hits, mark_hits, short_kw_hits, note_kw_hits
        for ent in container:
            et = ent.dxftype()
            try:
                raw_ly = str(ent.dxf.get("layer", "") or "")
            except Exception:
                raw_ly = ""
            eff_raw_ly = inherited_layer if (not raw_ly or raw_ly == "0") and inherited_layer else raw_ly
            dec_ly = decode_layer_name(eff_raw_ly)
            if et in _FOUNDATION_GEOM_TYPES:
                if _FOUNDATION_LAYER_RE.search(dec_ly) and not _FOUNDATION_LAYER_SKIP_RE.search(dec_ly):
                    layer_hits += 1
                    pt = _entity_xy_with_xf(ent, ox, oy, sx, sy, cos_a, sin_a)
                    if pt is not None:
                        geom_pts.append((pt[0], pt[1], _is_closed_or_insert_geom(ent)))
            if et in ("TEXT", "MTEXT"):
                txt = get_text_content(ent)
                if not txt:
                    continue
                is_note_or_idx = bool(_FOUNDATION_NOTE_OR_INDEX_LAYER_RE.search(dec_ly))
                is_beam_or_rebar = bool(_FOUNDATION_BEAM_OR_REBAR_TEXT_RE.search(txt))
                if not is_note_or_idx:
                    m_marks = _FOUNDATION_MARK_LABEL_RE.findall(txt)
                    matched_here = False
                    if m_marks:
                        mark_hits += len(m_marks)
                        matched_here = True
                    if (
                        len(txt) <= 24
                        and _FOUNDATION_SHORT_KW_RE.search(txt)
                        and not _COLUMN_RANGE_LABEL_RE.search(txt)
                        and not is_beam_or_rebar
                    ):
                        short_kw_hits += 1
                        matched_here = True
                    elif _FOUNDATION_SHORT_KW_RE.search(txt):
                        note_kw_hits += 1
                    if matched_here:
                        pt = _entity_xy_with_xf(ent, ox, oy, sx, sy, cos_a, sin_a)
                        if pt is not None:
                            kw_pts.append(pt)
                elif _FOUNDATION_SHORT_KW_RE.search(txt):
                    note_kw_hits += 1
            if et == "INSERT" and depth < 3:
                try:
                    bname = str(ent.dxf.get("name", "") or "")
                except Exception:
                    bname = ""
                if not bname or bname.startswith("*") or bname in visited_blocks:
                    continue
                visited_blocks.add(bname)
                try:
                    blk = doc_struct.blocks.get(bname)
                except Exception:
                    blk = None
                if blk is not None:
                    try:
                        ins = ent.dxf.insert
                        ix, iy = float(ins.x), float(ins.y)
                        cx_s = float(ent.dxf.get("xscale", 1.0) or 1.0)
                        cy_s = float(ent.dxf.get("yscale", 1.0) or 1.0)
                        rot_r = math.radians(float(ent.dxf.get("rotation", 0.0) or 0.0))
                    except Exception:
                        ix, iy, cx_s, cy_s, rot_r = 0.0, 0.0, 1.0, 1.0, 0.0
                    c_rot, s_rot = math.cos(rot_r), math.sin(rot_r)
                    n_ox = ox + (ix * sx) * cos_a - (iy * sy) * sin_a
                    n_oy = oy + (ix * sx) * sin_a + (iy * sy) * cos_a
                    n_cos = cos_a * c_rot - sin_a * s_rot
                    n_sin = sin_a * c_rot + cos_a * s_rot
                    _walk(blk, depth + 1, eff_raw_ly, n_ox, n_oy, sx * cx_s, sy * cy_s, n_cos, n_sin)

    _walk(doc_struct.modelspace(), 0, "", 0.0, 0.0, 1.0, 1.0, 1.0, 0.0)

    has_spatial_pair = False
    if geom_pts and kw_pts:
        radius = 15000.0
        g_tree = STRtree([Point(gx, gy) for gx, gy, _ in geom_pts])
        for kx, ky in kw_pts:
            kpt = Point(kx, ky)
            probe = kpt.buffer(radius)
            near_closed = 0
            near_total = 0
            for gi in g_tree.query(probe):
                gx, gy, is_ci = geom_pts[int(gi)]
                if math.hypot(gx - kx, gy - ky) <= radius:
                    near_total += 1
                    if is_ci:
                        near_closed += 1
                    if near_closed >= 1 or near_total >= 2:
                        has_spatial_pair = True
                        break
            if has_spatial_pair:
                break

    return layer_hits, mark_hits, short_kw_hits, note_kw_hits, has_spatial_pair


def classify_foundation_gap(
    doc_struct,
    struct_info: dict[str, Any] | None,
    elements: list[dict[str, Any]] | None,
    storey_elev_map: dict[str, Any] | list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """
    Diagnose why a model appears to lack foundation coverage using purely input DXF,
    `struct_info`, exported `elements`, and `storey_elev_map` (zero `reference.ifc` reads).
    """
    sinfo = struct_info if isinstance(struct_info, dict) else {}
    elems = [e for e in (elements or []) if isinstance(e, dict)]
    elev_by_sid = _resolve_storey_elev_map(storey_elev_map)
    lowest_sid, lowest_elev = _resolve_lowest_storey(storey_elev_map)
    notes: list[str] = []

    found_plans = [p for p in (sinfo.get("foundation_plans") or []) if isinstance(p, dict)]
    dxf_found_plan_count = len(found_plans)
    layer_hits, mark_hits, short_kw_hits, note_kw_hits, has_spatial_pair = _scan_dxf_foundation_evidence(doc_struct)
    dxf_footing_keyword_hits = mark_hits + short_kw_hits

    if mark_hits:
        notes.append(f"dxf_footing_mark_hits={mark_hits}")
    if short_kw_hits:
        notes.append(f"dxf_short_footing_label_hits={short_kw_hits}")
    if note_kw_hits and dxf_footing_keyword_hits == 0:
        notes.append(f"ignored_{note_kw_hits}_index_or_prose_keyword_mentions")
    if layer_hits > 0 and dxf_footing_keyword_hits > 0 and not has_spatial_pair:
        notes.append("dxf_footing_layer_and_label_not_spatially_colocated")

    held_found_views = [
        h for h in (sinfo.get("held_views") or [])
        if isinstance(h, dict)
        and any(
            kw in " ".join(str(t) for t in ((h.get("evidence_summary") or {}).get("titles") or []))
            for kw in ("基础", "承台", "独基", "筏板", "桩")
        )
    ]
    if held_found_views:
        notes.append(f"held_views_with_foundation_titles={len(held_found_views)}")

    # 1. Explicit foundation elements (`IfcFooting`, `BASESLAB`, or `category == "footing"`)
    footings = [el for el in elems if _is_foundation_element(el)]
    footing_count_total = len(footings)
    footing_storeys_seen = sorted({str(el.get("storey_id") or "").strip() for el in footings if str(el.get("storey_id") or "").strip()})
    footing_count_on_lowest = 0
    for el in footings:
        sid = str(el.get("storey_id") or "").strip()
        zt = _safe_finite_float(el.get("z_top_mm"))
        elev_ok = lowest_elev is None or zt is None or zt <= lowest_elev + 100.0
        rel = _storey_rel_to_lowest(sid, lowest_sid) if lowest_sid else 0
        if rel is not None:
            storey_ok = rel <= 0
        elif sid in elev_by_sid and lowest_elev is not None:
            storey_ok = elev_by_sid[sid] <= lowest_elev + 100.0
        elif lowest_elev is not None and zt is not None:
            storey_ok = zt <= lowest_elev + 100.0
        else:
            storey_ok = lowest_sid is None
        if storey_ok and elev_ok:
            footing_count_on_lowest += 1

    misassigned_footing_count = footing_count_total - footing_count_on_lowest
    diagnosis: str
    if footing_count_total > 0:
        if footing_count_on_lowest > 0:
            diagnosis = "supported"
            notes.append(f"{footing_count_on_lowest}/{footing_count_total} foundation element(s) on/below lowest storey")
            if misassigned_footing_count > 0:
                notes.append(f"misassigned_footing_count={misassigned_footing_count}")
        else:
            diagnosis = "wrong_storey_assignment"
            z_tops = sorted({round(zt, 1) for el in footings if (zt := _safe_finite_float(el.get("z_top_mm"))) is not None})
            notes.append(
                f"found {footing_count_total} foundation element(s) on {footing_storeys_seen} "
                f"(z_top_mm={z_tops[:5]}) vs lowest={lowest_sid} ({lowest_elev} mm)"
            )
    else:
        # 2. Check for unlabeled valid foundation slabs (`false_alarm_checker`)
        unlabeled_hits: list[str] = []
        if lowest_elev is not None:
            for el in elems:
                cat = str(el.get("category") or "").strip().lower()
                ifc_cls = str(el.get("ifc_class") or "").strip().upper()
                if cat != "slab" and ifc_cls != "IFCSLAB":
                    continue
                zt = _safe_finite_float(el.get("z_top_mm"))
                if zt is None or zt > lowest_elev + 100.0:
                    continue
                sid = str(el.get("storey_id") or "").strip()
                rel = _storey_rel_to_lowest(sid, lowest_sid) if lowest_sid else None
                prov = el.get("provenance") if isinstance(el.get("provenance"), dict) else {}
                src_type = str(prov.get("source_type") or "").strip().lower()
                eid_name = f"{el.get('element_id') or ''} {el.get('name') or ''}"
                has_hint = src_type in _FOUNDATION_SOURCE_TYPES or bool(_FOUNDATION_NAME_HINT_RE.search(eid_name))
                if rel is not None:
                    is_strictly_below_storey = rel < 0
                elif sid in elev_by_sid:
                    is_strictly_below_storey = elev_by_sid[sid] < lowest_elev - 100.0
                else:
                    is_strictly_below_storey = False
                is_subterranean_slab = zt < lowest_elev - 500.0
                if has_hint or is_strictly_below_storey or is_subterranean_slab:
                    unlabeled_hits.append(f"{el.get('element_id') or '?'}@{sid}(z_top={zt:.1f})")
        if unlabeled_hits:
            diagnosis = "false_alarm_checker"
            notes.append(f"unlabeled foundation-like slab(s) <= lowest+100mm: {unlabeled_hits[:6]}")
        elif dxf_found_plan_count > 0 or has_spatial_pair:
            diagnosis = "undetected_footing"
            if dxf_found_plan_count > 0:
                notes.append(f"foundation_plans={dxf_found_plan_count} present in struct_info")
            if has_spatial_pair:
                notes.append(f"dxf has {layer_hits} footing layer entity hit(s) and {dxf_footing_keyword_hits} colocated footing label hit(s)")
        else:
            diagnosis = "missing_in_dxf"
            notes.append("zero foundation elements, zero aligned foundation plans, and no colocated footing layer+label pair in DXF")

    return {
        "diagnosis": diagnosis,
        "evidence": {
            "footing_count_total": footing_count_total,
            "footing_count_on_lowest": footing_count_on_lowest,
            "lowest_storey_id": lowest_sid,
            "lowest_elev_mm": lowest_elev,
            "dxf_found_plan_count": dxf_found_plan_count,
            "dxf_footing_keyword_hits": dxf_footing_keyword_hits,
            "dxf_footing_layer_hits": layer_hits,
            "footing_storeys_seen": footing_storeys_seen,
            "notes": notes,
        },
    }
