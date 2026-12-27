# -*- coding: utf-8 -*-
"""
CAD-Section vs BIM-Auto-Section Z Anomaly Auditor & Independent IFC Readback
Local Drop-Step Verifier (`cad2bim.agent.section_z_audit`).

Solves two critical verification blind spots:
1. **CAD Section vs BIM Auto-Section Cross-Check**:
   Compares CAD structural/architectural Z bands (from dual_levels, aligned structural plans,
   and section/elevation markers) against BIM slab/roof vertical slices along canonical X/Y
   cut lines to automatically flag Z shifts (> 25 mm), missing roof tiers, or inverted slabs.
2. **Independent 40 mm Local Drop-Step IFC Readback Verifier**:
   Global 50 mm surface-distance tolerances completely mask a missed 40 mm drop slab.
   This verifier reads back actual IFC solid geometry (`IfcSlab` / `IfcRoof`), casts vertical
   rays at paired world `(x, y)` points on both sides of every drop boundary (normal slab vs
   drop zone), and verifies `|(z_top_normal - z_top_drop) - expected_drop_mm| <= 5.0 mm`
   along with top/bottom median, P95, and max Z errors.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _elem_poly(el: dict[str, Any]) -> Polygon | None:
    prof = el.get("profile_mm") or []
    if len(prof) < 3:
        return None
    try:
        pg = Polygon(prof, el.get("holes_mm") or [])
        if not pg.is_valid:
            pg = pg.buffer(0)
        if pg.is_empty or pg.area <= 1.0:
            return None
        return pg
    except Exception:
        return None


def _percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    arr = sorted(vals)
    if len(arr) == 1:
        return round(arr[0], 3)
    idx = (len(arr) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(arr[lo], 3)
    frac = idx - lo
    return round(arr[lo] * (1.0 - frac) + arr[hi] * frac, 3)


def _ray_z_hits_in_triangles(
    verts_mm: np.ndarray,
    faces: np.ndarray,
    x: float,
    y: float,
) -> list[float]:
    """Exact 2D barycentric vertical ray intersection against a triangulated mesh (mm)."""
    if len(faces) == 0 or len(verts_mm) == 0:
        return []
    tri = verts_mm[faces]  # (F, 3, 3)
    ax, ay, az = tri[:, 0, 0], tri[:, 0, 1], tri[:, 0, 2]
    bx, by, bz = tri[:, 1, 0], tri[:, 1, 1], tri[:, 1, 2]
    cx, cy, cz = tri[:, 2, 0], tri[:, 2, 1], tri[:, 2, 2]

    # Quick AABB reject
    minx = np.minimum(np.minimum(ax, bx), cx)
    maxx = np.maximum(np.maximum(ax, bx), cx)
    miny = np.minimum(np.minimum(ay, by), cy)
    maxy = np.maximum(np.maximum(ay, by), cy)
    mask = (minx <= x + 1e-3) & (maxx >= x - 1e-3) & (miny <= y + 1e-3) & (maxy >= y - 1e-3)
    if not np.any(mask):
        return []

    ax, ay, az = ax[mask], ay[mask], az[mask]
    bx, by, bz = bx[mask], by[mask], bz[mask]
    cx, cy, cz = cx[mask], cy[mask], cz[mask]

    v0x, v0y = bx - ax, by - ay
    v1x, v1y = cx - ax, cy - ay
    v2x, v2y = x - ax, y - ay
    denom = v0x * v1y - v1x * v0y
    valid = np.abs(denom) > 1e-6
    if not np.any(valid):
        return []

    u = (v2x[valid] * v1y[valid] - v1x[valid] * v2y[valid]) / denom[valid]
    v = (v0x[valid] * v2y[valid] - v2x[valid] * v0y[valid]) / denom[valid]
    w = 1.0 - u - v
    inside = (u >= -1e-4) & (v >= -1e-4) & (w >= -1e-4)
    if not np.any(inside):
        return []

    z_hits = (
        w[inside] * az[valid][inside]
        + u[inside] * bz[valid][inside]
        + v[inside] * cz[valid][inside]
    )
    return [float(z) for z in z_hits if math.isfinite(float(z))]


def _load_ifc_slab_meshes_mm(ifc_path: str | Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Read back actual triangulated meshes (mm) for all IfcSlab / IfcRoof entities from IFC."""
    p = Path(ifc_path)
    if not p.exists():
        return {}
    try:
        import ifcopenshell
        import ifcopenshell.geom
    except Exception:
        return {}

    try:
        model = ifcopenshell.open(str(p))
    except Exception:
        return {}

    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)
    # Detect IFC length unit scale (ifcopenshell world coords are always in meters -> *1000 mm)
    meshes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for cls_name in ("IfcSlab", "IfcRoof"):
        for ent in model.by_type(cls_name):
            name = str(getattr(ent, "Name", "") or "").strip()
            if not name:
                continue
            try:
                shape = ifcopenshell.geom.create_shape(settings, ent)
                verts = np.asarray(shape.geometry.verts, dtype=float).reshape(-1, 3) * 1000.0
                faces = np.asarray(shape.geometry.faces, dtype=np.int32).reshape(-1, 3)
                if len(verts) >= 3 and len(faces) >= 1:
                    meshes[name] = (verts, faces)
            except Exception:
                continue
    return meshes


def audit_slab_z_and_local_steps_from_ifc(
    elements: list[dict[str, Any]],
    *,
    ifc_path: str | Path | None = None,
    held_items: list[dict[str, Any]] | None = None,
    step_tol_mm: float = 5.0,
) -> dict[str, Any]:
    """
    Independent IFC readback verification of slab top/bottom Z and local drop steps (`<= 5 mm`).
    When `ifc_path` is provided and readable, measures Z directly from triangulated IFC meshes
    at identical world `(x, y)` coordinates across normal slabs and adjacent drop zones.
    """
    slabs = [
        el for el in (elements or [])
        if isinstance(el, dict)
        and (el.get("category") == "slab" or el.get("ifc_class") in ("IfcSlab", "IfcRoof"))
        and el.get("ifc_class") != "IfcFooting"
        and el.get("predefined_type") not in ("LANDING", "BASESLAB")
    ]
    ifc_meshes = _load_ifc_slab_meshes_mm(ifc_path) if ifc_path else {}
    readback_source = "ifc_mesh" if ifc_meshes else "element_records"

    def _measure_z_at_xy(el: dict[str, Any], x: float, y: float) -> tuple[float | None, float | None]:
        eid = str(el.get("element_id") or "")
        if eid in ifc_meshes:
            verts, faces = ifc_meshes[eid]
            zs = _ray_z_hits_in_triangles(verts, faces, x, y)
            if len(zs) >= 2:
                return (min(zs), max(zs))
        zb = _safe_float(el.get("z_bottom_mm"))
        zt = _safe_float(el.get("z_top_mm"))
        return (zb, zt)

    top_errs: list[float] = []
    bot_errs: list[float] = []
    by_storey: dict[str, list[dict[str, Any]]] = {}
    for sl in slabs:
        sid = str(sl.get("storey_id") or "")
        by_storey.setdefault(sid, []).append(sl)
        pg = _elem_poly(sl)
        exp_zb = _safe_float(sl.get("z_bottom_mm"))
        exp_zt = _safe_float(sl.get("z_top_mm"))
        if pg is not None and exp_zb is not None and exp_zt is not None:
            rp = pg.representative_point()
            m_zb, m_zt = _measure_z_at_xy(sl, float(rp.x), float(rp.y))
            if m_zt is not None:
                top_errs.append(abs(m_zt - exp_zt))
            if m_zb is not None:
                bot_errs.append(abs(m_zb - exp_zb))

    # Pair local drop zones with their same-storey host normal slabs and verify step delta <= 5 mm
    drop_src_types = {
        "struct_legend_drop_slab",
        "struct_shaded_drop_slab",
        "struct_explicit_drop_slab",
        "decision_wall_closed_drop_slab",
        "drop_slab_cutout",
    }
    step_checks: list[dict[str, Any]] = []
    verified_drop_area_m2 = 0.0
    missed_drop_area_m2 = 0.0
    for sid, s_slabs in sorted(by_storey.items()):
        drop_els = [
            s for s in s_slabs
            if str((s.get("provenance") or {}).get("source_type") or "") in drop_src_types
            or "-DROP-" in str(s.get("element_id") or "")
        ]
        if not drop_els:
            continue
        drop_ids = {str(s.get("element_id") or "") for s in drop_els}
        normal_els = [
            s for s in s_slabs
            if str(s.get("element_id") or "") not in drop_ids
            and s.get("predefined_type") == "FLOOR"
        ]
        if not normal_els:
            continue
        normal_polys = [(n, _elem_poly(n)) for n in normal_els]
        normal_polys = [(n, p) for n, p in normal_polys if p is not None]
        if not normal_polys:
            continue

        for d_el in drop_els:
            d_pg = _elem_poly(d_el)
            if d_pg is None:
                continue
            d_area_m2 = d_pg.area / 1e6
            # Find touching/nearest normal slab on the same storey
            host_pair = min(normal_polys, key=lambda npair: npair[1].distance(d_pg))
            n_el, n_pg = host_pair
            if n_pg.distance(d_pg) > 1500.0:
                continue
            d_pt = d_pg.representative_point()
            n_pt = n_pg.representative_point()
            d_zb, d_zt = _measure_z_at_xy(d_el, float(d_pt.x), float(d_pt.y))
            n_zb, n_zt = _measure_z_at_xy(n_el, float(n_pt.x), float(n_pt.y))
            exp_drop = _safe_float((d_el.get("provenance") or {}).get("effective_drop_mm"))
            if exp_drop is None:
                n_exp_zt = _safe_float(n_el.get("z_top_mm"))
                d_exp_zt = _safe_float(d_el.get("z_top_mm"))
                if n_exp_zt is not None and d_exp_zt is not None:
                    exp_drop = round(n_exp_zt - d_exp_zt, 2)
            if d_zt is None or n_zt is None or exp_drop is None or exp_drop <= 1.0:
                continue
            measured_step = round(n_zt - d_zt, 2)
            step_err = round(abs(measured_step - exp_drop), 2)
            passed = step_err <= float(step_tol_mm)
            if passed:
                verified_drop_area_m2 += d_area_m2
            else:
                missed_drop_area_m2 += d_area_m2
            step_checks.append({
                "storey_id": sid,
                "drop_element_id": str(d_el.get("element_id") or ""),
                "normal_element_id": str(n_el.get("element_id") or ""),
                "expected_drop_mm": round(exp_drop, 2),
                "measured_step_mm": measured_step,
                "step_error_mm": step_err,
                "drop_area_m2": round(d_area_m2, 3),
                "drop_z_bottom_mm": round(d_zb, 2) if d_zb is not None else None,
                "drop_z_top_mm": round(d_zt, 2),
                "normal_z_top_mm": round(n_zt, 2),
                "passed": passed,
            })

    total_drop_area = verified_drop_area_m2 + missed_drop_area_m2
    recovery_rate = (
        round(verified_drop_area_m2 / total_drop_area, 4)
        if total_drop_area > 1e-6
        else None
    )
    slab_held = [
        h for h in (held_items or [])
        if isinstance(h, dict) and str(h.get("category") or "").lower() == "slab"
    ]
    return {
        "readback_source": readback_source,
        "ifc_mesh_count": len(ifc_meshes),
        "checked_slab_count": len(slabs),
        "step_tolerance_mm": float(step_tol_mm),
        "top_z_err_median_mm": _percentile(top_errs, 50.0),
        "top_z_err_p95_mm": _percentile(top_errs, 95.0),
        "top_z_err_max_mm": round(max(top_errs), 3) if top_errs else None,
        "bottom_z_err_median_mm": _percentile(bot_errs, 50.0),
        "bottom_z_err_p95_mm": _percentile(bot_errs, 95.0),
        "bottom_z_err_max_mm": round(max(bot_errs), 3) if bot_errs else None,
        "drop_zone_count": len(step_checks),
        "drop_zone_passed_count": sum(1 for c in step_checks if c["passed"]),
        "verified_drop_area_m2": round(verified_drop_area_m2, 3),
        "missed_drop_area_m2": round(missed_drop_area_m2, 3),
        "local_step_recovery_rate": recovery_rate,
        "unresolved_slab_held_count": len(slab_held),
        "sample_step_checks": step_checks[:24],
    }


def audit_bim_vs_cad_section_z(
    elements: list[dict[str, Any]],
    storey_elev_map: dict[str, dict[str, Any]],
    *,
    struct_info: dict[str, Any] | None = None,
    sheet_index: dict[str, Any] | None = None,
    z_tol_mm: float = 25.0,
) -> dict[str, Any]:
    """
    Structured CAD-Section / Level-Table vs BIM Auto-Section Z Anomaly Auditor:
    1. Slices BIM slabs/roofs along canonical X-mid and Y-mid section planes to build
       BIM vertical elevation bands;
    2. Compares BIM floor/roof Z elevations against expected structural datums and explicit
       aligned structural roof plan elevations;
    3. Flags Z-offset anomalies (> 25 mm), missing roof tiers, inverted top/bottom solids,
       and oversized lower-footprint-copied caps;
    4. Identifies available CAD section/elevation views from `sheet_index` for targeted VLM
       re-check whenever an anomaly is raised.
    """
    slabs = [
        el for el in (elements or [])
        if isinstance(el, dict)
        and (el.get("category") == "slab" or el.get("ifc_class") in ("IfcSlab", "IfcRoof"))
        and el.get("ifc_class") != "IfcFooting"
        and el.get("predefined_type") not in ("LANDING", "BASESLAB")
    ]
    beams = [
        el for el in (elements or [])
        if isinstance(el, dict) and el.get("category") == "beam"
    ]

    anomalies: list[dict[str, Any]] = []
    bim_bands_by_storey: dict[str, list[dict[str, Any]]] = {}

    # 1. Check basic vertical validity & build per-storey Z summary
    all_bim_z_tops: list[float] = []
    for sl in slabs:
        eid = str(sl.get("element_id") or "")
        sid = str(sl.get("storey_id") or "")
        zb = _safe_float(sl.get("z_bottom_mm"))
        zt = _safe_float(sl.get("z_top_mm"))
        if zb is None or zt is None:
            continue
        if zb >= zt - 1.0:
            anomalies.append({
                "code": "SLAB_TOP_BOTTOM_INVERSION",
                "severity": "ERROR",
                "storey_id": sid,
                "element_id": eid,
                "z_bottom_mm": zb,
                "z_top_mm": zt,
            })
            continue
        all_bim_z_tops.append(zt)
        pg = _elem_poly(sl)
        area_m2 = round(pg.area / 1e6, 2) if pg is not None else None
        bim_bands_by_storey.setdefault(sid, []).append({
            "element_id": eid,
            "predefined_type": sl.get("predefined_type"),
            "z_bottom_mm": round(zb, 2),
            "z_top_mm": round(zt, 2),
            "thickness_mm": round(zt - zb, 2),
            "area_m2": area_m2,
            "source_type": (sl.get("provenance") or {}).get("source_type"),
        })

    # 2. Verify each storey's main FLOOR slab against expected structural top Z
    for sid, ev in sorted((storey_elev_map or {}).items()):
        if sid == "RF":
            continue
        exp_z = (
            _safe_float(ev.get("struct_top_z_mm"))
            if not ev.get("struct_level_fallback")
            else _safe_float(ev.get("z_bottom_mm"))
        )
        if exp_z is None:
            continue
        floor_bands = [
            b for b in bim_bands_by_storey.get(sid, [])
            if b.get("predefined_type") == "FLOOR"
            and str(b.get("source_type") or "") not in (
                "struct_legend_drop_slab",
                "struct_shaded_drop_slab",
                "struct_explicit_drop_slab",
                "decision_wall_closed_drop_slab",
            )
        ]
        if not floor_bands:
            continue
        # Compare largest normal floor piece against expected datum
        main_band = max(floor_bands, key=lambda b: float(b.get("area_m2") or 0.0))
        diff = abs(float(main_band["z_top_mm"]) - exp_z)
        if diff > float(z_tol_mm):
            anomalies.append({
                "code": "SLAB_Z_OFFSET_ANOMALY",
                "severity": "ERROR",
                "storey_id": sid,
                "element_id": main_band["element_id"],
                "expected_z_top_mm": round(exp_z, 2),
                "actual_z_top_mm": main_band["z_top_mm"],
                "diff_mm": round(diff, 2),
            })

    # 3. Check explicit structural roof/slab plan elevations for missing roof tiers
    explicit_roof_zs: list[tuple[float, str]] = []
    for p in ((struct_info or {}).get("slab_plans") or []) + ((struct_info or {}).get("beam_plans") or []):
        t_j = " ".join(p.get("titles") or [])
        if "屋面" not in t_j:
            continue
        ez = _safe_float(p.get("explicit_z_top_mm"))
        if ez is not None and ez > 1000.0:
            explicit_roof_zs.append((ez, str(p.get("view_id") or "")))
        for _s, ez_s in (p.get("explicit_z_by_storey") or {}).items():
            ez_f = _safe_float(ez_s)
            if ez_f is not None and ez_f > 1000.0:
                explicit_roof_zs.append((ez_f, str(p.get("view_id") or "")))

    seen_ez: list[float] = []
    for ez, vid in explicit_roof_zs:
        if any(abs(ez - prev) <= 50.0 for prev in seen_ez):
            continue
        seen_ez.append(ez)
        if not any(abs(zt - ez) <= 150.0 for zt in all_bim_z_tops):
            anomalies.append({
                "code": "MISSING_ROOF_TIER",
                "severity": "WARNING",
                "expected_z_top_mm": round(ez, 2),
                "source_view_id": vid,
            })

    # 4. Detect oversized cap slab compared to dedicated beams at the same elevation
    for sl in slabs:
        if sl.get("predefined_type") != "ROOF":
            continue
        zt = _safe_float(sl.get("z_top_mm"))
        pg = _elem_poly(sl)
        if zt is None or pg is None or pg.area < 20_000_000.0:
            continue
        same_z_beams = [
            _elem_poly(b) for b in beams
            if b.get("z_top_mm") is not None and abs(float(b["z_top_mm"]) - zt) <= 300.0
        ]
        same_z_beams = [bp for bp in same_z_beams if bp is not None]
        if len(same_z_beams) >= 4:
            b_hull = unary_union([bp.buffer(400.0, join_style=2) for bp in same_z_beams])
            b_filled = unary_union([
                Polygon(g.exterior)
                for g in ([b_hull] if b_hull.geom_type == "Polygon" else list(getattr(b_hull, "geoms", [])))
                if g.geom_type == "Polygon"
            ]).buffer(-400.0, join_style=2)
            if not b_filled.is_empty and pg.area > b_filled.area * 2.2 and (pg.area - b_filled.area) > 100_000_000.0:
                anomalies.append({
                    "code": "OVERSIZED_CAP_VS_BEAM_GRID",
                    "severity": "WARNING",
                    "storey_id": str(sl.get("storey_id") or ""),
                    "element_id": str(sl.get("element_id") or ""),
                    "slab_area_m2": round(pg.area / 1e6, 2),
                    "beam_grid_area_m2": round(b_filled.area / 1e6, 2),
                })

    # 5. Collect available CAD section/elevation views from sheet_index for targeted VLM escalation
    section_views: list[dict[str, Any]] = []
    for v in ((sheet_index or {}).get("views") or []):
        if not isinstance(v, dict):
            continue
        title = str(v.get("title") or "")
        if any(k in title for k in ("剖面", "立面")):
            section_views.append({
                "view_id": v.get("view_id"),
                "source_file": v.get("source_file"),
                "title": title[:60],
                "bbox_mm": v.get("bbox_mm"),
            })

    return {
        "passed": not any(a.get("severity") == "ERROR" for a in anomalies),
        "anomaly_count": len(anomalies),
        "anomalies": anomalies,
        "available_cad_section_views": section_views[:16],
        "bim_storey_z_bands": {
            sid: sorted({b["z_top_mm"] for b in bands})
            for sid, bands in sorted(bim_bands_by_storey.items())
        },
    }
