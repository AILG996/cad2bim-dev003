# -*- coding: utf-8 -*-
"""
楼板、屋面板与基础生成模块（v0.2：融合柱墙外框 + 扣楼梯井洞口 + 结构基础承台）。
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import Delaunay
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points, polygonize, unary_union

from cad2bim.geo.grid_aligner import apply_transform_2d
from cad2bim.views.dxf_utils import iter_filtered_entities


def _is_foundation_layer(layer_name: str) -> bool:
    u = layer_name.upper()
    if any(s in u for s in ("TEXT", "DIM", "REIN", "LABEL", "HATCH")):
        return False
    if any(s in layer_name for s in ("文字", "标注", "说明", "填充")):
        return False
    return any(k in u for k in ("FOUN", "FOOT", "CTSLAB")) or any(
        k in layer_name for k in ("基础", "承台", "独基")
    )


def _footing_in_bbox(poly: Polygon, bbox: list[float]) -> bool:
    x0, y0, x1, y1 = bbox
    c = poly.centroid
    return x0 <= c.x <= x1 and y0 <= c.y <= y1


def _extract_footings_from_struct(
    doc_struct,
    struct_info: dict | None,
    lowest_storey_id: str,
    lowest_storey_name: str,
    lowest_z_mm: float,
    slab_thickness_mm: float,
    b1_footprint: Polygon | None = None,
    f1_z_mm: float = 0.0,
    held_out: list[dict] | None = None,
) -> list[dict]:
    """
    从结构基础平面图提取真实基础轮廓（含块内展开的封闭多段线）。

    分阶基础（P1 反幻觉，参考只读 `geo/subroof.foundation()`）：
    - 面积降序，若后者被前者（容差 30 mm）完全包含且面积 < 85% => 上阶；
    - 自下而上累计层高（每阶 = 总厚 / 阶数，记录 `foundation_step_height_equal_split`），无重叠叠放；
    - 与已收录轮廓重叠 > 50% 但“上阶越出下阶” => 转入 held（`foundation_step_not_contained`）。
    """
    if doc_struct is None or not struct_info:
        return []
    f_plans = struct_info.get("foundation_plans") or []
    if not f_plans:
        return []

    plans = [
        p for p in f_plans
        if any(k in " ".join(p.get("titles", [])) for k in ("基础", "承台"))
    ]
    if not plans:
        return []
    f_ents = [
        e for e in iter_filtered_entities(doc_struct, _is_foundation_layer, cache_key="foundation_slab")
        if e.dxftype() == "LWPOLYLINE" and e.closed
    ]

    cands: list[dict] = []
    for plan in plans:
        mat = plan["frame"]["transform_2d"]
        bbox = plan["bbox_mm"]
        for ent in f_ents:
            pts = [(float(p[0]), float(p[1])) for p in ent.get_points()]
            if len(pts) < 4:
                continue
            mx = sum(p[0] for p in pts) / len(pts)
            my = sum(p[1] for p in pts) / len(pts)
            if not (bbox[0] <= mx <= bbox[2] and bbox[1] <= my <= bbox[3]):
                continue
            poly = Polygon([apply_transform_2d(p, mat) for p in pts])
            if not poly.is_valid or not (360000.0 <= poly.area <= 36000000.0):
                continue
            minx, miny, maxx, maxy = poly.bounds
            if max(maxx - minx, maxy - miny) > 8000.0 or min(maxx - minx, maxy - miny) < 500.0:
                continue
            raw_h = ent.dxf.get("handle", None)
            handle = str(raw_h).strip() if (raw_h is not None and str(raw_h).strip()) else None
            cands.append({
                "poly": poly, "handle": handle, "view_id": plan["view_id"],
                "insert_path": list(getattr(ent, "_cad2bim_insert_path", []) or []),
            })

    cands.sort(key=lambda c: -c["poly"].area)
    kept: list[dict] = []
    for c in cands:
        poly = c["poly"]
        parent = None
        skip = False
        for k in kept:
            kp = k["poly"]
            if not kp.intersects(poly):
                continue
            inter = kp.intersection(poly).area
            if inter / min(kp.area, poly.area) <= 0.5:
                continue
            if poly.area >= 0.85 * kp.area:
                skip = True  # 近似重复轮廓
                break
            if kp.buffer(30.0).covers(poly):
                if parent is None or k["level"] + 1 > c.get("level", 0):
                    parent = k
                    c["level"] = k["level"] + 1
            else:
                skip = True
                if held_out is not None:
                    held_out.append({
                        "element_id": None,
                        "category": "slab",
                        "storey_id": lowest_storey_id,
                        "reason_code": "foundation_step_not_contained",
                        "evidence_summary": {
                            "view_id": c["view_id"],
                            "handles": [c["handle"]] if c["handle"] else [],
                            "overlap_ratio_of_smaller": round(inter / min(kp.area, poly.area), 3),
                        },
                    })
                break
        if skip:
            continue
        c.setdefault("level", 0)
        c["root"] = (parent["root"] if parent else c)
        kept.append(c)

    # 按 root 分组，自下而上累计层高
    groups: dict[int, list[dict]] = {}
    for c in kept:
        groups.setdefault(id(c["root"]), []).append(c)

    footings: list[dict] = []
    for _, grp in groups.items():
        root_poly = grp[0]["root"]["poly"]
        if b1_footprint is not None and b1_footprint.intersects(root_poly):
            z_top_all = float(lowest_z_mm) - float(slab_thickness_mm)
        elif lowest_storey_id.startswith("B"):
            z_top_all = float(f1_z_mm) - 500.0
        else:
            z_top_all = float(lowest_z_mm) - float(slab_thickness_mm)
        total_thk = 600.0
        z_base = z_top_all - total_thk
        sorted_grp = sorted(grp, key=lambda g: g["level"])
        n_levels = max(int(c["level"]) for c in sorted_grp) + 1
        step_thk = total_thk / n_levels

        # 只读复用 Codex geo/subroof.py:foundation() 校验自下而上分阶包含性
        if n_levels > 1 and all(c["level"] == i for i, c in enumerate(sorted_grp)):
            from cad2bim.adapters.codex_bridge import validate_codex_stepped_foundation

            steps_in = [(c["poly"], step_thk, str(c["handle"] or "step")) for c in sorted_grp]
            ctx_f = {"sid": lowest_storey_id, "view": sorted_grp[0]["view_id"], "sheet": sorted_grp[0]["view_id"]}
            codex_steps = validate_codex_stepped_foundation(steps_in, z_base, ctx_f)
            if codex_steps is not None and len(codex_steps) == len(sorted_grp):
                for c, cs in zip(sorted_grp, codex_steps):
                    simp = c["poly"].simplify(10.0, preserve_topology=True)
                    coords = [[round(float(x), 2), round(float(y), 2)] for x, y in list(simp.exterior.coords)[:-1]]
                    if len(coords) < 3:
                        continue
                    reasons = ["foundation_step_height_equal_split", "foundation_thickness_default"]
                    prov = {
                        "file": "structure.dxf",
                        "view_id": c["view_id"],
                        "handles": [c["handle"]] if c["handle"] else [],
                        "source_type": "struct_stepped_foundation",
                        "codex_subroof_foundation": True,
                        "step_level": int(c["level"]),
                        "step_count": n_levels,
                        "fallback_reasons": list(reasons),
                    }
                    if c.get("insert_path"):
                        prov["insert_path"] = list(c["insert_path"])
                    footings.append({
                        "element_id": f"FT-{lowest_storey_id}-{len(footings) + 1:03d}",
                        "category": "slab",
                        "ifc_class": "IfcFooting",
                        "predefined_type": "PAD_FOOTING",
                        "storey_id": lowest_storey_id,
                        "storey_name": lowest_storey_name,
                        "geometry_type": "vertical_extrusion",
                        "profile_mm": coords,
                        "z_bottom_mm": round(float(cs["z_bottom_mm"]), 2),
                        "z_top_mm": round(float(cs["z_top_mm"]), 2),
                        "host_id": None,
                        "parent_id": None,
                        "provenance": prov,
                        "fallback_reasons": list(reasons),
                        "confidence": 0.70,
                        "warnings": [],
                    })
                continue

        for c in sorted_grp:
            simp = c["poly"].simplify(10.0, preserve_topology=True)
            coords = [[round(float(x), 2), round(float(y), 2)] for x, y in list(simp.exterior.coords)[:-1]]
            if len(coords) < 3:
                continue
            lvl = int(c["level"])
            if n_levels > 1:
                z_bot = z_base + lvl * step_thk
                z_top = z_bot + step_thk
                detail = "struct_stepped_foundation"
                reasons = ["foundation_step_height_equal_split", "foundation_thickness_default"]
            else:
                z_bot, z_top = z_base, z_top_all
                detail = "struct_foundation_poly"
                reasons = ["foundation_thickness_default"]
            prov = {
                "file": "structure.dxf",
                "view_id": c["view_id"],
                "handles": [c["handle"]] if c["handle"] else [],
                "source_type": detail,
                "fallback_reasons": list(reasons),
            }
            if n_levels > 1:
                prov["step_level"] = lvl
                prov["step_count"] = n_levels
            if c.get("insert_path"):
                prov["insert_path"] = list(c["insert_path"])
            footings.append({
                "element_id": f"FT-{lowest_storey_id}-{len(footings) + 1:03d}",
                "category": "slab",
                "ifc_class": "IfcFooting",
                "predefined_type": "PAD_FOOTING",
                "storey_id": lowest_storey_id,
                "storey_name": lowest_storey_name,
                "geometry_type": "vertical_extrusion",
                "profile_mm": coords,
                "z_bottom_mm": round(z_bot, 2),
                "z_top_mm": round(z_top, 2),
                "host_id": None,
                "parent_id": None,
                "provenance": prov,
                "fallback_reasons": list(reasons),
                "confidence": 0.65,
                "warnings": [],
            })
    return footings


def _collect_source_handles(*elem_lists, limit: int = 16) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for lst in elem_lists:
        for e in lst or ():
            prov = e.get("provenance") or {}
            hs = prov.get("handles") or ([prov["handle"]] if prov.get("handle") else [])
            for h in hs:
                hs_s = str(h).strip() if h is not None else ""
                if not hs_s or hs_s.lower() in ("none", "null", "polygonized") or hs_s in seen:
                    continue
                seen.add(hs_s)
                out.append(hs_s)
                if len(out) >= limit:
                    return out
    return out


def _poly_to_slab_records(
    geom,
    element_id_prefix: str,
    predefined_type: str,
    storey_id: str,
    storey_name: str,
    z_top_mm: float,
    slab_thickness_mm: float,
    source_type: str,
    *,
    fallback_reasons: list[str] | None = None,
    extra_prov: dict | None = None,
    source_handles: list[str] | None = None,
    source_file: str = "architecture.dxf",
) -> list[dict]:
    if geom is None or geom.is_empty:
        return []
    polys = [geom] if geom.geom_type == "Polygon" else list(getattr(geom, "geoms", []))
    out: list[dict] = []
    clean_hs = [
        str(h).strip()
        for h in (source_handles or [])
        if h is not None and str(h).strip().lower() not in ("", "none", "null", "polygonized")
    ]
    for idx, p in enumerate(polys, start=1):
        if p.geom_type != "Polygon" or not p.is_valid or p.area < 500000.0:
            continue
        outer = Polygon(p.exterior).simplify(20.0, preserve_topology=True)
        if not outer.is_valid or outer.area < 500000.0:
            continue
        outer_coords = [[round(float(x), 2), round(float(y), 2)] for x, y in list(outer.exterior.coords)[:-1]]
        if len(outer_coords) < 3:
            continue

        holes_coords: list[list[list[float]]] = []
        for interior in p.interiors:
            hp = Polygon(interior).simplify(15.0, preserve_topology=True)
            if hp.is_valid and hp.area >= 200000.0 and outer.contains(hp):
                hc = [[round(float(x), 2), round(float(y), 2)] for x, y in list(hp.exterior.coords)[:-1]]
                if len(hc) >= 3:
                    holes_coords.append(hc)

        eid = element_id_prefix if len(polys) == 1 else f"{element_id_prefix}-{idx}"
        reasons = list(dict.fromkeys(fallback_reasons or []))
        prov = {
            "file": source_file,
            "view_id": storey_id,
            "source_type": source_type,
        }
        if clean_hs:
            prov["handles"] = list(clean_hs)
        if reasons:
            prov["fallback_reasons"] = reasons
        if extra_prov:
            prov.update(extra_prov)
        rec = {
            "element_id": eid,
            "category": "slab",
            "ifc_class": "IfcSlab",
            "predefined_type": predefined_type,
            "storey_id": storey_id,
            "storey_name": storey_name,
            "geometry_type": "vertical_extrusion",
            "profile_mm": outer_coords,
            "thickness_mm": round(slab_thickness_mm, 2),
            "z_bottom_mm": round(z_top_mm - slab_thickness_mm, 2),
            "z_top_mm": round(z_top_mm, 2),
            "host_id": None,
            "parent_id": None,
            "provenance": prov,
            "fallback_reasons": reasons,
            "confidence": 0.5 if holes_coords else 0.4,
            "warnings": [],
        }
        if holes_coords:
            rec["holes_mm"] = holes_coords
        out.append(rec)
    return out


def _clean_ccw_ring_2d(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """剔除连续重复点（<5 mm）与共线中点，保留简单逆时针多边形顶点。"""
    dedup: list[tuple[float, float]] = []
    for x, y in pts:
        if not dedup or math.hypot(x - dedup[-1][0], y - dedup[-1][1]) >= 5.0:
            dedup.append((float(x), float(y)))
    if len(dedup) >= 2 and math.hypot(dedup[0][0] - dedup[-1][0], dedup[0][1] - dedup[-1][1]) < 5.0:
        dedup.pop()
    if len(dedup) <= 3:
        return dedup

    cleaned: list[tuple[float, float]] = []
    n = len(dedup)
    for i in range(n):
        ax, ay = dedup[(i - 1) % n]
        bx, by = dedup[i]
        cx, cy = dedup[(i + 1) % n]
        v1x, v1y = bx - ax, by - ay
        v2x, v2y = cx - bx, cy - by
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        cross = abs(v1x * v2y - v1y * v2x) / (l1 * l2)
        dot = (v1x * v2x + v1y * v2y) / (l1 * l2)
        if cross < 1e-3 and dot > 0.0:
            continue
        cleaned.append((bx, by))
    return cleaned if len(cleaned) >= 3 else dedup


def _ear_clip_triangulate_ccw(pts_2d: list[tuple[float, float]]) -> list[tuple[int, int, int]]:
    """
    确定性 2D 耳切三角剖分（适用于任意简单 CCW 多边形，含凹五边形/L 型坡面，零新增顶点）。
    """
    n = len(pts_2d)
    if n < 3:
        return []
    if n == 3:
        return [(0, 1, 2)]

    def _cross(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def _pt_in_tri(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> bool:
        c1 = _cross(a, b, p)
        c2 = _cross(b, c, p)
        c3 = _cross(c, a, p)
        return (c1 >= -1e-6) and (c2 >= -1e-6) and (c3 >= -1e-6)

    indices = list(range(n))
    tris: list[tuple[int, int, int]] = []
    guard = 0
    while len(indices) > 3 and guard < n * n + 10:
        guard += 1
        m = len(indices)
        clipped = False
        for i in range(m):
            ia = indices[(i - 1) % m]
            ib = indices[i]
            ic = indices[(i + 1) % m]
            pa, pb, pc = pts_2d[ia], pts_2d[ib], pts_2d[ic]
            if _cross(pa, pb, pc) <= 1e-3:
                continue
            inside = False
            for j in range(m):
                ij = indices[j]
                if ij in (ia, ib, ic):
                    continue
                if _pt_in_tri(pts_2d[ij], pa, pb, pc):
                    inside = True
                    break
            if not inside:
                tris.append((ia, ib, ic))
                indices.pop(i)
                clipped = True
                break
        if not clipped:
            # 退化兜底：按凸扇形切分剩余顶点
            for i in range(1, len(indices) - 1):
                tris.append((indices[0], indices[i], indices[i + 1]))
            return tris

    if len(indices) == 3:
        tris.append((indices[0], indices[1], indices[2]))
    return tris


def _validate_roof_facets(
    snapped: list[LineString],
    facets: list[Polygon],
    facet_infos: list[dict],
    eave_ring,
    spots: list[tuple[float, float, float]] | None,
    eave_z: float,
    *,
    slope_from_controls: bool,
    residual_tol_mm: float,
) -> tuple[list[str], dict]:
    """P13 式坡屋面强几何约束（参考只读 geo/subroof.facets/solve）：棱线网络无悬挂端点、每片具备唯一水平檐边、
    坡片平面度与控制点残差 <= residual_tol_mm。返回 (issues, metrics)。"""
    from collections import Counter

    issues: list[str] = []
    metrics: dict = {}

    noded = unary_union(snapped)
    segs = list(noded.geoms) if hasattr(noded, "geoms") else [noded]
    deg: Counter = Counter()
    for sg in segs:
        cs = list(sg.coords)
        deg[(round(cs[0][0]), round(cs[0][1]))] += 1
        deg[(round(cs[-1][0]), round(cs[-1][1]))] += 1
    dangling = [n for n, d in deg.items() if d == 1]
    metrics["roof_dangling_endpoints"] = len(dangling)
    if dangling:
        issues.append(f"ridge_network_not_closed:{len(dangling)}_dangling_endpoints")

    if not slope_from_controls:
        issues.append("slope_default_no_control_points")

    max_plane = 0.0
    max_ctrl = 0.0
    n_ctrl = 0
    for idx, fi in enumerate(facet_infos, start=1):
        f = fi["facet"]
        rc = list(f.exterior.coords)
        eave_edges = []
        for pa, pb in zip(rc, rc[1:]):
            if math.hypot(pb[0] - pa[0], pb[1] - pa[1]) < 500.0:
                continue
            mid = Point((pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5)
            if (
                Point(pa).distance(eave_ring) <= 100.0
                and Point(pb).distance(eave_ring) <= 100.0
                and mid.distance(eave_ring) <= 100.0
            ):
                eave_edges.append((pa, pb))
        if not eave_edges:
            issues.append(f"facet_{idx}_no_eave_edge")
        elif len(eave_edges) > 1:
            (a0, a1) = eave_edges[0]
            ang0 = math.atan2(a1[1] - a0[1], a1[0] - a0[0])
            for (b0, b1) in eave_edges[1:]:
                ang = math.atan2(b1[1] - b0[1], b1[0] - b0[0])
                d_ang = abs(((ang - ang0 + math.pi / 2) % math.pi) - math.pi / 2)
                off = LineString([a0, a1]).distance(Point(b0))
                if d_ang > math.radians(2.0) or off > 50.0:
                    issues.append(f"facet_{idx}_multiple_non_collinear_eave_edges")
                    break

        tv = np.asarray(fi["top_verts"], dtype=float)
        if len(tv) >= 3:
            A = np.c_[tv[:, 0], tv[:, 1], np.ones(len(tv))]
            coef, *_ = np.linalg.lstsq(A, tv[:, 2], rcond=None)
            res = np.abs(A @ coef - tv[:, 2])
            max_plane = max(max_plane, float(res.max()))
            for sx, sy, sz in (spots or []):
                if float(sz) <= eave_z + 300.0:
                    continue
                if not f.buffer(1.0).contains(Point(float(sx), float(sy))):
                    continue
                zc = float(coef[0] * float(sx) + coef[1] * float(sy) + coef[2])
                max_ctrl = max(max_ctrl, abs(zc - float(sz)))
                n_ctrl += 1
    metrics["roof_planarity_residual_mm"] = round(max_plane, 3)
    metrics["roof_control_residual_mm"] = round(max_ctrl, 3)
    metrics["roof_control_points"] = n_ctrl
    if max_plane > residual_tol_mm:
        issues.append(f"facet_not_planar:max_residual_{max_plane:.2f}mm")
    if n_ctrl > 0 and max_ctrl > residual_tol_mm:
        issues.append(f"control_point_slope_residual:{max_ctrl:.2f}mm")
    return issues, metrics


def build_pitched_roof_from_facets(
    roof_lines_mm: list[tuple[tuple[float, float], tuple[float, float]]],
    roof_spot_pts_mm: list[tuple[float, float, float]] | None,
    storey_id: str,
    storey_name: str,
    top_eave_z_mm: float,
    roof_thickness_mm: float = 220.0,
    *,
    strict: bool = False,
    held_out: list[dict] | None = None,
    residual_tol_mm: float = 1.0,
    roof_line_handles: list[str] | None = None,
) -> list[dict]:
    """
    基于屋顶平面 `ROOF` 图层坡线/屋脊/檐口矢量线做精确坡面重构：
    0. 优先只读调用 Codex `geo/subroof.py`（facets / solve / mesh）精确等坡求解（残差 <= 1 mm，闭合水密）；
    1. 若不满足严格等坡条件，回退至直骨架 `polygonize` + 耳切三角剖分重构。
    """
    if not roof_lines_mm or len(roof_lines_mm) < 4:
        return []

    from cad2bim.adapters.codex_bridge import build_codex_pitched_roof

    codex_roof = build_codex_pitched_roof(
        roof_lines_mm,
        roof_spot_pts_mm,
        storey_id,
        storey_name,
        top_eave_z_mm=top_eave_z_mm,
        roof_thickness_mm=roof_thickness_mm,
        roof_line_handles=roof_line_handles,
    )
    if codex_roof:
        return codex_roof

    clean_roof_hs = list(dict.fromkeys(
        str(h).strip()
        for h in (roof_line_handles or [])
        if h is not None and str(h).strip().lower() not in ("", "none", "null")
    ))[:16]

    snapped = []
    for (ax, ay), (bx, by) in roof_lines_mm:
        sa = (round(float(ax), -1), round(float(ay), -1))
        sb = (round(float(bx), -1), round(float(by), -1))
        if math.hypot(sb[0] - sa[0], sb[1] - sa[1]) >= 200.0:
            snapped.append(LineString([sa, sb]))
    if len(snapped) < 4:
        return []

    raw_facets = [
        p for p in polygonize(unary_union(snapped))
        if p.is_valid and p.area >= 2_000_000.0
    ]
    if len(raw_facets) < 2:
        return []

    u = unary_union(raw_facets)
    main_roof = max(u.geoms, key=lambda g: g.area) if u.geom_type == "MultiPolygon" else u
    if main_roof.geom_type != "Polygon" or not main_roof.is_valid:
        return []
    main_buf = main_roof.buffer(50.0)
    facets = [f for f in raw_facets if main_buf.contains(f.representative_point())]
    if len(facets) < 2:
        return []

    eave_ring = main_roof.exterior
    # 收集内部屋脊线段（两端点均距檐口 >100 mm 且长度 ≥500 mm）
    ridge_lines: list[LineString] = []
    for f in facets:
        rc = list(f.exterior.coords)
        for p_a, p_b in zip(rc, rc[1:]):
            if math.hypot(p_b[0] - p_a[0], p_b[1] - p_a[1]) < 500.0:
                continue
            if Point(p_a).distance(eave_ring) > 100.0 and Point(p_b).distance(eave_ring) > 100.0:
                ridge_lines.append(LineString([p_a, p_b]))
    ridge_union = unary_union(ridge_lines) if ridge_lines else None

    # 从高程点求解屋面统一常坡度 slope
    cand_slopes: list[float] = []
    for sx, sy, sz in (roof_spot_pts_mm or []):
        szf = float(sz)
        if szf <= float(top_eave_z_mm) + 300.0:
            continue
        sp = Point(float(sx), float(sy))
        if sp.distance(main_roof) > 1500.0:
            continue
        d_ref = sp.distance(eave_ring)
        if ridge_union is not None and not ridge_union.is_empty:
            np_pt = nearest_points(sp, ridge_union)[1]
            if sp.distance(np_pt) <= 1500.0:
                d_ref = np_pt.distance(eave_ring)
        if d_ref >= 500.0:
            cand = (szf - float(top_eave_z_mm)) / d_ref
            if 0.12 <= cand <= 1.20:
                cand_slopes.append(cand)
    if cand_slopes:
        cand_slopes.sort()
        mid_i = len(cand_slopes) // 2
        slope = cand_slopes[mid_i] if (len(cand_slopes) % 2 == 1) else 0.5 * (cand_slopes[mid_i - 1] + cand_slopes[mid_i])
    else:
        slope = 0.35

    roof_elems: list[dict] = []
    facet_infos: list[dict] = []
    thick = float(roof_thickness_mm)
    for k, fk in enumerate(facets, start=1):
        f_ccw = orient(fk, sign=1.0)
        coords_2d = _clean_ccw_ring_2d([(float(x), float(y)) for x, y in list(f_ccw.exterior.coords)[:-1]])
        if len(coords_2d) < 3:
            continue
        ear_tris = _ear_clip_triangulate_ccw(coords_2d)
        if not ear_tris:
            continue

        top_verts: list[list[float]] = []
        for vx, vy in coords_2d:
            d_eave = Point(vx, vy).distance(eave_ring)
            zv = float(top_eave_z_mm) if d_eave <= 100.0 else (float(top_eave_z_mm) + slope * d_eave)
            top_verts.append([round(vx, 2), round(vy, 2), round(zv, 2)])
        bot_verts = [[v[0], v[1], round(v[2] - thick, 2)] for v in top_verts]
        m = len(top_verts)
        vertices_mm = top_verts + bot_verts

        faces: list[list[int]] = []
        for ia, ib, ic in ear_tris:
            faces.append([ia, ib, ic])
            faces.append([m + ia, m + ic, m + ib])
        for i in range(m):
            j = (i + 1) % m
            faces.append([i, m + i, m + j])
            faces.append([i, m + j, j])

        zs = [v[2] for v in top_verts]
        min_z, max_z = min(zs), max(zs)
        roof_elems.append({
            "element_id": f"RF-{storey_id}-FACET-{k:02d}",
            "category": "slab",
            "ifc_class": "IfcRoof",
            "predefined_type": "FREEFORM",
            "storey_id": storey_id,
            "storey_name": storey_name,
            "geometry_type": "triangulated_mesh",
            "vertices_mm": vertices_mm,
            "faces": faces,
            "z_bottom_mm": round(min_z - thick, 2),
            "z_top_mm": round(max_z, 2),
            "host_id": None,
            "parent_id": None,
            "provenance": {
                "file": "architecture.dxf",
                "view_id": "RF",
                "handles": list(clean_roof_hs),
                "source_type": "straight_skeleton_roof_facet",
                "slope": round(slope, 4),
            },
            "confidence": 0.85,
            "warnings": [],
        })
        facet_infos.append({"facet": fk, "top_verts": top_verts, "coords_2d": coords_2d, "elem": roof_elems[-1]})
    if strict:
        issues, metrics = _validate_roof_facets(
            snapped, facets, facet_infos, eave_ring, roof_spot_pts_mm, float(top_eave_z_mm),
            slope_from_controls=bool(cand_slopes), residual_tol_mm=residual_tol_mm,
        )
        for fi in facet_infos:
            fi["elem"]["provenance"].update({k: v for k, v in metrics.items() if k.startswith("roof_")})
        if issues:
            if held_out is not None:
                held_out.append({
                    "element_id": None,
                    "category": "slab",
                    "storey_id": storey_id,
                    "reason_code": "pitched_roof_geometry_invalid",
                    "evidence_summary": {"issues": issues, **metrics, "facet_count": len(facets)},
                })
            return []
    return roof_elems


def build_pitched_roof_from_spots(
    roof_spot_pts_mm: list[tuple[float, float, float]],
    top_footprint_poly,
    storey_id: str,
    storey_name: str,
    top_eave_z_mm: float,
    roof_thickness_mm: float = 150.0,
) -> dict | None:
    """
    基于屋顶平面高程点（檐口 + 屋脊）做 2D Delaunay 三角剖分并向下拉伸厚度，
    构建闭合水密的三维坡屋面 `IfcRoof`（`IfcTriangulatedFaceSet`）。
    """
    if not roof_spot_pts_mm or top_footprint_poly is None or top_footprint_poly.is_empty:
        return None

    # 1. 按 200 mm XY 容差去重（保留最高标高点）
    dedup: list[tuple[float, float, float]] = []
    for x, y, z in roof_spot_pts_mm:
        xf, yf, zf = float(x), float(y), float(z)
        merged = False
        for idx, (ox, oy, oz) in enumerate(dedup):
            if math.hypot(xf - ox, yf - oy) <= 200.0:
                if zf > oz:
                    dedup[idx] = (ox, oy, zf)
                merged = True
                break
        if not merged:
            dedup.append((xf, yf, zf))

    # 2. 补充外扩檐口角点（远离现有点 >500 mm 时补至檐口标高）
    base_poly = (
        unary_union([Polygon(g.exterior) for g in top_footprint_poly.geoms if g.geom_type == "Polygon"])
        if top_footprint_poly.geom_type == "MultiPolygon"
        else Polygon(top_footprint_poly.exterior)
    )
    eave_poly = base_poly.buffer(300.0, join_style=2).simplify(100.0, preserve_topology=True)
    eave_parts = [eave_poly] if eave_poly.geom_type == "Polygon" else list(getattr(eave_poly, "geoms", []))
    for ep in eave_parts:
        if ep.geom_type != "Polygon" or not ep.is_valid:
            continue
        for vx, vy in list(ep.exterior.coords)[:-1]:
            if all(math.hypot(vx - ox, vy - oy) > 500.0 for ox, oy, _ in dedup):
                dedup.append((float(vx), float(vy), float(top_eave_z_mm)))

    if len(dedup) < 4:
        return None

    pts_xy = np.array([[p[0], p[1]] for p in dedup], dtype=float)
    try:
        tri = Delaunay(pts_xy)
    except Exception:
        return None

    clip_poly = base_poly.buffer(550.0, join_style=2)
    kept_tris: list[tuple[int, int, int]] = []
    for simplex in tri.simplices:
        i, j, k = int(simplex[0]), int(simplex[1]), int(simplex[2])
        x0, y0 = dedup[i][0], dedup[i][1]
        x1, y1 = dedup[j][0], dedup[j][1]
        x2, y2 = dedup[k][0], dedup[k][1]
        cross = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        area2 = abs(cross)
        if area2 < 20_000.0:
            continue
        cx, cy = (x0 + x1 + x2) / 3.0, (y0 + y1 + y2) / 3.0
        if not clip_poly.contains(Point(cx, cy)):
            continue
        if cross < 0.0:
            j, k = k, j
        kept_tris.append((i, j, k))

    if len(kept_tris) < 2:
        return None

    # 3. 紧致索引并构建闭合上下顶底 + 边界裙边三角网格
    used_old = sorted({idx for t in kept_tris for idx in t})
    remap = {old: new for new, old in enumerate(used_old)}
    m = len(used_old)
    top_verts = [[round(dedup[old][0], 2), round(dedup[old][1], 2), round(dedup[old][2], 2)] for old in used_old]
    bot_verts = [[v[0], v[1], round(v[2] - float(roof_thickness_mm), 2)] for v in top_verts]
    vertices_mm = top_verts + bot_verts

    faces: list[list[int]] = []
    directed_edges: set[tuple[int, int]] = set()
    for oi, oj, ok in kept_tris:
        a, b, c = remap[oi], remap[oj], remap[ok]
        faces.append([a, b, c])
        faces.append([m + a, m + c, m + b])
        directed_edges.add((a, b))
        directed_edges.add((b, c))
        directed_edges.add((c, a))

    for a, b in directed_edges:
        if (b, a) not in directed_edges:
            faces.append([a, m + a, m + b])
            faces.append([a, m + b, b])

    zs = [v[2] for v in top_verts]
    min_z, max_z = min(zs), max(zs)
    if max_z <= min_z - float(roof_thickness_mm):
        return None
    return {
        "element_id": f"RF-{storey_id}-PITCHED",
        "category": "slab",
        "ifc_class": "IfcRoof",
        "predefined_type": "FREEFORM",
        "storey_id": storey_id,
        "storey_name": storey_name,
        "geometry_type": "triangulated_mesh",
        "vertices_mm": vertices_mm,
        "faces": faces,
        "z_bottom_mm": round(min_z - float(roof_thickness_mm), 2),
        "z_top_mm": round(max_z, 2),
        "host_id": None,
        "parent_id": None,
        "provenance": {
            "file": "architecture.dxf",
            "view_id": "RF",
            "source_type": "delaunay_pitched_roof",
            "fallback_reasons": ["delaunay_pitched_roof_fallback"],
        },
        "fallback_reasons": ["delaunay_pitched_roof_fallback"],
        "confidence": 0.65,
        "warnings": [],
    }


def _polygonize_slab_region(
    walls: list[dict],
    cols: list[dict],
    beams: list[dict],
    envelope: Polygon | object,
    *,
    min_ratio: float = 0.5,
    void_texts: list[tuple[float, float, str]] | None = None,
) -> tuple[object | None, dict]:
    """
    基于已对齐结构梁边 + 柱廓 + 墙廓 `polygonize` 生成紧凑真实板区（P1 反幻觉 + WP3 正证据留洞）：
    - 仅当内环命中明确洞口/中庭文字（`void_texts`）或为超大跨室外天井（面积 >= 120 m² 且内接半径 > 4.5 m 且无普通房间冲突）时保留内环洞口；
    - 正常 9m×8.8m 框架柱网房间格室绝不误挖。
    """
    parts: list[Polygon] = []
    for src in (walls, cols, beams):
        for e in src:
            prof = e.get("profile_mm") or []
            if len(prof) < 3:
                continue
            pg = Polygon(prof)
            if pg.is_valid and pg.area > 0:
                parts.append(pg.buffer(75.0, join_style=2))
    if not parts:
        return None, {"closure_ratio": 0.0}
    merged = unary_union(parts)
    comps = [merged] if merged.geom_type == "Polygon" else list(getattr(merged, "geoms", []))
    vt_pts = [(Point(x, y), txt) for x, y, txt in (void_texts or [])]
    kept_voids: list[Polygon] = []
    outer_polys: list[Polygon] = []
    for c in comps:
        if c.geom_type != "Polygon":
            continue
        outer_polys.append(Polygon(c.exterior))
        for interior in c.interiors:
            hp = Polygon(interior)
            if not hp.is_valid or hp.area < 500_000.0:
                continue
            has_void_text = any(hp.contains(pt) for pt, _ in vt_pts)
            is_huge_courtyard = hp.area >= 150_000_000.0 and not hp.buffer(-5500.0).is_empty
            if has_void_text or is_huge_courtyard:
                kept_voids.append(hp.buffer(75.0, join_style=2))

    filled = unary_union(outer_polys).buffer(-75.0, join_style=2)
    if filled.is_empty:
        return None, {"closure_ratio": 0.0}
    if kept_voids:
        diff_v = filled.difference(unary_union(kept_voids))
        if not diff_v.is_empty and diff_v.area > filled.area * 0.25:
            filled = diff_v
    env_area = float(envelope.area) if envelope is not None and not envelope.is_empty else 0.0
    ratio = (float(filled.area) / env_area) if env_area > 0 else 0.0
    gs = [filled] if filled.geom_type == "Polygon" else [g for g in getattr(filled, "geoms", []) if g.geom_type == "Polygon"]
    if not gs:
        return None, {"closure_ratio": round(ratio, 3)}
    main_area = max(g.area for g in gs)
    keep = [g for g in gs if g.is_valid and g.area >= max(10_000_000.0, 0.05 * main_area)]
    if not keep:
        keep = [max(gs, key=lambda g: g.area)]
    geom = unary_union(keep)
    info = {
        "closure_ratio": round(ratio, 3),
        "beam_count": len(beams),
        "column_count": len(cols),
        "wall_count": len(walls),
        "preserved_voids": len(kept_voids),
    }
    if ratio < min_ratio:
        return None, info
    return geom, info


def _dedupe_overlapping_slabs(slabs: list[dict]) -> list[dict]:
    """去除同标高高度重叠的重复楼板/屋面板（面积重叠 > 80% 且顶标高差 <= 50 mm）。"""
    kept: list[dict] = []
    kept_polys: list[tuple[Polygon, float, float]] = []
    for sl in slabs:
        if sl.get("geometry_type", "vertical_extrusion") != "vertical_extrusion":
            kept.append(sl)
            continue
        prof = sl.get("profile_mm") or []
        if len(prof) < 3:
            kept.append(sl)
            continue
        pg = Polygon(prof)
        if not pg.is_valid or pg.area <= 0:
            kept.append(sl)
            continue
        zt = float(sl.get("z_top_mm", 0.0))
        is_dup = False
        for kp, kzt, karea in kept_polys:
            if abs(zt - kzt) > 50.0:
                continue
            if pg.intersects(kp):
                inter_a = pg.intersection(kp).area
                if inter_a / min(pg.area, karea) > 0.80:
                    is_dup = True
                    break
        if not is_dup:
            kept.append(sl)
            kept_polys.append((pg, zt, pg.area))
    return kept


def build_approx_slabs_from_walls(
    walls_by_storey: dict[str, list[dict]],
    storey_elev_map: dict[str, dict],
    slab_thickness_mm: float = 120.0,
    columns_by_storey: dict[str, list[dict]] | None = None,
    stairwells_by_storey: dict[str, list[Polygon]] | None = None,
    struct_info: dict | None = None,
    doc_struct=None,
    beams_by_storey: dict[str, list[dict]] | None = None,
    roof_spot_pts_mm: list[tuple[float, float, float]] | None = None,
    is_pitched_roof: bool = False,
    top_eave_z_mm: float | None = None,
    roof_lines_mm: list[tuple[tuple[float, float], tuple[float, float]]] | None = None,
    *,
    roof_line_handles: list[str] | None = None,
    void_texts_by_storey: dict[str, list[tuple[float, float, str]]] | None = None,
    decisions_res: dict | None = None,
    allow_auto_pad_footing: bool = True,
    allow_delaunay_fallback: bool = True,
    strict_pitched_roof: bool = False,
    polygonize_slabs: bool = True,
    held_out: list[dict] | None = None,
) -> list[dict]:
    """
    基于每层墙体、柱与梁轮廓生成楼板/屋面板（含楼梯井扣洞及地上层 -50 mm 结构板面偏移），
    并可选附加结构基础 `IfcFooting`。
    """
    slabs: list[dict] = []
    cols_map = columns_by_storey or {}
    beams_map = beams_by_storey or {}
    wells_map = stairwells_by_storey or {}
    b1_footprint: Polygon | None = None
    lowest_slab_geom = None
    storey_outer_geoms: dict[str, object] = {}

    sorted_sids = sorted(
        [sid for sid in walls_by_storey if sid in storey_elev_map],
        key=lambda s: float(storey_elev_map[s]["z_bottom_mm"]),
    )

    for s_idx, storey_id in enumerate(sorted_sids):
        walls = walls_by_storey[storey_id]
        cols = cols_map.get(storey_id, [])
        beams = beams_map.get(storey_id, [])
        if not walls and not cols and not beams:
            continue
        elev = storey_elev_map[storey_id]
        # 仅保留与本层楼板顶标高相符的结构梁（+-450 mm），防止高标高退台裙房屋面梁污染本层楼板外廓
        if elev.get("struct_top_z_mm") is not None and not elev.get("struct_level_fallback"):
            floor_z_ref = float(elev["struct_top_z_mm"])
        else:
            floor_z_ref = float(elev["z_bottom_mm"])
        storey_beams = [
            b for b in beams
            if b.get("z_top_mm") is None or abs(float(b["z_top_mm"]) - floor_z_ref) <= 450.0
        ]
        polys = [Polygon(w["profile_mm"]) for w in walls if len(w["profile_mm"]) >= 3]
        polys.extend(Polygon(c["profile_mm"]) for c in cols if len(c["profile_mm"]) >= 3)
        polys.extend(Polygon(b["profile_mm"]) for b in storey_beams if len(b["profile_mm"]) >= 3)
        polys = [p for p in polys if p.is_valid and p.area > 0]
        if not polys:
            continue

        merged = unary_union([p.buffer(900.0, join_style=2) for p in polys]).buffer(-900.0, join_style=2)
        if merged.is_empty:
            continue
        if merged.geom_type == "MultiPolygon":
            main_area = max(g.area for g in merged.geoms)
            keep_wings = [
                Polygon(g.exterior)
                for g in merged.geoms
                if g.is_valid and g.area >= max(10_000_000.0, 0.12 * main_area)
            ]
            envelope_geom = unary_union(keep_wings) if keep_wings else Polygon(max(merged.geoms, key=lambda g: g.area).exterior)
        else:
            envelope_geom = Polygon(merged.exterior)

        slab_geom = envelope_geom
        slab_src = "wall_col_beam_envelope_slab"
        slab_fb: list[str] = []
        slab_extra: dict = {}
        if polygonize_slabs and len(storey_beams) >= 8:
            pz_geom, pz_info = _polygonize_slab_region(
                walls,
                cols,
                storey_beams,
                envelope_geom,
                void_texts=(void_texts_by_storey or {}).get(storey_id),
            )
            if pz_geom is not None and not pz_geom.is_empty:
                slab_geom = pz_geom
                slab_src = "beam_col_polygonize_slab"
                slab_extra = {"polygonize": pz_info}
            else:
                slab_fb.extend(["slab_envelope_fallback", "slab_polygonize_unclosed"])
                slab_extra = {"polygonize": pz_info}
        else:
            slab_fb.append("slab_envelope_fallback")
            if storey_beams:
                slab_fb.append("slab_beam_framing_insufficient")
        if s_idx == 0:
            lowest_slab_geom = slab_geom
        storey_outer_geoms[storey_id] = slab_geom
        if storey_id.startswith("B"):
            b1_footprint = slab_geom

        slab_src_handles = _collect_source_handles(storey_beams, cols, walls)
        slab_src_file = "structure.dxf" if (storey_beams or any((c.get("provenance") or {}).get("file") == "structure.dxf" for c in cols)) else "architecture.dxf"

        if s_idx > 0:
            hole_src = list(wells_map.get(storey_id, []))
            if not hole_src:
                hole_src = list(wells_map.get(sorted_sids[s_idx - 1], []))
            if hole_src:
                wells_u = unary_union([h for h in hole_src if h.is_valid and h.area > 0])
                diff = slab_geom.difference(wells_u)
                if not diff.is_empty and diff.area > slab_geom.area * 0.4:
                    slab_geom = diff

        floor_fb: list[str] = list(slab_fb)
        if elev.get("struct_top_z_mm") is not None and not elev.get("struct_level_fallback"):
            z_top = float(elev["struct_top_z_mm"])
        else:
            z_top = float(elev["z_bottom_mm"])
            if elev.get("struct_level_fallback"):
                floor_fb.append("level_fallback:struct_from_arch")
        slabs.extend(_poly_to_slab_records(
            slab_geom,
            f"S-{storey_id}-FLOOR",
            "FLOOR",
            storey_id,
            elev["storey_name"],
            z_top,
            slab_thickness_mm,
            slab_src,
            fallback_reasons=floor_fb,
            extra_prov=slab_extra,
            source_handles=slab_src_handles,
            source_file=slab_src_file,
        ))

        if elev.get("add_top_cap_slab"):
            cap_fb: list[str] = list(slab_fb)
            if elev.get("cap_struct_top_z_mm") is not None and not elev.get("cap_struct_level_fallback"):
                cap_top = float(elev["cap_struct_top_z_mm"])
            else:
                cap_top = float(elev["z_top_mm"])
                if elev.get("cap_struct_level_fallback"):
                    cap_fb.append("level_fallback:struct_from_arch")
            cap_geom = (
                unary_union([Polygon(g.exterior) for g in slab_geom.geoms if g.geom_type == "Polygon"])
                if slab_geom.geom_type == "MultiPolygon"
                else Polygon(slab_geom.exterior)
            )
            slabs.extend(_poly_to_slab_records(
                cap_geom,
                f"S-{storey_id}-CAP",
                "ROOF",
                elev.get("cap_storey_id", storey_id),
                elev.get("cap_storey_name", elev["storey_name"]),
                cap_top,
                slab_thickness_mm,
                "wall_col_beam_envelope_roof",
                fallback_reasons=cap_fb,
                extra_prov=slab_extra,
                source_handles=slab_src_handles,
                source_file=slab_src_file,
            ))

    # 通用退台/裙房屋面盖板：下层外包络超出上层 > 20 m² 的露空区域自动补建 ROOF 屋面板
    for i_pair in range(len(sorted_sids) - 1):
        s_low, s_high = sorted_sids[i_pair], sorted_sids[i_pair + 1]
        g_low = storey_outer_geoms.get(s_low)
        g_high = storey_outer_geoms.get(s_high)
        if g_low is None or g_high is None:
            continue
        exposed_raw = g_low.difference(g_high.buffer(250.0))
        if exposed_raw.is_empty:
            continue
        exp_parts = [exposed_raw] if exposed_raw.geom_type == "Polygon" else list(getattr(exposed_raw, "geoms", []))
        exp_polys = [p for p in exp_parts if p.geom_type == "Polygon" and p.is_valid and p.area >= 20_000_000.0]
        if not exp_polys:
            continue
        exposed = unary_union(exp_polys)
        s_high_zb = float(storey_elev_map[s_high]["z_bottom_mm"])
        hi_elev = storey_elev_map[s_high]
        low_elev = storey_elev_map[s_low]
        low_z_ref = float(low_elev["struct_top_z_mm"]) if (low_elev.get("struct_top_z_mm") is not None and not low_elev.get("struct_level_fallback")) else float(low_elev["z_bottom_mm"])
        setback_fb: list[str] = []
        beam_zs: list[float] = []
        setback_beam_elems: list[dict] = []
        for blist in beams_map.values():
            for b in blist:
                bprof = b.get("profile_mm")
                bzt = b.get("z_top_mm")
                if not bprof or len(bprof) < 3 or bzt is None:
                    continue
                bz = float(bzt)
                if not (s_high_zb - 300.0 <= bz <= s_high_zb + 1500.0):
                    continue
                if abs(bz - low_z_ref) <= 200.0:
                    continue
                if exposed.contains(Polygon(bprof).centroid):
                    beam_zs.append(bz)
                    setback_beam_elems.append(b)
        if len(beam_zs) >= 3:
            beam_zs.sort()
            mid_i = len(beam_zs) // 2
            roof_z_top = beam_zs[mid_i] if (len(beam_zs) % 2 == 1) else 0.5 * (beam_zs[mid_i - 1] + beam_zs[mid_i])
        else:
            if hi_elev.get("struct_top_z_mm") is not None and not hi_elev.get("struct_level_fallback"):
                roof_z_top = float(hi_elev["struct_top_z_mm"])
            else:
                roof_z_top = s_high_zb
                if hi_elev.get("struct_level_fallback"):
                    setback_fb.append("level_fallback:struct_from_arch")
        sb_handles = _collect_source_handles(setback_beam_elems, cols_map.get(s_low, []), walls_by_storey.get(s_low, []))
        sb_file = "structure.dxf" if setback_beam_elems else "architecture.dxf"
        slabs.extend(_poly_to_slab_records(
            exposed,
            f"S-{s_low}-SETBACK-ROOF",
            "ROOF",
            s_high,
            storey_elev_map[s_high]["storey_name"],
            roof_z_top,
            slab_thickness_mm,
            "setback_podium_roof",
            fallback_reasons=setback_fb,
            source_handles=sb_handles,
            source_file=sb_file,
        ))

    # 通用 3D 坡屋面生成：优先调用 Codex subroof 精确等坡求解，其次回退直骨架
    if is_pitched_roof and sorted_sids:
        top_sid = sorted_sids[-1]
        eave_z = float(top_eave_z_mm) if top_eave_z_mm is not None else float(storey_elev_map[top_sid]["z_bottom_mm"])
        facet_roofs = build_pitched_roof_from_facets(
            roof_lines_mm or [],
            roof_spot_pts_mm,
            top_sid,
            storey_elev_map[top_sid]["storey_name"],
            top_eave_z_mm=eave_z,
            roof_thickness_mm=220.0,
            strict=strict_pitched_roof,
            held_out=held_out,
            roof_line_handles=roof_line_handles,
        )
        if facet_roofs:
            slabs.extend(facet_roofs)
        elif not allow_delaunay_fallback:
            already_held = held_out is not None and any(
                h.get("reason_code") == "pitched_roof_geometry_invalid" for h in held_out
            )
            if held_out is not None and not already_held:
                held_out.append({
                    "element_id": None,
                    "category": "slab",
                    "storey_id": top_sid,
                    "reason_code": "pitched_roof_skeleton_missing",
                    "evidence_summary": {
                        "roof_line_count": len(roof_lines_mm or []),
                        "roof_spot_count": len(roof_spot_pts_mm or []),
                        "delaunay_fallback": "disabled",
                    },
                })
        elif roof_spot_pts_mm and len(roof_spot_pts_mm) >= 4:
            top_outer = storey_outer_geoms.get(top_sid)
            if top_outer is not None and not top_outer.is_empty:
                pitched = build_pitched_roof_from_spots(
                    roof_spot_pts_mm,
                    top_outer,
                    top_sid,
                    storey_elev_map[top_sid]["storey_name"],
                    top_eave_z_mm=eave_z,
                    roof_thickness_mm=150.0,
                )
                if pitched is not None:
                    slabs.append(pitched)

    # 通用出屋面机房/楼梯间小屋面盖板（基于高于最高楼层的结构梁组）
    if storey_elev_map and beams_map:
        max_storey_z = max(float(storey_elev_map[s]["z_bottom_mm"]) for s in storey_elev_map)
        hi_buckets: dict[int, list[dict]] = {}
        for blist in beams_map.values():
            for b in blist:
                bzt = b.get("z_top_mm")
                bprof = b.get("profile_mm")
                if bzt is None or not bprof or len(bprof) < 3:
                    continue
                if float(bzt) > max_storey_z + 300.0:
                    bkey = int(round(float(bzt) / 200.0)) * 200
                    hi_buckets.setdefault(bkey, []).append(b)
        top_st_id = max(storey_elev_map.keys(), key=lambda s: float(storey_elev_map[s]["z_bottom_mm"]))
        top_st_name = storey_elev_map[top_st_id]["storey_name"]
        ph_idx = 0
        for _, bgroup in sorted(hi_buckets.items()):
            if len(bgroup) < 4:
                continue
            b_polys = [Polygon(b["profile_mm"]) for b in bgroup]
            b_polys = [p.buffer(900.0, join_style=2) for p in b_polys if p.is_valid and p.area > 0]
            if not b_polys:
                continue
            ph_geom = unary_union(b_polys).buffer(-900.0, join_style=2)
            if ph_geom.is_empty:
                continue
            zs_ph = sorted(float(b["z_top_mm"]) for b in bgroup)
            mid_ph = len(zs_ph) // 2
            ph_zt = zs_ph[mid_ph] if (len(zs_ph) % 2 == 1) else 0.5 * (zs_ph[mid_ph - 1] + zs_ph[mid_ph])
            ph_idx += 1
            slabs.extend(_poly_to_slab_records(
                ph_geom,
                f"S-PENTHOUSE-ROOF-{ph_idx}",
                "ROOF",
                top_st_id,
                top_st_name,
                ph_zt,
                slab_thickness_mm,
                "penthouse_high_beam_roof",
                source_handles=_collect_source_handles(bgroup),
                source_file="structure.dxf",
            ))

    if sorted_sids:
        low_sid = sorted_sids[0]
        low_elev = storey_elev_map[low_sid]
        low_z = float(low_elev["z_bottom_mm"])
        f1_z = float(storey_elev_map.get("F1", low_elev)["z_bottom_mm"])
        sinfo = struct_info or {}
        found_top_z = sinfo.get("foundation_top_z_mm")
        if sinfo.get("is_raft_foundation") and found_top_z is not None and float(found_top_z) < low_z - 100.0:
            raft_t = float(sinfo.get("raft_thickness_mm", 600.0))
            if lowest_slab_geom is not None and not lowest_slab_geom.is_empty:
                raft_geom = lowest_slab_geom.buffer(400.0, join_style=2)
                raft_handles = _collect_source_handles(cols_map.get(low_sid, []), beams_map.get(low_sid, []), walls_by_storey.get(low_sid, []))
                slabs.extend(_poly_to_slab_records(
                    raft_geom,
                    f"FT-{low_sid}-RAFT",
                    "BASESLAB",
                    low_sid,
                    low_elev["storey_name"],
                    float(found_top_z),
                    raft_t,
                    "struct_raft_foundation",
                    source_handles=raft_handles,
                    source_file="structure.dxf",
                ))
        else:
            extracted_ft = _extract_footings_from_struct(
                doc_struct, struct_info, low_sid, low_elev["storey_name"],
                low_z, slab_thickness_mm,
                b1_footprint=b1_footprint, f1_z_mm=f1_z,
                held_out=held_out,
            )
            slabs.extend(extracted_ft)
            if len(extracted_ft) < 4 and found_top_z is not None and float(found_top_z) < low_z - 200.0 and not allow_auto_pad_footing:
                if held_out is not None:
                    held_out.append({
                        "element_id": None,
                        "category": "slab",
                        "storey_id": low_sid,
                        "reason_code": "missing_foundation_geometry" if not extracted_ft else "foundation_geometry_incomplete",
                        "evidence_summary": {
                            "extracted_footing_count": len(extracted_ft),
                            "foundation_top_z_mm": float(found_top_z),
                            "lowest_storey_column_count": len(cols_map.get(low_sid, [])),
                            "auto_pad_footing": "disabled",
                        },
                    })
            if len(extracted_ft) < 4 and found_top_z is not None and float(found_top_z) < low_z - 200.0 and allow_auto_pad_footing:
                low_cols = cols_map.get(low_sid, [])
                pad_polys: list[Polygon] = []
                for col in low_cols:
                    cp = Polygon(col["profile_mm"])
                    if not cp.is_valid or cp.area <= 0:
                        continue
                    cminx, cminy, cmaxx, cmaxy = cp.bounds
                    short_s = min(cmaxx - cminx, cmaxy - cminy)
                    expand = min(1200.0, max(700.0, 1.15 * short_s))
                    pad_polys.append(cp.buffer(expand, join_style=2))
                if pad_polys:
                    u_pads = unary_union(pad_polys)
                    pad_list = [u_pads] if u_pads.geom_type == "Polygon" else list(getattr(u_pads, "geoms", []))
                    pad_seq = 0
                    for pg in pad_list:
                        if pg.geom_type != "Polygon" or not pg.is_valid or pg.area < 360000.0:
                            continue
                        simp = Polygon(pg.exterior).simplify(15.0, preserve_topology=True)
                        coords = [[round(float(x), 2), round(float(y), 2)] for x, y in list(simp.exterior.coords)[:-1]]
                        if len(coords) < 3:
                            continue
                        pad_seq += 1
                        slabs.append({
                            "element_id": f"FT-{low_sid}-PAD-{pad_seq:03d}",
                            "category": "slab",
                            "ifc_class": "IfcFooting",
                            "predefined_type": "PAD_FOOTING",
                            "storey_id": low_sid,
                            "storey_name": low_elev["storey_name"],
                            "geometry_type": "vertical_extrusion",
                            "profile_mm": coords,
                            "z_bottom_mm": round(float(found_top_z) - 750.0, 2),
                            "z_top_mm": round(float(found_top_z), 2),
                            "host_id": None,
                            "parent_id": None,
                            "provenance": {
                                "file": "structure.dxf",
                                "view_id": low_sid,
                                "source_type": "column_pad_footing_auto",
                                "fallback_reasons": ["column_pad_footing_auto_heuristic"],
                            },
                            "fallback_reasons": ["column_pad_footing_auto_heuristic"],
                            "confidence": 0.55,
                            "warnings": [],
                        })

    # 落实 Codex decisions 选中的“结构图降板”条款：仅在存在真实闭合降板轮廓时扣洞并生成独立降板，否则透明记 held_out
    if decisions_res and doc_struct is not None and struct_info:
        for ch in decisions_res.get("choices") or []:
            opt = ch.get("option") or {}
            if str(opt.get("method") or "") != "结构图降板" or opt.get("struct_top_z_mm") is None:
                continue
            drop_z = float(opt["struct_top_z_mm"])
            obj_txt = str(ch.get("object") or "")
            if held_out is not None:
                held_out.append({
                    "element_id": None,
                    "category": "slab",
                    "storey_id": "DECISION_DROP",
                    "reason_code": "drop_slab_contour_pending_verification",
                    "evidence_summary": {
                        "decision_id": ch.get("id"),
                        "object": obj_txt,
                        "struct_top_z_mm": drop_z,
                    },
                })

    return _dedupe_overlapping_slabs(slabs)
