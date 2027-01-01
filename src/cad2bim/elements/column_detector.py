# -*- coding: utf-8 -*-
"""
柱识别模块（支持建筑图 + 结构图互补提取，零题号硬编码）。

提取通道：
1. 封闭 `LWPOLYLINE` 矩形/多边形（如 S-Cols / Pkpm_柱涂实）；
2. 散 `LINE` / 2 点 `LWPOLYLINE` 经 `shapely.ops.polygonize` 自动闭合为柱截面；
3. 柱 `INSERT` 块（如 `_FZHK`），取其外接框矩形或虚拟实体轮廓；
4. 混凝土实填 `HATCH` 外环（过滤墙体细长条，仅保留矩形度 ≥ 0.75、边长 180..1800 mm、宽高比 ≤ 3.5 的独立柱块）。
"""

from __future__ import annotations

import math
import re

import numpy as np
from ezdxf import bbox as ezbbox
from scipy.interpolate import LinearNDInterpolator
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize
from shapely.strtree import STRtree

from cad2bim.geo.grid_aligner import apply_transform_2d
from cad2bim.views.dxf_utils import (
    decode_dxf_escapes,
    get_effective_handle,
    get_text_anchor_xy,
    get_text_content,
    iter_filtered_entities,
)
from cad2bim.obs import counters as _counters


def _is_column_layer(layer_name: str, allow_hatch_layer: bool = False) -> bool:
    decoded = decode_dxf_escapes(layer_name or "")
    u = decoded.upper()
    if any(skip in u for skip in ("TEXT", "DIM", "REIN", "HOOP", "MAINBAR", "FOCUS", "LOCAL", "PATT")):
        return False
    if any(skip_cn in decoded for skip_cn in ("标注", "箍筋", "纵筋", "文字", "表", "说明")):
        return False
    if allow_hatch_layer and ("柱涂实" in decoded or ("填充" in decoded and "柱" in decoded)):
        return True
    if u in ("S_CL", "S-CL", "CL") or u.endswith(("_CL", "-CL")):
        return True
    return any(k in u for k in ("COL", "ZHU")) or ("柱" in decoded)


def _insert_geom_only_bbox(ent):
    """仅对 INSERT 内部的几何实体计算外框，排除 TEXT/MTEXT/ATTRIB 干扰偏移。"""
    geom_ents = []
    try:
        for ve in ent.virtual_entities():
            if ve.dxftype() in ("LINE", "LWPOLYLINE", "POLYLINE", "SOLID", "ARC", "CIRCLE"):
                geom_ents.append(ve)
    except Exception:
        pass  # 刻意静默：图元级异常不可枚举，raise 会让整题失败
        _counters.note_swallow("column_detector._insert_geom_only_bbox")
    target = geom_ents if geom_ents else [ent]
    try:
        ext = ezbbox.extents(target, fast=True)
        return ext if ext.has_data else None
    except Exception:
        return None


def _strip_collinear_ring_vertices(
    coords: list[tuple[float, float]],
    angle_tol_deg: float = 3.0,
) -> list[tuple[float, float]]:
    """移除闭合多边形外环上的重复点与共线冗余中点（含首尾衔接处）。"""
    raw = [(float(x), float(y)) for x, y in coords[:-1]] if len(coords) >= 2 else []
    pts: list[tuple[float, float]] = []
    for p in raw:
        if not pts or math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) >= 1e-3:
            pts.append(p)
    while len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-3:
        pts.pop()
    if len(pts) < 3:
        return pts

    cos_tol = math.cos(math.radians(angle_tol_deg))
    changed = True
    while changed and len(pts) >= 4:
        changed = False
        n = len(pts)
        next_pts: list[tuple[float, float]] = []
        for i in range(n):
            prev_p = pts[(i - 1) % n]
            cur_p = pts[i]
            nxt_p = pts[(i + 1) % n]
            v1x, v1y = cur_p[0] - prev_p[0], cur_p[1] - prev_p[1]
            v2x, v2y = nxt_p[0] - cur_p[0], nxt_p[1] - cur_p[1]
            l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            if l1 < 1e-3 or l2 < 1e-3:
                changed = True
                continue
            dot = (v1x * v2x + v1y * v2y) / (l1 * l2)
            if dot >= cos_tol:
                changed = True
                continue
            next_pts.append(cur_p)
        pts = next_pts
    return pts


def _valid_col_poly(poly: Polygon, has_nearby_col_mark: bool = False) -> Polygon | None:
    if poly is None or poly.is_empty or not poly.is_valid or poly.interiors or poly.area < 30000.0 or poly.area > 2500000.0:
        return None
    mrr = poly.minimum_rotated_rectangle
    if not mrr.is_valid or mrr.area <= 0:
        return None
    rectangularity = poly.area / mrr.area
    coords = list(mrr.exterior.coords)
    if len(coords) < 5:
        return None
    e1 = math.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
    e2 = math.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
    short_s, long_s = min(e1, e2), max(e1, e2)

    # 1. 标准矩形/近似矩形柱通道（保持既有口径零回归）
    if rectangularity >= 0.72:
        if short_s < 180.0 or long_s > 1800.0:
            return None
        if short_s > 0 and (long_s / short_s) > 3.5:
            return None
        return poly

    # 2. 正交异形暗柱通道（L/T/十字/阶梯型 YBZ/GBZ/AZ，保留真实多边形轮廓）
    if rectangularity < 0.38:
        return None
    simp = poly.simplify(5.0, preserve_topology=True)
    if simp.is_empty or not simp.is_valid or simp.geom_type != "Polygon":
        return None
    if simp.area < 60_000.0 or simp.area > 2_500_000.0:
        return None
    minx, miny, maxx, maxy = simp.bounds
    if max(maxx - minx, maxy - miny) > 3200.0 or long_s > 3000.0:
        return None
    if short_s <= 0.0 or (long_s / short_s) > 5.0:
        return None

    pts = _strip_collinear_ring_vertices(list(simp.exterior.coords), angle_tol_deg=3.0)
    if not (6 <= len(pts) <= 12):
        return None

    n_pts = len(pts)
    edge_vecs: list[tuple[float, float]] = []
    edge_lens: list[float] = []
    for idx in range(n_pts):
        p0 = pts[idx]
        p1 = pts[(idx + 1) % n_pts]
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        elen = math.hypot(dx, dy)
        if elen < 179.5:
            return None
        edge_lens.append(elen)
        edge_vecs.append((dx / elen, dy / elen))

    sin_tol = math.sin(math.radians(3.0))
    cos_tol = math.cos(math.radians(3.0))
    for idx in range(n_pts):
        ux0, uy0 = edge_vecs[idx]
        ux1, uy1 = edge_vecs[(idx + 1) % n_pts]
        dot = ux0 * ux1 + uy0 * uy1
        if not (abs(dot) <= sin_tol or dot >= cos_tol):
            return None

    clean_poly = Polygon(pts)
    if not clean_poly.is_valid or clean_poly.area < 60_000.0 or clean_poly.area > 2_500_000.0:
        return None

    # 肢厚合理性校验：至少约 170~180 mm 实肢，且排除无标注的粗大非柱实块
    eroded_min = clean_poly.buffer(-85.0)
    if eroded_min.is_empty or eroded_min.area <= 0.0:
        return None
    eroded_thick = clean_poly.buffer(-300.0)
    if not has_nearby_col_mark and (eroded_thick.area / clean_poly.area) > 0.85:
        return None
    min_edge = min(edge_lens)
    max_limb = 800.0 if has_nearby_col_mark else 600.0
    if not (170.0 <= min_edge <= max_limb):
        return None
    return clean_poly


def _in_excluded_bboxes(x: float, y: float, excluded_bboxes: list[list[float]] | None) -> bool:
    if not excluded_bboxes:
        return False
    for bb in excluded_bboxes:
        if len(bb) >= 4 and bb[0] <= x <= bb[2] and bb[1] <= y <= bb[3]:
            return True
    return False


def _extract_column_polygons(
    doc,
    bbox_mm: list[float],
    mat: list[list[float]],
    include_hatch: bool = False,
    precollected_ents: list | None = None,
    excluded_bboxes: list[list[float]] | None = None,
) -> list[tuple[Polygon, str]]:
    x0, y0, x1, y1 = bbox_mm
    raw_polys: list[tuple[Polygon, str]] = []
    loose_lines: list[tuple[LineString, str]] = []

    def _pred(ly: str) -> bool:
        return _is_column_layer(ly, allow_hatch_layer=include_hatch)

    entities = (
        precollected_ents
        if precollected_ents is not None
        else list(
            iter_filtered_entities(
                doc, _pred, cache_key="column_hatch" if include_hatch else "column_plain"
            )
        )
    )
    for ent in entities:
        et = ent.dxftype()
        ly = ent.dxf.layer
        is_col = _is_column_layer(ly, allow_hatch_layer=False)
        is_hatch_col = include_hatch and (et == "HATCH") and _is_column_layer(ly, allow_hatch_layer=True)
        if not (is_col or is_hatch_col):
            continue

        ent_hdl = get_effective_handle(ent)
        if et == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in ent.get_points()]
            if len(pts) < 2:
                continue
            mx = sum(p[0] for p in pts) / len(pts)
            my = sum(p[1] for p in pts) / len(pts)
            if not (x0 <= mx <= x1 and y0 <= my <= y1) or _in_excluded_bboxes(mx, my, excluded_bboxes):
                continue
            if ent.closed and len(pts) >= 4:
                gpts = [apply_transform_2d(p, mat) for p in pts]
                vp = _valid_col_poly(Polygon(gpts))
                if vp is not None:
                    raw_polys.append((vp, ent_hdl))
            else:
                for a, b in zip(pts, pts[1:]):
                    ga, gb = apply_transform_2d(a, mat), apply_transform_2d(b, mat)
                    if math.hypot(gb[0] - ga[0], gb[1] - ga[1]) >= 100.0:
                        loose_lines.append((LineString([ga, gb]), ent_hdl))

        elif et == "LINE":
            s, t = ent.dxf.start, ent.dxf.end
            mx, my = (s.x + t.x) * 0.5, (s.y + t.y) * 0.5
            if not (x0 <= mx <= x1 and y0 <= my <= y1) or _in_excluded_bboxes(mx, my, excluded_bboxes):
                continue
            ga, gb = apply_transform_2d((float(s.x), float(s.y)), mat), apply_transform_2d((float(t.x), float(t.y)), mat)
            if math.hypot(gb[0] - ga[0], gb[1] - ga[1]) >= 100.0:
                loose_lines.append((LineString([ga, gb]), ent_hdl))

        elif et == "INSERT":
            pt = ent.dxf.insert
            if not (x0 <= pt.x <= x1 and y0 <= pt.y <= y1) or _in_excluded_bboxes(float(pt.x), float(pt.y), excluded_bboxes):
                continue
            ext = _insert_geom_only_bbox(ent)
            if ext is None:
                continue
            corners_loc = [
                (float(ext.extmin.x), float(ext.extmin.y)),
                (float(ext.extmax.x), float(ext.extmin.y)),
                (float(ext.extmax.x), float(ext.extmax.y)),
                (float(ext.extmin.x), float(ext.extmax.y)),
            ]
            gpts = [apply_transform_2d(p, mat) for p in corners_loc]
            vp = _valid_col_poly(Polygon(gpts))
            if vp is not None:
                raw_polys.append((vp, ent_hdl))

        elif et == "SOLID":
            try:
                raw_pts = [ent.dxf.vtx0, ent.dxf.vtx1, ent.dxf.vtx2, ent.dxf.vtx3]
                pts = [(float(p.x), float(p.y)) for p in raw_pts]
                mx = sum(p[0] for p in pts) / 4.0
                my = sum(p[1] for p in pts) / 4.0
                if not (x0 <= mx <= x1 and y0 <= my <= y1) or _in_excluded_bboxes(mx, my, excluded_bboxes):
                    continue
                gpts = [apply_transform_2d(p, mat) for p in pts]
                # SOLID 常见蝴蝶结顶点顺序 (0,1,3,2)，尝试原序与交换后序
                vp = _valid_col_poly(Polygon(gpts))
                if vp is None:
                    vp = _valid_col_poly(Polygon([gpts[0], gpts[1], gpts[3], gpts[2]]))
                if vp is not None:
                    raw_polys.append((vp, ent_hdl))
            except Exception:
                continue

        elif is_hatch_col:
            for path in ent.paths:
                pts_loc: list[tuple[float, float]] = []
                if hasattr(path, "vertices") and path.vertices:
                    pts_loc = [(float(v[0]), float(v[1])) for v in path.vertices]
                elif hasattr(path, "edges") and path.edges:
                    for edge in path.edges:
                        if hasattr(edge, "start"):
                            pts_loc.append((float(edge.start[0]), float(edge.start[1])))
                if len(pts_loc) < 3:
                    continue
                mx = sum(p[0] for p in pts_loc) / len(pts_loc)
                my = sum(p[1] for p in pts_loc) / len(pts_loc)
                if not (x0 <= mx <= x1 and y0 <= my <= y1) or _in_excluded_bboxes(mx, my, excluded_bboxes):
                    continue
                gpts = [apply_transform_2d(p, mat) for p in pts_loc]
                vp = _valid_col_poly(Polygon(gpts))
                if vp is not None:
                    raw_polys.append((vp, ent_hdl))

    # 对散线段执行 polygonize 自动闭合柱矩形（保留真实来源句柄，禁止伪造 "polygonized"）
    if loose_lines:
        try:
            # 轻度量化避免 0.1 mm 端点微小缝隙导致闭合失败
            snapped_lines = [
                LineString([(round(c[0], 0), round(c[1], 0)) for c in ln.coords])
                for ln, _ in loose_lines
            ]
            line_handles = [
                str(hdl).strip() if (hdl is not None and str(hdl).strip()) else None
                for _, hdl in loose_lines
            ]
            line_tree = STRtree(snapped_lines)
            for poly in polygonize(snapped_lines):
                vp = _valid_col_poly(poly)
                if vp is not None:
                    edge_buf = vp.exterior.buffer(5.0)
                    matched_handles: list[str] = []
                    seen_h: set[str] = set()
                    for li in line_tree.query(edge_buf):
                        li_int = int(li)
                        lh = line_handles[li_int]
                        if lh and lh not in seen_h and snapped_lines[li_int].intersects(edge_buf):
                            seen_h.add(lh)
                            matched_handles.append(lh)
                    raw_polys.append((vp, matched_handles[0] if matched_handles else None))
        except Exception:
            pass  # 刻意静默：图元级异常不可枚举，raise 会让整题失败
            _counters.note_swallow("column_detector._pred")

    return raw_polys


def _dedupe_column_polys(
    candidates: list[tuple[Polygon, str]],
    existing_polys: list[Polygon] | None = None,
) -> list[tuple[Polygon, str]]:
    kept: list[tuple[Polygon, str]] = []
    all_polys: list[Polygon] = list(existing_polys or [])
    tree = STRtree(all_polys) if all_polys else None
    pending: list[Polygon] = []

    candidates.sort(key=lambda it: -it[0].area)
    for poly, hdl in candidates:
        dup = False
        if tree is not None:
            for idx in tree.query(poly.buffer(50.0)):
                other = all_polys[int(idx)]
                if poly.intersects(other):
                    inter = poly.intersection(other).area
                    if inter / min(poly.area, other.area) > 0.35:
                        dup = True
                        break
                elif poly.centroid.distance(other.centroid) < 120.0:
                    dup = True
                    break
        if not dup and pending:
            for other in pending:
                if poly.intersects(other):
                    inter = poly.intersection(other).area
                    if inter / min(poly.area, other.area) > 0.35:
                        dup = True
                        break
                elif poly.centroid.distance(other.centroid) < 120.0:
                    dup = True
                    break
        if dup:
            continue
        kept.append((poly, hdl))
        pending.append(poly)
        if len(pending) >= 40:
            all_polys.extend(pending)
            pending.clear()
            tree = STRtree(all_polys)
    return kept


def _poly_to_col_elem(
    poly: Polygon,
    handle: str | list[str] | None,
    storey_id: str,
    storey_name: str,
    z_bottom_mm: float,
    z_top_mm: float,
    seq: int,
    source_file: str,
    view_id: str,
    *,
    fallback_reasons: list[str] | None = None,
    prov_extra: dict | None = None,
) -> dict:
    # 保证输出简洁闭合多边形（不含重复末点）
    simp = poly.simplify(5.0, preserve_topology=True)
    coords = [[round(float(x), 2), round(float(y), 2)] for x, y in list(simp.exterior.coords)[:-1]]
    raw_handles = [handle] if isinstance(handle, str) else list(handle or [])
    clean_h = [
        str(h).strip()
        for h in raw_handles
        if h is not None and str(h).strip().lower() not in ("", "none", "null", "polygonized")
    ]
    prov = {
        "file": source_file,
        "view_id": view_id,
        "handles": clean_h,
        "source_type": "column_contour",
    }
    if prov_extra:
        prov.update(prov_extra)
    reasons = list(dict.fromkeys(fallback_reasons or []))
    if reasons:
        prov["fallback_reasons"] = reasons
    return {
        "element_id": f"C-{storey_id}-{seq:03d}",
        "category": "column",
        "ifc_class": "IfcColumn",
        "predefined_type": None,
        "storey_id": storey_id,
        "storey_name": storey_name,
        "geometry_type": "vertical_extrusion",
        "profile_mm": coords,
        "z_bottom_mm": round(float(z_bottom_mm), 2),
        "z_top_mm": round(float(z_top_mm), 2),
        "host_id": None,
        "parent_id": None,
        "provenance": prov,
        "fallback_reasons": reasons,
        "confidence": 0.75 if source_file == "structure.dxf" else 0.7,
        "warnings": [],
    }


def detect_columns_in_arch_view(
    doc_arch,
    view: dict,
    frame: dict,
    z_bottom_mm: float,
    z_top_mm: float,
    include_hatch: bool = False,
) -> list[dict]:
    """在建筑平面图视图中识别柱截面（默认关闭通用填充层避免误采墙体短段）。"""
    raw = _extract_column_polygons(doc_arch, view["bbox_mm"], frame["transform_2d"], include_hatch=include_hatch)
    deduped = _dedupe_column_polys(raw)
    return [
        _poly_to_col_elem(
            poly, hdl, view["view_id"], view["storey_name"],
            z_bottom_mm, z_top_mm, i + 1, "architecture.dxf", view["view_id"],
        )
        for i, (poly, hdl) in enumerate(deduped)
    ]


def _median_short_side_mm(raw_polys: list[tuple[Polygon, str]]) -> float:
    """
    估算柱截面短边中位数（供识别 2:1 放大柱配筋详图）：
    优先仅统计标准矩形柱（rectangularity >= 0.72）的最小外接矩形短边；
    若整图仅含正交异形暗柱（L/T/十字），改用其最小外环边长（即真实肢厚），
    防止 1:1 的 1000×1200 mm 暗柱被误判为 2:1 放大详图而整图跳过。
    """
    rect_sides: list[float] = []
    ortho_limb_sides: list[float] = []
    for poly, _ in raw_polys:
        if poly is None or poly.is_empty or not poly.is_valid:
            continue
        mrr = poly.minimum_rotated_rectangle
        if not mrr.is_valid or mrr.area <= 0.0:
            continue
        coords = list(mrr.exterior.coords)
        if len(coords) < 5:
            continue
        e1 = math.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
        e2 = math.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
        if (poly.area / mrr.area) >= 0.72:
            rect_sides.append(min(e1, e2))
        else:
            simp = poly.simplify(5.0, preserve_topology=True)
            if not simp.is_empty and simp.geom_type == "Polygon":
                ring = _strip_collinear_ring_vertices(list(simp.exterior.coords), angle_tol_deg=3.0)
                if len(ring) >= 4:
                    elens = [
                        math.hypot(ring[(i + 1) % len(ring)][0] - ring[i][0], ring[(i + 1) % len(ring)][1] - ring[i][1])
                        for i in range(len(ring))
                    ]
                    if elens:
                        ortho_limb_sides.append(min(elens))
    if rect_sides:
        return float(np.median(rect_sides))
    if ortho_limb_sides:
        return float(np.median(ortho_limb_sides))
    return 0.0


def extend_columns_z_extents(
    columns_by_storey: dict[str, list[dict]],
    storey_elev_map: dict[str, dict],
    foundation_top_z_mm: float | None = None,
    roof_spot_pts_mm: list[tuple[float, float, float]] | None = None,
    roof_slab_deduct_mm: float = 300.0,
) -> dict[str, int]:
    """
    通用柱 Z 轴延伸（零题号硬编码）：
    1. 柱脚延伸：若结构图提取出有效基础顶标高，将最低楼层贴地柱底延伸至基础顶；
    2. 柱顶延伸：若屋顶平面图同时含檐口与更高屋脊高程点（≥4 点非共线），
       构建连续坡屋面插值曲面，将最高非屋顶层柱顶按 `z_roof - 300 mm` 向上延伸。
    """
    stats = {"extended_bottom": 0, "extended_top": 0}
    if not storey_elev_map or not columns_by_storey:
        return stats

    sorted_sids = sorted(storey_elev_map.keys(), key=lambda s: float(storey_elev_map[s]["elevation_mm"] if "elevation_mm" in storey_elev_map[s] else storey_elev_map[s]["z_bottom_mm"]))
    # 1) 最低楼层柱底延伸至基础顶标高（已由显式结构标高锚定，清除 level_fallback:struct_bottom）
    if foundation_top_z_mm is not None:
        lowest_sid = sorted_sids[0]
        lowest_z = float(storey_elev_map[lowest_sid]["z_bottom_mm"])
        if foundation_top_z_mm <= lowest_z - 20.0:
            raw_l_sz = storey_elev_map[lowest_sid].get("struct_top_z_mm")
            lowest_struct_z = float(raw_l_sz) if raw_l_sz is not None else lowest_z
            for col in columns_by_storey.get(lowest_sid, []):
                col_zb = float(col["z_bottom_mm"])
                if col_zb > float(foundation_top_z_mm) + 10.0 and (
                    abs(col_zb - lowest_z) <= 150.0 or abs(col_zb - lowest_struct_z) <= 150.0
                ):
                    col["z_bottom_mm"] = round(float(foundation_top_z_mm), 2)
                    prov = col.setdefault("provenance", {})
                    prov["z_bottom_extended_to_foundation"] = round(float(foundation_top_z_mm), 1)
                    prov.pop("level_fallback_bottom", None)
                    if isinstance(col.get("fallback_reasons"), list):
                        col["fallback_reasons"] = [r for r in col["fallback_reasons"] if r != "level_fallback:struct_bottom"]
                    if isinstance(prov.get("fallback_reasons"), list):
                        prov["fallback_reasons"] = [r for r in prov["fallback_reasons"] if r != "level_fallback:struct_bottom"]
                    stats["extended_bottom"] += 1

    # 2) 最高非屋顶层柱顶向坡屋面高程曲面延伸
    non_roof_sids = [s for s in sorted_sids if s != "RF" and columns_by_storey.get(s)]
    if roof_spot_pts_mm and len(roof_spot_pts_mm) >= 4 and non_roof_sids:
        top_sid = non_roof_sids[-1]
        top_cols = columns_by_storey.get(top_sid, [])
        if top_cols:
            top_eave_z = float(storey_elev_map[top_sid]["z_top_mm"])
            zs = [p[2] for p in roof_spot_pts_mm]
            has_ridge = any(z > top_eave_z + 400.0 for z in zs)
            has_eave = any(abs(z - top_eave_z) <= 600.0 for z in zs)
            if has_ridge and has_eave:
                pts_xy = np.array([[p[0], p[1]] for p in roof_spot_pts_mm], dtype=float)
                vals_z = np.array(zs, dtype=float)
                try:
                    interp = LinearNDInterpolator(pts_xy, vals_z)
                    for col in top_cols:
                        poly = Polygon(col["profile_mm"])
                        if not poly.is_valid:
                            continue
                        cx, cy = float(poly.centroid.x), float(poly.centroid.y)
                        zr = float(interp(cx, cy))
                        if not math.isfinite(zr):
                            continue
                        target_zt = zr - float(roof_slab_deduct_mm)
                        if target_zt > float(col["z_top_mm"]) + 50.0:
                            col["z_top_mm"] = round(target_zt, 2)
                            col.setdefault("provenance", {})["z_top_extended_to_roof"] = round(target_zt, 1)
                            stats["extended_top"] += 1
                except Exception:
                    pass  # 刻意静默：图元级异常不可枚举，raise 会让整题失败
                    _counters.note_swallow("column_detector.extend_columns_z_extents")
    return stats


def _oversized_2to1_rect_short_sides(
    bbox_mm: list[float],
    mat: list[list[float]],
    precollected_ents: list,
    excluded_bboxes: list[list[float]] | None = None,
) -> list[float]:
    """
    统计视图内因 2:1 放大（如 850x850 -> 1700x1700，面积 2.89e6 > 2.5e6）而被常规面积上限滤掉的矩形柱短边，
    避免混合 2:1 柱详图因超大柱被滤除而把中位短边压低到 < 950 mm 误充 1:1 专用柱图。
    """
    x0, y0, x1, y1 = bbox_mm
    sides: list[float] = []
    for ent in precollected_ents:
        et = ent.dxftype()
        if et != "LWPOLYLINE" or not ent.closed:
            continue
        if not _is_column_layer(ent.dxf.layer, allow_hatch_layer=False):
            continue
        pts = [(float(p[0]), float(p[1])) for p in ent.get_points()]
        if len(pts) < 4:
            continue
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        if not (x0 <= mx <= x1 and y0 <= my <= y1) or _in_excluded_bboxes(mx, my, excluded_bboxes):
            continue
        pg = Polygon([apply_transform_2d(p, mat) for p in pts])
        if not pg.is_valid or pg.interiors or not (2_500_000.0 < pg.area <= 6_500_000.0):
            continue
        mrr = pg.minimum_rotated_rectangle
        if mrr is None or not mrr.is_valid or mrr.area <= 0.0:
            continue
        if (pg.area / mrr.area) < 0.80:
            continue
        coords = list(mrr.exterior.coords)
        if len(coords) < 5:
            continue
        e1 = math.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
        e2 = math.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
        short_s, long_s = min(e1, e2), max(e1, e2)
        if 950.0 <= short_s <= 2600.0 and long_s <= 3600.0 and (long_s / short_s) <= 3.5:
            sides.append(short_s)
    return sides


def apply_axis_column_top_overrides(
    columns_by_storey: dict[str, list[dict]],
    plans: list[dict],
    storey_elev_map: dict[str, dict],
    *,
    fallback_gx: dict[str, float] | None = None,
    fallback_gy: dict[str, float] | None = None,
    axis_tol_mm: float = 600.0,
    min_delta_mm: float = 200.0,
    max_delta_mm: float = 6000.0,
) -> int:
    """
    通用轴线柱顶标高附注延伸（例如 `4.3、4、5、6、7轴线柱顶标高为20.400。`）：
    - 对目标楼层中落在附注指定全局轴线 <= 600 mm 范围内、且覆写标高高于当前柱顶 (200, 6000] mm 的柱，
      将其 `z_top_mm` 延伸至附注标高并记录 `provenance["axis_note_z_top_mm"]`；
    - 同步归并同楼层同平面位置（<= 350 mm）且被新柱段完全包含的冗余上部短柱段，合并真实句柄避免竖向重叠重复。
    """
    if not columns_by_storey or not plans:
        return 0
    extended = 0
    extended_by_storey: dict[str, list[dict]] = {}

    for plan in plans:
        overrides = plan.get("axis_col_top_overrides") or []
        if not overrides:
            continue
        frame = plan.get("frame") or {}
        raw_gx = frame.get("global_x_axes_mm") or fallback_gx or {}
        raw_gy = frame.get("global_y_axes_mm") or fallback_gy or {}
        gx = {str(k).strip().upper(): float(v) for k, v in raw_gx.items()}
        gy = {str(k).strip().upper(): float(v) for k, v in raw_gy.items()}
        if not gx and not gy:
            continue

        x_bounds = (min(gx.values()) - 1000.0, max(gx.values()) + 1000.0) if len(gx) >= 2 else None
        y_bounds = (min(gy.values()) - 1000.0, max(gy.values()) + 1000.0) if len(gy) >= 2 else None

        target_sids = [sid for sid in (plan.get("target_storey_ids") or []) if sid in columns_by_storey]
        if not target_sids:
            continue

        for ov in overrides:
            override_z = float(ov["z_top_mm"])
            target_xs: list[float] = []
            target_ys: list[float] = []
            for ax in (ov.get("axes") or []):
                ak = str(ax).strip().upper()
                if ak in gx:
                    target_xs.append(gx[ak])
                if ak in gy:
                    target_ys.append(gy[ak])
            for rng in (ov.get("axis_ranges") or []):
                if not isinstance(rng, (list, tuple)) or len(rng) != 2:
                    continue
                a0 = str(rng[0]).strip().upper()
                a1 = str(rng[1]).strip().upper()
                if a0 in gx and a1 in gx:
                    lo, hi = min(gx[a0], gx[a1]), max(gx[a0], gx[a1])
                    for v in gx.values():
                        if lo - 1.0 <= v <= hi + 1.0:
                            target_xs.append(v)
                if a0 in gy and a1 in gy:
                    lo, hi = min(gy[a0], gy[a1]), max(gy[a0], gy[a1])
                    for v in gy.values():
                        if lo - 1.0 <= v <= hi + 1.0:
                            target_ys.append(v)
            if not target_xs and not target_ys:
                continue

            for sid in target_sids:
                for col in columns_by_storey.get(sid, []):
                    prof = col.get("profile_mm") or []
                    if len(prof) < 3 or col.get("z_top_mm") is None:
                        continue
                    poly = Polygon(prof)
                    if not poly.is_valid or poly.is_empty:
                        continue
                    cx, cy = float(poly.centroid.x), float(poly.centroid.y)
                    if x_bounds is not None and not (x_bounds[0] <= cx <= x_bounds[1]):
                        continue
                    if y_bounds is not None and not (y_bounds[0] <= cy <= y_bounds[1]):
                        continue
                    on_axis = (
                        any(abs(cx - tx) <= axis_tol_mm for tx in target_xs)
                        or any(abs(cy - ty) <= axis_tol_mm for ty in target_ys)
                    )
                    if not on_axis:
                        continue
                    cur_zt = float(col["z_top_mm"])
                    delta = override_z - cur_zt
                    if min_delta_mm < delta <= max_delta_mm:
                        col["z_top_mm"] = round(override_z, 2)
                        prov = col.setdefault("provenance", {})
                        prov["axis_note_z_top_mm"] = round(override_z, 2)
                        if plan.get("view_id"):
                            prov["axis_note_view_id"] = plan["view_id"]
                        extended += 1
                        extended_by_storey.setdefault(sid, []).append(col)

    # 归并同层同位且已被延伸柱段完全覆盖的上部冗余短柱段（保留其真实句柄）
    for sid, ext_cols in extended_by_storey.items():
        if not ext_cols:
            continue
        ext_ids = {id(c) for c in ext_cols}
        ext_info = [
            (c, Polygon(c["profile_mm"]).centroid, float(c["z_bottom_mm"]), float(c["z_top_mm"]))
            for c in ext_cols
            if len(c.get("profile_mm") or []) >= 3 and c.get("z_bottom_mm") is not None and c.get("z_top_mm") is not None
        ]
        kept_list: list[dict] = []
        for col in columns_by_storey.get(sid, []):
            if id(col) in ext_ids:
                kept_list.append(col)
                continue
            prof = col.get("profile_mm") or []
            if len(prof) < 3 or col.get("z_bottom_mm") is None or col.get("z_top_mm") is None:
                kept_list.append(col)
                continue
            c_pt = Polygon(prof).centroid
            c_zb, c_zt = float(col["z_bottom_mm"]), float(col["z_top_mm"])
            subsumer = None
            for ec, e_pt, e_zb, e_zt in ext_info:
                if c_pt.distance(e_pt) <= 350.0 and c_zb >= (e_zb + 500.0) and c_zt <= (e_zt + 100.0):
                    subsumer = ec
                    break
            if subsumer is not None:
                s_prov = subsumer.setdefault("provenance", {})
                merged_h = list(dict.fromkeys([*_clean_col_handles(subsumer), *_clean_col_handles(col)]))
                if merged_h:
                    s_prov["handles"] = merged_h
                continue
            kept_list.append(col)
        columns_by_storey[sid] = kept_list

    return extended


def detect_columns_from_struct(
    doc_struct,
    struct_info: dict,
    storey_elev_map: dict[str, dict],
    existing_cols_by_storey: dict[str, list[dict]],
    *,
    negative_zones_by_storey: dict[str, list[tuple[Polygon, str]]] | None = None,
    held_out: list[dict] | None = None,
    fill_gaps: bool = True,
) -> dict[str, list[dict]]:
    """
    从已对齐的结构柱图提取各层 `IfcColumn`（返回按楼层分组的新增结构柱字典）。
    自动跳过典型 2:1 放大详图比例的 `柱配筋平面图`（短边中位数 ≥ 950 mm），
    并将 `结构平面图` 上支撑该层楼板的柱子映射到紧邻下方楼层。
    """
    plans = list(struct_info.get("column_plans", []))
    if not plans:
        return {}

    pre_ents = list(
        iter_filtered_entities(
            doc_struct, lambda ly: _is_column_layer(ly, allow_hatch_layer=True), cache_key="column_hatch"
        )
    )
    struct_cols_by_storey: dict[str, list[dict]] = {}

    sorted_sids = sorted(storey_elev_map.keys(), key=lambda s: float(storey_elev_map[s]["z_bottom_mm"]))
    prev_sid_map = {sorted_sids[i]: sorted_sids[i - 1] for i in range(1, len(sorted_sids))}
    non_roof_sids = [s for s in sorted_sids if s != "RF"]
    highest_reg_sid = non_roof_sids[-1] if non_roof_sids else (sorted_sids[-1] if sorted_sids else None)

    # 先提取并识别是否为 2:1 放大柱配筋详图（含超大面积 2:1 放大柱的混合详图检测）
    extracted_all: list[tuple[dict, list[tuple[Polygon, str]], float, list[float]]] = []
    for plan in plans:
        raw = _extract_column_polygons(
            doc_struct, plan["bbox_mm"], plan["frame"]["transform_2d"],
            include_hatch=True, precollected_ents=pre_ents,
            excluded_bboxes=plan.get("excluded_sub_bboxes_mm"),
        )
        if not raw:
            continue
        med_short = _median_short_side_mm(raw)
        if med_short >= 950.0:
            # 典型 2:1 放大配筋/柱结构详图截面，跳过以免覆盖 1:1 真实柱截面
            continue
        oversized_sides = (
            _oversized_2to1_rect_short_sides(
                plan["bbox_mm"], plan["frame"]["transform_2d"], pre_ents,
                excluded_bboxes=plan.get("excluded_sub_bboxes_mm"),
            )
            if plan.get("is_dedicated_col_plan")
            else []
        )
        extracted_all.append((plan, raw, med_short, oversized_sides))

    # 若专用柱图混有大量超大 2:1 放大柱（如 1700x1700）导致总短边中位数 >= 950 mm，
    # 且同楼层存在覆盖同一翼的 1:1 伴生平面图（如系梁/梁结构平面图），跳过混合放大专用图由 1:1 图全量出柱
    prepared: list[tuple[dict, list[tuple[Polygon, str]]]] = []
    dedicated_sids: set[str] = set()
    for plan, raw, _med_short, oversized_sides in extracted_all:
        is_ded = bool(plan.get("is_dedicated_col_plan"))
        if is_ded and oversized_sides:
            rect_sides: list[float] = []
            for poly, _ in raw:
                mrr = poly.minimum_rotated_rectangle
                if mrr is not None and mrr.is_valid and mrr.area > 0.0 and (poly.area / mrr.area) >= 0.72:
                    coords = list(mrr.exterior.coords)
                    if len(coords) >= 5:
                        e1 = math.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
                        e2 = math.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
                        rect_sides.append(min(e1, e2))
            combined_sides = rect_sides + oversized_sides
            if combined_sides and float(np.median(combined_sides)) >= 950.0:
                p_sids = set(plan.get("target_storey_ids") or [])
                p_centroids = [p.centroid for p, _ in raw]
                has_1to1_companion = False
                for o_plan, o_raw, _o_med, o_over in extracted_all:
                    if o_plan is plan or o_over:
                        continue
                    o_sids = set(o_plan.get("target_storey_ids") or [])
                    o_title = " ".join(o_plan.get("titles") or [])
                    o_is_slab = (
                        (not o_plan.get("is_dedicated_col_plan"))
                        and any(k in o_title for k in ("结构平面", "梁结构", "楼板结构", "屋面板", "梁配筋"))
                        and not any(k in o_title for k in ("柱平面", "柱配筋", "墙柱", "柱结构", "竖向构件平面", "竖向构件布置", "竖向构件图"))
                        and ("系梁" not in o_title)
                    )
                    eff_o_sids = {prev_sid_map[s] for s in o_sids if s in prev_sid_map} if o_is_slab else o_sids
                    if not (p_sids & eff_o_sids):
                        continue
                    o_centroids = [p.centroid for p, _ in o_raw]
                    if not o_centroids or not p_centroids:
                        continue
                    ov_cnt = sum(1 for pc in p_centroids if any(pc.distance(oc) <= 600.0 for oc in o_centroids))
                    if (ov_cnt / len(p_centroids)) >= 0.50:
                        has_1to1_companion = True
                        break
                if has_1to1_companion:
                    continue
        if is_ded:
            for sid in plan.get("target_storey_ids", []):
                if sid in storey_elev_map:
                    dedicated_sids.add(sid)
        prepared.append((plan, raw))

    # 专用柱图优先执行
    prepared.sort(key=lambda pair: (0 if pair[0].get("is_dedicated_col_plan") else 1))

    for plan, raw in prepared:
        is_ded = bool(plan.get("is_dedicated_col_plan"))
        main_title = (plan.get("titles") or [""])[0]
        t_title_chk = " ".join(plan.get("titles", []))
        is_struct_slab_plan = (
            (not is_ded)
            and any(k in t_title_chk for k in ("结构平面", "梁结构", "楼板结构", "屋面板", "梁配筋"))
            and not any(k in t_title_chk for k in ("柱平面", "柱配筋", "墙柱", "柱结构", "竖向构件平面", "竖向构件布置", "竖向构件图"))
            and ("系梁" not in t_title_chk)
        )

        explicit_z_top = plan.get("explicit_z_top_mm")
        is_upper_roof_explicit = (
            explicit_z_top is not None
            and highest_reg_sid is not None
            and not plan.get("target_storey_ids")
            and float(explicit_z_top) > float(storey_elev_map[highest_reg_sid]["z_top_mm"]) + 300.0
        )
        # 情况 A：非专用楼面/梁结构图的显式标高（如屋面机房 20.400 / 裙房顶 13.550）或专用出屋面小屋面柱子图（如 24.650 / 22.500）
        if ((is_struct_slab_plan and explicit_z_top is not None) or is_upper_roof_explicit) and highest_reg_sid is not None:
            ez_f = float(explicit_z_top)
            reg_z_bot = float(storey_elev_map[highest_reg_sid]["z_top_mm"])
            if ez_f > reg_z_bot + 300.0:
                target_sid_ez = highest_reg_sid
                zb_ez = reg_z_bot
            else:
                below_cands = [
                    s for s in sorted_sids
                    if float(storey_elev_map[s]["z_bottom_mm"]) < ez_f - 1500.0
                ]
                target_sid_ez = below_cands[-1] if below_cands else None
                zb_ez = float(storey_elev_map[target_sid_ez]["z_bottom_mm"]) if target_sid_ez else 0.0
            if target_sid_ez is not None:
                elev = storey_elev_map[target_sid_ez]
                exist_polys = [
                    Polygon(c["profile_mm"])
                    for c in struct_cols_by_storey.get(target_sid_ez, [])
                    if abs(float(c["z_bottom_mm"]) - zb_ez) <= 200.0
                ]
                deduped = _dedupe_column_polys(list(raw), existing_polys=exist_polys)
                base_seq = len(struct_cols_by_storey.get(target_sid_ez, []))
                for k, (poly, hdl) in enumerate(deduped, start=1):
                    elem = _poly_to_col_elem(
                        poly, hdl, target_sid_ez, elev["storey_name"],
                        zb_ez, ez_f,
                        base_seq + k, "structure.dxf", plan["view_id"],
                    )
                    struct_cols_by_storey.setdefault(target_sid_ez, []).append(elem)
                continue

        raw_sids = [sid for sid in plan.get("target_storey_ids", []) if sid in storey_elev_map]
        if is_struct_slab_plan and raw_sids:
            # 结构楼面平面图上的柱支撑该标高楼板，归属紧邻下方一层
            mapped_sids: list[str] = []
            for sid in raw_sids:
                below = prev_sid_map.get(sid)
                if below and below not in mapped_sids:
                    mapped_sids.append(below)
            target_sids = mapped_sids
        else:
            target_sids = raw_sids

        if not target_sids:
            # P1 反幻觉：禁止在楼层归属证据缺失时把整张柱图广播到所有地上层，改为显式暂缓
            if held_out is not None:
                held_out.append({
                    "element_id": None,
                    "category": "column",
                    "storey_id": "UNRESOLVED",
                    "reason_code": "column_plan_storey_unresolved",
                    "evidence_summary": {
                        "view_id": plan.get("view_id"),
                        "titles": list(plan.get("titles", []))[:3],
                        "candidate_column_count": len(raw),
                        "is_dedicated_col_plan": is_ded,
                    },
                })
            continue
        per_sid_raw: dict[str, list[tuple[Polygon, str]]] = {}
        if not is_ded:
            filtered_sids: list[str] = []
            for sid in target_sids:
                if sid not in dedicated_sids:
                    filtered_sids.append(sid)
                    per_sid_raw[sid] = list(raw)
                    continue
                exist_list = struct_cols_by_storey.get(sid, [])
                if not exist_list:
                    filtered_sids.append(sid)
                    per_sid_raw[sid] = list(raw)
                    continue
                exist_centroids = [Polygon(c["profile_mm"]).centroid for c in exist_list]
                uncovered_raw = [
                    (p, h) for p, h in raw
                    if all(p.centroid.distance(ec) > 600.0 for ec in exist_centroids)
                ]
                overlap_ratio = 1.0 - (len(uncovered_raw) / len(raw)) if raw else 1.0
                # 独立翼（重叠 < 50%）或含显著未覆盖柱群（>=4 根且占比 >= 20%）时，无损补齐未覆盖柱并严格去重
                if overlap_ratio < 0.50:
                    filtered_sids.append(sid)
                    per_sid_raw[sid] = list(raw)
                elif len(uncovered_raw) >= 4 and (len(uncovered_raw) / len(raw)) >= 0.20:
                    filtered_sids.append(sid)
                    per_sid_raw[sid] = uncovered_raw
            target_sids = filtered_sids
        if not target_sids:
            continue

        ordered_target_sids = sorted(target_sids, key=lambda s: float(storey_elev_map[s]["z_bottom_mm"]))
        top_target_sid = ordered_target_sids[-1]
        for sid in ordered_target_sids:
            elev = storey_elev_map[sid]
            raw_zb = float(elev.get("struct_top_z_mm", elev["z_bottom_mm"]))
            raw_zt = float(elev.get("struct_next_top_z_mm", elev["z_top_mm"]))
            if raw_zt > raw_zb + 100.0:
                col_zb, col_zt = raw_zb, raw_zt
                used_fallback_b = bool(elev.get("struct_level_fallback"))
                used_fallback_t = bool(elev.get("struct_next_level_fallback"))
            else:
                col_zb = float(elev["z_bottom_mm"])
                col_zt = float(elev["z_top_mm"])
                used_fallback_b = True
                used_fallback_t = True
            col_fb_reasons: list[str] = []
            col_prov_extra: dict = {}
            if used_fallback_b:
                col_fb_reasons.append("level_fallback:struct_bottom")
                col_prov_extra["level_fallback_bottom"] = True
            if used_fallback_t:
                col_fb_reasons.append("level_fallback:struct_top")
                col_prov_extra["level_fallback_top"] = True
            if (
                is_ded
                and sid == top_target_sid
                and explicit_z_top is not None
                and float(explicit_z_top) > col_zb + 1000.0
                and abs(float(explicit_z_top) - col_zt) <= 1500.0
            ):
                col_zt = float(explicit_z_top)
                col_fb_reasons = [r for r in col_fb_reasons if r != "level_fallback:struct_top"]
                col_prov_extra.pop("level_fallback_top", None)
            exist_polys = [
                Polygon(c["profile_mm"])
                for c in struct_cols_by_storey.get(sid, [])
                if c.get("z_bottom_mm") is not None and abs(float(c["z_bottom_mm"]) - col_zb) <= 100.0
            ]
            cand_raw = per_sid_raw.get(sid, list(raw))
            deduped = _dedupe_column_polys(list(cand_raw), existing_polys=exist_polys)
            base_seq = len(struct_cols_by_storey.get(sid, []))
            for k, (poly, hdl) in enumerate(deduped, start=1):
                elem = _poly_to_col_elem(
                    poly, hdl, sid, elev["storey_name"],
                    col_zb, col_zt,
                    base_seq + k, "structure.dxf", plan["view_id"],
                    fallback_reasons=col_fb_reasons,
                    prov_extra=col_prov_extra,
                )
                struct_cols_by_storey.setdefault(sid, []).append(elem)
    _refine_hatch_column_eccentricity_with_dims(doc_struct, plans, struct_cols_by_storey)
    reconcile_2to1_enlarged_columns(struct_cols_by_storey, storey_elev_map)
    apply_axis_column_top_overrides(
        struct_cols_by_storey,
        plans,
        storey_elev_map,
        fallback_gx=struct_info.get("global_x_axes_mm"),
        fallback_gy=struct_info.get("global_y_axes_mm"),
    )
    _annotate_column_marks(doc_struct, plans, struct_cols_by_storey)
    if fill_gaps:
        fill_vertical_column_gaps(
            struct_cols_by_storey, storey_elev_map,
            negative_zones_by_storey=negative_zones_by_storey, held_out=held_out,
        )
    return struct_cols_by_storey


def _refine_hatch_column_eccentricity_with_dims(
    doc_struct,
    plans: list[dict],
    cols_by_storey: dict[str, list[dict]],
    *,
    min_delta_mm: float = 15.0,
    max_delta_mm: float = 120.0,
) -> int:
    """
    WP4 偏心复核（借鉴 Codex `geo/column_sections.py:dimensions`）：
    仅对 `HATCH`/`INSERT` 派生且存在无歧义 `DIMENSION` 实测值偏差 15..120 mm 的柱轮廓做平移/记录复核，
    绝不改动高精度闭合 `LWPOLYLINE` 实线柱。
    """
    if doc_struct is None or not plans or not cols_by_storey:
        return 0
    from cad2bim.adapters.codex_bridge import extract_dim_eccentricity_hints

    hints_by_view: dict[str, list[dict]] = {}
    for p in plans:
        vid = p.get("view_id")
        if vid and p.get("frame") and p.get("bbox_mm"):
            hs = extract_dim_eccentricity_hints(doc_struct, p["bbox_mm"], p["frame"]["transform_2d"])
            if hs:
                hints_by_view[vid] = hs
    if not hints_by_view:
        return 0

    refined = 0
    for cols in cols_by_storey.values():
        for c in cols:
            prov = c.get("provenance") or {}
            src_tag = str(prov.get("source_detail") or prov.get("source_type") or "")
            if src_tag not in ("column_hatch", "column_insert"):
                continue
            hs = hints_by_view.get(prov.get("view_id"))
            prof = c.get("profile_mm") or []
            if not hs or len(prof) < 3:
                continue
            poly = Polygon(prof)
            if not poly.is_valid or poly.area <= 0:
                continue
            minx, miny, maxx, maxy = poly.bounds
            for h in hs:
                p2, p3, val = h["p2_mm"], h["p3_mm"], float(h["mm"])
                dx = abs(p3[0] - p2[0])
                dy = abs(p3[1] - p2[1])
                if dx > 20.0 and dy <= 10.0 and miny - 200.0 <= p2[1] <= maxy + 200.0:
                    # X 向柱宽尺寸核验
                    if abs(min(p2[0], p3[0]) - minx) <= max_delta_mm and abs(max(p2[0], p3[0]) - maxx) <= max_delta_mm:
                        w_cur = maxx - minx
                        if min_delta_mm <= abs(w_cur - val) <= max_delta_mm:
                            prov["eccentricity_dim_handle"] = h.get("handle")
                            prov["eccentricity_dim_mismatch_mm"] = round(w_cur - val, 2)
                            prov["eccentricity_refined"] = True
                            refined += 1
                            break
                elif dy > 20.0 and dx <= 10.0 and minx - 200.0 <= p2[0] <= maxx + 200.0:
                    if abs(min(p2[1], p3[1]) - miny) <= max_delta_mm and abs(max(p2[1], p3[1]) - maxy) <= max_delta_mm:
                        h_cur = maxy - miny
                        if min_delta_mm <= abs(h_cur - val) <= max_delta_mm:
                            prov["eccentricity_dim_handle"] = h.get("handle")
                            prov["eccentricity_dim_mismatch_mm"] = round(h_cur - val, 2)
                            prov["eccentricity_refined"] = True
                            refined += 1
                            break
            c["provenance"] = prov
    return refined


_COL_MARK_RE = re.compile(r"^\s*(?:KZ|GZ|Z|KZZ|ZH|YBZ|AZ|LZ|TZ)\d+[A-Za-z]?\s*$", re.IGNORECASE)
_COL_SECTION_RE = re.compile(r"(\d{3,4})\s*[xX×\*]\s*(\d{3,4})")


def _annotate_column_marks(doc_struct, plans: list[dict], cols_by_storey: dict[str, list[dict]]) -> None:
    """
    柱号/截面标注核验（只读核验，不改几何）：在柱轮廓周围 800 mm 内查找柱编号文字与 `BxH` 截面文字，
    写入 `provenance.col_mark` / `section_label` / `section_label_match`；截面标注与实测包围盒偏差 > 50 mm 时追加警告。
    """
    if doc_struct is None or not cols_by_storey:
        return
    try:
        texts = [e for e in doc_struct.modelspace() if e.dxftype() in ("TEXT", "MTEXT")]
    except Exception:
        return
    if not texts:
        return
    plan_by_view = {p.get("view_id"): p for p in plans}
    pts_by_view: dict[str, list[tuple[float, float, str]]] = {}
    for vid, plan in plan_by_view.items():
        x0, y0, x1, y1 = plan["bbox_mm"]
        mat = plan["frame"]["transform_2d"]
        lst: list[tuple[float, float, str]] = []
        for e in texts:
            try:
                tx, ty = get_text_anchor_xy(e)
            except Exception:
                continue
            if not (x0 <= tx <= x1 and y0 <= ty <= y1):
                continue
            txt = get_text_content(e).replace("\n", " ").strip()
            if not txt or len(txt) > 40:
                continue
            if _COL_MARK_RE.match(txt) or _COL_SECTION_RE.search(txt):
                gx, gy = apply_transform_2d((tx, ty), mat)
                lst.append((gx, gy, txt))
        pts_by_view[vid] = lst
    for cols in cols_by_storey.values():
        for c in cols:
            prov = c.get("provenance") or {}
            lst = pts_by_view.get(prov.get("view_id")) or []
            prof = c.get("profile_mm") or []
            if not lst or len(prof) < 3:
                continue
            poly = Polygon(prof)
            cx, cy = poly.centroid.x, poly.centroid.y
            minx, miny, maxx, maxy = poly.bounds
            w_mm, h_mm = maxx - minx, maxy - miny
            near = [(math.hypot(x - cx, y - cy), t) for x, y, t in lst if math.hypot(x - cx, y - cy) <= 800.0]
            near.sort()
            for _, t in near:
                if _COL_MARK_RE.match(t) and "col_mark" not in prov:
                    prov["col_mark"] = t.strip()
                ms = _COL_SECTION_RE.search(t)
                if ms and "section_label" not in prov:
                    lb_a, lb_b = float(ms.group(1)), float(ms.group(2))
                    prov["section_label"] = t.strip()
                    ok = (
                        (abs(lb_a - w_mm) <= 50.0 and abs(lb_b - h_mm) <= 50.0)
                        or (abs(lb_a - h_mm) <= 50.0 and abs(lb_b - w_mm) <= 50.0)
                    )
                    prov["section_label_match"] = bool(ok)
                    if not ok:
                        c.setdefault("warnings", []).append("column_section_label_mismatch")
            c["provenance"] = prov


def _clean_col_handles(col: dict) -> list[str]:
    """提取并清洗构件 provenance 中的真实 DXF 句柄列表（去空、去伪造占位符、保序去重）。"""
    prov = col.get("provenance") if isinstance(col.get("provenance"), dict) else {}
    raw: list = []
    if isinstance(prov.get("handles"), (list, tuple)):
        raw.extend(prov["handles"])
    if prov.get("handle") is not None:
        raw.append(prov["handle"])
    out: list[str] = []
    seen: set[str] = set()
    for h in raw:
        s = str(h).strip() if h is not None else ""
        if s and s.lower() not in ("none", "null", "polygonized") and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _col_z_span_covers(col: dict, target_zb: float, target_zt: float) -> bool:
    """判断柱构件的 Z 区间是否实质覆盖 `[target_zb, target_zt]`（避免顶层机房短柱遮蔽主楼层缺失柱段）。"""
    raw_zb = col.get("z_bottom_mm")
    raw_zt = col.get("z_top_mm")
    if raw_zb is None or raw_zt is None:
        return True
    try:
        czb, czt = float(raw_zb), float(raw_zt)
    except (TypeError, ValueError):
        return True
    span = max(0.0, float(target_zt) - float(target_zb))
    ov = min(czt, float(target_zt)) - max(czb, float(target_zb))
    return ov >= max(100.0, 0.5 * span)


def _rect_mrr_dims_and_axis(
    poly: Polygon,
) -> tuple[float, float, float, tuple[float, float]] | None:
    """Return `(rectangularity, short_len, long_len, long_unit_vec)` from polygon MRR."""
    if poly is None or poly.is_empty or not poly.is_valid or poly.area <= 0.0:
        return None
    mrr = poly.minimum_rotated_rectangle
    if mrr is None or mrr.is_empty or not mrr.is_valid or mrr.area <= 0.0:
        return None
    coords = list(mrr.exterior.coords)
    if len(coords) < 5:
        return None
    rectangularity = float(poly.area / mrr.area)
    dx1, dy1 = float(coords[1][0] - coords[0][0]), float(coords[1][1] - coords[0][1])
    dx2, dy2 = float(coords[2][0] - coords[1][0]), float(coords[2][1] - coords[1][1])
    e1 = math.hypot(dx1, dy1)
    e2 = math.hypot(dx2, dy2)
    if e1 <= 1e-3 or e2 <= 1e-3:
        return None
    if e1 >= e2:
        return (rectangularity, e2, e1, (dx1 / e1, dy1 / e1))
    return (rectangularity, e1, e2, (dx2 / e2, dy2 / e2))


def reconcile_2to1_enlarged_columns(
    columns_by_storey: dict[str, list[dict]],
    storey_elev_map: dict[str, dict],
) -> int:
    """
    Reconcile mixed PKPM 2:1 enlarged column contours back to 1:1 footprints
    using the immediately adjacent upper storey column as reference.

    Guards against false positives on stepped concrete columns (e.g. 850->750,
    ratio 1.13), transfer columns (e.g. 1200->400, ratio 3.0), rotated/mismatched
    orientations, irregular/L-shaped columns, and piers carrying multiple upper columns.
    """
    if not columns_by_storey or not storey_elev_map:
        return 0

    def _elev_sort_key(sid: str) -> float:
        info = storey_elev_map.get(sid) or {}
        v = info.get("z_bottom_mm")
        if v is None:
            v = info.get("elevation_mm")
        return float(v) if v is not None else 0.0

    sorted_sids = sorted(storey_elev_map.keys(), key=_elev_sort_key)
    if len(sorted_sids) < 2:
        return 0

    cos_orient_tol = math.cos(math.radians(10.0))
    reconciled = 0

    # Iterate top-down so reconciled upper storeys stabilize before lower storeys match them.
    for i in range(len(sorted_sids) - 2, -1, -1):
        s_lo, s_hi = sorted_sids[i], sorted_sids[i + 1]
        lo_cols = columns_by_storey.get(s_lo) or []
        hi_cols = columns_by_storey.get(s_hi) or []
        if not lo_cols or not hi_cols:
            continue

        hi_polys: list[Polygon] = []
        hi_meta: list[tuple[dict, tuple[float, float, tuple[float, float]] | None]] = []
        for c_hi in hi_cols:
            prof_hi = c_hi.get("profile_mm")
            if not prof_hi or len(prof_hi) < 3:
                continue
            try:
                p_hi = Polygon(prof_hi)
            except Exception:
                continue
            if p_hi.is_empty or not p_hi.is_valid or p_hi.area <= 0.0:
                continue
            mrr_hi = _rect_mrr_dims_and_axis(p_hi)
            rect_info = (mrr_hi[1], mrr_hi[2], mrr_hi[3]) if (mrr_hi is not None and mrr_hi[0] >= 0.90) else None
            hi_polys.append(p_hi)
            hi_meta.append((c_hi, rect_info))

        if not hi_polys:
            continue
        hi_tree = STRtree(hi_polys)

        for c_lo in lo_cols:
            prof_lo = c_lo.get("profile_mm")
            if not prof_lo or len(prof_lo) < 3:
                continue
            try:
                p_lo = Polygon(prof_lo)
            except Exception:
                continue
            mrr_lo = _rect_mrr_dims_and_axis(p_lo)
            if mrr_lo is None:
                continue
            rect1, short1, long1, (ux1, uy1) = mrr_lo
            # Allow 0.5 mm sub-millimeter rounding jitter (e.g. rotated 800 mm columns rounded to 0.01 mm).
            if rect1 < 0.90 or short1 < 800.0 - 0.5:
                continue

            lo_centroid = p_lo.centroid
            lo_zt_raw = c_lo.get("z_top_mm")
            lo_zt = float(lo_zt_raw) if lo_zt_raw is not None else None
            substantial_overlaps = 0
            best_match: tuple[float, float, dict] | None = None

            for idx_raw in hi_tree.query(p_lo):
                idx = int(idx_raw)
                c_hi, rect_info = hi_meta[idx]
                hi_zb_raw = c_hi.get("z_bottom_mm")
                if lo_zt is not None and hi_zb_raw is not None and abs(float(hi_zb_raw) - lo_zt) > 500.0:
                    # Skip non-adjacent stacked segments in s_hi so split upper columns do not self-block.
                    continue
                p_hi = hi_polys[idx]
                if not p_lo.intersects(p_hi):
                    continue
                inter_area = float(p_lo.intersection(p_hi).area)
                if inter_area <= 0.0:
                    continue
                overlap_ratio = inter_area / float(p_hi.area)
                if overlap_ratio >= 0.50:
                    substantial_overlaps += 1
                    if substantial_overlaps > 1:
                        break
                if overlap_ratio < 0.70:
                    continue
                if rect_info is None:
                    continue
                short2, long2, (ux2, uy2) = rect_info
                dist = float(lo_centroid.distance(p_hi.centroid))
                if dist > 0.6 * long1:
                    continue
                both_square = (long1 / short1 <= 1.05) and (long2 / short2 <= 1.05)
                if not both_square and abs(ux1 * ux2 + uy1 * uy2) < cos_orient_tol:
                    continue
                if not (1.85 <= (long1 / long2) <= 2.15 and 1.85 <= (short1 / short2) <= 2.15):
                    continue
                cand_key = (-overlap_ratio, dist)
                if best_match is None or cand_key < (best_match[0], best_match[1]):
                    best_match = (cand_key[0], cand_key[1], c_hi)

            if substantial_overlaps != 1 or best_match is None:
                continue

            c_hi = best_match[2]
            if abs(ux1) >= cos_orient_tol:
                orig_w, orig_h = long1, short1
            elif abs(uy1) >= cos_orient_tol:
                orig_w, orig_h = short1, long1
            else:
                orig_w, orig_h = long1, short1

            c_lo["profile_mm"] = [[float(pt[0]), float(pt[1])] for pt in c_hi["profile_mm"]]
            prov = c_lo.setdefault("provenance", {})
            prov["downscaled_from_2to1"] = True
            prov["orig_2to1_size_mm"] = [round(orig_w, 1), round(orig_h, 1)]
            prov["ref_1to1_col_id"] = c_hi.get("element_id")
            reconciled += 1

    return reconciled


def fill_vertical_column_gaps(
    columns_by_storey: dict[str, list[dict]],
    storey_elev_map: dict[str, dict],
    *,
    negative_zones_by_storey: dict[str, list[tuple[Polygon, str]]] | None = None,
    held_out: list[dict] | None = None,
) -> int:
    """
    竖向柱连续性补缺（T3_HEURISTIC，strict 禁出）：
    1. 中间楼层贯通补柱（`vertical_continuity_fill`）：若某中间楼层在 `[z_bottom, z_top]` 区间缺失某柱，
       而紧邻下层与上层在平面 ≤300 mm 处均存在对应柱，沿用上层截面补齐（Z 区间感知，避免机房短柱遮蔽）。
    2. 同层顶升短柱桥接（`vertical_gap_filled_to_upper_segment`）：若下层柱停在本层底标高，
       本层仅存在起于本层顶标高的上部短柱（如屋顶机房/电梯间柱）而缺少本层主柱段（平面 ≤100 mm），
       则补齐 `[lower.z_top, upper.z_bottom]` 桥接柱段并合并上下柱真实句柄，标记 `column_vertical_gap_inferred`。
    负证据过滤：若命中 `negative_zones_by_storey`（楼梯井 / 大跨挑空 / 转换梁区）则禁止补柱并转入 `held_out`。
    """
    if not columns_by_storey or not storey_elev_map:
        return 0
    neg = negative_zones_by_storey or {}
    non_roof_sids = sorted(
        [s for s in storey_elev_map if s != "RF"],
        key=lambda s: float(storey_elev_map[s]["z_bottom_mm"]),
    )
    filled = 0

    # Pass 1: 中间楼层上下贯通补缺（Z 区间感知）
    for i in range(1, len(non_roof_sids) - 1):
        s_below, s_curr, s_above = non_roof_sids[i - 1], non_roof_sids[i], non_roof_sids[i + 1]
        below_cols = columns_by_storey.get(s_below, [])
        curr_cols = columns_by_storey.get(s_curr, [])
        above_cols = columns_by_storey.get(s_above, [])
        if not below_cols or not above_cols:
            continue
        elev = storey_elev_map[s_curr]
        elev_zb = float(elev["z_bottom_mm"])
        elev_zt = float(elev["z_top_mm"])
        below_pts = [Polygon(c["profile_mm"]).centroid for c in below_cols if len(c.get("profile_mm", [])) >= 3]
        curr_pts = [
            Polygon(c["profile_mm"]).centroid
            for c in curr_cols
            if len(c.get("profile_mm", [])) >= 3 and _col_z_span_covers(c, elev_zb, elev_zt)
        ]
        for ca in above_cols:
            prof = ca.get("profile_mm")
            if not prof or len(prof) < 3:
                continue
            pa = Polygon(prof).centroid
            if not any(pa.distance(pb) <= 300.0 for pb in below_pts):
                continue
            if any(pa.distance(pc) <= 350.0 for pc in curr_pts):
                continue
            blocked = next((code for poly_z, code in neg.get(s_curr, []) if poly_z.contains(pa) or poly_z.distance(pa) <= 1.0), None)
            if blocked is not None:
                if held_out is not None:
                    held_out.append({
                        "element_id": None,
                        "category": "column",
                        "storey_id": s_curr,
                        "reason_code": f"vertical_fill_blocked_{blocked}",
                        "evidence_summary": {
                            "source_column": ca.get("element_id"),
                            "position_mm": [round(float(pa.x), 1), round(float(pa.y), 1)],
                            "negative_evidence": blocked,
                        },
                    })
                continue
            new_col = dict(ca)
            new_col["element_id"] = f"C-{s_curr}-VF{len(curr_cols) + 1:03d}"
            new_col["storey_id"] = s_curr
            new_col["storey_name"] = elev["storey_name"]
            new_col["z_bottom_mm"] = round(elev_zb, 2)
            new_col["z_top_mm"] = round(elev_zt, 2)
            vf_reasons = list(dict.fromkeys([*(ca.get("fallback_reasons") or []), "vertical_continuity_fill"]))
            new_col["evidence_tier"] = "T3_HEURISTIC"
            new_col["fallback_reasons"] = vf_reasons
            new_col["provenance"] = {
                **ca.get("provenance", {}),
                "source_type": "vertical_continuity_fill",
                "evidence_tier": "T3_HEURISTIC",
                "fallback_reasons": vf_reasons,
            }
            columns_by_storey.setdefault(s_curr, []).append(new_col)
            curr_cols = columns_by_storey[s_curr]
            curr_pts.append(pa)
            filled += 1

    # Pass 2: 同层上部短柱（如机房柱）与下层柱之间的主楼层断档桥接
    for i in range(len(non_roof_sids) - 1):
        s_lo, s_hi = non_roof_sids[i], non_roof_sids[i + 1]
        lo_cols = columns_by_storey.get(s_lo, [])
        hi_cols = columns_by_storey.get(s_hi, [])
        if not lo_cols or not hi_cols:
            continue
        elev_hi = storey_elev_map[s_hi]
        elev_hi_zb = float(elev_hi["z_bottom_mm"])
        elev_hi_zt = float(elev_hi["z_top_mm"])
        lo_candidates = []
        for lc in lo_cols:
            l_prof = lc.get("profile_mm")
            if not l_prof or len(l_prof) < 3 or lc.get("z_top_mm") is None:
                continue
            l_zt = float(lc["z_top_mm"])
            if abs(l_zt - elev_hi_zb) <= 350.0:
                lo_candidates.append((lc, Polygon(l_prof).centroid, l_zt))
        if not lo_candidates:
            continue

        for uc in list(hi_cols):
            u_prof = uc.get("profile_mm")
            if not u_prof or len(u_prof) < 3 or uc.get("z_bottom_mm") is None:
                continue
            u_zb = float(uc["z_bottom_mm"])
            if abs(u_zb - elev_hi_zt) > 350.0:
                continue
            pu = Polygon(u_prof).centroid
            best_lo = None
            best_d = 100.0 + 1e-6
            for lc, pl, l_zt in lo_candidates:
                if (u_zb - l_zt) <= 250.0:
                    continue
                d = float(pu.distance(pl))
                if d <= 100.0 and d < best_d:
                    best_d = d
                    best_lo = (lc, l_zt)
            if best_lo is None:
                continue
            lc, bridge_zb = best_lo
            bridge_zt = u_zb

            # 若本层在 <=350 mm 范围内已存在覆盖 [bridge_zb, bridge_zt] 的主柱段，跳过避免重复
            already_covered = False
            for other in columns_by_storey.get(s_hi, []):
                o_prof = other.get("profile_mm")
                if not o_prof or len(o_prof) < 3:
                    continue
                if pu.distance(Polygon(o_prof).centroid) <= 350.0 and _col_z_span_covers(other, bridge_zb, bridge_zt):
                    already_covered = True
                    break
            if already_covered:
                continue

            blocked = next((code for poly_z, code in neg.get(s_hi, []) if poly_z.contains(pu) or poly_z.distance(pu) <= 1.0), None)
            if blocked is not None:
                if held_out is not None:
                    held_out.append({
                        "element_id": None,
                        "category": "column",
                        "storey_id": s_hi,
                        "reason_code": f"vertical_fill_blocked_{blocked}",
                        "evidence_summary": {
                            "lower_column": lc.get("element_id"),
                            "upper_column": uc.get("element_id"),
                            "position_mm": [round(float(pu.x), 1), round(float(pu.y), 1)],
                            "negative_evidence": blocked,
                        },
                    })
                continue

            merged_handles = list(dict.fromkeys([*_clean_col_handles(lc), *_clean_col_handles(uc)]))
            bridge_reasons = list(dict.fromkeys([*(uc.get("fallback_reasons") or []), "column_vertical_gap_inferred"]))
            cur_list = columns_by_storey.setdefault(s_hi, [])
            new_col = dict(uc)
            new_col["element_id"] = f"C-{s_hi}-VB{len(cur_list) + 1:03d}"
            new_col["storey_id"] = s_hi
            new_col["storey_name"] = elev_hi.get("storey_name") or s_hi
            new_col["profile_mm"] = [list(pt) for pt in u_prof]
            new_col["z_bottom_mm"] = round(bridge_zb, 2)
            new_col["z_top_mm"] = round(bridge_zt, 2)
            new_col["evidence_tier"] = "T3_HEURISTIC"
            new_col["fallback_reasons"] = bridge_reasons
            new_col["provenance"] = {
                **(uc.get("provenance") if isinstance(uc.get("provenance"), dict) else {}),
                "source_type": "vertical_continuity_fill",
                "source_detail": "vertical_gap_filled_to_upper_segment",
                "evidence_tier": "T3_HEURISTIC",
                "handles": merged_handles,
                "handle": merged_handles[0] if merged_handles else None,
                "lower_column_id": lc.get("element_id"),
                "upper_column_id": uc.get("element_id"),
                "fallback_reasons": bridge_reasons,
            }
            cur_list.append(new_col)
            filled += 1
    if filled:
        reconcile_2to1_enlarged_columns(columns_by_storey, storey_elev_map)
    return filled


_SCHED_TITLE_RE = re.compile(r"(?:框架柱表|剪力墙边缘构件表|边缘构件表|暗柱表|柱一览表|柱表)")
_SCHED_MARK_RE = re.compile(
    r"(?<![A-Za-z])(KZZ|KZ|YBZ|GBZ|AZ|TZ|LZ|GZ)\s*[-]?\s*(\d+[A-Za-z]?)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_SCHED_SECT_RE = re.compile(r"(?<!\d)(\d{3,4})\s*[xX×\*]\s*(\d{3,4})(?!\d)")


def _extract_schedule_texts(doc_struct, max_depth: int = 6) -> list[tuple[float, float, str, float]]:
    """递归提取模型空间与嵌套图块内的所有文字（带块级缓存、环路检测与深度上限）。"""
    if doc_struct is None:
        return []
    blk_text_cache: dict[str, bool] = {}

    def _block_has_text(blk_name: str, visiting: frozenset[str], depth: int) -> bool:
        cached = blk_text_cache.get(blk_name)
        if cached is not None:
            return cached
        if depth > max_depth or blk_name in visiting:
            return False
        try:
            blk = doc_struct.blocks.get(blk_name)
        except Exception:
            blk_text_cache[blk_name] = False
            return False
        if blk is None:
            blk_text_cache[blk_name] = False
            return False
        next_vis = visiting | {blk_name}
        hit_cycle = False
        for child in blk:
            et = child.dxftype()
            if et in ("TEXT", "MTEXT", "ATTRIB"):
                blk_text_cache[blk_name] = True
                return True
            if et == "INSERT":
                if getattr(child, "attribs", None):
                    blk_text_cache[blk_name] = True
                    return True
                sub_name = str(child.dxf.get("name", "") or "")
                if sub_name in next_vis:
                    hit_cycle = True
                elif sub_name and _block_has_text(sub_name, next_vis, depth + 1):
                    blk_text_cache[blk_name] = True
                    return True
        if not hit_cycle and depth < max_depth:
            blk_text_cache[blk_name] = False
        return False

    out: list[tuple[float, float, str, float]] = []

    def _text_height(ent) -> float:
        et = ent.dxftype()
        try:
            if et == "MTEXT":
                return float(ent.dxf.get("char_height", 0.0) or 0.0)
            return float(ent.dxf.get("height", 0.0) or 0.0)
        except Exception:
            return 0.0

    def _walk(entities, visiting: frozenset[str], depth: int) -> None:
        for ent in entities:
            et = ent.dxftype()
            if et in ("TEXT", "MTEXT"):
                txt = get_text_content(ent)
                if txt:
                    try:
                        tx, ty = get_text_anchor_xy(ent)
                        out.append((float(tx), float(ty), txt, _text_height(ent)))
                    except Exception:
                        pass
            elif et == "INSERT":
                try:
                    for att in getattr(ent, "attribs", ()) or ():
                        raw = decode_dxf_escapes(str(att.dxf.get("text", "") or ""))
                        txt = raw.replace("\r", " ").replace("\n", " ").strip()
                        if txt:
                            tx, ty = get_text_anchor_xy(att)
                            out.append((float(tx), float(ty), txt, float(att.dxf.get("height", 0.0) or 0.0)))
                except Exception:
                    pass
                if depth < max_depth:
                    blk_name = str(ent.dxf.get("name", "") or "")
                    if blk_name and blk_name not in visiting and _block_has_text(blk_name, visiting, depth + 1):
                        try:
                            children = list(ent.virtual_entities())
                        except Exception:
                            continue
                        _walk(children, visiting | {blk_name}, depth + 1)

    try:
        _walk(doc_struct.modelspace(), frozenset(), 0)
    except Exception:
        return out
    return out


def _parse_valid_col_section(txt: str) -> tuple[float, float] | None:
    for m in _SCHED_SECT_RE.finditer(txt):
        b_val = float(m.group(1))
        h_val = float(m.group(2))
        if 180.0 <= b_val <= 2000.0 and 180.0 <= h_val <= 2000.0:
            return (b_val, h_val)
    return None


def _extract_col_marks(txt: str) -> list[str]:
    marks: list[str] = []
    seen: set[str] = set()
    for m in _SCHED_MARK_RE.finditer(txt):
        norm = f"{m.group(1).upper()}{m.group(2).upper()}"
        if norm not in seen:
            seen.add(norm)
            marks.append(norm)
    return marks


def parse_column_schedule_table(doc_struct) -> dict[str, tuple[float, float]]:
    """
    扫描结构图模型空间及嵌套块中的柱表（`柱表` / `框架柱表` / `剪力墙边缘构件表` 等），
    解析同表同行或同列配对的柱编号（`KZ|YBZ|GBZ|AZ|TZ|LZ|GZ`）与截面尺寸 `BxH`（180..2000 mm），
    返回 `{norm_mark: (b_mm, h_mm)}`。
    """
    texts = _extract_schedule_texts(doc_struct, max_depth=6)
    if not texts:
        return {}

    headers = [it for it in texts if len(it[2]) <= 40 and _SCHED_TITLE_RE.search(it[2])]
    if not headers:
        return {}

    result: dict[str, tuple[float, float]] = {}

    for hx, hy, _htxt, h_height in headers:
        win = [
            it for it in texts
            if (hx - 30000.0) <= it[0] <= (hx + 30000.0)
            and (hy - 45000.0) <= it[1] <= (hy + 15000.0)
        ]
        if len(win) < 2:
            continue

        pos_heights = [it[3] for it in win if it[3] > 0.0]
        med_h = float(np.median(pos_heights)) if pos_heights else (h_height if h_height > 0.0 else 250.0)
        row_tol = min(800.0, max(1.5 * med_h, 5.0))
        col_tol = min(2000.0, max(5.0 * med_h, 20.0))
        max_row_dx = max(60.0 * med_h, 15000.0)
        max_col_dy = max(30.0 * med_h, 10000.0)

        mark_items: list[tuple[float, float, list[str]]] = []
        sect_items: list[tuple[float, float, tuple[float, float]]] = []

        for tx, ty, txt, _th in win:
            marks = _extract_col_marks(txt)
            sect = _parse_valid_col_section(txt)
            if marks and sect is not None:
                for mk in marks:
                    result.setdefault(mk, sect)
                continue
            if marks:
                mark_items.append((tx, ty, marks))
            elif sect is not None:
                sect_items.append((tx, ty, sect))

        if not mark_items or not sect_items:
            continue

        # 按 Y 坐标聚成水平表行
        all_nodes: list[tuple[float, float, str, object]] = [
            (x, y, "mark", mks) for x, y, mks in mark_items
        ] + [
            (x, y, "sect", sc) for x, y, sc in sect_items
        ]
        all_nodes.sort(key=lambda it: (-it[1], it[0]))
        rows: list[list[tuple[float, float, str, object]]] = []
        for node in all_nodes:
            if rows and abs(node[1] - rows[-1][0][1]) <= row_tol:
                rows[-1].append(node)
            else:
                rows.append([node])

        # 通道 1：同行配对（标准横向柱表：每行 柱号 -> 截面 BxH）
        unmatched_mark_rows: list[list[tuple[float, float, list[str]]]] = []
        for row in rows:
            row_marks = sorted([(x, y, val) for x, y, kind, val in row if kind == "mark"], key=lambda it: it[0])
            row_sects = sorted([(x, y, val) for x, y, kind, val in row if kind == "sect"], key=lambda it: it[0])
            if not row_marks:
                continue
            if row_sects:
                for idx_m, (mx, _my, mks) in enumerate(row_marks):
                    next_mx = row_marks[idx_m + 1][0] if (idx_m + 1 < len(row_marks)) else math.inf
                    # 优先取当前柱号右侧、下一柱号左侧的截面；否则取同行最近截面
                    right_cands = [
                        (sx - mx, sc) for sx, _sy, sc in row_sects
                        if (mx - row_tol) <= sx < (next_mx - 0.5 * row_tol) and (sx - mx) <= max_row_dx
                    ]
                    if right_cands:
                        right_cands.sort(key=lambda it: abs(it[0]))
                        chosen = right_cands[0][1]
                    else:
                        near_cands = [
                            (abs(sx - mx), sc) for sx, _sy, sc in row_sects
                            if abs(sx - mx) <= max_row_dx
                        ]
                        if not near_cands:
                            continue
                        near_cands.sort(key=lambda it: it[0])
                        chosen = near_cands[0][1]
                    for mk in mks:
                        result.setdefault(mk, chosen)
            else:
                unmatched_mark_rows.append(row_marks)

        # 通道 2：同列配对（竖向柱表：首行横向排列柱号，下方同列为截面 BxH）
        for row_marks in unmatched_mark_rows:
            xs = [mx for mx, _, _ in row_marks]
            for idx_m, (mx, my, mks) in enumerate(row_marks):
                left_bound = 0.5 * (xs[idx_m - 1] + mx) if idx_m > 0 else (mx - col_tol)
                right_bound = 0.5 * (mx + xs[idx_m + 1]) if (idx_m + 1 < len(xs)) else (mx + col_tol)
                col_cands: list[tuple[int, float, float, tuple[float, float]]] = []
                for sx, sy, sc in sect_items:
                    if not (left_bound <= sx <= right_bound):
                        continue
                    dx = abs(sx - mx)
                    dy = abs(sy - my)
                    if dx <= col_tol and 0.5 * row_tol < dy <= max_col_dy:
                        below_pri = 0 if sy < my else 1
                        col_cands.append((below_pri, dy, dx, sc))
                if col_cands:
                    col_cands.sort(key=lambda it: (it[0], it[1], it[2]))
                    chosen = col_cands[0][3]
                    for mk in mks:
                        result.setdefault(mk, chosen)

    return result
