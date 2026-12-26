# -*- coding: utf-8 -*-
"""
双线墙识别模块（v0.1 最小版）。

底层原理：
1. 在建筑平面图内抽取墙图层（layer 含 WALL 或 墙，排除 PRHT/文字/填充等非主体线）的线段，
   并全部转换至全局毫米坐标；
2. 利用 shapely.STRtree 空间索引召回邻近候选线段对（避免 O(N²) 暴力两两配对）；
3. 用叉积绝对值判平行（自带起终点方向无关性），用局部投影计算墙厚与沿线重叠段；
4. 按墙厚从小到大贪心保留无严重重叠（重叠面积比 ≤ 0.5）的墙段，防止跨窄走廊把两堵远墙错配成厚墙。
"""

from __future__ import annotations

from collections import defaultdict
import copy
import math
import re

from shapely.geometry import LineString, Polygon
from shapely.strtree import STRtree

from cad2bim.geo.grid_aligner import apply_transform_2d
from cad2bim.views.dxf_utils import (
    decode_dxf_escapes,
    get_effective_handle,
    iter_filtered_entities,
)

_INVALID_HANDLE_TOKENS = {"", "none", "null", "polygonized"}
_SHEAR_WALL_RE = re.compile(r"(?:^|[-_])S[-_]?WALL|WALL[-_]?CON|SWALL|PKPM[-_]?S[-_]?WALL|SHEAR[-_]?WALL|WALL[-_]?SHEAR")


def _is_wall_layer(layer_name: str) -> bool:
    decoded = decode_dxf_escapes(layer_name or "")
    u = decoded.upper()
    if any(
        skip in u
        for skip in (
            "PRHT", "TEXT", "DIM", "HATH", "HATCH", "SYMB", "STONE", "GRID",
            "PATT", "FNSH", "CURTWALL",
        )
    ):
        return False
    if any(skip_cn in decoded for skip_cn in ("景墙", "挡墙")):
        return False
    return ("WALL" in u) or ("墙" in decoded)


def _is_shear_wall_layer(layer_name: str) -> bool:
    """判定是否为结构混凝土剪力墙图层（自动解码 MIF/Unicode 转义）。"""
    decoded = decode_dxf_escapes(layer_name or "")
    u = decoded.upper()
    if any(
        skip in u
        for skip in (
            "TEXT", "DIM", "REIN", "HOOP", "MAINBAR", "LABEL", "SYMB",
            "GRID", "AXIS", "NOTE", "MARK", "PRHT", "CURTWALL",
        )
    ):
        return False
    if any(skip_cn in decoded for skip_cn in ("标注", "文字", "箍筋", "纵筋", "说明", "编号", "表", "景墙", "挡墙")):
        return False
    if _SHEAR_WALL_RE.search(u):
        return True
    if any(k in decoded for k in ("剪力墙", "砼墙", "混凝土墙", "柱墙")):
        return True
    return False


def pair_wall_edges(
    seg_a: tuple[tuple[float, float], tuple[float, float]],
    seg_b: tuple[tuple[float, float], tuple[float, float]],
    angle_tol_deg: float = 1.5,
    min_thick_mm: float = 80.0,
    max_thick_mm: float = 500.0,
    min_overlap_mm: float = 100.0,
) -> dict | None:
    """
    判断两条毫米级平面线段是否构成一对有效墙边。

    返回：
        匹配成功时返回字典（含 thickness_mm、overlap_length_mm、centerline_mm、polygon_mm）；
        否则返回 None。
    """
    (ax1, ay1), (ax2, ay2) = seg_a
    (bx1, by1), (bx2, by2) = seg_b

    vx, vy = ax2 - ax1, ay2 - ay1
    wx, wy = bx2 - bx1, by2 - by1
    la, lb = math.hypot(vx, vy), math.hypot(wx, wy)
    if la < 1e-6 or lb < 1e-6:
        return None

    # 用叉积绝对值判平行：即使其中一条线的起点和终点对调，sin_theta 仍然完全不变
    ux, uy = vx / la, vy / la
    sin_theta = abs(ux * (wy / lb) - uy * (wx / lb))
    if sin_theta > math.sin(math.radians(angle_tol_deg)):
        return None

    # 投影到 seg_a 的局部坐标系：t 为沿线坐标，d 为垂距（即候选墙厚）
    t1 = (bx1 - ax1) * ux + (by1 - ay1) * uy
    t2 = (bx2 - ax1) * ux + (by2 - ay1) * uy
    d1 = -(bx1 - ax1) * uy + (by1 - ay1) * ux
    d2 = -(bx2 - ax1) * uy + (by2 - ay1) * ux
    thickness = abs(0.5 * (d1 + d2))
    if not (min_thick_mm <= thickness <= max_thick_mm):
        return None

    # 沿线投影重叠区间
    ov_start = max(0.0, min(t1, t2))
    ov_end = min(la, max(t1, t2))
    overlap = ov_end - ov_start
    if overlap < min_overlap_mm:
        return None

    # 计算墙矩形四角点与中心线（保证闭合 CCW 顺序）
    signed_d = 0.5 * (d1 + d2)
    nx, ny = -uy * signed_d, ux * signed_d
    p1 = (ax1 + ux * ov_start, ay1 + uy * ov_start)
    p2 = (ax1 + ux * ov_end, ay1 + uy * ov_end)
    p3 = (p2[0] + nx, p2[1] + ny)
    p4 = (p1[0] + nx, p1[1] + ny)
    if signed_d >= 0:
        poly_pts = [p1, p2, p3, p4]
    else:
        poly_pts = [p1, p4, p3, p2]

    mid_start = (p1[0] + 0.5 * nx, p1[1] + 0.5 * ny)
    mid_end = (p2[0] + 0.5 * nx, p2[1] + 0.5 * ny)

    return {
        "thickness_mm": round(thickness, 2),
        "overlap_length_mm": round(overlap, 2),
        "centerline_mm": [[round(mid_start[0], 2), round(mid_start[1], 2)],
                          [round(mid_end[0], 2), round(mid_end[1], 2)]],
        "profile_mm": [[round(px, 2), round(py, 2)] for px, py in poly_pts],
    }


def _extract_wall_segments_global(doc, view: dict, frame: dict) -> list[dict]:
    """抽取视图边界内全部墙图层线段并转换至全局毫米坐标。"""
    x0, y0, x1, y1 = view["bbox_mm"]
    mat = frame["transform_2d"]
    segs: list[dict] = []
    msp = doc.modelspace()

    # 先扫描模型空间直属墙线段；仅当视图来自整幅图块封装（view.wrapper_block）或模型空间无直属墙线时才按需展开图块，
    # 避免误展开夹杂在模型空间里的详图/立面杂块造成幽灵墙干扰（如 002 中 A$C... 详图块）。
    if view.get("wrapper_block"):
        source_ents = list(iter_filtered_entities(doc, _is_wall_layer, max_depth=3))
    else:
        direct_ents = [ent for ent in msp if _is_wall_layer(ent.dxf.layer)]
        source_ents = direct_ents if len(direct_ents) >= 4 else list(iter_filtered_entities(doc, _is_wall_layer, max_depth=3))
    for ent in source_ents:
        et = ent.dxftype()
        raw_pairs = []
        if et == "LINE":
            s, t = ent.dxf.start, ent.dxf.end
            raw_pairs.append(((float(s.x), float(s.y)), (float(t.x), float(t.y))))
        elif et == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in ent.get_points()]
            for k in range(len(pts) - 1):
                raw_pairs.append((pts[k], pts[k + 1]))
            if ent.closed and len(pts) >= 3:
                raw_pairs.append((pts[-1], pts[0]))

        for p_a, p_b in raw_pairs:
            mx, my = (p_a[0] + p_b[0]) * 0.5, (p_a[1] + p_b[1]) * 0.5
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            ga = apply_transform_2d(p_a, mat)
            gb = apply_transform_2d(p_b, mat)
            if math.hypot(gb[0] - ga[0], gb[1] - ga[1]) < 50.0:
                continue
            ent_hdl = get_effective_handle(ent)
            segs.append({
                "handle": ent_hdl,
                "layer": ent.dxf.layer,
                "seg_mm": (ga, gb),
                "geom": LineString([ga, gb]),
            })
    return segs


def detect_walls_in_view(
    doc,
    view: dict,
    frame: dict,
    z_bottom_mm: float,
    z_top_mm: float,
    min_thick_mm: float = 80.0,
    max_thick_mm: float = 420.0,
    min_overlap_mm: float = 120.0,
) -> tuple[list[dict], list[dict]]:
    """
    在单个楼层平面图内识别双线墙，输出符合 CanonicalElement 规范的墙记录与原始线段（供叠图核查）。

    返回：
        (walls, raw_wall_segments_global)
    """
    segs = _extract_wall_segments_global(doc, view, frame)
    if len(segs) < 2:
        return [], segs

    # 用 STRtree 空间索引召回邻近线段对
    geoms = [s["geom"] for s in segs]
    tree = STRtree(geoms)
    candidates: list[dict] = []
    search_dist = max_thick_mm + 20.0

    for i, sa in enumerate(segs):
        nearby = tree.query(sa["geom"].buffer(search_dist))
        for j in nearby:
            j = int(j)
            if j <= i:
                continue
            sb = segs[j]
            res = pair_wall_edges(
                sa["seg_mm"],
                sb["seg_mm"],
                angle_tol_deg=1.5,
                min_thick_mm=min_thick_mm,
                max_thick_mm=max_thick_mm,
                min_overlap_mm=min_overlap_mm,
            )
            if res is None:
                continue
            poly = Polygon(res["profile_mm"])
            if not poly.is_valid or poly.area < 1000.0:
                continue
            candidates.append({
                "res": res,
                "poly": poly,
                "handles": [sa["handle"], sb["handle"]],
                "layers": sorted({sa["layer"], sb["layer"]}),
            })

    # 优先选薄墙再选长墙，抑制“跨过小房间把两堵远墙误配成厚墙”的问题
    candidates.sort(key=lambda c: (round(c["res"]["thickness_mm"] / 10.0), -c["res"]["overlap_length_mm"]))

    accepted: list[dict] = []
    indexed_polys: list[Polygon] = []
    pending_polys: list[Polygon] = []
    acc_tree = None
    rebuild_batch = 50

    for cand in candidates:
        poly: Polygon = cand["poly"]
        skip = False

        if acc_tree is not None:
            for hi in acc_tree.query(poly):
                other = indexed_polys[int(hi)]
                if poly.intersects(other):
                    inter_area = poly.intersection(other).area
                    min_area = min(poly.area, other.area)
                    if min_area > 0 and (inter_area / min_area) > 0.45:
                        skip = True
                        break

        if not skip and pending_polys:
            for other in pending_polys:
                if poly.intersects(other):
                    inter_area = poly.intersection(other).area
                    min_area = min(poly.area, other.area)
                    if min_area > 0 and (inter_area / min_area) > 0.45:
                        skip = True
                        break

        if skip:
            continue

        pending_polys.append(poly)
        if len(pending_polys) >= rebuild_batch:
            indexed_polys.extend(pending_polys)
            pending_polys.clear()
            acc_tree = STRtree(indexed_polys)

        res = cand["res"]
        elem_id = f"W-{view['view_id']}-{len(accepted) + 1:03d}"
        accepted.append({
            "element_id": elem_id,
            "category": "wall",
            "ifc_class": "IfcWall",
            "predefined_type": None,
            "storey_id": view["view_id"],
            "storey_name": view["storey_name"],
            "geometry_type": "vertical_extrusion",
            "profile_mm": res["profile_mm"],
            "centerline_mm": res["centerline_mm"],
            "thickness_mm": res["thickness_mm"],
            "length_mm": res["overlap_length_mm"],
            "z_bottom_mm": round(float(z_bottom_mm), 2),
            "z_top_mm": round(float(z_top_mm), 2),
            "host_id": None,
            "parent_id": None,
            "provenance": {
                "file": "architecture.dxf",
                "view_id": view["view_id"],
                "handles": cand["handles"],
                "layers": cand["layers"],
                "source_type": "computed_double_line",
            },
            "confidence": 0.7,
            "warnings": ["v0.1 未扣除门窗洞口、未屏蔽柱嵌入段，待阶段六优化"],
        })

    return accepted, segs


def _clean_wall_handles(raw_handles) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for h in raw_handles or []:
        if h is None:
            continue
        s = str(h).strip()
        if s.lower() in _INVALID_HANDLE_TOKENS or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def _is_mixed_col_wall_layer(decoded_layer: str) -> bool:
    return ("柱墙" in decoded_layer) or ("柱" in decoded_layer and "墙" in decoded_layer)


def _poly_to_shear_wall_metrics(
    poly: Polygon,
    min_thick_mm: float = 150.0,
    max_thick_mm: float = 600.0,
    min_length_mm: float = 400.0,
    *,
    is_mixed_col_wall_layer: bool = False,
) -> tuple[Polygon, list[list[float]], float, float] | None:
    """校验闭合多边形是否为有效剪力墙（厚 150..600 mm，长 >= 400 mm，排除紧凑柱截面），返回 (轮廓, 中心线, 厚度, 长度)。"""
    if poly is None or poly.is_empty or not poly.is_valid:
        return None
    if poly.area < (min_thick_mm * min_length_mm * 0.85):
        return None
    mrr = poly.minimum_rotated_rectangle
    if not mrr.is_valid or mrr.area <= 0.0:
        return None
    mrr_coords = list(mrr.exterior.coords)
    if len(mrr_coords) < 5:
        return None

    e1 = math.hypot(mrr_coords[1][0] - mrr_coords[0][0], mrr_coords[1][1] - mrr_coords[0][1])
    e2 = math.hypot(mrr_coords[2][0] - mrr_coords[1][0], mrr_coords[2][1] - mrr_coords[1][1])
    if e1 <= e2:
        short_s, long_s = e1, e2
        c0 = (0.5 * (mrr_coords[0][0] + mrr_coords[1][0]), 0.5 * (mrr_coords[0][1] + mrr_coords[1][1]))
        c1 = (0.5 * (mrr_coords[2][0] + mrr_coords[3][0]), 0.5 * (mrr_coords[2][1] + mrr_coords[3][1]))
    else:
        short_s, long_s = e2, e1
        c0 = (0.5 * (mrr_coords[1][0] + mrr_coords[2][0]), 0.5 * (mrr_coords[1][1] + mrr_coords[2][1]))
        c1 = (0.5 * (mrr_coords[3][0] + mrr_coords[0][0]), 0.5 * (mrr_coords[3][1] + mrr_coords[0][1]))

    if long_s < min_length_mm:
        return None

    centerline = [[round(float(c0[0]), 2), round(float(c0[1]), 2)], [round(float(c1[0]), 2), round(float(c1[1]), 2)]]
    rect_ratio = poly.area / mrr.area
    if rect_ratio >= 0.72:
        if not (min_thick_mm <= short_s <= max_thick_mm):
            return None
        # 排除独立方柱/短矩形柱（如 400×400 / 500×500 / 600×600），混排柱墙图层阈值更严格
        min_aspect = 1.8 if is_mixed_col_wall_layer else 1.5
        if short_s <= 0.0 or (long_s / short_s) < min_aspect:
            return None
        simp = poly.simplify(2.0, preserve_topology=True)
        if simp.is_empty or not simp.is_valid or simp.geom_type != "Polygon":
            simp = poly
        return simp, centerline, round(short_s, 2), round(long_s, 2)

    # 非矩形（L/T 形核心筒剪力墙）：混排柱墙图层拦截紧凑暗柱（外包框 <= 1200 mm）
    if is_mixed_col_wall_layer:
        minx, miny, maxx, maxy = poly.bounds
        if max(maxx - minx, maxy - miny) <= 1200.0:
            return None
    # 以腐蚀半径核验墙厚落在 [150, 600] mm
    eroded_min = poly.buffer(-0.45 * min_thick_mm)
    if eroded_min.is_empty or eroded_min.area <= 0.0:
        return None
    eroded_max = poly.buffer(-0.52 * max_thick_mm)
    if (eroded_max.area / poly.area) > 0.25:
        return None
    perim = poly.length
    if perim <= 1e-3:
        return None
    est_t = 2.0 * poly.area / max(perim - 2.0 * min_thick_mm, perim * 0.5)
    est_t = min(max_thick_mm, max(min_thick_mm, est_t))
    simp = poly.simplify(5.0, preserve_topology=True)
    if simp.is_empty or not simp.is_valid or simp.geom_type != "Polygon":
        simp = poly
    return simp, centerline, round(est_t, 2), round(long_s, 2)


def _extract_shear_wall_candidates_in_view(
    entities: list,
    bbox_mm: list[float],
    mat: list[list[float]],
    min_thick_mm: float = 150.0,
    max_thick_mm: float = 600.0,
    min_length_mm: float = 400.0,
) -> list[dict]:
    """从预筛选的结构剪力墙图层图元中提取闭合轮廓、实填 HATCH 与双线配对剪力墙。"""
    x0, y0, x1, y1 = bbox_mm
    cands: list[dict] = []
    segs: list[dict] = []

    for ent in entities:
        et = ent.dxftype()
        ly = ent.dxf.layer
        dec_ly = decode_dxf_escapes(ly)
        is_mixed_ly = _is_mixed_col_wall_layer(dec_ly)
        hdl = get_effective_handle(ent)
        if not hdl:
            continue

        if et == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in ent.get_points()]
            if len(pts) < 2:
                continue
            if ent.closed and len(pts) >= 4:
                mx = sum(p[0] for p in pts) / len(pts)
                my = sum(p[1] for p in pts) / len(pts)
                if not (x0 <= mx <= x1 and y0 <= my <= y1):
                    continue
                gpts = [apply_transform_2d(p, mat) for p in pts]
                met = _poly_to_shear_wall_metrics(
                    Polygon(gpts), min_thick_mm, max_thick_mm, min_length_mm,
                    is_mixed_col_wall_layer=is_mixed_ly,
                )
                if met is not None:
                    sp, cl, thick, length = met
                    cands.append({
                        "priority": 0,
                        "poly": sp,
                        "centerline_mm": cl,
                        "thickness_mm": thick,
                        "length_mm": length,
                        "handles": [hdl],
                        "layers": [dec_ly],
                    })
                continue
            for a, b in zip(pts, pts[1:]):
                mx, my = (a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5
                if not (x0 <= mx <= x1 and y0 <= my <= y1):
                    continue
                ga, gb = apply_transform_2d(a, mat), apply_transform_2d(b, mat)
                if math.hypot(gb[0] - ga[0], gb[1] - ga[1]) >= 100.0:
                    segs.append({
                        "handle": hdl,
                        "layer": dec_ly,
                        "is_mixed": is_mixed_ly,
                        "seg_mm": (ga, gb),
                        "geom": LineString([ga, gb]),
                    })

        elif et == "LINE":
            s, t = ent.dxf.start, ent.dxf.end
            mx, my = (float(s.x) + float(t.x)) * 0.5, (float(s.y) + float(t.y)) * 0.5
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            ga = apply_transform_2d((float(s.x), float(s.y)), mat)
            gb = apply_transform_2d((float(t.x), float(t.y)), mat)
            if math.hypot(gb[0] - ga[0], gb[1] - ga[1]) >= 100.0:
                segs.append({
                    "handle": hdl,
                    "layer": dec_ly,
                    "is_mixed": is_mixed_ly,
                    "seg_mm": (ga, gb),
                    "geom": LineString([ga, gb]),
                })

        elif et == "SOLID":
            try:
                raw_pts = [ent.dxf.vtx0, ent.dxf.vtx1, ent.dxf.vtx2, ent.dxf.vtx3]
                pts = [(float(p.x), float(p.y)) for p in raw_pts]
                mx = sum(p[0] for p in pts) / 4.0
                my = sum(p[1] for p in pts) / 4.0
                if not (x0 <= mx <= x1 and y0 <= my <= y1):
                    continue
                gpts = [apply_transform_2d(p, mat) for p in pts]
                met = _poly_to_shear_wall_metrics(
                    Polygon(gpts), min_thick_mm, max_thick_mm, min_length_mm,
                    is_mixed_col_wall_layer=is_mixed_ly,
                )
                if met is None:
                    met = _poly_to_shear_wall_metrics(
                        Polygon([gpts[0], gpts[1], gpts[3], gpts[2]]),
                        min_thick_mm,
                        max_thick_mm,
                        min_length_mm,
                        is_mixed_col_wall_layer=is_mixed_ly,
                    )
                if met is not None:
                    sp, cl, thick, length = met
                    cands.append({
                        "priority": 1,
                        "poly": sp,
                        "centerline_mm": cl,
                        "thickness_mm": thick,
                        "length_mm": length,
                        "handles": [hdl],
                        "layers": [dec_ly],
                    })
            except Exception:
                continue

        elif et == "HATCH":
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
                if not (x0 <= mx <= x1 and y0 <= my <= y1):
                    continue
                gpts = [apply_transform_2d(p, mat) for p in pts_loc]
                met = _poly_to_shear_wall_metrics(
                    Polygon(gpts), min_thick_mm, max_thick_mm, min_length_mm,
                    is_mixed_col_wall_layer=is_mixed_ly,
                )
                if met is not None:
                    sp, cl, thick, length = met
                    cands.append({
                        "priority": 2,
                        "poly": sp,
                        "centerline_mm": cl,
                        "thickness_mm": thick,
                        "length_mm": length,
                        "handles": [hdl],
                        "layers": [dec_ly],
                    })

    # 双线配对剪力墙（LINE / 开放 LWPOLYLINE）
    if len(segs) >= 2:
        tree = STRtree([s["geom"] for s in segs])
        search_dist = max_thick_mm + 20.0
        for i, sa in enumerate(segs):
            for j in tree.query(sa["geom"].buffer(search_dist)):
                j_int = int(j)
                if j_int <= i:
                    continue
                sb = segs[j_int]
                res = pair_wall_edges(
                    sa["seg_mm"],
                    sb["seg_mm"],
                    angle_tol_deg=1.5,
                    min_thick_mm=min_thick_mm,
                    max_thick_mm=max_thick_mm,
                    min_overlap_mm=min_length_mm,
                )
                if res is None:
                    continue
                min_asp = 1.8 if (sa["is_mixed"] or sb["is_mixed"]) else 1.5
                if res["thickness_mm"] <= 0.0 or (res["overlap_length_mm"] / res["thickness_mm"]) < min_asp:
                    continue
                poly = Polygon(res["profile_mm"])
                if not poly.is_valid or poly.area < (min_thick_mm * min_length_mm * 0.85):
                    continue
                handles = _clean_wall_handles([sa["handle"], sb["handle"]])
                if not handles:
                    continue
                cands.append({
                    "priority": 0,
                    "poly": poly,
                    "centerline_mm": res["centerline_mm"],
                    "thickness_mm": res["thickness_mm"],
                    "length_mm": res["overlap_length_mm"],
                    "handles": handles,
                    "layers": sorted({sa["layer"], sb["layer"]}),
                })

    return cands


def detect_shear_walls_from_struct(
    doc_struct,
    struct_info: dict,
    storey_elev_map: dict[str, dict],
) -> dict[str, list[dict]]:
    """
    从已对齐的结构柱/墙/梁/板平面视图提取结构混凝土剪力墙（`S-WALL` / `WALL_CON` / `剪力墙` / `S-填充-柱墙` 等），
    转换至全局毫米坐标并附带完整 `structure.dxf` 句柄溯源与 `T1_EXPLICIT` 证据等级。
    """
    if doc_struct is None or not struct_info or not storey_elev_map:
        return {}

    raw_plans: list[dict] = []
    seen_vids: set[str] = set()
    for key in ("wall_plans", "column_plans", "beam_plans", "slab_plans"):
        for plan in struct_info.get(key) or []:
            vid = str(plan.get("view_id") or "")
            if vid and vid in seen_vids:
                continue
            if not plan.get("bbox_mm") or not (plan.get("frame") or {}).get("transform_2d"):
                continue
            if vid:
                seen_vids.add(vid)
            raw_plans.append(plan)

    if not raw_plans:
        return {}

    # 专用墙柱图优先
    raw_plans.sort(key=lambda p: (0 if p.get("is_dedicated_col_plan") else 1))

    pre_ents = list(iter_filtered_entities(doc_struct, _is_shear_wall_layer, max_depth=3, min_hits=1))
    if not pre_ents:
        return {}

    sorted_sids = sorted(
        storey_elev_map.keys(),
        key=lambda s: float(storey_elev_map[s].get("z_bottom_mm", storey_elev_map[s].get("elevation_mm", 0.0))),
    )
    prev_sid_map = {sorted_sids[i]: sorted_sids[i - 1] for i in range(1, len(sorted_sids))}

    out_by_storey: dict[str, list[dict]] = {}
    polys_by_storey: dict[str, list[Polygon]] = defaultdict(list)

    for plan in raw_plans:
        cands = _extract_shear_wall_candidates_in_view(
            pre_ents,
            plan["bbox_mm"],
            plan["frame"]["transform_2d"],
        )
        if not cands:
            continue

        t_joined = " ".join(plan.get("titles") or [])
        is_ded = bool(plan.get("is_dedicated_col_plan")) or any(k in t_joined for k in ("墙柱", "剪力墙", "柱平面", "柱平法", "竖向构件"))
        is_framing_slab = (
            not is_ded
            and any(k in t_joined for k in ("结构平面", "梁结构", "楼板结构", "梁配筋"))
            and ("系梁" not in t_joined)
        )
        raw_sids = [sid for sid in (plan.get("target_storey_ids") or []) if sid in storey_elev_map]
        if is_framing_slab and raw_sids:
            target_sids: list[str] = []
            for sid in raw_sids:
                mapped = prev_sid_map.get(sid, sid)
                if mapped in storey_elev_map and mapped not in target_sids:
                    target_sids.append(mapped)
        else:
            target_sids = raw_sids
        if not target_sids:
            continue

        # 优先级高 -> 薄墙优先 -> 长墙优先
        cands.sort(key=lambda c: (c["priority"], round(c["thickness_mm"] / 10.0), -c["length_mm"]))

        for sid in target_sids:
            elev = storey_elev_map[sid]
            raw_zb = float(elev.get("struct_top_z_mm", elev.get("z_bottom_mm", elev.get("elevation_mm", 0.0))))
            raw_zt = float(elev.get("struct_next_top_z_mm", elev.get("z_top_mm", raw_zb + 3000.0)))
            if raw_zt > raw_zb + 100.0:
                zb, zt = raw_zb, raw_zt
            else:
                zb = float(elev.get("z_bottom_mm", elev.get("elevation_mm", 0.0)))
                zt = float(elev.get("z_top_mm", zb + 3000.0))

            existing_polys = polys_by_storey[sid]
            tree = STRtree(existing_polys) if existing_polys else None
            pending_polys: list[Polygon] = []

            for cand in cands:
                poly: Polygon = cand["poly"]
                dup = False
                if tree is not None:
                    for hi in tree.query(poly):
                        other = existing_polys[int(hi)]
                        if poly.intersects(other):
                            inter = poly.intersection(other).area
                            denom = min(poly.area, other.area)
                            if denom > 0 and (inter / denom) > 0.45:
                                dup = True
                                break
                if not dup and pending_polys:
                    for other in pending_polys:
                        if poly.intersects(other):
                            inter = poly.intersection(other).area
                            denom = min(poly.area, other.area)
                            if denom > 0 and (inter / denom) > 0.45:
                                dup = True
                                break
                if dup:
                    continue

                pending_polys.append(poly)
                if len(pending_polys) >= 40:
                    existing_polys.extend(pending_polys)
                    pending_polys.clear()
                    tree = STRtree(existing_polys)

                coords = [[round(float(x), 2), round(float(y), 2)] for x, y in list(poly.exterior.coords)[:-1]]
                if len(coords) < 3:
                    continue
                handles = _clean_wall_handles(cand["handles"])
                if not handles:
                    continue
                seq = len(out_by_storey.get(sid, [])) + 1
                out_by_storey.setdefault(sid, []).append({
                    "element_id": f"SW-{sid}-{seq:03d}",
                    "category": "wall",
                    "ifc_class": "IfcWall",
                    "predefined_type": "SHEAR",
                    "storey_id": sid,
                    "storey_name": elev.get("storey_name", sid),
                    "geometry_type": "vertical_extrusion",
                    "profile_mm": coords,
                    "centerline_mm": cand["centerline_mm"],
                    "thickness_mm": cand["thickness_mm"],
                    "length_mm": cand["length_mm"],
                    "z_bottom_mm": round(zb, 2),
                    "z_top_mm": round(zt, 2),
                    "host_id": None,
                    "parent_id": None,
                    "material": "concrete",
                    "evidence_tier": "T1_EXPLICIT",
                    "provenance": {
                        "file": "structure.dxf",
                        "view_id": str(plan.get("view_id") or sid),
                        "handles": handles,
                        "handle": handles[0] if handles else None,
                        "layers": list(cand["layers"]),
                        "source_type": "struct_shear_wall",
                        "source_detail": "struct_shear_wall",
                        "evidence_tier": "T1_EXPLICIT",
                    },
                    "confidence": 0.85,
                    "warnings": [],
                })
            if pending_polys:
                existing_polys.extend(pending_polys)

    return out_by_storey


def _rebuild_wall_profile_for_thickness(centerline_mm: list[list[float]], thickness_mm: float) -> list[list[float]] | None:
    if not centerline_mm or len(centerline_mm) < 2 or thickness_mm <= 0.0:
        return None
    (ax, ay), (bx, by) = centerline_mm[0], centerline_mm[1]
    vx, vy = float(bx) - float(ax), float(by) - float(ay)
    length = math.hypot(vx, vy)
    if length < 1.0:
        return None
    ux, uy = vx / length, vy / length
    nx, ny = -uy * (thickness_mm * 0.5), ux * (thickness_mm * 0.5)
    pts = [
        [round(ax - nx, 2), round(ay - ny, 2)],
        [round(bx - nx, 2), round(by - ny, 2)],
        [round(bx + nx, 2), round(by + ny, 2)],
        [round(ax + nx, 2), round(ay + ny, 2)],
    ]
    poly = Polygon(pts)
    return pts if (poly.is_valid and poly.area > 0.0) else None


def fuse_arch_and_struct_walls(
    arch_walls: list[dict],
    struct_walls: list[dict],
    *,
    overlap_ratio_thresh: float = 0.55,
) -> list[dict]:
    """
    VecFormer BFR 启发式建筑-结构墙融合：
    1. 同楼层以 STRtree 快速匹配建筑墙与结构混凝土剪力墙；
    2. 重叠比（交集面积 / min(建筑墙面积, 结构墙面积)）> `overlap_ratio_thresh` 时，
       采纳结构混凝土剪力墙几何与材料/厚度（同时保留建筑开洞感知标高并合并双方句柄，溯源零丢失）；
    3. 未与建筑墙重叠（最大重叠比 < 0.25）的结构剪力墙（如地下室/核心筒漏墙）作为补充剪力墙并入；
    4. 非重叠建筑隔墙原样保留。
    """
    arch_by_storey: dict[str, list[dict]] = defaultdict(list)
    struct_by_storey: dict[str, list[dict]] = defaultdict(list)
    storey_order: list[str] = []
    seen_s: set[str] = set()

    for w in arch_walls or []:
        sid = str(w.get("storey_id") or "")
        arch_by_storey[sid].append(w)
        if sid not in seen_s:
            seen_s.add(sid)
            storey_order.append(sid)
    for w in struct_walls or []:
        sid = str(w.get("storey_id") or "")
        struct_by_storey[sid].append(w)
        if sid not in seen_s:
            seen_s.add(sid)
            storey_order.append(sid)

    fused: list[dict] = []
    for sid in storey_order:
        a_list = arch_by_storey.get(sid) or []
        s_list = struct_by_storey.get(sid) or []

        s_polys: list[Polygon | None] = []
        s_valid_polys: list[Polygon] = []
        s_valid_map: list[int] = []
        for idx, sw in enumerate(s_list):
            prof = sw.get("profile_mm") or []
            pg = Polygon(prof) if len(prof) >= 3 else None
            if pg is not None and not pg.is_valid:
                pg = pg.buffer(0)
            if pg is not None and not pg.is_empty and pg.geom_type == "Polygon" and pg.area > 0.0:
                s_polys.append(pg)
                s_valid_polys.append(pg)
                s_valid_map.append(idx)
            else:
                s_polys.append(None)

        s_tree = STRtree(s_valid_polys) if s_valid_polys else None
        max_overlap_for_struct: dict[int, float] = {}
        consumed_struct: set[int] = set()
        match_count: dict[int, int] = defaultdict(int)
        arch_matches: list[tuple[Polygon | None, int | None, float, float]] = []

        # Pass 1: 预统计每道结构剪力墙匹配到的建筑墙段数（防止多段被洞口切开的建筑墙误触发整体铺平）
        for aw in a_list:
            if s_tree is None:
                arch_matches.append((None, None, 0.0, 0.0))
                continue
            a_prof = aw.get("profile_mm") or []
            ap = Polygon(a_prof) if len(a_prof) >= 3 else None
            if ap is not None and not ap.is_valid:
                ap = ap.buffer(0)
            if ap is None or ap.is_empty or ap.area <= 0.0:
                arch_matches.append((None, None, 0.0, 0.0))
                continue

            best_si: int | None = None
            best_inter = 0.0
            best_ratio = 0.0
            for ti in s_tree.query(ap):
                si = s_valid_map[int(ti)]
                sp = s_polys[si]
                if sp is None or not ap.intersects(sp):
                    continue
                inter = ap.intersection(sp).area
                denom = min(ap.area, sp.area)
                if denom <= 0.0:
                    continue
                ratio = inter / denom
                if ratio > max_overlap_for_struct.get(si, 0.0):
                    max_overlap_for_struct[si] = ratio
                if ratio > overlap_ratio_thresh and (inter > best_inter or (inter == best_inter and ratio > best_ratio)):
                    best_si = si
                    best_inter = inter
                    best_ratio = ratio

            arch_matches.append((ap, best_si, best_inter, best_ratio))
            if best_si is not None:
                match_count[best_si] += 1

        # Pass 2: 按匹配数与开洞语义分流融合
        for aw, (ap, best_si, best_inter, _best_ratio) in zip(a_list, arch_matches):
            aw_copy = copy.deepcopy(aw)
            if best_si is None or ap is None:
                fused.append(aw_copy)
                continue

            sw = s_list[best_si]
            sp = s_polys[best_si]
            assert sp is not None
            a_prov = aw_copy.get("provenance") if isinstance(aw_copy.get("provenance"), dict) else {}
            s_prov = sw.get("provenance") if isinstance(sw.get("provenance"), dict) else {}
            arch_handles = _clean_wall_handles(
                list(a_prov.get("handles") or []) + ([a_prov.get("handle")] if a_prov.get("handle") else [])
            )
            struct_handles = _clean_wall_handles(
                list(s_prov.get("handles") or []) + ([s_prov.get("handle")] if s_prov.get("handle") else [])
            )
            merged_layers = sorted({
                *[str(x) for x in (a_prov.get("layers") or []) if x],
                *[str(x) for x in (s_prov.get("layers") or []) if x],
            })

            a_zb = aw_copy.get("z_bottom_mm")
            a_zt = aw_copy.get("z_top_mm")
            has_valid_arch_z = (
                a_zb is not None and a_zt is not None and float(a_zt) > float(a_zb)
            )
            use_zb = float(a_zb) if has_valid_arch_z else float(sw.get("z_bottom_mm", 0.0))
            use_zt = float(a_zt) if has_valid_arch_z else float(sw.get("z_top_mm", use_zb + 3000.0))

            sw_thick = float(sw.get("thickness_mm") or aw_copy.get("thickness_mm") or 200.0)
            a_src = str(a_prov.get("source_detail") or a_prov.get("source_type") or "")
            is_opening_aware_subwall = (a_src == "opening_infill_wall") or bool(aw_copy.get("host_id"))

            # Branch 2：同一结构剪力墙跨越多段被洞口切开的建筑墙，或当前为洞口填充/宿主分段墙，
            # 严格保留建筑墙分段跨度与标高（绝不铺平洞口），仅升级为混凝土剪力墙厚度与材料并合并句柄
            if match_count[best_si] > 1 or is_opening_aware_subwall or best_si in consumed_struct or (ap.area < 0.65 * sp.area):
                cl_for_rebuild = aw_copy.get("centerline_mm")
                if not cl_for_rebuild:
                    mrr_a = ap.minimum_rotated_rectangle
                    if mrr_a.is_valid and mrr_a.area > 0.0 and (ap.area / mrr_a.area) >= 0.90:
                        cs_a = list(mrr_a.exterior.coords)
                        e1_a = math.hypot(cs_a[1][0] - cs_a[0][0], cs_a[1][1] - cs_a[0][1])
                        e2_a = math.hypot(cs_a[2][0] - cs_a[1][0], cs_a[2][1] - cs_a[1][1])
                        if e1_a <= e2_a:
                            cl_for_rebuild = [
                                [0.5 * (cs_a[0][0] + cs_a[1][0]), 0.5 * (cs_a[0][1] + cs_a[1][1])],
                                [0.5 * (cs_a[2][0] + cs_a[3][0]), 0.5 * (cs_a[2][1] + cs_a[3][1])],
                            ]
                        else:
                            cl_for_rebuild = [
                                [0.5 * (cs_a[1][0] + cs_a[2][0]), 0.5 * (cs_a[1][1] + cs_a[2][1])],
                                [0.5 * (cs_a[3][0] + cs_a[0][0]), 0.5 * (cs_a[3][1] + cs_a[0][1])],
                            ]
                rebuilt = _rebuild_wall_profile_for_thickness(cl_for_rebuild, sw_thick) if cl_for_rebuild else None
                if rebuilt is not None:
                    aw_copy["profile_mm"] = rebuilt
                    aw_copy["centerline_mm"] = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in cl_for_rebuild]
                aw_copy["thickness_mm"] = round(sw_thick, 2)
                aw_copy["predefined_type"] = "SHEAR"
                aw_copy["material"] = "concrete"
                aw_copy["z_bottom_mm"] = round(use_zb, 2)
                aw_copy["z_top_mm"] = round(use_zt, 2)
                aw_copy["evidence_tier"] = "T1_EXPLICIT"
                # 保留建筑文件作为主 file 时，建筑句柄置前以保证 provenance.handle 与 file 一致
                b2_file = a_prov.get("file") or s_prov.get("file") or "architecture.dxf"
                b2_handles = _clean_wall_handles(
                    (arch_handles + struct_handles) if b2_file == "architecture.dxf" else (struct_handles + arch_handles)
                )
                aw_copy["provenance"] = {
                    **a_prov,
                    "file": b2_file,
                    "handles": b2_handles,
                    "handle": b2_handles[0] if b2_handles else None,
                    "layers": merged_layers,
                    "source_type": "struct_shear_wall",
                    "source_detail": "struct_shear_wall",
                    "fused_from_struct": True,
                    "struct_element_id": sw.get("element_id"),
                    "struct_file": s_prov.get("file", "structure.dxf"),
                    "evidence_tier": "T1_EXPLICIT",
                }
                fused.append(aw_copy)
                consumed_struct.add(best_si)
                continue

            # Branch 3：结构剪力墙与单段建筑墙 1:1 匹配，直接采纳结构墙几何并合并双方句柄
            b3_handles = _clean_wall_handles(struct_handles + arch_handles)
            adopted = copy.deepcopy(aw_copy)
            adopted["profile_mm"] = copy.deepcopy(sw["profile_mm"])
            if sw.get("centerline_mm"):
                adopted["centerline_mm"] = copy.deepcopy(sw["centerline_mm"])
            adopted["thickness_mm"] = round(sw_thick, 2)
            if sw.get("length_mm") is not None:
                adopted["length_mm"] = round(float(sw["length_mm"]), 2)
            adopted["predefined_type"] = "SHEAR"
            adopted["material"] = "concrete"
            adopted["z_bottom_mm"] = round(use_zb, 2)
            adopted["z_top_mm"] = round(use_zt, 2)
            adopted["evidence_tier"] = "T1_EXPLICIT"
            adopted["confidence"] = max(float(aw_copy.get("confidence") or 0.7), float(sw.get("confidence") or 0.85))
            adopted["provenance"] = {
                **a_prov,
                "file": s_prov.get("file") or a_prov.get("file") or "structure.dxf",
                "handles": b3_handles,
                "handle": b3_handles[0] if b3_handles else None,
                "layers": merged_layers,
                "source_type": "struct_shear_wall",
                "source_detail": "struct_shear_wall",
                "fused_from_struct": True,
                "arch_file": a_prov.get("file", "architecture.dxf"),
                "struct_element_id": sw.get("element_id"),
                "evidence_tier": "T1_EXPLICIT",
            }
            fused.append(adopted)
            consumed_struct.add(best_si)

            # 若建筑墙远长于局部嵌入剪力墙（剩余部分面积 >= 20,000 mm²），重算截断后的 centerline_mm 与 length_mm
            if ap.area > 1.6 * sp.area and (best_inter / ap.area) < overlap_ratio_thresh:
                rem = ap.difference(sp.buffer(5.0))
                rem_geoms = [rem] if rem.geom_type == "Polygon" else (list(rem.geoms) if hasattr(rem, "geoms") else [])
                for r_idx, rg in enumerate(rem_geoms, 1):
                    if rg.geom_type != "Polygon" or not rg.is_valid or rg.area < 20_000.0:
                        continue
                    mrr_r = rg.minimum_rotated_rectangle
                    if not mrr_r.is_valid or mrr_r.area <= 0.0:
                        continue
                    cs_r = list(mrr_r.exterior.coords)
                    if len(cs_r) < 5:
                        continue
                    e1_r = math.hypot(cs_r[1][0] - cs_r[0][0], cs_r[1][1] - cs_r[0][1])
                    e2_r = math.hypot(cs_r[2][0] - cs_r[1][0], cs_r[2][1] - cs_r[1][1])
                    if e1_r <= e2_r:
                        short_r, long_r = e1_r, e2_r
                        rc0 = (0.5 * (cs_r[0][0] + cs_r[1][0]), 0.5 * (cs_r[0][1] + cs_r[1][1]))
                        rc1 = (0.5 * (cs_r[2][0] + cs_r[3][0]), 0.5 * (cs_r[2][1] + cs_r[3][1]))
                    else:
                        short_r, long_r = e2_r, e1_r
                        rc0 = (0.5 * (cs_r[1][0] + cs_r[2][0]), 0.5 * (cs_r[1][1] + cs_r[2][1]))
                        rc1 = (0.5 * (cs_r[3][0] + cs_r[0][0]), 0.5 * (cs_r[3][1] + cs_r[0][1]))
                    if long_r < 100.0:
                        continue
                    rem_copy = copy.deepcopy(aw_copy)
                    rem_copy["element_id"] = f"{aw_copy.get('element_id', 'W')}-REM{r_idx}"
                    rem_copy["profile_mm"] = [[round(float(x), 2), round(float(y), 2)] for x, y in list(rg.exterior.coords)[:-1]]
                    rem_copy["length_mm"] = round(long_r, 2)
                    if (rg.area / mrr_r.area) >= 0.90:
                        rem_copy["centerline_mm"] = [
                            [round(float(rc0[0]), 2), round(float(rc0[1]), 2)],
                            [round(float(rc1[0]), 2), round(float(rc1[1]), 2)],
                        ]
                        rem_copy["thickness_mm"] = round(short_r, 2)
                    else:
                        rem_copy.pop("centerline_mm", None)
                    fused.append(rem_copy)

        # 未与建筑墙重叠（< 0.25）的结构剪力墙作为补充墙体并入
        for si, sw in enumerate(s_list):
            if si in consumed_struct:
                continue
            if max_overlap_for_struct.get(si, 0.0) >= 0.25:
                continue
            supp = copy.deepcopy(sw)
            supp["predefined_type"] = "SHEAR"
            supp["material"] = "concrete"
            supp["evidence_tier"] = "T1_EXPLICIT"
            s_prov = supp.get("provenance") if isinstance(supp.get("provenance"), dict) else {}
            s_handles = _clean_wall_handles(
                list(s_prov.get("handles") or []) + ([s_prov.get("handle")] if s_prov.get("handle") else [])
            )
            supp["provenance"] = {
                **s_prov,
                "file": s_prov.get("file") or "structure.dxf",
                "handles": s_handles,
                "handle": s_handles[0] if s_handles else None,
                "source_type": "struct_shear_wall_supplemented",
                "source_detail": "struct_shear_wall_supplemented",
                "evidence_tier": "T1_EXPLICIT",
            }
            fused.append(supp)

    return fused
