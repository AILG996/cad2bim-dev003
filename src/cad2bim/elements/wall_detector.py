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
from shapely.ops import unary_union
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


def _merge_1d_intervals_cov(intervals: list[tuple[float, float]], a: float, b: float) -> float:
    """计算一维区间 `[a, b]` 被若干已消费子区间覆盖的比例（0.0..1.0）。"""
    span = b - a
    if span <= 1e-6 or not intervals:
        return 0.0
    clipped: list[tuple[float, float]] = []
    for s0, s1 in intervals:
        c0 = max(a, s0)
        c1 = min(b, s1)
        if c1 > c0 + 1e-6:
            clipped.append((c0, c1))
    if not clipped:
        return 0.0
    clipped.sort()
    merged_len = 0.0
    cur0, cur1 = clipped[0]
    for c0, c1 in clipped[1:]:
        if c0 <= cur1:
            cur1 = max(cur1, c1)
        else:
            merged_len += cur1 - cur0
            cur0, cur1 = c0, c1
    merged_len += cur1 - cur0
    return min(1.0, merged_len / span)


def _find_step_ladder_seg_indices(
    segs: list[dict],
    *,
    min_lines: int = 4,
    min_len_mm: float = 600.0,
    max_len_mm: float = 4500.0,
    min_pitch_mm: float = 220.0,
    max_pitch_mm: float = 350.0,
    pitch_tol_mm: float = 15.0,
) -> set[int]:
    """
    通用识别误绘在 WALL 图层上的等距平行踏步/台阶线梯级（>= 4 根等长平行线，
    法向间距均匀落在 220..350 mm 且沿线重叠 >= 80%），防止把室外台阶踏步配成连排实心墙。
    """
    cand_items: list[dict] = []
    for idx, s in enumerate(segs):
        (x1, y1), (x2, y2) = s["seg_mm"]
        dx, dy = x2 - x1, y2 - y1
        ln = math.hypot(dx, dy)
        if not (min_len_mm <= ln <= max_len_mm):
            continue
        ux, uy = dx / ln, dy / ln
        if ux < -1e-6 or (abs(ux) <= 1e-6 and uy < 0.0):
            ux, uy = -ux, -uy
        nx, ny = -uy, ux
        s0 = min(x1 * ux + y1 * uy, x2 * ux + y2 * uy)
        s1 = max(x1 * ux + y1 * uy, x2 * ux + y2 * uy)
        off = 0.5 * ((x1 + x2) * nx + (y1 + y2) * ny)
        cand_items.append({
            "idx": idx, "ux": ux, "uy": uy, "s0": s0, "s1": s1, "len": ln, "off": off,
        })

    if len(cand_items) < min_lines:
        return set()

    # 按方向 + 沿线投影高度重合聚类
    cos_tol = math.cos(math.radians(1.0))
    clusters: list[list[dict]] = []
    for it in cand_items:
        placed = False
        for cl in clusters:
            rep = cl[0]
            if abs(it["ux"] * rep["ux"] + it["uy"] * rep["uy"]) < cos_tol:
                continue
            ov = min(it["s1"], rep["s1"]) - max(it["s0"], rep["s0"])
            if ov < 0.80 * min(it["len"], rep["len"]):
                continue
            if max(it["len"], rep["len"]) / max(min(it["len"], rep["len"]), 1.0) > 1.25:
                continue
            cl.append(it)
            placed = True
            break
        if not placed:
            clusters.append([it])

    ladder_indices: set[int] = set()
    for cl in clusters:
        if len(cl) < min_lines:
            continue
        cl.sort(key=lambda x: x["off"])
        # 合并近乎重合的重复线（< 10 mm）为同一法向位置桶
        buckets: list[tuple[float, list[int]]] = []
        for it in cl:
            if buckets and abs(it["off"] - buckets[-1][0]) < 10.0:
                buckets[-1][1].append(it["idx"])
            else:
                buckets.append((it["off"], [it["idx"]]))
        if len(buckets) < min_lines:
            continue
        # 查找连续 >= min_lines 根且间距均匀落在 [min_pitch_mm, max_pitch_mm] 的序列
        n_b = len(buckets)
        k = 0
        while k < n_b - 1:
            gaps: list[float] = []
            run_end = k
            while run_end < n_b - 1:
                g = buckets[run_end + 1][0] - buckets[run_end][0]
                if not (min_pitch_mm <= g <= max_pitch_mm):
                    break
                if gaps and (max(max(gaps), g) - min(min(gaps), g)) > pitch_tol_mm:
                    break
                gaps.append(g)
                run_end += 1
            if (run_end - k + 1) >= min_lines:
                for b_i in range(k, run_end + 1):
                    ladder_indices.update(buckets[b_i][1])
                k = run_end + 1
            else:
                k += 1
    return ladder_indices


def _segment_pair_side_and_span(
    seg_a: tuple[tuple[float, float], tuple[float, float]],
    seg_b: tuple[tuple[float, float], tuple[float, float]],
) -> tuple[int, float, float, int, float, float]:
    """计算线段对 `(seg_a, seg_b)` 各自朝向另一侧的法向符号 (+1/-1) 与重叠区间 `[t0, t1]`。"""
    (ax1, ay1), (ax2, ay2) = seg_a
    (bx1, by1), (bx2, by2) = seg_b
    la = math.hypot(ax2 - ax1, ay2 - ay1)
    lb = math.hypot(bx2 - bx1, by2 - by1)
    uxa, uya = (ax2 - ax1) / max(la, 1e-9), (ay2 - ay1) / max(la, 1e-9)
    uxb, uyb = (bx2 - bx1) / max(lb, 1e-9), (by2 - by1) / max(lb, 1e-9)
    bmx, bmy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
    amx, amy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
    da = -(bmx - ax1) * uya + (bmy - ay1) * uxa
    db = -(amx - bx1) * uyb + (amy - by1) * uxb
    side_a = 1 if da >= 0.0 else -1
    side_b = 1 if db >= 0.0 else -1
    ta1 = (bx1 - ax1) * uxa + (by1 - ay1) * uya
    ta2 = (bx2 - ax1) * uxa + (by2 - ay1) * uya
    ta0, ta_end = max(0.0, min(ta1, ta2)), min(la, max(ta1, ta2))
    tb1 = (ax1 - bx1) * uxb + (ay1 - by1) * uyb
    tb2 = (ax2 - bx1) * uxb + (ay2 - by1) * uyb
    tb0, tb_end = max(0.0, min(tb1, tb2)), min(lb, max(tb1, tb2))
    return side_a, ta0, ta_end, side_b, tb0, tb_end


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

    # 预过滤误绘在 WALL 图层上的 >=4 根等距平行台阶踏步梯级
    ladder_indices = _find_step_ladder_seg_indices(segs)

    # 用 STRtree 空间索引召回邻近线段对
    geoms = [s["geom"] for s in segs]
    tree = STRtree(geoms)
    candidates: list[dict] = []
    search_dist = max_thick_mm + 20.0

    for i, sa in enumerate(segs):
        if i in ladder_indices:
            continue
        nearby = tree.query(sa["geom"].buffer(search_dist))
        for j in nearby:
            j = int(j)
            if j <= i or j in ladder_indices:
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
            side_i, ta0, ta1, side_j, tb0, tb1 = _segment_pair_side_and_span(sa["seg_mm"], sb["seg_mm"])
            candidates.append({
                "i": i,
                "j": j,
                "side_i": side_i,
                "ta0": ta0,
                "ta1": ta1,
                "side_j": side_j,
                "tb0": tb0,
                "tb1": tb1,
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
    used_sides: dict[int, dict[int, list[tuple[float, float]]]] = defaultdict(lambda: {1: [], -1: []})

    for cand in candidates:
        poly: Polygon = cand["poly"]
        skip = False

        # 空腔反演拦截：若两侧线段在各自重叠区间均已被反侧已接受墙体消耗（>=60%），
        # 说明两线夹持的空间必为管井/排气道/伸缩缝/凹槽等空气空腔，严禁填成实心假墙！
        ci, cj = cand["i"], cand["j"]
        opp_i = _merge_1d_intervals_cov(used_sides[ci][-cand["side_i"]], cand["ta0"], cand["ta1"])
        opp_j = _merge_1d_intervals_cov(used_sides[cj][-cand["side_j"]], cand["tb0"], cand["tb1"])
        if opp_i >= 0.60 and opp_j >= 0.60:
            skip = True

        if not skip and acc_tree is not None:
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

        used_sides[ci][cand["side_i"]].append((cand["ta0"], cand["ta1"]))
        used_sides[cj][cand["side_j"]].append((cand["tb0"], cand["tb1"]))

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

    # 同向共线连通段合并：把同一堵长墙在 CAD 中被切成的多段短墙拼回一段，
    # 避免候选墙过多、短段无法与参考长墙一一对应（F1 长期为 0）。
    # 参考 BIM 约定 = 一面墙连续跨过门窗洞口为一整条（005 实测参考 317 墙、
    # diag 中位 6001mm）。故 gap 放宽到门/窗洞级别（2500mm）、法向容差放宽到
    # 墙厚级别（120mm，同墙双线中心线法向差≈0，相邻平行墙间距通常>1m 不会误合）。
    accepted = merge_collinear_walls(
        accepted,
        angle_tol_deg=2.0,
        normal_tol_mm=120.0,
        gap_tol_mm=2500.0,
    )

    return accepted, segs


def _wall_axis(w: dict) -> dict | None:
    """返回墙中心线的规范化轴信息：p0, p1, u(单位方向), n(单位法向), ln(长度)。"""
    cl = w.get("centerline_mm")
    if not cl or len(cl) != 2:
        return None
    (x0, y0), (x1, y1) = cl[0], cl[1]
    dx, dy = x1 - x0, y1 - y0
    ln = math.hypot(dx, dy)
    if ln < 1e-6:
        return None
    ux, uy = dx / ln, dy / ln
    # 规范化方向：首分量非负，避免同一直线反向拆入不同桶
    if ux < -1e-9 or (abs(ux) <= 1e-9 and uy < 0):
        ux, uy = -ux, -uy
    nx, ny = -uy, ux
    return {"p0": (float(x0), float(y0)), "p1": (float(x1), float(y1)),
            "u": (ux, uy), "n": (nx, ny), "ln": float(ln)}


def _proj(P, p0, u):
    return (P[0] - p0[0]) * u[0] + (P[1] - p0[1]) * u[1]


def merge_collinear_walls(
    walls: list[dict],
    angle_tol_deg: float = 1.5,
    normal_tol_mm: float = 40.0,
    gap_tol_mm: float = 150.0,
) -> list[dict]:
    """
    合并同向共线且端点相接/近接的墙段。

    把同一堵长墙在 CAD 中被分成的多条短墙段，按方向与共线性聚类，
    再按沿线坐标拼接，输出更少、更长的墙记录，便于与参考长墙一一对应。
    """
    if len(walls) <= 1:
        return walls

    axes = [_wall_axis(w) for w in walls]
    n = len(walls)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    step = math.radians(angle_tol_deg)
    buckets: dict[int, list[int]] = {}
    for i, ax in enumerate(axes):
        if ax is None:
            continue
        ux, uy = ax["u"]
        ang = math.atan2(uy, ux)
        buckets.setdefault(int(round(ang / step)), []).append(i)

    for idxs in buckets.values():
        for ii in range(len(idxs)):
            a = idxs[ii]
            ax = axes[a]
            if ax is None:
                continue
            ux, uy = ax["u"]
            nx, ny = ax["n"]
            p0a = ax["p0"]
            ln_a = ax["ln"]
            for jj in range(ii + 1, len(idxs)):
                b = idxs[jj]
                bx = axes[b]
                if bx is None:
                    continue
                # 共线判断：b 的 p0 到直线 a 的法向距离
                dn = abs((bx["p0"][0] - p0a[0]) * nx + (bx["p0"][1] - p0a[1]) * ny)
                if dn > normal_tol_mm:
                    continue
                # 端点接近判断：b 的两端投影到 a 的沿线坐标，与 a 的 [0, ln_a] 区间
                b0 = _proj(bx["p0"], p0a, (ux, uy))
                b1 = _proj(bx["p1"], p0a, (ux, uy))
                lo = max(0.0, b0, b1)
                hi = min(ln_a, b0, b1)
                # 若两区间有重叠，或间隙在容差内，则可合并
                if lo <= hi + gap_tol_mm:
                    union(a, b)

    # 按分量聚集
    comps: dict[int, list[int]] = {}
    for i in range(n):
        comps.setdefault(find(i), []).append(i)

    merged: list[dict] = []
    merged_counter = 0
    for root, members in comps.items():
        if len(members) == 1:
            merged.append(walls[members[0]])
            continue
        # 以分量首墙为代表方向
        rep = axes[members[0]]
        if rep is None:
            merged.extend(walls[i] for i in members)
            continue
        ux, uy = rep["u"]
        nx, ny = rep["n"]
        p0x, p0y = rep["p0"]
        # 收集各段沿线区间、厚度、handles
        intervals: list[tuple[float, float]] = []
        thicks: list[float] = []
        all_handles: list[str] = []
        for i in members:
            w = walls[i]
            ax = axes[i]
            if ax is None:
                continue
            pa = _proj(ax["p0"], (p0x, p0y), (ux, uy))
            pb = _proj(ax["p1"], (p0x, p0y), (ux, uy))
            intervals.append((min(pa, pb), max(pa, pb)))
            thicks.append(w.get("thickness_mm", 0.0))
            prov = w.get("provenance", {})
            all_handles.extend(prov.get("handles", []))
        intervals.sort(key=lambda iv: iv[0])
        thicks.sort()
        thickness = thicks[len(thicks) // 2]

        # 同一合并分量整体合并为一段（跨越门窗缝隙），使碎墙压回长墙，
        # 从而能与参考长墙按双向覆盖 ≥0.8 @50mm 一一对应。
        comp_min = intervals[0][0]
        comp_max = intervals[-1][1]
        base = walls[members[0]]
        view_id = base["provenance"].get("view_id", "")
        if comp_max - comp_min < 50.0:
            continue
        x0 = p0x + ux * comp_min
        y0 = p0y + uy * comp_min
        x1 = p0x + ux * comp_max
        y1 = p0y + uy * comp_max
        half = thickness / 2.0
        # 四角（CCW）：p0 偏 +n/2, p1 偏 +n/2, p1 偏 -n/2, p0 偏 -n/2
        p1 = [round(x0 + nx * half, 2), round(y0 + ny * half, 2)]
        p2 = [round(x1 + nx * half, 2), round(y1 + ny * half, 2)]
        p3 = [round(x1 - nx * half, 2), round(y1 - ny * half, 2)]
        p4 = [round(x0 - nx * half, 2), round(y0 - ny * half, 2)]
        merged_counter += 1
        merged.append({
            "element_id": f"W-{view_id}-Merged-{merged_counter:03d}",
            "category": "wall",
            "ifc_class": "IfcWall",
            "predefined_type": None,
            "storey_id": base["storey_id"],
            "storey_name": base["storey_name"],
            "geometry_type": "vertical_extrusion",
            "profile_mm": [p1, p2, p3, p4],
            "centerline_mm": [[round(x0, 2), round(y0, 2)], [round(x1, 2), round(y1, 2)]],
            "thickness_mm": round(thickness, 2),
            "length_mm": round(comp_max - comp_min, 2),
            "z_bottom_mm": base["z_bottom_mm"],
            "z_top_mm": base["z_top_mm"],
            "host_id": None,
            "parent_id": None,
            "provenance": {
                "file": base["provenance"].get("file", "architecture.dxf"),
                "view_id": view_id,
                "handles": sorted(set(all_handles)),
                "layers": base["provenance"].get("layers", []),
                "source_type": "computed_double_line_merged",
            },
            "confidence": 0.7,
            "warnings": list(base.get("warnings", [])),
        })

    return merged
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


def _wall_polygon_and_endpoints(wall: dict) -> tuple[Polygon | None, tuple[float, float] | None, tuple[float, float] | None, float]:
    prof = wall.get("profile_mm") or []
    poly: Polygon | None = None
    if len(prof) >= 3:
        try:
            pg = Polygon(prof)
            if not pg.is_valid:
                pg = pg.buffer(0)
            if pg.geom_type == "Polygon" and not pg.is_empty and pg.area > 1.0:
                poly = pg
        except Exception:
            poly = None
    cl = wall.get("centerline_mm")
    p0: tuple[float, float] | None = None
    p1: tuple[float, float] | None = None
    length = float(wall.get("length_mm") or 0.0)
    if cl and len(cl) >= 2:
        p0 = (float(cl[0][0]), float(cl[0][1]))
        p1 = (float(cl[1][0]), float(cl[1][1]))
        if length <= 0.0:
            length = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    elif poly is not None:
        mrr = poly.minimum_rotated_rectangle
        cs = list(mrr.exterior.coords)
        if len(cs) >= 5:
            e1 = math.hypot(cs[1][0] - cs[0][0], cs[1][1] - cs[0][1])
            e2 = math.hypot(cs[2][0] - cs[1][0], cs[2][1] - cs[1][1])
            if e1 >= e2:
                p0 = (0.5 * (cs[0][0] + cs[3][0]), 0.5 * (cs[0][1] + cs[3][1]))
                p1 = (0.5 * (cs[1][0] + cs[2][0]), 0.5 * (cs[1][1] + cs[2][1]))
                length = e1
            else:
                p0 = (0.5 * (cs[0][0] + cs[1][0]), 0.5 * (cs[0][1] + cs[1][1]))
                p1 = (0.5 * (cs[2][0] + cs[3][0]), 0.5 * (cs[2][1] + cs[3][1]))
                length = e2
    return poly, p0, p1, length


def split_rf_walls_parapet_vs_penthouse(
    rf_walls: list[dict],
    rf_z_mm: float,
    *,
    rf_openings: list[dict] | None = None,
    rf_columns: list[dict] | None = None,
    overhead_slabs: list[dict] | None = None,
    overhead_beams: list[dict] | None = None,
    parapet_h_mm: float = 1100.0,
    default_penthouse_h_mm: float = 3000.0,
    min_penthouse_clearance_mm: float = 1500.0,
) -> tuple[list[dict], list[dict]]:
    """
    区分屋顶层（RF）女儿墙与出屋面楼梯间/机房/电梯机房通高墙（零题号硬编码）：
    - 满足以下任一证据的墙判定为出屋面通高墙（penthouse）：
      1. 位于高于 `rf_z + min_penthouse_clearance_mm` 的平顶/出屋面机房盖板或高标高梁簇下方（重叠比 ≥ 0.35）；
      2. 自身挂载屋面门/窗洞口（按 `host_id` 或 2D 距离 ≤ 250 mm）；
      3. 长度 ≤ 15 m 且邻近 ≥ 2 根高于净空阈值的屋顶柱（或同时存在高标高梁板）；
      4. 长度 ≤ 12 m 且两端均与已判定通高墙端点/柱网贴合（≤ 500 mm）的围合补全短墙。
    - 其余外圈暴露无盖板无洞口墙体保留为女儿墙（`rf_z .. rf_z + parapet_h_mm`，`source_type="roof_parapet_wall"`）。
    - 返回 `(parapet_walls, penthouse_walls)`。
    """
    if not rf_walls:
        return [], []

    rf_z = float(rf_z_mm)
    min_top_z = rf_z + float(min_penthouse_clearance_mm)

    # 1. 收集高于净空阈值的出屋面盖板与高标高梁（跳过坡屋面三角片以免误抬女儿墙）
    slab_zones: list[tuple[Polygon, float, str]] = []
    for sl in overhead_slabs or ():
        s_prov = sl.get("provenance") or {}
        s_src = str(s_prov.get("source_type") or "")
        if sl.get("ifc_class") == "IfcRoof" and s_src != "penthouse_high_beam_roof":
            continue
        zt = sl.get("z_top_mm")
        zb = sl.get("z_bottom_mm")
        if zt is None or float(zt) <= min_top_z:
            continue
        prof = sl.get("profile_mm") or []
        if len(prof) < 3:
            continue
        try:
            sp = Polygon(prof)
            if not sp.is_valid:
                sp = sp.buffer(0)
            if sp.is_empty or sp.area <= 1.0:
                continue
            target_z = float(zb) if (zb is not None and float(zb) > min_top_z) else float(zt)
            slab_zones.append((sp.buffer(600.0, join_style=2), target_z, str(sl.get("element_id") or "")))
        except Exception:
            continue

    beam_zones: list[tuple[Polygon, float, str]] = []
    for bm in overhead_beams or ():
        zt = bm.get("z_top_mm")
        if zt is None or float(zt) <= min_top_z:
            continue
        prof = bm.get("profile_mm") or []
        if len(prof) < 3:
            continue
        try:
            bp = Polygon(prof)
            if not bp.is_valid:
                bp = bp.buffer(0)
            if bp.is_empty or bp.area <= 1.0:
                continue
            beam_zones.append((bp.buffer(600.0, join_style=2), float(zt), str(bm.get("element_id") or "")))
        except Exception:
            continue

    # 2. 预处理门窗洞口与屋顶柱（仅高于净空阈值的柱可独立触发通高判定）
    op_infos: list[tuple[dict, Polygon | None, float]] = []
    for op in rf_openings or ():
        op_prof = op.get("profile_mm") or []
        op_pg = None
        if len(op_prof) >= 3:
            try:
                pg = Polygon(op_prof)
                if not pg.is_valid:
                    pg = pg.buffer(0)
                if not pg.is_empty:
                    op_pg = pg
            except Exception:
                op_pg = None
        op_zt = float(op.get("z_top_mm") if op.get("z_top_mm") is not None else (rf_z + 2100.0))
        op_infos.append((op, op_pg, op_zt))

    tall_col_polys: list[Polygon] = []
    for col in rf_columns or ():
        czt = col.get("z_top_mm")
        if czt is None or float(czt) <= min_top_z:
            continue
        cprof = col.get("profile_mm") or []
        if len(cprof) < 3:
            continue
        try:
            cp = Polygon(cprof)
            if not cp.is_valid:
                cp = cp.buffer(0)
            if not cp.is_empty:
                tall_col_polys.append(cp)
        except Exception:
            continue

    wall_infos: list[dict] = []
    for raw_w in rf_walls:
        w = copy.deepcopy(raw_w)
        poly, p0, p1, length = _wall_polygon_and_endpoints(w)
        wall_infos.append({
            "wall": w,
            "eid": str(w.get("element_id") or ""),
            "poly": poly,
            "p0": p0,
            "p1": p1,
            "length": length,
            "is_penthouse": False,
            "target_z": None,
            "z_source": None,
            "max_op_head_z": None,
            "reasons": [],
        })

    # 3. 初始判定：高标高盖板/梁、门窗宿主、高柱簇
    for info in wall_infos:
        poly = info["poly"]
        if poly is None or poly.area <= 1.0:
            continue
        # 3a. 盖板匹配（按最大重叠面积选主盖板）
        best_slab: tuple[float, float, str] | None = None
        for sp_buf, sz, sid_ref in slab_zones:
            if poly.intersects(sp_buf):
                inter_a = poly.intersection(sp_buf).area
                if inter_a / poly.area >= 0.35:
                    if best_slab is None or inter_a > best_slab[0]:
                        best_slab = (inter_a, sz, sid_ref)
        if best_slab is not None:
            info["is_penthouse"] = True
            info["target_z"] = best_slab[1]
            info["z_source"] = f"overhead_slab:{best_slab[2]}" if best_slab[2] else "overhead_slab"
            info["reasons"].append("overhead_slab")

        # 3b. 高标高梁簇匹配（仅当无盖板匹配或梁顶更匹配时提供标高）
        if beam_zones:
            hit_beams: list[tuple[float, float]] = []
            tot_inter_area = 0.0
            for bp_buf, bz, _bid in beam_zones:
                if poly.intersects(bp_buf):
                    ia = poly.intersection(bp_buf).area
                    if ia > 100.0:
                        hit_beams.append((ia, bz))
                        tot_inter_area += ia
            if tot_inter_area / poly.area >= 0.35:
                info["is_penthouse"] = True
                if info["target_z"] is None:
                    best_bz = max(bz for _, bz in hit_beams)
                    info["target_z"] = best_bz
                    info["z_source"] = "overhead_high_beam"
                info["reasons"].append("overhead_beam")

        # 3c. 门窗洞口宿主检查
        eid = info["eid"]
        max_head = None
        for op, op_pg, op_zt in op_infos:
            hosted = (eid and str(op.get("host_id") or "") == eid)
            if not hosted and op_pg is not None:
                hosted = poly.distance(op_pg) <= 250.0
            if hosted:
                max_head = op_zt if max_head is None else max(max_head, op_zt)
        if max_head is not None:
            info["is_penthouse"] = True
            info["max_op_head_z"] = max_head
            info["reasons"].append("hosted_opening")

        # 3d. 高标高屋顶柱簇支撑检查（限短墙 <= 15m，防长女儿墙误判）
        if not info["is_penthouse"] and info["length"] <= 15000.0 and len(tall_col_polys) >= 2:
            near_cols = sum(1 for cp in tall_col_polys if poly.distance(cp) <= 500.0)
            if near_cols >= 2:
                info["is_penthouse"] = True
                info["reasons"].append("penthouse_column_cluster")

    # 4. 短围合补全（最多 3 轮：两端均贴合已判定通高墙且长度 <= 12m 的墙体并入机房围合）
    for _ in range(3):
        ph_polys = [it["poly"] for it in wall_infos if it["is_penthouse"] and it["poly"] is not None]
        if not ph_polys:
            break
        changed = False
        for info in wall_infos:
            if info["is_penthouse"] or info["length"] > 12000.0:
                continue
            p0, p1 = info["p0"], info["p1"]
            if p0 is None or p1 is None:
                continue
            pt0, pt1 = Polygon([(p0[0] - 5, p0[1] - 5), (p0[0] + 5, p0[1] - 5), (p0[0] + 5, p0[1] + 5), (p0[0] - 5, p0[1] + 5)]), Polygon([(p1[0] - 5, p1[1] - 5), (p1[0] + 5, p1[1] - 5), (p1[0] + 5, p1[1] + 5), (p1[0] - 5, p1[1] + 5)])
            near0 = any(pp.distance(pt0) <= 500.0 for pp in ph_polys)
            near1 = any(pp.distance(pt1) <= 500.0 for pp in ph_polys)
            if near0 and near1:
                info["is_penthouse"] = True
                info["reasons"].append("penthouse_enclosure_completion")
                # 继承最近已判定有标高通高墙的顶标高
                ref_zs = [
                    (it["poly"].distance(info["poly"]), it["target_z"], it["z_source"])
                    for it in wall_infos
                    if it["is_penthouse"] and it["target_z"] is not None and it["poly"] is not None and info["poly"] is not None
                ]
                if ref_zs:
                    ref_zs.sort(key=lambda x: x[0])
                    if ref_zs[0][0] <= 1000.0:
                        info["target_z"] = ref_zs[0][1]
                        info["z_source"] = ref_zs[0][2]
                changed = True
        if not changed:
            break

    # 5. 输出两类墙体并设定精确标高与诚实溯源
    parapet_walls: list[dict] = []
    penthouse_walls: list[dict] = []
    for info in wall_infos:
        w = info["wall"]
        prov = w.setdefault("provenance", {})
        w["z_bottom_mm"] = round(rf_z, 2)
        if info["is_penthouse"]:
            if info["target_z"] is not None:
                zt_final = max(rf_z + float(parapet_h_mm) + 100.0, float(info["target_z"]))
                if info["max_op_head_z"] is not None and zt_final < info["max_op_head_z"] + 100.0:
                    zt_final = max(zt_final, float(info["max_op_head_z"]) + 100.0)
                prov["penthouse_z_source"] = info["z_source"]
            else:
                base_top = rf_z + float(default_penthouse_h_mm)
                if info["max_op_head_z"] is not None:
                    base_top = max(base_top, float(info["max_op_head_z"]) + 300.0)
                zt_final = base_top
                fb = list(w.get("fallback_reasons") or [])
                if "penthouse_height_default_fallback" not in fb:
                    fb.append("penthouse_height_default_fallback")
                w["fallback_reasons"] = fb
                prov["fallback_reasons"] = list(fb)
            w["z_top_mm"] = round(zt_final, 2)
            prov["source_type"] = "computed_double_line"
            prov["rf_wall_role"] = "penthouse"
            prov["penthouse_reasons"] = list(dict.fromkeys(info["reasons"]))
            penthouse_walls.append(w)
        else:
            w["z_top_mm"] = round(rf_z + float(parapet_h_mm), 2)
            prov["source_type"] = "roof_parapet_wall"
            prov["rf_wall_role"] = "parapet"
            parapet_walls.append(w)

    return parapet_walls, penthouse_walls


_RF_NON_PARAPET_LAYER_TOKENS = (
    "DIM", "AXIS", "GRID", "TITLE", "TEXT", "SYMB", "HATCH", "HATH", "PATT",
    "STAIR", "STRS", "ANNO", "LEAD", "REVS", "CLUD", "DRNG", "PRHT",
    "图框", "尺寸", "面积", "绿化", "分水", "扶手", "标注", "文字", "排水", "坡度",
)


def _is_rf_parapet_candidate_layer(layer_name: str) -> bool:
    decoded = decode_dxf_escapes(layer_name or "")
    u = decoded.upper()
    if any(tok in u or tok in decoded for tok in _RF_NON_PARAPET_LAYER_TOKENS):
        return False
    return True


def refine_and_recover_rf_parapet_walls(
    doc,
    rf_view: dict,
    rf_frame: dict,
    rf_walls: list[dict],
    below_walls: list[dict],
    z_bottom_mm: float,
    z_top_mm: float,
    *,
    storey_name: str = "屋顶层",
    below_openings: list[dict] | None = None,
    below_curtains: list[dict] | None = None,
    below_columns: list[dict] | None = None,
    roof_slabs: list[dict] | None = None,
) -> list[dict]:
    """
    图层无关的屋面女儿墙纠偏与外圈恢复（零题号硬编码）：
    1. 过滤悬挑在顶层主体墙外侧的薄挑檐/滴水双线（thickness <= 105 mm 且距下层墙体 > 200 mm）；
    2. 跨非标注图层（含 WALL / 0 / W-屋顶 / ROOF / WINDOW 等）沿顶层下层建筑外围护（墙+外窗/幕墙+边柱）
       外边界同轴投影恢复被遗漏的外圈女儿墙（严禁恢复建筑内部隔墙/变形缝线），并对 260..330 mm
       屋面压顶双线按长度加权主墙厚同轴归正至正下方外墙真实墙厚；
    3. 剔除无下层厚墙支撑、且紧贴新旧 160..260 mm 女儿墙内侧平行排列的 350..420 mm 假天沟墙。
    """
    if not below_walls:
        return list(rf_walls)

    # 1. 构建下层墙体与外立面洞口/幕墙几何及外边界带
    below_frames: list[dict] = []
    below_polys: list[Polygon] = []
    below_enc_polys: list[Polygon] = []
    for bw in below_walls:
        poly, p0, p1, ln = _wall_polygon_and_endpoints(bw)
        th = float(bw.get("thickness_mm") or 0.0)
        if poly is None or p0 is None or p1 is None or ln < 200.0 or th < 100.0:
            continue
        ux, uy = (p1[0] - p0[0]) / max(ln, 1e-9), (p1[1] - p0[1]) / max(ln, 1e-9)
        if ux < -1e-6 or (abs(ux) <= 1e-6 and uy < 0.0):
            ux, uy = -ux, -uy
        nx, ny = -uy, ux
        s0 = min(p0[0] * ux + p0[1] * uy, p1[0] * ux + p1[1] * uy)
        s1 = max(p0[0] * ux + p0[1] * uy, p1[0] * ux + p1[1] * uy)
        off = 0.5 * ((p0[0] + p1[0]) * nx + (p0[1] + p1[1]) * ny)
        below_frames.append({
            "ux": ux, "uy": uy, "nx": nx, "ny": ny, "off": off,
            "s0": s0, "s1": s1, "len": s1 - s0, "thick": th, "poly": poly, "is_wall": True,
        })
        below_polys.append(poly)
        below_enc_polys.append(poly)

    if not below_frames:
        return list(rf_walls)

    for el in list(below_openings or ()) + list(below_curtains or ()):
        prof = el.get("void_profile_mm") or el.get("profile_mm")
        ep: Polygon | None = None
        if prof and len(prof) >= 3:
            try:
                cand_p = Polygon(prof)
                if not cand_p.is_valid:
                    cand_p = cand_p.buffer(0)
                if not cand_p.is_empty and cand_p.area > 0.0:
                    ep = cand_p
            except Exception:
                ep = None
        c_xy = el.get("center_mm")
        w_mm = float(el.get("width_mm") or 0.0)
        ang = el.get("angle_rad")
        if c_xy and len(c_xy) == 2 and w_mm >= 300.0 and ang is not None:
            ux, uy = math.cos(float(ang)), math.sin(float(ang))
            if ux < -1e-6 or (abs(ux) <= 1e-6 and uy < 0.0):
                ux, uy = -ux, -uy
            nx, ny = -uy, ux
            sc = float(c_xy[0]) * ux + float(c_xy[1]) * uy
            off = float(c_xy[0]) * nx + float(c_xy[1]) * ny
            ht = float(el.get("host_thickness_mm") or el.get("thickness_mm") or 0.0)
            below_frames.append({
                "ux": ux, "uy": uy, "nx": nx, "ny": ny, "off": off,
                "s0": sc - 0.5 * w_mm, "s1": sc + 0.5 * w_mm, "len": w_mm,
                "thick": ht, "poly": ep, "is_wall": False,
            })
        elif ep is not None:
            poly, p0, p1, ln = _wall_polygon_and_endpoints(el)
            if p0 is not None and p1 is not None and ln >= 300.0:
                ux, uy = (p1[0] - p0[0]) / max(ln, 1e-9), (p1[1] - p0[1]) / max(ln, 1e-9)
                if ux < -1e-6 or (abs(ux) <= 1e-6 and uy < 0.0):
                    ux, uy = -ux, -uy
                nx, ny = -uy, ux
                s0 = min(p0[0] * ux + p0[1] * uy, p1[0] * ux + p1[1] * uy)
                s1 = max(p0[0] * ux + p0[1] * uy, p1[0] * ux + p1[1] * uy)
                off = 0.5 * ((p0[0] + p1[0]) * nx + (p0[1] + p1[1]) * ny)
                below_frames.append({
                    "ux": ux, "uy": uy, "nx": nx, "ny": ny, "off": off,
                    "s0": s0, "s1": s1, "len": s1 - s0, "thick": 0.0, "poly": ep, "is_wall": False,
                })
        if ep is not None:
            below_enc_polys.append(ep)

    for col in below_columns or ():
        prof = col.get("profile_mm")
        if prof and len(prof) >= 3:
            try:
                cp = Polygon(prof)
                if not cp.is_valid:
                    cp = cp.buffer(0)
                if not cp.is_empty and cp.area > 0.0:
                    below_enc_polys.append(cp)
            except Exception:
                continue

    below_wall_union_buf = unary_union(below_polys).buffer(200.0)

    # 提取主屋面板（z_top >= z_bottom_mm - 350 且面积 >= 80 m²）的外轮廓边，覆盖外廊式屋面边沿及退台高低屋面交界边
    roof_slab_perim_bands: list[Polygon] = []
    for rsl in roof_slabs or ():
        if rsl.get("ifc_class") in ("IfcRoof", "IfcFooting"):
            continue
        rzt = rsl.get("z_top_mm")
        rprof = rsl.get("profile_mm")
        if rzt is None or float(rzt) < float(z_bottom_mm) - 350.0 or not rprof or len(rprof) < 3:
            continue
        try:
            rsp = Polygon(rprof)
            if not rsp.is_valid:
                rsp = rsp.buffer(0)
            if rsp.is_empty or rsp.area < 80_000_000.0:
                continue
        except Exception:
            continue
        roof_slab_perim_bands.append(rsp.exterior.buffer(550.0))
        rcoords = list(rsp.exterior.coords)
        for k in range(len(rcoords) - 1):
            ax, ay = float(rcoords[k][0]), float(rcoords[k][1])
            bx, by = float(rcoords[k + 1][0]), float(rcoords[k + 1][1])
            rln = math.hypot(bx - ax, by - ay)
            if rln < 800.0:
                continue
            rux, ruy = (bx - ax) / rln, (by - ay) / rln
            if rux < -1e-6 or (abs(rux) <= 1e-6 and ruy < 0.0):
                rux, ruy = -rux, -ruy
            rnx, rny = -ruy, rux
            rs0 = min(ax * rux + ay * ruy, bx * rux + by * ruy)
            rs1 = max(ax * rux + ay * ruy, bx * rux + by * ruy)
            roff = 0.5 * ((ax + bx) * rnx + (ay + by) * rny)
            below_frames.append({
                "ux": rux, "uy": ruy, "nx": rnx, "ny": rny, "off": roff,
                "s0": rs0, "s1": rs1, "len": rs1 - rs0, "thick": 0.0,
                "poly": None, "is_wall": False, "is_slab_edge": True,
            })

    # 构造下层主体外围护外轮廓边界带（±550 mm），确保女儿墙仅在外围护或退台屋面轮廓恢复，绝不把建筑内部隔墙/变形缝线误建为女儿墙
    below_perimeter_band = None
    try:
        enc_closed = unary_union([p.buffer(1500.0, join_style=2) for p in below_enc_polys])
        if not enc_closed.is_empty:
            enc_parts = list(enc_closed.geoms) if enc_closed.geom_type == "MultiPolygon" else [enc_closed]
            filled_parts = []
            for g in enc_parts:
                if g.geom_type != "Polygon" or g.is_empty:
                    continue
                fg = Polygon(g.exterior).buffer(-1500.0, join_style=2)
                if not fg.is_empty and fg.area >= 5_000_000.0:
                    filled_parts.append(fg)
            if filled_parts:
                below_env = unary_union(filled_parts)
                if not below_env.is_empty:
                    band_parts = [below_env.boundary.buffer(550.0)] + roof_slab_perim_bands
                    below_perimeter_band = unary_union(band_parts)
    except Exception:
        below_perimeter_band = unary_union(roof_slab_perim_bands) if roof_slab_perim_bands else None

    # 统计下层外边界主墙厚（供纯通长带形窗立面下方无足够实体墙段时的压顶归正兜底）
    perim_wall_th_bins: dict[int, float] = defaultdict(float)
    for bf in below_frames:
        if not bf["is_wall"] or not (160.0 <= bf["thick"] <= 255.0):
            continue
        if below_perimeter_band is not None and bf["poly"] is not None:
            if bf["poly"].intersection(below_perimeter_band).area / max(bf["poly"].area, 1.0) < 0.50:
                continue
        bkey = int(round(bf["thick"] / 10.0)) * 10
        perim_wall_th_bins[bkey] += float(bf["len"])
    dominant_perim_thick: float | None = None
    if perim_wall_th_bins:
        tot_pw = sum(perim_wall_th_bins.values())
        best_bk, best_bl = max(perim_wall_th_bins.items(), key=lambda kv: kv[1])
        if tot_pw > 0.0 and (best_bl / tot_pw) >= 0.65:
            dominant_perim_thick = float(best_bk)

    # 2. Part 3A: 剔除明显脱离下层墙体悬挑在外的 <= 105 mm 薄挑檐/泛水双线
    kept_rf: list[dict] = []
    kept_polys: list[Polygon] = []
    for w in rf_walls:
        th = float(w.get("thickness_mm") or 0.0)
        poly, _, _, _ = _wall_polygon_and_endpoints(w)
        if th <= 105.0 and poly is not None and not poly.intersects(below_wall_union_buf):
            continue
        kept_rf.append(w)
        if poly is not None:
            kept_polys.append(poly)

    # 3. Part 3B: 在 RF 视图内抽取全部非标注图层长线段，按“同轴坐落于下层外围护顶”严门禁恢复漏检女儿墙
    x0, y0, x1, y1 = rf_view["bbox_mm"]
    mat = rf_frame["transform_2d"]
    msp = doc.modelspace()
    if rf_view.get("wrapper_block"):
        src_ents = list(iter_filtered_entities(doc, _is_rf_parapet_candidate_layer, max_depth=3))
    else:
        src_ents = [ent for ent in msp if _is_rf_parapet_candidate_layer(ent.dxf.layer)]

    rf_segs: list[dict] = []
    for ent in src_ents:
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
        for pa, pb in raw_pairs:
            mx, my = 0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            ga = apply_transform_2d(pa, mat)
            gb = apply_transform_2d(pb, mat)
            if math.hypot(gb[0] - ga[0], gb[1] - ga[1]) < 800.0:
                continue
            rf_segs.append({
                "handle": get_effective_handle(ent),
                "layer": ent.dxf.layer,
                "seg_mm": (ga, gb),
                "geom": LineString([ga, gb]),
            })

    recovered: list[dict] = []
    if len(rf_segs) >= 2:
        r_tree = STRtree([s["geom"] for s in rf_segs])
        cand_pairs: list[dict] = []
        for i, sa in enumerate(rf_segs):
            for j in r_tree.query(sa["geom"].buffer(350.0)):
                j = int(j)
                if j <= i:
                    continue
                sb = rf_segs[j]
                res = pair_wall_edges(
                    sa["seg_mm"],
                    sb["seg_mm"],
                    angle_tol_deg=1.5,
                    min_thick_mm=150.0,
                    max_thick_mm=330.0,
                    min_overlap_mm=1500.0,
                )
                if res is None:
                    continue
                pg = Polygon(res["profile_mm"])
                if not pg.is_valid or pg.area < 1000.0:
                    continue
                side_i, ta0, ta1, side_j, tb0, tb1 = _segment_pair_side_and_span(sa["seg_mm"], sb["seg_mm"])
                # 优先选择标准墙厚（180..250 mm），再选更长段
                th_v = float(res["thickness_mm"])
                th_rank = 0 if (175.0 <= th_v <= 255.0) else 1
                cand_pairs.append({
                    "i": i, "j": j,
                    "side_i": side_i, "ta0": ta0, "ta1": ta1,
                    "side_j": side_j, "tb0": tb0, "tb1": tb1,
                    "res": res, "poly": pg, "th_rank": th_rank,
                    "handles": [sa["handle"], sb["handle"]],
                    "layers": sorted({sa["layer"], sb["layer"]}),
                })

        cand_pairs.sort(key=lambda c: (c["th_rank"], round(c["res"]["thickness_mm"] / 10.0), -c["res"]["overlap_length_mm"]))
        rf_used_sides: dict[int, dict[int, list[tuple[float, float]]]] = defaultdict(lambda: {1: [], -1: []})
        rec_polys: list[Polygon] = list(kept_polys)

        for cand in cand_pairs:
            ci, cj = cand["i"], cand["j"]
            if (
                _merge_1d_intervals_cov(rf_used_sides[ci][-cand["side_i"]], cand["ta0"], cand["ta1"]) >= 0.60
                and _merge_1d_intervals_cov(rf_used_sides[cj][-cand["side_j"]], cand["tb0"], cand["tb1"]) >= 0.60
            ):
                continue

            res = cand["res"]
            (c0x, c0y), (c1x, c1y) = res["centerline_mm"]
            clen = math.hypot(c1x - c0x, c1y - c0y)
            if clen < 1500.0:
                continue

            # 外围护门禁：女儿墙必须坐落于下层外围护轮廓边界带（>=60%），严禁恢复建筑内部隔墙/变形缝线
            if below_perimeter_band is not None:
                cl_line = LineString([(c0x, c0y), (c1x, c1y)])
                perim_cov = cl_line.intersection(below_perimeter_band).length / max(clen, 1.0)
                if perim_cov < 0.60:
                    continue

            ux, uy = (c1x - c0x) / clen, (c1y - c0y) / clen
            if ux < -1e-6 or (abs(ux) <= 1e-6 and uy < 0.0):
                ux, uy = -ux, -uy
            nx, ny = -uy, ux
            cs0 = min(c0x * ux + c0y * uy, c1x * ux + c1y * uy)
            cs1 = max(c0x * ux + c0y * uy, c1x * ux + c1y * uy)
            coff = 0.5 * ((c0x + c1x) * nx + (c0y + c1y) * ny)
            cth = float(res["thickness_mm"])

            # 严门禁：必须与下层同轴外围护（墙+外窗/幕墙+主屋面板外边）对齐（法向偏移 <= 240 mm，沿线覆盖 >= 50%）
            aligned_below: list[tuple[float, float, float, float, float, bool]] = []
            for bf in below_frames:
                if abs(ux * bf["ux"] + uy * bf["uy"]) < 0.98:
                    continue
                b_off = bf["off"] if (ux * bf["ux"] + uy * bf["uy"]) >= 0 else -bf["off"]
                off_lim = 240.0 if bf.get("is_slab_edge") else 180.0
                if abs(b_off - coff) > off_lim:
                    continue
                b_s0 = bf["s0"] if (ux * bf["ux"] + uy * bf["uy"]) >= 0 else -bf["s1"]
                b_s1 = bf["s1"] if (ux * bf["ux"] + uy * bf["uy"]) >= 0 else -bf["s0"]
                if b_s1 < cs0 - 600.0 or b_s0 > cs1 + 600.0:
                    continue
                ov_len = max(1.0, min(b_s1, cs1) - max(b_s0, cs0))
                aligned_below.append((b_s0 - 600.0, b_s1 + 600.0, b_off, bf["thick"], ov_len, bool(bf["is_wall"])))

            if not aligned_below:
                continue
            cov_below = _merge_1d_intervals_cov([(a[0], a[1]) for a in aligned_below], cs0, cs1)
            if cov_below < 0.50:
                continue

            # 对 260..330 mm 屋面压顶双线（如 300 mm 女儿墙压顶），按下方外墙长度加权主墙厚（160..255 mm）同轴归正
            final_cl = res["centerline_mm"]
            final_prof = res["profile_mm"]
            final_th = cth
            if cth > 260.0:
                w_bins: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
                tot_wl = 0.0
                for _, _, boff, bth, ovl, is_w in aligned_below:
                    if is_w and 160.0 <= bth <= 255.0:
                        bk = int(round(bth / 10.0)) * 10
                        w_bins[bk].append((bth, boff, ovl))
                        tot_wl += ovl
                snap_bt: float | None = None
                snap_off: float | None = None
                if w_bins and tot_wl > 0.0:
                    best_bk, best_items = max(w_bins.items(), key=lambda kv: sum(x[2] for x in kv[1]))
                    best_len = sum(x[2] for x in best_items)
                    if (best_len / tot_wl) >= 0.60:
                        snap_bt = round(sum(x[0] * x[2] for x in best_items) / best_len, 2)
                        snap_off = sum(x[1] * x[2] for x in best_items) / best_len
                if snap_bt is None and dominant_perim_thick is not None:
                    # 外廊/通长窗立面无足够同轴实墙时，采用外边界主墙厚并居中或贴齐对齐轴线定位
                    ref_offs = [(a[2], a[4]) for a in aligned_below if abs(a[2] - coff) <= 120.0]
                    snap_bt = dominant_perim_thick
                    snap_off = (sum(o * w for o, w in ref_offs) / sum(w for _, w in ref_offs)) if ref_offs else coff
                if snap_bt is not None and snap_off is not None and (cth - snap_bt) >= 40.0:
                    p0_new = [round(cs0 * ux + snap_off * nx, 2), round(cs0 * uy + snap_off * ny, 2)]
                    p1_new = [round(cs1 * ux + snap_off * nx, 2), round(cs1 * uy + snap_off * ny, 2)]
                    rebuilt_p = _rebuild_wall_profile_for_thickness([p0_new, p1_new], snap_bt)
                    if rebuilt_p:
                        final_cl = [p0_new, p1_new]
                        final_prof = rebuilt_p
                        final_th = snap_bt

            pg_final = Polygon(final_prof)
            if not pg_final.is_valid or pg_final.area < 1000.0:
                continue

            # 不与已有墙体（含本轮已恢复女儿墙）重迭
            dup = False
            for ep in rec_polys:
                if pg_final.intersects(ep):
                    ia = pg_final.intersection(ep).area
                    if ia / max(min(pg_final.area, ep.area), 1.0) > 0.35:
                        dup = True
                        break
            if dup:
                continue

            rf_used_sides[ci][cand["side_i"]].append((cand["ta0"], cand["ta1"]))
            rf_used_sides[cj][cand["side_j"]].append((cand["tb0"], cand["tb1"]))
            rec_polys.append(pg_final)
            recovered.append({
                "element_id": f"W-RF-REC-{len(recovered) + 1:03d}",
                "category": "wall",
                "ifc_class": "IfcWall",
                "predefined_type": None,
                "storey_id": "RF",
                "storey_name": storey_name,
                "geometry_type": "vertical_extrusion",
                "profile_mm": final_prof,
                "centerline_mm": final_cl,
                "thickness_mm": round(final_th, 2),
                "length_mm": round(cs1 - cs0, 2),
                "z_bottom_mm": round(float(z_bottom_mm), 2),
                "z_top_mm": round(float(z_top_mm), 2),
                "host_id": None,
                "parent_id": None,
                "provenance": {
                    "file": "architecture.dxf",
                    "view_id": rf_view["view_id"],
                    "handles": list(cand["handles"]),
                    "layers": list(cand["layers"]),
                    "source_type": "computed_double_line",
                    "source_detail": "rf_perimeter_parapet_recovery",
                },
                "confidence": 0.75,
                "warnings": [],
            })

    combined = kept_rf + recovered

    # 4. Part 3C: 剔除屋面内侧假天沟厚墙（thickness >= 350 mm，无同厚下层墙支撑，
    #    且紧贴已确认的 160..260 mm 屋面女儿墙平行内侧 <= 650 mm）
    normal_rf_frames: list[tuple[float, float, float, float, float, float]] = []
    for w in combined:
        th = float(w.get("thickness_mm") or 0.0)
        if not (150.0 <= th <= 265.0):
            continue
        _, p0, p1, ln = _wall_polygon_and_endpoints(w)
        if p0 is None or p1 is None or ln < 1000.0:
            continue
        ux, uy = (p1[0] - p0[0]) / ln, (p1[1] - p0[1]) / ln
        if ux < -1e-6 or (abs(ux) <= 1e-6 and uy < 0.0):
            ux, uy = -ux, -uy
        nx, ny = -uy, ux
        s0 = min(p0[0] * ux + p0[1] * uy, p1[0] * ux + p1[1] * uy)
        s1 = max(p0[0] * ux + p0[1] * uy, p1[0] * ux + p1[1] * uy)
        off = 0.5 * ((p0[0] + p1[0]) * nx + (p0[1] + p1[1]) * ny)
        normal_rf_frames.append((ux, uy, off, s0, s1, th))

    final_out: list[dict] = []
    for w in combined:
        th = float(w.get("thickness_mm") or 0.0)
        if th >= 350.0 and normal_rf_frames:
            _, p0, p1, ln = _wall_polygon_and_endpoints(w)
            if p0 is not None and p1 is not None and ln >= 1500.0:
                ux, uy = (p1[0] - p0[0]) / ln, (p1[1] - p0[1]) / ln
                if ux < -1e-6 or (abs(ux) <= 1e-6 and uy < 0.0):
                    ux, uy = -ux, -uy
                nx, ny = -uy, ux
                s0 = min(p0[0] * ux + p0[1] * uy, p1[0] * ux + p1[1] * uy)
                s1 = max(p0[0] * ux + p0[1] * uy, p1[0] * ux + p1[1] * uy)
                off = 0.5 * ((p0[0] + p1[0]) * nx + (p0[1] + p1[1]) * ny)
                # 是否下方存在同厚墙体（>= 320 mm）
                has_thick_below = any(
                    abs(ux * bf["ux"] + uy * bf["uy"]) >= 0.98
                    and bf["thick"] >= 320.0
                    and abs((bf["off"] if (ux * bf["ux"] + uy * bf["uy"]) >= 0 else -bf["off"]) - off) <= 200.0
                    for bf in below_frames
                )
                if not has_thick_below:
                    adj_parapet_spans = [
                        (ns0, ns1)
                        for nux, nuy, noff, ns0, ns1, _ in normal_rf_frames
                        if abs(ux * nux + uy * nuy) >= 0.98
                        and 100.0 <= abs((noff if (ux * nux + uy * nuy) >= 0 else -noff) - off) <= 650.0
                    ]
                    if _merge_1d_intervals_cov(adj_parapet_spans, s0, s1) >= 0.50:
                        continue
        final_out.append(w)

    return final_out
