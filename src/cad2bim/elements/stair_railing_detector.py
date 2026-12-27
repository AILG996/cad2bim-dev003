# -*- coding: utf-8 -*-
"""
楼梯（梯段 + 休息平台）与栏杆识别模块（通用版，零题号硬编码）。

核心原理：
1. 楼梯识别：
   - 提取楼梯图层（STRS / STAIR / 楼梯，排除 RAIL）的踏步线段并转换至全局坐标；
   - 将长度 700..2800 mm 的平行线段按方向聚类，寻找连续 ≥ 5 条、相邻间距 200..380 mm
     且沿线投影重叠 ≥ 70% 的等距踏步组，形成梯段；
   - 将空间邻近（≤ 2500 mm）的梯段聚为楼梯间，生成：
     * 离散阶梯闭合体 `IfcStairFlight`（严格闭合 Body，双跑分别从 z_bottom→z_mid 与 z_mid→z_top）；
     * 中间休息平台 `IfcSlab(PredefinedType="LANDING")`（在 z_mid 处）；
     * 楼梯井洞口多边形 `stairwell_polygons`（供上一层楼板扣洞）。
2. 栏杆识别：
   - 通道 A：直接提取栏杆图层（RAIL / BALU / 栏杆 / 栏板 / 扶手）的线段，按 80 mm 厚、1100 mm 高生成 `IfcRailing`；
   - 通道 B：在检出的每跑梯段内侧边自动补建随阶梯上升的护栏（厚 60 mm，高 950 mm）。
"""

from __future__ import annotations

import math
import statistics
import re
from collections import defaultdict

from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from cad2bim.geo.grid_aligner import apply_transform_2d
from cad2bim.views.dxf_utils import get_text_anchor_xy, get_text_content, iter_filtered_entities

_WIN_RAIL_H_RE = re.compile(r"护窗栏杆[^。；\n]{0,12}(?:高|H\s*=)\s*(\d+(?:\.\d+)?)")
_STAIR_RAIL_H_RE = re.compile(r"楼梯(?:斜段)?(?:栏杆|扶手)[^。；\n]{0,16}(?:高|H\s*=|起高|≥)\s*(\d+(?:\.\d+)?)")
_LAND_RAIL_H_RE = re.compile(r"(?:水平(?:栏杆|扶手)|平台(?:栏杆|扶手))[^。；\n]{0,18}(?:高|H\s*=|为|不低于)\s*(\d+(?:\.\d+)?)")


def _extract_stair_dir_markers(doc_arch, bbox_mm: list[float], mat: list[list[float]]) -> list[dict]:
    """提取平面内独立的 `上` / `下` 楼梯指向文字（排除 `地下`/`以上`/`以下`/`上人`/`下两阶` 等干扰词）。"""
    x0, y0, x1, y1 = bbox_mm
    markers: list[dict] = []
    for ent in doc_arch.modelspace().query("TEXT MTEXT"):
        tx, ty = get_text_anchor_xy(ent)
        if not (x0 <= tx <= x1 and y0 <= ty <= y1):
            continue
        txt = get_text_content(ent).strip()
        if not txt or len(txt) > 3:
            continue
        if any(sk in txt for sk in ("地", "以", "人", "阶", "步", "层", "间", "口")):
            continue
        if txt in ("上", "上↑", "上行"):
            kind = "up"
        elif txt in ("下", "下↓", "下行"):
            kind = "down"
        else:
            continue
        gx, gy = apply_transform_2d((tx, ty), mat)
        markers.append({"kind": kind, "x": float(gx), "y": float(gy), "text": txt})
    return markers


def _is_stair_layer(layer_name: str) -> bool:
    u = layer_name.upper()
    if any(skip in u for skip in ("RAIL", "TEXT", "DIM", "IDEN", "SYMB", "TAB")):
        return False
    if any(skip_cn in layer_name for skip_cn in ("栏杆", "栏板", "扶手", "文字", "标注")):
        return False
    if any(k in u for k in ("STRS", "STAIR")):
        return True
    # 中国施工图常把楼梯与电梯并在一层，写法如 `A-平-楼面-楼、电梯`、
    # `楼梯及电梯`；"楼、电梯"里不含连续的"楼梯"二字，需按顿号/及/与形式单独认。
    if any(k in layer_name for k in ("楼梯", "踏步", "梯段", "楼、电梯", "楼电梯", "楼梯间")):
        return True
    return False


def _is_railing_layer(layer_name: str) -> bool:
    u = layer_name.upper()
    if any(skip in u for skip in ("TEXT", "DIM", "IDEN", "SYMB", "HATCH", "NOTE", "TAB")):
        return False
    if any(skip_cn in layer_name for skip_cn in ("文字", "标注", "尺寸", "填充")):
        return False
    return any(k in u for k in ("RAIL", "BALU", "HDRL", "HANDRAIL", "GUARD")) or any(
        k in layer_name for k in ("栏杆", "栏板", "扶手", "护栏", "护窗")
    )


def _parse_valid_rail_height_mm(raw_val: str, lo_mm: float, hi_mm: float) -> float | None:
    try:
        v = float(raw_val)
    except Exception:
        return None
    if 0.85 <= v <= 1.25:
        v *= 1000.0
    elif not (850.0 <= v <= 1250.0):
        return None
    return max(lo_mm, min(hi_mm, v))


def _extract_railing_heights_from_doc(doc_arch) -> dict[str, float]:
    """从建筑图文字注释中自动解析护窗/楼梯斜段/水平平台栏杆高度（毫米）。"""
    heights = {
        "window_rail_h_mm": 900.0,
        "stair_rail_h_mm": 950.0,
        "landing_rail_h_mm": 1050.0,
    }
    found = {"window_rail_h_mm": False, "stair_rail_h_mm": False, "landing_rail_h_mm": False}
    for ent in doc_arch.modelspace().query("TEXT MTEXT"):
        txt = get_text_content(ent)
        if not txt:
            continue
        if not found["window_rail_h_mm"] and "护窗栏杆" in txt:
            m = _WIN_RAIL_H_RE.search(txt)
            if m:
                h = _parse_valid_rail_height_mm(m.group(1), 850.0, 1200.0)
                if h is not None:
                    heights["window_rail_h_mm"] = h
                    found["window_rail_h_mm"] = True
        if not found["stair_rail_h_mm"] and "楼梯" in txt:
            m = _STAIR_RAIL_H_RE.search(txt)
            if m:
                h = _parse_valid_rail_height_mm(m.group(1), 900.0, 1150.0)
                if h is not None:
                    heights["stair_rail_h_mm"] = h
                    found["stair_rail_h_mm"] = True
        if not found["landing_rail_h_mm"] and ("水平" in txt or "平台" in txt):
            m = _LAND_RAIL_H_RE.search(txt)
            if m:
                h = _parse_valid_rail_height_mm(m.group(1), 950.0, 1200.0)
                if h is not None:
                    heights["landing_rail_h_mm"] = h
                    found["landing_rail_h_mm"] = True
        if all(found.values()):
            break
    return heights


def _make_sloped_prism_railing(
    element_id: str,
    storey_id: str,
    storey_name: str,
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
    z_start_mm: float,
    z_end_mm: float,
    rail_h_mm: float,
    thick_mm: float,
    handles: list[str],
    source_type: str,
    confidence: float = 0.72,
) -> dict | None:
    """构造严格朝外 CCW、闭合水密的 8 顶点 12 三角面斜棱柱护栏（附带 2D 投影 profile_mm 供包络过滤）。"""
    sx, sy = float(start_xy[0]), float(start_xy[1])
    ex, ey = float(end_xy[0]), float(end_xy[1])
    dx, dy = ex - sx, ey - sy
    ln = math.hypot(dx, dy)
    if ln < 80.0 or float(rail_h_mm) < 100.0:
        return None
    dux, duy = dx / ln, dy / ln
    dnx, dny = -duy, dux
    ht = float(thick_mm) * 0.5
    zs = float(z_start_mm)
    ze = float(z_end_mm)
    rh = float(rail_h_mm)

    verts = [
        [round(sx - dnx * ht, 2), round(sy - dny * ht, 2), round(zs, 2)],
        [round(ex - dnx * ht, 2), round(ey - dny * ht, 2), round(ze, 2)],
        [round(ex + dnx * ht, 2), round(ey + dny * ht, 2), round(ze, 2)],
        [round(sx + dnx * ht, 2), round(sy + dny * ht, 2), round(zs, 2)],
        [round(sx - dnx * ht, 2), round(sy - dny * ht, 2), round(zs + rh, 2)],
        [round(ex - dnx * ht, 2), round(ey - dny * ht, 2), round(ze + rh, 2)],
        [round(ex + dnx * ht, 2), round(ey + dny * ht, 2), round(ze + rh, 2)],
        [round(sx + dnx * ht, 2), round(sy + dny * ht, 2), round(zs + rh, 2)],
    ]
    faces = [
        [0, 3, 2], [0, 2, 1],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [3, 7, 6], [3, 6, 2],
        [0, 4, 7], [0, 7, 3],
        [1, 2, 6], [1, 6, 5],
    ]
    profile_2d = [[verts[i][0], verts[i][1]] for i in range(4)]
    return {
        "element_id": element_id,
        "category": "railing",
        "ifc_class": "IfcRailing",
        "predefined_type": None,
        "storey_id": storey_id,
        "storey_name": storey_name,
        "geometry_type": "triangulated_mesh",
        "vertices_mm": verts,
        "faces": faces,
        "profile_mm": profile_2d,
        "z_bottom_mm": round(min(zs, ze), 2),
        "z_top_mm": round(max(zs, ze) + rh, 2),
        "host_id": None,
        "parent_id": None,
        "provenance": {
            "file": "architecture.dxf",
            "view_id": storey_id,
            "handles": list(handles),
            "source_type": source_type,
            "rail_height_mm": round(rh, 1),
        },
        "confidence": confidence,
        "warnings": [],
    }


def _make_stepped_flight_mesh(
    element_id: str,
    storey_id: str,
    storey_name: str,
    ux: float,
    uy: float,
    nx: float,
    ny: float,
    u0: float,
    u1: float,
    n0: float,
    n1: float,
    direction: int,
    z_bottom_mm: float,
    z_top_mm: float,
    n_steps: int,
    handles: list[str],
    confidence: float = 0.72,
    waist_mm: float = 150.0,
) -> dict | None:
    """
    构造严格闭合水密、带连续斜底板（waist_mm=150 mm）的锯齿踏步梯段 IfcStairFlight 三角网格。
    无 T 型接缝、统一朝外 CCW 法向，附带 2D 投影 profile_mm 供包络过滤。
    """
    L = float(n1) - float(n0)
    if L < 200.0 or n_steps < 2 or z_top_mm <= z_bottom_mm + 100.0 or u1 <= u0 + 50.0:
        return None
    tread = L / n_steps
    step_h = (z_top_mm - z_bottom_mm) / (n_steps + 1)
    slope = (n_steps * step_h) / L
    v_waist = waist_mm * math.hypot(1.0, slope)
    s_vals = [i * tread for i in range(n_steps + 1)]
    b_vals = [max(z_bottom_mm, z_bottom_mm + i * step_h - v_waist) for i in range(n_steps + 1)]
    for i in range(n_steps):
        t_i = z_bottom_mm + (i + 1) * step_h
        b_vals[i] = min(b_vals[i], t_i - 40.0)
        b_vals[i + 1] = min(b_vals[i + 1], t_i - 40.0)

    def _to_xyz(u: float, s: float, z: float) -> list[float]:
        n_pos = (n0 + s) if direction == 1 else (n1 - s)
        return [round(ux * u + nx * n_pos, 2), round(uy * u + ny * n_pos, 2), round(z, 2)]

    vmap: dict[tuple[float, float, float], int] = {}
    verts: list[list[float]] = []

    def _vid(u: float, s: float, z: float) -> int:
        key = (round(u, 3), round(s, 3), round(z, 3))
        if key not in vmap:
            vmap[key] = len(verts)
            verts.append(_to_xyz(u, s, z))
        return vmap[key]

    faces: list[list[int]] = []
    snx, sny = (nx, ny) if direction == 1 else (-nx, -ny)
    flip = (snx * uy - sny * ux) >= 0.0

    def _tri(a: int, b: int, c: int) -> None:
        faces.append([a, c, b] if flip else [a, b, c])

    def _quad(a: int, b: int, c: int, d: int) -> None:
        _tri(a, b, c)
        _tri(a, c, d)

    for i in range(n_steps):
        s_a, s_b = s_vals[i], s_vals[i + 1]
        b_a, b_b = b_vals[i], b_vals[i + 1]
        t_i = z_bottom_mm + (i + 1) * step_h
        prev_t = b_a if i == 0 else (z_bottom_mm + i * step_h)

        bl0, br0, tr0, tl0 = _vid(u0, s_a, b_a), _vid(u0, s_b, b_b), _vid(u0, s_b, t_i), _vid(u0, s_a, t_i)
        bl1, br1, tr1, tl1 = _vid(u1, s_a, b_a), _vid(u1, s_b, b_b), _vid(u1, s_b, t_i), _vid(u1, s_a, t_i)
        pt0, pt1 = _vid(u0, s_a, prev_t), _vid(u1, s_a, prev_t)

        if i == 0:
            _quad(bl0, tl0, tr0, br0)
            _quad(bl1, br1, tr1, tl1)
        else:
            _tri(bl0, pt0, br0)
            _tri(pt0, tl0, tr0)
            _tri(pt0, tr0, br0)
            _tri(bl1, br1, pt1)
            _tri(pt1, tr1, tl1)
            _tri(pt1, br1, tr1)

        _quad(tl0, tl1, tr1, tr0)
        _quad(bl0, br0, br1, bl1)
        _quad(pt0, pt1, tl1, tl0)
        if i == n_steps - 1:
            _quad(br0, tr0, tr1, br1)

    profile_2d = _rect_from_center(
        ux * 0.5 * (u0 + u1) + nx * 0.5 * (n0 + n1),
        uy * 0.5 * (u0 + u1) + ny * 0.5 * (n0 + n1),
        ux, uy, u1 - u0, L,
    )
    return {
        "element_id": element_id,
        "category": "stair",
        "ifc_class": "IfcStairFlight",
        "predefined_type": "STRAIGHT",
        "storey_id": storey_id,
        "storey_name": storey_name,
        "geometry_type": "triangulated_mesh",
        "vertices_mm": verts,
        "faces": faces,
        "profile_mm": profile_2d,
        "z_bottom_mm": round(float(z_bottom_mm), 2),
        "z_top_mm": round(float(z_bottom_mm + n_steps * step_h), 2),
        "host_id": None,
        "parent_id": None,
        "provenance": {
            "file": "architecture.dxf",
            "view_id": storey_id,
            "handles": list(handles),
            "source_type": "stair_stepped_waist_flight",
        },
        "confidence": confidence,
        "warnings": [],
    }


def _rect_from_center(
    cx: float, cy: float, ux: float, uy: float, len_u: float, len_n: float
) -> list[list[float]]:
    nx, ny = -uy, ux
    hu, hn = len_u * 0.5, len_n * 0.5
    pts = [
        (cx - ux * hu - nx * hn, cy - uy * hu - ny * hn),
        (cx + ux * hu - nx * hn, cy + uy * hu - ny * hn),
        (cx + ux * hu + nx * hn, cy + uy * hu + ny * hn),
        (cx - ux * hu + nx * hn, cy - uy * hu + ny * hn),
    ]
    return [[round(px, 2), round(py, 2)] for px, py in pts]


def _extract_step_segments(doc, bbox_mm: list[float], mat: list[list[float]]) -> list[dict]:
    segs: list[dict] = []
    cache = _stair_entity_cache(doc)
    # 顶层优先：绝大多数图纸的踏步线就在模型空间，无需展开任何块。
    top_iter = (e for e in doc.modelspace() if _is_stair_layer(e.dxf.layer))
    _collect_step_segments(top_iter, bbox_mm, mat, segs)
    if len(segs) >= 5:
        return segs
    # 不足时才展开 INSERT（部分初赛图纸把整层平面做成 AR_SHEET_xx 块，
    # 踏步线全在块内）。展开结果按 doc 缓存，避免每个视图重复递归展开。
    for ent in cache:
        if _stair_in_block(ent):
            _collect_step_segments(iter(ent), bbox_mm, mat, segs)
    return segs


_STAIR_CACHE_KEY = "_cad2bim_stair_entities"
_STAIR_BLOCK_CACHE = "_cad2bim_stair_block_hit"


def _stair_in_block(insert_ent) -> bool:
    """该顶层 INSERT 的块定义里是否可能出现楼梯图层（便宜的预筛）。"""
    try:
        doc = insert_ent.doc
    except Exception:  # noqa: BLE001
        return True
    table = getattr(doc, _STAIR_BLOCK_CACHE, None)
    if table is None:
        table = {}
        try:
            object.__setattr__(doc, _STAIR_BLOCK_CACHE, table)
        except Exception:  # noqa: BLE001
            return True
    try:
        name = insert_ent.dxf.get("name", "")
    except Exception:  # noqa: BLE001
        return True
    if not name:
        return False
    if name in table:
        return table[name]
    hit = False
    try:
        blk = doc.blocks.get(name)
    except Exception:  # noqa: BLE001
        blk = None
    if blk is not None:
        for e in blk:
            if _is_stair_layer(e.dxf.layer):
                hit = True
                break
    table[name] = hit
    return hit


def _stair_entity_cache(doc):
    """整份 doc 展开一次，供所有视图复用。"""
    cached = getattr(doc, _STAIR_CACHE_KEY, None)
    if cached is not None:
        return cached
    expanded: list = []
    for insert_ent in doc.modelspace().query("INSERT"):
        if not _stair_in_block(insert_ent):
            continue
        try:
            expanded.extend(list(insert_ent.virtual_entities()))
        except Exception:  # noqa: BLE001
            continue
    try:
        object.__setattr__(doc, _STAIR_CACHE_KEY, expanded)
    except Exception:  # noqa: BLE001
        pass
    return expanded


def _collect_step_segments(entity_iter, bbox_mm, mat, segs) -> None:
    x0, y0, x1, y1 = bbox_mm
    for ent in entity_iter:
        et = ent.dxftype()
        raw_pairs = []
        if et == "LINE":
            s, t = ent.dxf.start, ent.dxf.end
            raw_pairs.append(((float(s.x), float(s.y)), (float(t.x), float(t.y))))
        elif et == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in ent.get_points()]
            raw_pairs.extend(zip(pts, pts[1:]))
            if ent.closed and len(pts) >= 3:
                raw_pairs.append((pts[-1], pts[0]))
        for pa, pb in raw_pairs:
            mx, my = (pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            ga, gb = apply_transform_2d(pa, mat), apply_transform_2d(pb, mat)
            ln = math.hypot(gb[0] - ga[0], gb[1] - ga[1])
            if not (700.0 <= ln <= 2800.0):
                continue
            ang = math.atan2(gb[1] - ga[1], gb[0] - ga[0])
            # 规范化方向到 [0, pi)
            if ang < 0:
                ang += math.pi
            if ang >= math.pi - 1e-4:
                ang -= math.pi
            ux, uy = math.cos(ang), math.sin(ang)
            nx, ny = -uy, ux
            u0 = ga[0] * ux + ga[1] * uy
            u1 = gb[0] * ux + gb[1] * uy
            if u0 > u1:
                u0, u1 = u1, u0
            n_val = ((ga[0] + gb[0]) * 0.5) * nx + ((ga[1] + gb[1]) * 0.5) * ny
            segs.append({
                "ang_deg": round(math.degrees(ang), 1),
                "ux": ux, "uy": uy, "nx": nx, "ny": ny,
                "u0": u0, "u1": u1, "n": n_val, "len": ln,
                "handle": ent.dxf.handle,
            })


def _detect_flights_from_steps(segs: list[dict]) -> list[dict]:
    """按角度分桶，寻找等距平行踏步组形成梯段。"""
    if len(segs) < 5:
        return []
    # 按 2° 分桶
    by_ang: dict[int, list[dict]] = defaultdict(list)
    for s in segs:
        bucket = int(round(s["ang_deg"] / 2.0)) % 90
        by_ang[bucket].append(s)

    flights: list[dict] = []
    for bucket_segs in by_ang.values():
        if len(bucket_segs) < 5:
            continue
        # 按沿线区间 [u0, u1] 聚类（重叠 ≥ 70%）
        used = [False] * len(bucket_segs)
        for i in range(len(bucket_segs)):
            if used[i]:
                continue
            ref = bucket_segs[i]
            group = [ref]
            used[i] = True
            for j in range(i + 1, len(bucket_segs)):
                if used[j]:
                    continue
                cand = bucket_segs[j]
                ov = min(ref["u1"], cand["u1"]) - max(ref["u0"], cand["u0"])
                min_l = min(ref["len"], cand["len"])
                if min_l > 0 and (ov / min_l) >= 0.70 and abs(cand["len"] - ref["len"]) <= 350.0:
                    group.append(cand)
                    used[j] = True
            if len(group) < 5:
                continue

            # 按法向 n 排序并去重过近线（< 80 mm）
            group.sort(key=lambda g: g["n"])
            dedup_g: list[dict] = [group[0]]
            for g in group[1:]:
                if abs(g["n"] - dedup_g[-1]["n"]) >= 80.0:
                    dedup_g.append(g)

            # 切分连续等距踏步子序列（间距 180..380 mm）
            runs: list[list[dict]] = [[dedup_g[0]]]
            for g in dedup_g[1:]:
                gap = g["n"] - runs[-1][-1]["n"]
                if 180.0 <= gap <= 380.0:
                    runs[-1].append(g)
                else:
                    runs.append([g])

            for run in runs:
                if len(run) < 5:
                    continue
                ux = sum(g["ux"] for g in run) / len(run)
                uy = sum(g["uy"] for g in run) / len(run)
                ulen = math.hypot(ux, uy)
                ux, uy = ux / ulen, uy / ulen
                nx, ny = -uy, ux

                u0 = float(sorted(g["u0"] for g in run)[len(run) // 2])
                u1 = float(sorted(g["u1"] for g in run)[len(run) // 2])
                n0 = run[0]["n"]
                n1 = run[-1]["n"]
                gaps = [run[k + 1]["n"] - run[k]["n"] for k in range(len(run) - 1)]
                tread_mm = float(sorted(gaps)[len(gaps) // 2])
                flight_w = u1 - u0
                flight_len = n1 - n0
                if not (700.0 <= flight_w <= 2800.0 and 1000.0 <= flight_len <= 7000.0):
                    continue
                # 梯段宽 / 踏步间距 必须落在 [2, 25]：过小是填充斜线，过大是表格行。
                # （判据借自 Stairway-to-heaven 的 min_aspect/max_aspect 规则）
                if tread_mm <= 0 or not (2.0 <= flight_w / tread_mm <= 25.0):
                    continue
                gm = statistics.fmean(gaps) if gaps else 0.0
                if gm <= 0 or statistics.pstdev(gaps) / gm > 0.35:
                    continue

                uc = 0.5 * (u0 + u1)
                nc = 0.5 * (n0 + n1)
                cx = ux * uc + nx * nc
                cy = uy * uc + ny * nc
                poly_pts = _rect_from_center(cx, cy, ux, uy, flight_w, flight_len)
                poly = Polygon(poly_pts)
                if not poly.is_valid or poly.area < 500000.0:
                    continue
                flights.append({
                    "ux": ux, "uy": uy, "nx": nx, "ny": ny,
                    "u0": u0, "u1": u1, "n0": n0, "n1": n1,
                    "uc": uc, "nc": nc,
                    "width_mm": flight_w,
                    "length_mm": flight_len,
                    "tread_mm": tread_mm,
                    "step_count": len(run) - 1,
                    "profile_mm": poly_pts,
                    "poly": poly,
                    "handles": list({g["handle"] for g in run})[:8],
                })

    # 对重叠梯段去重（优先保留踏步更多的梯段）
    flights.sort(key=lambda f: (-f["step_count"], -f["poly"].area))
    kept: list[dict] = []
    for fl in flights:
        dup = False
        for kf in kept:
            if fl["poly"].intersects(kf["poly"]):
                inter = fl["poly"].intersection(kf["poly"]).area
                if inter / min(fl["poly"].area, kf["poly"].area) > 0.45:
                    dup = True
                    break
        if not dup:
            kept.append(fl)
    return kept


def detect_stairs_in_view(
    doc_arch,
    view: dict,
    frame: dict,
    z_bottom_mm: float,
    z_top_mm: float,
) -> tuple[list[dict], list[Polygon], list[dict]]:
    """
    识别单个楼层视图中的楼梯（阶梯状闭合梯段 + 中间休息平台）与楼梯井扣洞多边形。
    返回 `(stair_elements, stairwell_polygons, flight_infos)`。
    """
    segs = _extract_step_segments(doc_arch, view["bbox_mm"], frame["transform_2d"])
    flights = _detect_flights_from_steps(segs)
    if not flights:
        return [], [], []

    storey_id = view["view_id"]
    storey_name = view["storey_name"]
    total_h = float(z_top_mm) - float(z_bottom_mm)
    if total_h < 1500.0:
        return [], [], []

    # 并查集按 2500 mm 邻近度将梯段聚成楼梯间
    parent = list(range(len(flights)))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(flights)):
        for j in range(i + 1, len(flights)):
            if flights[i]["poly"].distance(flights[j]["poly"]) <= 2500.0:
                ri, rj = _find(i), _find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: dict[int, list[dict]] = defaultdict(list)
    for i, fl in enumerate(flights):
        groups[_find(i)].append(fl)

    elements: list[dict] = []
    stairwells: list[Polygon] = []
    flight_infos: list[dict] = []
    step_seq = 0
    land_seq = 0

    for g_idx, grp in enumerate(groups.values(), start=1):
        # 楼梯井洞口：各梯段外包框适度沿两端外扩（保留真实尺寸）
        u_poly = unary_union([f["poly"] for f in grp])
        minx, miny, maxx, maxy = u_poly.bounds
        stairwells.append(box(minx - 100.0, miny - 100.0, maxx + 100.0, maxy + 100.0))

        # 判断双跑还是单跑
        is_double = len(grp) >= 2
        z_mid = float(z_bottom_mm) + total_h * 0.5
        # 仅保留最多 2 跑作为主楼梯，避免重复
        run_list = sorted(grp, key=lambda f: f["nc"])[:2]

        for r_idx, fl in enumerate(run_list):
            if is_double:
                f_zb = float(z_bottom_mm) if r_idx == 0 else z_mid
                f_zt = z_mid if r_idx == 0 else float(z_top_mm)
                direction = 1 if r_idx == 0 else -1
            else:
                f_zb = float(z_bottom_mm)
                f_zt = float(z_top_mm)
                direction = 1

            n_steps = max(4, min(int(fl["step_count"]), 16))
            step_h = (f_zt - f_zb) / n_steps
            tread = fl["length_mm"] / n_steps
            slab_thick = max(140.0, step_h + 20.0)

            for s_i in range(n_steps):
                frac = s_i if direction == 1 else (n_steps - 1 - s_i)
                sn_c = fl["n0"] + (frac + 0.5) * tread
                scx = fl["ux"] * fl["uc"] + fl["nx"] * sn_c
                scy = fl["uy"] * fl["uc"] + fl["ny"] * sn_c
                step_prof = _rect_from_center(scx, scy, fl["ux"], fl["uy"], fl["width_mm"], tread + 10.0)
                st_top = f_zb + (s_i + 1) * step_h
                st_bot = max(f_zb, st_top - slab_thick)
                if st_top <= st_bot + 10.0:
                    continue
                step_seq += 1
                elements.append({
                    "element_id": f"ST-{storey_id}-{g_idx}-{r_idx + 1}-{step_seq:03d}",
                    "category": "stair",
                    "ifc_class": "IfcStairFlight",
                    "predefined_type": "STRAIGHT",
                    "storey_id": storey_id,
                    "storey_name": storey_name,
                    "geometry_type": "vertical_extrusion",
                    "profile_mm": step_prof,
                    "z_bottom_mm": round(st_bot, 2),
                    "z_top_mm": round(st_top, 2),
                    "host_id": None,
                    "parent_id": None,
                    "provenance": {
                        "file": "architecture.dxf",
                        "view_id": storey_id,
                        "handles": fl["handles"],
                        "source_type": "stair_step_flight",
                    },
                    "confidence": 0.65,
                    "warnings": [],
                })

            flight_infos.append({
                "ux": fl["ux"], "uy": fl["uy"], "nx": fl["nx"], "ny": fl["ny"],
                "u0": fl["u0"], "u1": fl["u1"], "n0": fl["n0"], "n1": fl["n1"],
                "width_mm": fl["width_mm"], "length_mm": fl["length_mm"],
                "z_bottom_mm": f_zb, "z_top_mm": f_zt,
                "handles": fl["handles"],
            })

        # 在双跑梯段端头生成中间休息平台 IfcSlab(LANDING)
        if is_double:
            f0 = run_list[0]
            l_w = max(f0["width_mm"], max(f["u1"] for f in run_list) - min(f["u0"] for f in run_list))
            l_u_c = 0.5 * (min(f["u0"] for f in run_list) + max(f["u1"] for f in run_list))
            l_depth = min(1300.0, max(900.0, f0["width_mm"] * 0.9))
            l_n_c = max(f["n1"] for f in run_list) + l_depth * 0.5
            lcx = f0["ux"] * l_u_c + f0["nx"] * l_n_c
            lcy = f0["uy"] * l_u_c + f0["ny"] * l_n_c
            land_prof = _rect_from_center(lcx, lcy, f0["ux"], f0["uy"], l_w, l_depth)
            land_seq += 1
            elements.append({
                "element_id": f"LD-{storey_id}-{land_seq:02d}",
                "category": "stair",
                "ifc_class": "IfcSlab",
                "predefined_type": "LANDING",
                "storey_id": storey_id,
                "storey_name": storey_name,
                "geometry_type": "vertical_extrusion",
                "profile_mm": land_prof,
                "z_bottom_mm": round(z_mid - 150.0, 2),
                "z_top_mm": round(z_mid, 2),
                "host_id": None,
                "parent_id": None,
                "provenance": {
                    "file": "architecture.dxf",
                    "view_id": storey_id,
                    "handles": f0["handles"],
                    "source_type": "stair_mid_landing",
                },
                "confidence": 0.6,
                "warnings": [],
            })

    return elements, stairwells, flight_infos


def detect_railings_in_view(
    doc_arch,
    view: dict,
    frame: dict,
    z_bottom_mm: float,
    z_top_mm: float,
    flight_infos: list[dict] | None = None,
) -> list[dict]:
    """
    识别栏杆（`IfcRailing`）：
    - 通道 A：直接提取栏杆图层线段（厚 80 mm，高 1100 mm）；
    - 通道 B：在楼梯梯段内侧边生成楼梯护栏（厚 60 mm，高 950 mm）。
    """
    x0, y0, x1, y1 = view["bbox_mm"]
    mat = frame["transform_2d"]
    storey_id = view["view_id"]
    storey_name = view["storey_name"]
    rail_h = min(1100.0, max(800.0, float(z_top_mm) - float(z_bottom_mm) - 100.0))

    raw_segs: list[tuple[tuple[float, float], tuple[float, float], str]] = []
    for ent in doc_arch.modelspace():
        if not _is_railing_layer(ent.dxf.layer):
            continue
        et = ent.dxftype()
        raw_pairs = []
        if et == "LINE":
            s, t = ent.dxf.start, ent.dxf.end
            raw_pairs.append(((float(s.x), float(s.y)), (float(t.x), float(t.y))))
        elif et == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in ent.get_points()]
            raw_pairs.extend(zip(pts, pts[1:]))
            if ent.closed and len(pts) >= 3:
                raw_pairs.append((pts[-1], pts[0]))
        for pa, pb in raw_pairs:
            mx, my = (pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            ga, gb = apply_transform_2d(pa, mat), apply_transform_2d(pb, mat)
            if math.hypot(gb[0] - ga[0], gb[1] - ga[1]) >= 300.0:
                raw_segs.append((ga, gb, ent.dxf.handle))

    # 去重极近的平行栏杆双线（只留一条中线拉伸 80 mm）
    raw_segs.sort(key=lambda s: -math.hypot(s[1][0] - s[0][0], s[1][1] - s[0][1]))
    kept_polys: list[Polygon] = []
    railings: list[dict] = []

    for ga, gb, hdl in raw_segs:
        ln = math.hypot(gb[0] - ga[0], gb[1] - ga[1])
        ux, uy = (gb[0] - ga[0]) / ln, (gb[1] - ga[1]) / ln
        cx, cy = (ga[0] + gb[0]) * 0.5, (ga[1] + gb[1]) * 0.5
        prof = _rect_from_center(cx, cy, ux, uy, ln, 80.0)
        p = Polygon(prof)
        if not p.is_valid or p.area < 5000.0:
            continue
        p_buf = p.buffer(60.0)
        if any(kp.intersects(p_buf) and kp.intersection(p_buf).area / p.area > 0.55 for kp in kept_polys):
            continue
        kept_polys.append(p_buf)
        railings.append({
            "element_id": f"RL-{storey_id}-{len(railings) + 1:03d}",
            "category": "railing",
            "ifc_class": "IfcRailing",
            "predefined_type": None,
            "storey_id": storey_id,
            "storey_name": storey_name,
            "geometry_type": "vertical_extrusion",
            "profile_mm": prof,
            "z_bottom_mm": round(float(z_bottom_mm), 2),
            "z_top_mm": round(float(z_bottom_mm) + rail_h, 2),
            "host_id": None,
            "parent_id": None,
            "provenance": {
                "file": "architecture.dxf",
                "view_id": storey_id,
                "handles": [hdl],
                "source_type": "railing_layer_line",
            },
            "confidence": 0.65,
            "warnings": [],
        })

    # 通道 B：为检出的梯段补建楼梯护栏（若该梯段两侧尚未被图层栏杆覆盖）
    for f_i, fl in enumerate(flight_infos or [], start=1):
        nc = 0.5 * (fl["n0"] + fl["n1"])
        rcx = fl["ux"] * fl["u0"] + fl["nx"] * nc
        rcy = fl["uy"] * fl["u0"] + fl["ny"] * nc
        prof = _rect_from_center(rcx, rcy, fl["nx"], fl["ny"], fl["length_mm"], 60.0)
        p = Polygon(prof)
        if not p.is_valid or p.area < 5000.0:
            continue
        if any(kp.intersects(p.buffer(80.0)) and kp.intersection(p.buffer(80.0)).area / p.area > 0.5 for kp in kept_polys):
            continue
        f_zm = 0.5 * (fl["z_bottom_mm"] + fl["z_top_mm"])
        railings.append({
            "element_id": f"RL-{storey_id}-ST{f_i:02d}",
            "category": "railing",
            "ifc_class": "IfcRailing",
            "predefined_type": None,
            "storey_id": storey_id,
            "storey_name": storey_name,
            "geometry_type": "vertical_extrusion",
            "profile_mm": prof,
            "z_bottom_mm": round(f_zm, 2),
            "z_top_mm": round(f_zm + 950.0, 2),
            "host_id": None,
            "parent_id": None,
            "provenance": {
                "file": "architecture.dxf",
                "view_id": storey_id,
                "handles": fl["handles"],
                "source_type": "stair_auto_railing",
            },
            "confidence": 0.55,
            "warnings": [],
        })

    return railings


def _orient_and_build_shaft_floor(
    grp: list[dict],
    markers: list[dict],
    storey_id: str,
    storey_name: str,
    z_bottom_mm: float,
    z_top_mm: float,
    g_idx: int,
    step_seq_start: int,
    land_seq_start: int,
    walls: list[dict] | None = None,
) -> tuple[list[dict], Polygon, list[dict], int, int]:
    """
    依据 `上`/`下` 指向标注判定双跑第一跑、上行方向与休息平台端，
    生成 `IfcStairFlight` 梯段与 `IfcSlab(LANDING)` 中间休息平台。
    """
    total_h = float(z_top_mm) - float(z_bottom_mm)
    u_poly = unary_union([f["poly"] for f in grp])
    minx, miny, maxx, maxy = u_poly.bounds

    # 若附近只有 `下` 没有 `上`：说明楼梯在本层终止（顶层），仅保留楼梯井洞口供楼板扣洞
    cx_grp, cy_grp = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
    near_markers = [m for m in markers if math.hypot(m["x"] - cx_grp, m["y"] - cy_grp) <= 4500.0]
    has_up = any(m["kind"] == "up" for m in near_markers)
    has_down = any(m["kind"] == "down" for m in near_markers)
    if has_down and not has_up:
        return [], box(minx - 100.0, miny - 100.0, maxx + 100.0, maxy + 100.0), [], step_seq_start, land_seq_start

    is_double = len(grp) >= 2
    run_list = sorted(grp, key=lambda f: f["nc"])[:2]
    z_mid = float(z_bottom_mm) + total_h * 0.5

    # 对因折断线被截短的一跑，按同组平行完整跑补齐起止区间（避免 `上` 标注误判最近跑）
    if is_double:
        f_a, f_b = run_list[0], run_list[1]
        if abs(f_a["ux"] * f_b["ux"] + f_a["uy"] * f_b["uy"]) >= 0.96:
            # 统一到 f_a 的 (u, n) 方向基准
            if f_a["nx"] * f_b["nx"] + f_a["ny"] * f_b["ny"] > 0.96:
                full_n0 = min(f_a["n0"], f_b["n0"])
                full_n1 = max(f_a["n1"], f_b["n1"])
                full_len = full_n1 - full_n0
                full_steps = max(f_a["step_count"], f_b["step_count"])
                for idx_r in (0, 1):
                    rf = dict(run_list[idx_r])
                    if rf["length_mm"] < 0.80 * full_len:
                        rf["n0"] = full_n0
                        rf["n1"] = full_n1
                        rf["nc"] = 0.5 * (full_n0 + full_n1)
                        rf["length_mm"] = full_len
                        rf["step_count"] = full_steps
                        rcx = rf["ux"] * rf["uc"] + rf["nx"] * rf["nc"]
                        rcy = rf["uy"] * rf["uc"] + rf["ny"] * rf["nc"]
                        rf["profile_mm"] = _rect_from_center(rcx, rcy, rf["ux"], rf["uy"], rf["width_mm"], full_len)
                        rf["poly"] = Polygon(rf["profile_mm"])
                        run_list[idx_r] = rf

    # 根据 `上` 标注决定哪一跑是第一跑以及上行方向（默认 n0 -> n1）
    up_markers = [m for m in near_markers if m["kind"] == "up"]
    f1_asc = True  # True: n0 -> n1，休息平台在 n1 端；False: n1 -> n0，平台在 n0 端
    if up_markers:
        um = up_markers[0]
        if is_double:
            d0 = run_list[0]["poly"].distance(Polygon([(um["x"] - 10, um["y"] - 10), (um["x"] + 10, um["y"] - 10), (um["x"] + 10, um["y"] + 10)]))
            d1 = run_list[1]["poly"].distance(Polygon([(um["x"] - 10, um["y"] - 10), (um["x"] + 10, um["y"] - 10), (um["x"] + 10, um["y"] + 10)]))
            if d1 < d0:
                run_list = [run_list[1], run_list[0]]
        f_first = run_list[0]
        proj_n = um["x"] * f_first["nx"] + um["y"] * f_first["ny"]
        f1_asc = abs(proj_n - f_first["n0"]) <= abs(proj_n - f_first["n1"])

    elements: list[dict] = []
    flight_infos: list[dict] = []
    step_seq = step_seq_start
    land_seq = land_seq_start
    well_parts = [f["poly"] for f in run_list]

    for r_idx, fl in enumerate(run_list):
        if is_double:
            f_zb = float(z_bottom_mm) if r_idx == 0 else z_mid
            f_zt = z_mid if r_idx == 0 else float(z_top_mm)
            direction = (1 if f1_asc else -1) if r_idx == 0 else (-1 if f1_asc else 1)
        else:
            f_zb = float(z_bottom_mm)
            f_zt = float(z_top_mm)
            direction = 1 if f1_asc else -1

        n_steps = max(4, min(int(fl["step_count"]), 18))
        # N 个踏面对应 N+1 个踢面（顶层踏面比平台/楼面低一个踢步高）
        step_h = (f_zt - f_zb) / (n_steps + 1)
        step_seq += 1
        flight_mesh = _make_stepped_flight_mesh(
            element_id=f"ST-{storey_id}-{g_idx}-{r_idx + 1}-{step_seq:03d}",
            storey_id=storey_id,
            storey_name=storey_name,
            ux=float(fl["ux"]),
            uy=float(fl["uy"]),
            nx=float(fl["nx"]),
            ny=float(fl["ny"]),
            u0=float(fl["u0"]),
            u1=float(fl["u1"]),
            n0=float(fl["n0"]),
            n1=float(fl["n1"]),
            direction=direction,
            z_bottom_mm=f_zb,
            z_top_mm=f_zt,
            n_steps=n_steps,
            handles=fl["handles"],
            confidence=0.75 if up_markers else 0.68,
            waist_mm=150.0,
        )
        if flight_mesh is not None:
            elements.append(flight_mesh)

        # 计算朝向另一跑中心的内侧井口边（供斜护栏定位）
        inner_u = fl["u0"]
        if is_double:
            other = run_list[1 - r_idx]
            other_cx = other["ux"] * other["uc"] + other["nx"] * other["nc"]
            other_cy = other["uy"] * other["uc"] + other["ny"] * other["nc"]
            p_u0 = (fl["ux"] * fl["u0"] + fl["nx"] * fl["nc"], fl["uy"] * fl["u0"] + fl["ny"] * fl["nc"])
            p_u1 = (fl["ux"] * fl["u1"] + fl["nx"] * fl["nc"], fl["uy"] * fl["u1"] + fl["ny"] * fl["nc"])
            if math.hypot(p_u1[0] - other_cx, p_u1[1] - other_cy) < math.hypot(p_u0[0] - other_cx, p_u0[1] - other_cy):
                inner_u = fl["u1"]

        flight_infos.append({
            "ux": fl["ux"], "uy": fl["uy"], "nx": fl["nx"], "ny": fl["ny"],
            "u0": fl["u0"], "u1": fl["u1"], "uc": fl["uc"],
            "inner_u": inner_u,
            "outer_u": fl["u1"] if inner_u == fl["u0"] else fl["u0"],
            "n0": fl["n0"], "n1": fl["n1"], "direction": direction,
            "width_mm": fl["width_mm"], "length_mm": fl["length_mm"],
            "step_h_mm": step_h,
            "z_bottom_mm": f_zb, "z_top_mm": f_zt,
            "handles": fl["handles"],
            "is_double": is_double,
            "f1_asc": f1_asc,
            "run_idx": r_idx,
            "shaft_group_idx": g_idx,
        })

    if is_double:
        f0 = run_list[0]
        l_u_lo = min(f["u0"] for f in run_list)
        l_u_hi = max(f["u1"] for f in run_list)
        l_w = max(f0["width_mm"], l_u_hi - l_u_lo)
        l_u_c = 0.5 * (l_u_lo + l_u_hi)
        l_depth = min(1300.0, max(900.0, f0["width_mm"] * 0.9))
        # f1_asc=True 则平台在 n1 端，否则在 n0 端
        n_end = max(f["n1"] for f in run_list) if f1_asc else min(f["n0"] for f in run_list)
        dir_sign = 1.0 if f1_asc else -1.0
        # 优先将中间休息平台延伸至楼梯井真实封堵后墙内表面（避免固定 1300 mm 截短留缝）
        if walls:
            ux_l, uy_l, nx_l, ny_l = float(f0["ux"]), float(f0["uy"]), float(f0["nx"]), float(f0["ny"])
            span_u = max(1.0, l_u_hi - l_u_lo)
            best_wall = None
            for w in walls:
                ai = _wall_axis_info(w)
                if ai is None:
                    continue
                wx1, wy1, wx2, wy2, wthick = ai
                wdx, wdy = wx2 - wx1, wy2 - wy1
                wl = math.hypot(wdx, wdy)
                if wl < 400.0:
                    continue
                if abs((wdx / wl) * ux_l + (wdy / wl) * uy_l) < 0.95:
                    continue
                wu1 = wx1 * ux_l + wy1 * uy_l
                wu2 = wx2 * ux_l + wy2 * uy_l
                w_u0, w_u1 = (wu1, wu2) if wu1 <= wu2 else (wu2, wu1)
                ov_u = min(l_u_hi, w_u1) - max(l_u_lo, w_u0)
                if ov_u / span_u < 0.40:
                    continue
                w_cn = 0.5 * ((wx1 + wx2) * nx_l + (wy1 + wy2) * ny_l)
                inner_dist = dir_sign * (w_cn - n_end) - wthick * 0.5
                if 900.0 <= inner_dist <= 2400.0:
                    if best_wall is None or inner_dist < best_wall:
                        best_wall = inner_dist
            if best_wall is not None:
                l_depth = best_wall
        l_n_c = n_end + dir_sign * l_depth * 0.5
        lcx = f0["ux"] * l_u_c + f0["nx"] * l_n_c
        lcy = f0["uy"] * l_u_c + f0["ny"] * l_n_c
        land_prof = _rect_from_center(lcx, lcy, f0["ux"], f0["uy"], l_w, l_depth)
        well_parts.append(Polygon(land_prof))
        land_seq += 1
        elements.append({
            "element_id": f"LD-{storey_id}-{land_seq:02d}",
            "category": "stair",
            "ifc_class": "IfcSlab",
            "predefined_type": "LANDING",
            "storey_id": storey_id,
            "storey_name": storey_name,
            "geometry_type": "vertical_extrusion",
            "profile_mm": land_prof,
            "z_bottom_mm": round(z_mid - 150.0, 2),
            "z_top_mm": round(z_mid, 2),
            "host_id": None,
            "parent_id": None,
            "provenance": {
                "file": "architecture.dxf",
                "view_id": storey_id,
                "handles": f0["handles"],
                "source_type": "stair_mid_landing",
            },
            "confidence": 0.65,
            "warnings": [],
        })

    w_union = unary_union([p for p in well_parts if p.is_valid and p.area > 0])
    wminx, wminy, wmaxx, wmaxy = w_union.bounds
    well_poly = box(wminx - 100.0, wminy - 100.0, wmaxx + 100.0, wmaxy + 100.0)
    return elements, well_poly, flight_infos, step_seq, land_seq


def _opening_polygon(op: dict) -> Polygon | None:
    prof = op.get("profile_mm")
    if prof and len(prof) >= 3:
        p = Polygon(prof)
        if p.is_valid and p.area > 0:
            return p
    c = op.get("center_mm")
    w = op.get("width_mm")
    if c and len(c) == 2 and w and float(w) > 0:
        ang = float(op.get("angle_rad", 0.0) or 0.0)
        ux, uy = math.cos(ang), math.sin(ang)
        thick = float(op.get("thickness_mm", 200.0) or 200.0)
        p = Polygon(_rect_from_center(float(c[0]), float(c[1]), ux, uy, float(w), max(thick, 60.0)))
        if p.is_valid and p.area > 0:
            return p
    return None


def _wall_axis_info(w: dict) -> tuple[float, float, float, float, float] | None:
    """提取墙体中心线 (x1, y1, x2, y2, thickness_mm)，兼容无 centerline_mm 的合成轮廓。"""
    cl = w.get("centerline_mm")
    if cl and len(cl) == 2:
        (x1, y1), (x2, y2) = cl
        if math.hypot(x2 - x1, y2 - y1) >= 100.0:
            return (float(x1), float(y1), float(x2), float(y2), float(w.get("thickness_mm", 200.0) or 200.0))
    prof = w.get("profile_mm")
    if not prof or len(prof) < 4:
        return None
    p = Polygon(prof)
    if not p.is_valid or p.area <= 0:
        return None
    mr = p.minimum_rotated_rectangle
    coords = list(mr.exterior.coords)
    if len(coords) < 4:
        return None
    e0 = (coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
    e1 = (coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
    l0 = math.hypot(*e0)
    l1 = math.hypot(*e1)
    if max(l0, l1) < 100.0:
        return None
    if l0 >= l1:
        ux, uy, half_l, thick = e0[0] / l0, e0[1] / l0, l0 * 0.5, l1
    else:
        ux, uy, half_l, thick = e1[0] / l1, e1[1] / l1, l1 * 0.5, l0
    cx, cy = p.centroid.x, p.centroid.y
    return (cx - ux * half_l, cy - uy * half_l, cx + ux * half_l, cy + uy * half_l, float(thick))


def _seg_angle_and_frame(ga: tuple[float, float], gb: tuple[float, float]) -> tuple[float, float, float, float, float, float, float, float]:
    ln = math.hypot(gb[0] - ga[0], gb[1] - ga[1])
    ux, uy = (gb[0] - ga[0]) / ln, (gb[1] - ga[1]) / ln
    if ux < -1e-6 or (abs(ux) <= 1e-6 and uy < 0):
        ux, uy = -ux, -uy
    nx, ny = -uy, ux
    u0 = ga[0] * ux + ga[1] * uy
    u1 = gb[0] * ux + gb[1] * uy
    if u0 > u1:
        u0, u1 = u1, u0
    n_val = 0.5 * ((ga[0] + gb[0]) * nx + (ga[1] + gb[1]) * ny)
    return ux, uy, nx, ny, u0, u1, n_val, ln


def _merge_double_line_railing_segs(
    raw_segs: list[tuple[tuple[float, float], tuple[float, float], str, str]],
) -> list[dict]:
    """
    同图层平行双线预处理：
    - 间距 15..110 mm 且沿线重叠 ≥60% -> 合并为中线单段（双线扶手居中去重）；
    - 间距 200..400 mm 且沿线重叠 ≥60% -> 标记为 `is_parapet_pair=True`（实体栏板边线）。
    """
    items = []
    for ga, gb, hdl, lay in raw_segs:
        ux, uy, nx, ny, u0, u1, n_val, ln = _seg_angle_and_frame(ga, gb)
        items.append({
            "ga": ga, "gb": gb, "handle": hdl, "layer": lay,
            "ux": ux, "uy": uy, "nx": nx, "ny": ny,
            "u0": u0, "u1": u1, "n": n_val, "len": ln,
            "is_double": False, "is_parapet_pair": False, "handles": [hdl],
        })

    # 先标记 200..400 mm 实体栏板边线对
    for i in range(len(items)):
        a = items[i]
        for j in range(i + 1, len(items)):
            b = items[j]
            if a["layer"] != b["layer"]:
                continue
            if abs(a["ux"] * b["ux"] + a["uy"] * b["uy"]) < math.cos(math.radians(3.0)):
                continue
            nd = abs(a["n"] - b["n"])
            if 200.0 <= nd <= 400.0:
                ov = min(a["u1"], b["u1"]) - max(a["u0"], b["u0"])
                min_l = min(a["len"], b["len"])
                if min_l > 0 and (ov / min_l) >= 0.60:
                    a["is_parapet_pair"] = True
                    b["is_parapet_pair"] = True

    # 再按长度降序合并 15..110 mm 平行双线
    items.sort(key=lambda s: -s["len"])
    used = [False] * len(items)
    merged: list[dict] = []
    for i, a in enumerate(items):
        if used[i]:
            continue
        used[i] = True
        group = [a]
        for j in range(i + 1, len(items)):
            if used[j]:
                continue
            b = items[j]
            if a["layer"] != b["layer"]:
                continue
            if abs(a["ux"] * b["ux"] + a["uy"] * b["uy"]) < math.cos(math.radians(3.0)):
                continue
            nd = abs(a["n"] - b["n"])
            if 15.0 <= nd <= 110.0:
                ov = min(a["u1"], b["u1"]) - max(a["u0"], b["u0"])
                min_l = min(a["len"], b["len"])
                if min_l > 0 and (ov / min_l) >= 0.60:
                    used[j] = True
                    group.append(b)
        if len(group) == 1:
            merged.append(a)
        else:
            ux, uy, nx, ny = a["ux"], a["uy"], a["nx"], a["ny"]
            avg_n = sum(g["n"] * g["len"] for g in group) / max(1e-6, sum(g["len"] for g in group))
            u0 = min(g["u0"] for g in group)
            u1 = max(g["u1"] for g in group)
            p_a = (ux * u0 + nx * avg_n, uy * u0 + ny * avg_n)
            p_b = (ux * u1 + nx * avg_n, uy * u1 + ny * avg_n)
            merged.append({
                "ga": p_a, "gb": p_b, "handle": a["handle"], "layer": a["layer"],
                "ux": ux, "uy": uy, "nx": nx, "ny": ny,
                "u0": u0, "u1": u1, "n": avg_n, "len": u1 - u0,
                "is_double": True,
                "is_parapet_pair": any(g["is_parapet_pair"] for g in group),
                "handles": list(dict.fromkeys(g["handle"] for g in group if g["handle"])),
            })
    return merged


def _build_railings_for_storey(
    doc_arch,
    view: dict,
    frame: dict,
    storey_id: str,
    storey_name: str,
    z_bottom_mm: float,
    z_top_mm: float,
    flight_infos: list[dict],
    openings: list[dict],
    wall_env: Polygon | None = None,
    walls: list[dict] | None = None,
    stairwell_polys: list[Polygon] | None = None,
    rail_heights: dict[str, float] | None = None,
) -> list[dict]:
    """
    双通道高精度栏杆生成：
    - 通道 A：显式栏杆/扶手图层（含 HDRL 及块内 0 层继承展开），平行双线居中、窗洞豁免、楼梯井平面投影去重；
    - 通道 B：楼梯内侧水密真斜护栏（向梯井间隙方向贴边）+ 外侧靠墙顶部斜扶手条 + 中间休息平台内侧及墙体锚定外圈 U 形水平扶手。
    """
    x0, y0, x1, y1 = view["bbox_mm"]
    mat = frame["transform_2d"]
    heights = rail_heights or _extract_railing_heights_from_doc(doc_arch)
    win_rail_h = float(heights.get("window_rail_h_mm", 900.0))
    stair_rail_h = float(heights.get("stair_rail_h_mm", 950.0))
    default_rail_h = min(1100.0, max(800.0, float(z_top_mm) - float(z_bottom_mm) - 100.0))

    wall_bufs: list[Polygon] = []
    wall_env_bufs: list[Polygon] = []
    if walls:
        for w in walls:
            prof = w.get("profile_mm")
            if prof and len(prof) >= 3:
                wp = Polygon(prof)
                if wp.is_valid and wp.area > 0:
                    wall_bufs.append(wp.buffer(60.0))
                    wall_env_bufs.append(wp.buffer(300.0, join_style=2))
    wall_union = unary_union(wall_bufs) if wall_bufs else None
    tight_wall_env = None
    if wall_env_bufs:
        wu = unary_union(wall_env_bufs)
        if not wu.is_empty:
            main_w = max(wu.geoms, key=lambda g: g.area) if wu.geom_type == "MultiPolygon" else wu
            tight_wall_env = Polygon(main_w.exterior)
    elif wall_env is not None:
        tight_wall_env = wall_env

    # 门窗缓冲（用于紧贴外窗的护窗栏杆豁免墙体重叠过滤与包络边界保留）
    win_bufs: list[Polygon] = []
    op_bufs: list[Polygon] = []
    for o in openings or []:
        op_p = _opening_polygon(o)
        if op_p is None:
            continue
        op_bufs.append(op_p.buffer(400.0))
        if o.get("category") == "window" and o.get("ifc_class") != "IfcCurtainWall":
            win_bufs.append(op_p.buffer(300.0))
    win_union_buf = unary_union(win_bufs) if win_bufs else None
    op_union_buf = unary_union(op_bufs) if op_bufs else None

    stair_mask = None
    if flight_infos and stairwell_polys:
        valid_sw = [p.buffer(300.0) for p in stairwell_polys if p is not None and p.is_valid and p.area > 0]
        if valid_sw:
            stair_mask = unary_union(valid_sw)

    raw_segs: list[tuple[tuple[float, float], tuple[float, float], str, str]] = []
    for ent in iter_filtered_entities(
        doc_arch, _is_railing_layer, max_depth=2, min_hits=1, cache_key="railing"
    ):
        et = ent.dxftype()
        if et not in ("LINE", "LWPOLYLINE"):
            continue
        lay = ent.dxf.layer
        min_len = 1000.0 if ("无障碍" in lay) else 300.0
        hdl = str(ent.dxf.get("handle", "") or "")
        raw_pairs = []
        if et == "LINE":
            s, t = ent.dxf.start, ent.dxf.end
            raw_pairs.append(((float(s.x), float(s.y)), (float(t.x), float(t.y))))
        elif et == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in ent.get_points()]
            raw_pairs.extend(zip(pts, pts[1:]))
            if ent.closed and len(pts) >= 3:
                raw_pairs.append((pts[-1], pts[0]))
        for pa, pb in raw_pairs:
            mx, my = (pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            ga, gb = apply_transform_2d(pa, mat), apply_transform_2d(pb, mat)
            ln = math.hypot(gb[0] - ga[0], gb[1] - ga[1])
            if ln < min_len or ln > 10000.0:
                continue
            mid_pt = LineString([(ga[0], ga[1]), (gb[0], gb[1])]).centroid
            near_op = (op_union_buf is not None and op_union_buf.contains(mid_pt))
            if tight_wall_env is not None and (not tight_wall_env.contains(mid_pt)) and (not near_op):
                continue
            near_win = (win_union_buf is not None and win_union_buf.contains(mid_pt))
            if "无障碍" not in lay and (not near_win) and ln < 500.0:
                continue
            if stair_mask is not None and stair_mask.contains(mid_pt) and (not near_win):
                continue
            raw_segs.append((ga, gb, hdl, lay))

    merged_segs = _merge_double_line_railing_segs(raw_segs)
    kept_polys: list[Polygon] = []
    railings: list[dict] = []

    for seg in merged_segs:
        ga, gb = seg["ga"], seg["gb"]
        ln = seg["len"]
        if ln < 300.0:
            continue
        ux, uy = seg["ux"], seg["uy"]
        cx, cy = (ga[0] + gb[0]) * 0.5, (ga[1] + gb[1]) * 0.5
        near_win = (win_union_buf is not None and win_union_buf.intersects(LineString([ga, gb])))
        if "无障碍" not in seg["layer"] and (not near_win) and ln < 500.0:
            continue
        seg_thick = 50.0 if (seg["is_double"] or near_win) else 80.0
        prof = _rect_from_center(cx, cy, ux, uy, ln, seg_thick)
        p = Polygon(prof)
        if not p.is_valid or p.area < 5000.0:
            continue
        if wall_union is not None and wall_union.intersects(p) and (not near_win):
            ov_ratio = wall_union.intersection(p).area / p.area
            if ov_ratio > 0.50 or (seg["is_parapet_pair"] and ov_ratio > 0.30):
                continue
        p_buf = p.buffer(60.0)
        if any(kp.intersects(p_buf) and kp.intersection(p_buf).area / p.area > 0.55 for kp in kept_polys):
            continue
        kept_polys.append(p_buf)
        seg_h = win_rail_h if near_win else default_rail_h
        railings.append({
            "element_id": f"RL-{storey_id}-{len(railings) + 1:03d}",
            "category": "railing",
            "ifc_class": "IfcRailing",
            "predefined_type": None,
            "storey_id": storey_id,
            "storey_name": storey_name,
            "geometry_type": "vertical_extrusion",
            "profile_mm": prof,
            "z_bottom_mm": round(float(z_bottom_mm), 2),
            "z_top_mm": round(float(z_bottom_mm) + seg_h, 2),
            "host_id": None,
            "parent_id": None,
            "provenance": {
                "file": "architecture.dxf",
                "view_id": storey_id,
                "handles": seg["handles"],
                "source_type": "railing_layer_line",
                "layer": seg["layer"],
                "double_line_merged": bool(seg["is_double"]),
            },
            "confidence": 0.72 if (seg["is_double"] or near_win) else 0.65,
            "warnings": [],
        })

    # 通道 B：楼梯内侧水密真斜护栏（向梯井间隙方向贴边）+ 外侧靠墙顶部斜扶手条 + 休息平台内侧及墙体锚定外圈 U 形水平扶手
    flights_by_group: dict[int, list[dict]] = defaultdict(list)
    for fl in flight_infos:
        if fl.get("shaft_group_idx") is not None:
            flights_by_group[int(fl["shaft_group_idx"])].append(fl)

    wall_axes = [ai for ai in (_wall_axis_info(w) for w in (walls or [])) if ai is not None]
    outer_bar_h = 200.0

    def _compute_inner_u_toward_gap(fl_cur: dict) -> float:
        iu_cur = float(fl_cur.get("inner_u", fl_cur["u0"]))
        g_idx = fl_cur.get("shaft_group_idx")
        if g_idx is None:
            return iu_cur
        peers = [p for p in flights_by_group.get(int(g_idx), []) if p is not fl_cur]
        if not peers:
            return iu_cur
        other = peers[0]
        o_iu = float(other.get("inner_u", other["u0"]))
        o_nc = 0.5 * (float(other["n0"]) + float(other["n1"]))
        ox = other["ux"] * o_iu + other["nx"] * o_nc
        oy = other["uy"] * o_iu + other["ny"] * o_nc
        iu_other_proj = ox * fl_cur["ux"] + oy * fl_cur["uy"]
        gap_w = abs(iu_other_proj - iu_cur)
        gap_sign = 1.0 if iu_other_proj > iu_cur else -1.0
        return iu_cur + gap_sign * min(20.0, max(0.0, gap_w * 0.25))

    for f_i, fl in enumerate(flight_infos, start=1):
        iu = float(fl.get("inner_u", fl["u0"]))
        ou = float(fl.get("outer_u", fl["u1"] if iu == fl["u0"] else fl["u0"]))
        iu_use = _compute_inner_u_toward_gap(fl)
        ou_use = ou
        n0, n1 = float(fl["n0"]), float(fl["n1"])
        f_zb, f_zt = float(fl["z_bottom_mm"]), float(fl["z_top_mm"])
        direction = int(fl.get("direction", 1))
        step_h = float(fl.get("step_h_mm", 150.0))

        n_low, n_high = (n0, n1) if direction == 1 else (n1, n0)
        z_low = min(f_zt - 50.0, f_zb + step_h)
        z_high = f_zt

        # 内侧临空斜护栏（单个水密斜棱柱）
        in_s = (fl["ux"] * iu_use + fl["nx"] * n_low, fl["uy"] * iu_use + fl["ny"] * n_low)
        in_e = (fl["ux"] * iu_use + fl["nx"] * n_high, fl["uy"] * iu_use + fl["ny"] * n_high)
        in_el = _make_sloped_prism_railing(
            element_id=f"RL-{storey_id}-ST{f_i:02d}-IN",
            storey_id=storey_id,
            storey_name=storey_name,
            start_xy=in_s,
            end_xy=in_e,
            z_start_mm=z_low,
            z_end_mm=z_high,
            rail_h_mm=stair_rail_h,
            thick_mm=40.0,
            handles=fl["handles"],
            source_type="stair_inner_sloped_balustrade",
            confidence=0.75,
        )
        if in_el is not None:
            railings.append(in_el)

        # 外侧靠墙斜扶手（顶部纤细连续斜扶手条）
        out_s = (fl["ux"] * ou_use + fl["nx"] * n_low, fl["uy"] * ou_use + fl["ny"] * n_low)
        out_e = (fl["ux"] * ou_use + fl["nx"] * n_high, fl["uy"] * ou_use + fl["ny"] * n_high)
        out_el = _make_sloped_prism_railing(
            element_id=f"RL-{storey_id}-ST{f_i:02d}-OUT",
            storey_id=storey_id,
            storey_name=storey_name,
            start_xy=out_s,
            end_xy=out_e,
            z_start_mm=z_low + stair_rail_h - outer_bar_h,
            z_end_mm=z_high + stair_rail_h - outer_bar_h,
            rail_h_mm=outer_bar_h,
            thick_mm=40.0,
            handles=fl["handles"],
            source_type="stair_outer_sloped_handrail",
            confidence=0.72,
        )
        if out_el is not None:
            railings.append(out_el)

    # 通道 B 补充：双跑楼梯休息平台内侧井口水平扶手 + 墙体锚定外圈 U 形水平扶手
    for g_idx, g_flights in flights_by_group.items():
        if len(g_flights) < 2:
            continue
        f0, f1 = g_flights[0], g_flights[1]
        if not f0.get("is_double"):
            continue
        ux, uy, nx, ny = f0["ux"], f0["uy"], f0["nx"], f0["ny"]
        iu0 = float(f0.get("inner_u", f0["u0"]))
        iu1 = float(f1.get("inner_u", f1["u0"]))
        iu0_use = _compute_inner_u_toward_gap(f0)
        iu1_use = _compute_inner_u_toward_gap(f1)
        ou0 = float(f0.get("outer_u", f0["u1"] if iu0 == f0["u0"] else f0["u0"]))
        ou1 = float(f1.get("outer_u", f1["u1"] if iu1 == f1["u0"] else f1["u0"]))
        ou0_use = ou0
        ou1_use = ou1

        f1_asc = bool(f0.get("f1_asc", True))
        dir_sign = 1.0 if f1_asc else -1.0
        n_end = max(float(f0["n1"]), float(f1["n1"])) if f1_asc else min(float(f0["n0"]), float(f1["n0"]))
        z_mid = 0.5 * (float(z_bottom_mm) + float(z_top_mm))

        gap_w = abs(iu1_use - iu0_use)
        if gap_w >= 80.0:
            mid_u = 0.5 * (iu0_use + iu1_use)
            rcx = ux * mid_u + nx * n_end
            rcy = uy * mid_u + ny * n_end
            land_rail_prof = _rect_from_center(rcx, rcy, ux, uy, gap_w + 40.0, 40.0)
            railings.append({
                "element_id": f"RL-{storey_id}-LD{g_idx:02d}",
                "category": "railing",
                "ifc_class": "IfcRailing",
                "predefined_type": None,
                "storey_id": storey_id,
                "storey_name": storey_name,
                "geometry_type": "vertical_extrusion",
                "profile_mm": land_rail_prof,
                "z_bottom_mm": round(z_mid, 2),
                "z_top_mm": round(z_mid + stair_rail_h, 2),
                "host_id": None,
                "parent_id": None,
                "provenance": {
                    "file": "architecture.dxf",
                    "view_id": storey_id,
                    "handles": f0["handles"],
                    "source_type": "stair_landing_balustrade",
                },
                "confidence": 0.72,
                "warnings": [],
            })

        # 搜索休息平台外侧真实封堵后墙（距离 850..1950 mm，平行 ux,uy，u 向重叠 ≥40%）
        u_lo, u_hi = min(ou0_use, ou1_use), max(ou0_use, ou1_use)
        span_u = max(1.0, u_hi - u_lo)
        best_wall = None
        for wx1, wy1, wx2, wy2, wthick in wall_axes:
            wdx, wdy = wx2 - wx1, wy2 - wy1
            wl = math.hypot(wdx, wdy)
            if wl < 400.0:
                continue
            wux, wuy = wdx / wl, wdy / wl
            if abs(wux * ux + wuy * uy) < 0.95:
                continue
            wu1 = wx1 * ux + wy1 * uy
            wu2 = wx2 * ux + wy2 * uy
            w_u0, w_u1 = (wu1, wu2) if wu1 <= wu2 else (wu2, wu1)
            ov_u = min(u_hi, w_u1) - max(u_lo, w_u0)
            if ov_u / span_u < 0.40:
                continue
            w_cn = 0.5 * ((wx1 + wx2) * nx + (wy1 + wy2) * ny)
            dist = dir_sign * (w_cn - n_end)
            if 850.0 <= dist <= 1950.0:
                if best_wall is None or dist < best_wall[0]:
                    best_wall = (dist, w_cn, wthick)

        if best_wall is not None:
            _, w_cn, wthick = best_wall
            n_back = w_cn - dir_sign * (wthick * 0.5 + 25.0)
            side_len = dir_sign * (n_back - n_end)
            if 750.0 <= side_len <= 1850.0:
                n_mid = 0.5 * (n_end + n_back)
                for s_idx, ou_val in enumerate((ou0_use, ou1_use), start=1):
                    scx = ux * ou_val + nx * n_mid
                    scy = uy * ou_val + ny * n_mid
                    s_prof = _rect_from_center(scx, scy, nx, ny, side_len + 40.0, 40.0)
                    railings.append({
                        "element_id": f"RL-{storey_id}-LD{g_idx:02d}-S{s_idx}",
                        "category": "railing",
                        "ifc_class": "IfcRailing",
                        "predefined_type": None,
                        "storey_id": storey_id,
                        "storey_name": storey_name,
                        "geometry_type": "vertical_extrusion",
                        "profile_mm": s_prof,
                        "z_bottom_mm": round(z_mid, 2),
                        "z_top_mm": round(z_mid + stair_rail_h, 2),
                        "host_id": None,
                        "parent_id": None,
                        "provenance": {
                            "file": "architecture.dxf",
                            "view_id": storey_id,
                            "handles": f0["handles"],
                            "source_type": "stair_outer_landing_side",
                        },
                        "confidence": 0.68,
                        "warnings": [],
                    })
                bcx = ux * (0.5 * (u_lo + u_hi)) + nx * n_back
                bcy = uy * (0.5 * (u_lo + u_hi)) + ny * n_back
                b_prof = _rect_from_center(bcx, bcy, ux, uy, (u_hi - u_lo) + 40.0, 40.0)
                railings.append({
                    "element_id": f"RL-{storey_id}-LD{g_idx:02d}-B",
                    "category": "railing",
                    "ifc_class": "IfcRailing",
                    "predefined_type": None,
                    "storey_id": storey_id,
                    "storey_name": storey_name,
                    "geometry_type": "vertical_extrusion",
                    "profile_mm": b_prof,
                    "z_bottom_mm": round(z_mid, 2),
                    "z_top_mm": round(z_mid + stair_rail_h, 2),
                    "host_id": None,
                    "parent_id": None,
                    "provenance": {
                        "file": "architecture.dxf",
                        "view_id": storey_id,
                        "handles": f0["handles"],
                        "source_type": "stair_outer_landing_back",
                    },
                    "confidence": 0.68,
                    "warnings": [],
                })

    # 通道 C：当本视图内存在护窗/护栏短注释（排除长篇设计总说明）时，为低窗台窗补建护窗栏杆
    _guard_kws = ("护窗栏杆", "护窗", "不锈钢护栏", "窗台不足900", "窗台净高低于900", "临空护栏")
    has_short_guard_note = False
    sill_limit_mm = 600.0
    for ent in doc_arch.modelspace().query("TEXT MTEXT"):
        tx, ty = get_text_anchor_xy(ent)
        if not (x0 <= tx <= x1 and y0 <= ty <= y1):
            continue
        txt = get_text_content(ent).strip()
        if txt and len(txt) <= 40 and any(kw in txt for kw in _guard_kws) and "、" not in txt[:4]:
            has_short_guard_note = True
            if "900" in txt:
                sill_limit_mm = 890.0
            break

    if has_short_guard_note and openings:
        c_seq = 0
        for op in openings:
            if op.get("category") != "window" or op.get("ifc_class") == "IfcCurtainWall":
                continue
            if op.get("z_bottom_mm") is not None:
                sill = float(op["z_bottom_mm"]) - float(z_bottom_mm)
            else:
                sill = float(op.get("sill_mm", 9999.0))
            if sill >= sill_limit_mm if sill_limit_mm > 600.0 else sill > sill_limit_mm:
                continue
            c_xy = op.get("center_mm")
            w_mm = float(op.get("width_mm", 0.0) or 0.0)
            if not c_xy or len(c_xy) != 2 or w_mm < 350.0:
                continue
            ang = float(op.get("angle_rad", 0.0) or 0.0)
            prof = _rect_from_center(float(c_xy[0]), float(c_xy[1]), math.cos(ang), math.sin(ang), w_mm, 50.0)
            p = Polygon(prof)
            if not p.is_valid or p.area < 5000.0:
                continue
            if any(kp.intersects(p) and kp.intersection(p).area / p.area > 0.45 for kp in kept_polys):
                continue
            kept_polys.append(p.buffer(60.0))
            c_seq += 1
            railings.append({
                "element_id": f"RL-{storey_id}-WG{c_seq:03d}",
                "category": "railing",
                "ifc_class": "IfcRailing",
                "predefined_type": None,
                "storey_id": storey_id,
                "storey_name": storey_name,
                "geometry_type": "vertical_extrusion",
                "profile_mm": prof,
                "z_bottom_mm": round(float(z_bottom_mm), 2),
                "z_top_mm": round(float(z_bottom_mm) + win_rail_h, 2),
                "host_id": op.get("element_id"),
                "parent_id": None,
                "provenance": {
                    "file": "architecture.dxf",
                    "view_id": storey_id,
                    "handles": op.get("provenance", {}).get("handles", []),
                    "source_type": "text_anchored_window_guardrail",
                },
                "confidence": 0.66,
                "warnings": [],
            })

    return railings


def build_stairs_and_railings_across_storeys(
    doc_arch,
    floor_entries: list[dict],
) -> tuple[dict[str, list[dict]], dict[str, list[Polygon]], dict[str, list[dict]]]:
    """
    跨楼层竖向楼梯井筒对齐 + 首层折断线双跑补全 + 顶层停跑过滤 + 双通道栏杆生成。

    每个 floor_entry 需含：
        `view`, `frame`, `storey_id`, `storey_name`, `z_bottom_mm`, `z_top_mm`, `openings`, `walls`
    返回 `(stairs_by_storey, stairwells_by_storey, railings_by_storey)`。
    """
    # 1. 抽取每层的原始梯段组与 `上`/`下` 标注
    rail_heights = _extract_railing_heights_from_doc(doc_arch)
    per_floor_data: list[dict] = []
    all_groups_flat: list[tuple[int, list[dict], Polygon]] = []

    for f_idx, ent in enumerate(floor_entries):
        view, frame = ent["view"], ent["frame"]
        segs = _extract_step_segments(doc_arch, view["bbox_mm"], frame["transform_2d"])
        flights = _detect_flights_from_steps(segs)
        markers = _extract_stair_dir_markers(doc_arch, view["bbox_mm"], frame["transform_2d"])

        groups: list[list[dict]] = []
        if flights:
            parent = list(range(len(flights)))

            def _find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for i in range(len(flights)):
                for j in range(i + 1, len(flights)):
                    if flights[i]["poly"].distance(flights[j]["poly"]) <= 2500.0:
                        ri, rj = _find(i), _find(j)
                        if ri != rj:
                            parent[rj] = ri

            gmap: dict[int, list[dict]] = defaultdict(list)
            for i, fl in enumerate(flights):
                gmap[_find(i)].append(fl)
            groups = list(gmap.values())
            for grp in groups:
                gp = unary_union([fl["poly"] for fl in grp])
                all_groups_flat.append((f_idx, grp, gp))

        # 计算本层墙体有效外包框（用于过滤室外散水/围栏线）
        wall_env = None
        w_polys = [Polygon(w["profile_mm"]) for w in ent.get("walls", []) if len(w.get("profile_mm", [])) >= 3]
        w_polys = [p for p in w_polys if p.is_valid and p.area > 0]
        if w_polys:
            wu = unary_union([p.buffer(800.0, join_style=2) for p in w_polys])
            if not wu.is_empty:
                main_w = max(wu.geoms, key=lambda g: g.area) if wu.geom_type == "MultiPolygon" else wu
                wall_env = Polygon(main_w.exterior)

        per_floor_data.append({
            "entry": ent,
            "groups": groups,
            "markers": markers,
            "wall_env": wall_env,
        })

    # 2. 将各层楼梯组按 2D 空间距离 ≤ 2500 mm 聚成跨层竖向楼梯井筒（Shaft）
    shaft_parent = list(range(len(all_groups_flat)))

    def _sfind(x: int) -> int:
        while shaft_parent[x] != x:
            shaft_parent[x] = shaft_parent[shaft_parent[x]]
            x = shaft_parent[x]
        return x

    for i in range(len(all_groups_flat)):
        for j in range(i + 1, len(all_groups_flat)):
            if all_groups_flat[i][2].distance(all_groups_flat[j][2]) <= 2500.0:
                ri, rj = _sfind(i), _sfind(j)
                if ri != rj:
                    shaft_parent[rj] = ri

    shaft_best_double: dict[int, list[dict]] = {}
    shaft_union_poly: dict[int, Polygon] = {}
    for idx, (_, grp, gp) in enumerate(all_groups_flat):
        sid = _sfind(idx)
        shaft_union_poly[sid] = unary_union([shaft_union_poly[sid], gp]) if sid in shaft_union_poly else gp
        if len(grp) >= 2:
            cur = shaft_best_double.get(sid)
            if cur is None or sum(f["step_count"] for f in grp) > sum(f["step_count"] for f in cur):
                shaft_best_double[sid] = grp

    # 3. 逐层生成对齐后的双跑楼梯、休息平台与栏杆
    stairs_by_storey: dict[str, list[dict]] = {}
    stairwells_by_storey: dict[str, list[Polygon]] = {}
    railings_by_storey: dict[str, list[dict]] = {}

    floor_groups_with_shaft: dict[int, list[tuple[int, list[dict]]]] = defaultdict(list)
    for idx, (f_idx, grp, _) in enumerate(all_groups_flat):
        floor_groups_with_shaft[f_idx].append((_sfind(idx), grp))

    # 若某楼层（如首层）因折断线漏检某楼梯井筒的全部梯段，但该井筒附近确有 `上` 标注，则从同井筒相邻层继承双跑
    for f_idx, fdata in enumerate(per_floor_data):
        covered_sh = {sh_id for sh_id, _ in floor_groups_with_shaft.get(f_idx, [])}
        up_mks = [m for m in fdata["markers"] if m["kind"] == "up"]
        if not up_mks:
            continue
        for sh_id, tmpl_grp in shaft_best_double.items():
            if sh_id in covered_sh:
                continue
            sp = shaft_union_poly[sh_id]
            if any(sp.distance(Polygon([(m["x"] - 10, m["y"] - 10), (m["x"] + 10, m["y"] - 10), (m["x"] + 10, m["y"] + 10)])) <= 2500.0 for m in up_mks):
                floor_groups_with_shaft[f_idx].append((sh_id, tmpl_grp))

    for f_idx, fdata in enumerate(per_floor_data):
        ent = fdata["entry"]
        sid = ent["storey_id"]
        sname = ent["storey_name"]
        zb = float(ent["z_bottom_mm"])
        zt = float(ent["z_top_mm"])
        if zt - zb < 1500.0:
            continue

        step_seq = 0
        land_seq = 0
        f_stairs: list[dict] = []
        f_wells: list[Polygon] = []
        f_finfos: list[dict] = []

        for g_idx, (sh_id, grp) in enumerate(floor_groups_with_shaft.get(f_idx, []), start=1):
            use_grp = grp
            # F1 折断线双跑补全：仅检出 1 跑但同井筒其它楼层有完整双跑时，继承缺失的一跑
            if len(grp) == 1 and sh_id in shaft_best_double:
                tmpl = sorted(shaft_best_double[sh_id], key=lambda f: f["nc"])[:2]
                g0 = grp[0]
                matched_idx = min(range(len(tmpl)), key=lambda k: tmpl[k]["poly"].distance(g0["poly"]))
                other_fl = tmpl[1 - matched_idx]
                use_grp = [g0, other_fl]

            els, wpoly, finfos, step_seq, land_seq = _orient_and_build_shaft_floor(
                use_grp, fdata["markers"], sid, sname, zb, zt, g_idx, step_seq, land_seq,
                walls=ent.get("walls", []),
            )
            f_stairs.extend(els)
            f_wells.append(wpoly)
            f_finfos.extend(finfos)

        stairs_by_storey[sid] = f_stairs
        if f_wells:
            stairwells_by_storey[sid] = f_wells
        railings_by_storey[sid] = _build_railings_for_storey(
            doc_arch, ent["view"], ent["frame"], sid, sname, zb, zt,
            f_finfos, ent.get("openings", []), wall_env=fdata["wall_env"],
            walls=ent.get("walls", []),
            stairwell_polys=f_wells,
            rail_heights=rail_heights,
        )

    return stairs_by_storey, stairwells_by_storey, railings_by_storey
