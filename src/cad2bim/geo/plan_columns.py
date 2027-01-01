# -*- coding: utf-8 -*-
"""通用结构平面柱适配器：当题包不含独立 `墙柱*` 视图时，从 `结构平面` 闭合 `砼柱`/`COLU` 轮廓提取实柱。

严格护栏：
1. 仅在 `extended=True` 且全图无 `柱墙*` 视图时作为回退通道启用；
2. 对重复叠加块按全局毫米包围框去重，保留唯一实柱轮廓；
3. 每根柱均记录 `source_kind="framing_plan_column"` 与原始 DXF 句柄，经 `survey_plan_column` 独立复量；
4. 上下标高严禁猜测，严格取自 `elevations.json` 已核齐的 `struct_top_z_mm`。
"""

from __future__ import annotations

import math

from shapely.geometry import Polygon

from cad2bim.geo.column_audit import axis_point, check, original
from cad2bim.geo.column_sections import (
    axes_for,
    centre,
    close,
    one,
    rectangle,
    require,
    transform,
    verify_transform,
)
from cad2bim.geo.storey_helpers import ordered_arch_storeys

_PLAN_COL_LAYERS = ("砼柱", "COLU")


def _level_ends_for_plan(sid: str, levels: dict) -> list[dict]:
    floors = levels["floors"]
    by_id = {f["storey_id"]: f for f in floors}
    require(sid in by_id, f"标高表缺少楼层 {sid}")
    lo_fl = by_id[sid]
    require(
        not lo_fl.get("issues") and lo_fl.get("struct_top_z_mm") is not None,
        f"{sid} 结构板顶未就绪",
    )
    z_lo = float(lo_fl["struct_top_z_mm"])
    # 按结构板顶标高排序查找紧邻上层（兼容 RF 无建筑完成面但有 struct_top_z_mm 的情况，如 002）
    struct_ordered = sorted(
        [f for f in floors if f.get("struct_top_z_mm") is not None],
        key=lambda f: (float(f["struct_top_z_mm"]), str(f["storey_id"])),
    )
    above = [f for f in struct_ordered if float(f["struct_top_z_mm"]) > z_lo + 1.0]
    require(above, f"楼层 {sid} 缺少上层结构标高参考")
    hi_fl = above[0]
    upper_sid = hi_fl["storey_id"]
    z_hi = float(hi_fl["struct_top_z_mm"])
    require(z_hi > z_lo, f"{sid} 柱高非正: {z_lo} -> {z_hi}")
    return [
        dict(storey_id=sid, struct_mm=z_lo, finish_mm=lo_fl.get("arch_finish_z_mm"), source=dict(kind="elevations_json", storey_id=sid)),
        dict(storey_id=upper_sid, struct_mm=z_hi, finish_mm=hi_fl.get("arch_finish_z_mm"), source=dict(kind="elevations_json", storey_id=upper_sid)),
    ]


def _pick_column_layer_profiles(rows: list[dict]) -> tuple[str, list[dict]]:
    """选择包含最多合法正交闭合柱矩形的柱轮廓图层，并按包围框去重。"""
    best_layer = ""
    best_items: list[dict] = []
    for lay in _PLAN_COL_LAYERS:
        seen_keys: set[tuple[float, float, float, float]] = set()
        items: list[dict] = []
        for r in rows:
            if r.get("layer") != lay or r.get("type") != "LWPOLYLINE" or not r.get("closed"):
                continue
            try:
                bx = rectangle(r)
            except ValueError:
                continue
            w, h = bx[2] - bx[0], bx[3] - bx[1]
            if not (180.0 <= min(w, h) and max(w, h) <= 2200.0):
                continue
            key = (round(bx[0], 1), round(bx[1], 1), round(bx[2], 1), round(bx[3], 1))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            items.append(r)
        if len(items) > len(best_items):
            best_layer = lay
            best_items = items
    return best_layer, best_items


def recognize_plan_columns(
    rows: list[dict],
    grid: dict,
    view: dict,
    pair: dict,
    levels: dict,
    origin_labels: list[str],
) -> tuple[list[dict], list[dict]]:
    """从结构平面图提取唯一去重闭合柱矩形，经轴网原点变换至全局毫米系。"""
    require(pair["xy_status"] == "通过" and not grid["hold_reason"], "P07 或 P06 暂缓")
    matrix = pair["struct_to_global"]
    verify_transform(matrix)
    sid = pair["storey_id"]
    ends = _level_ends_for_plan(sid, levels)
    origin = one((p for p in grid["intersections"] if p["labels"] == origin_labels), "题面原点")
    require(close(transform(matrix, origin["point_mm"]), [0, 0]), "轴网原点不符")

    layer_name, profiles = _pick_column_layer_profiles(rows)
    require(profiles, f"{view['sheet_number']} 未找到闭合柱轮廓图层 ({'/'.join(_PLAN_COL_LAYERS)})")

    intersections = grid["intersections"]
    found = []
    held = []
    for e in profiles:
        try:
            x, y, u, v = rectangle(e)
            mid = centre([x, y, u, v])
            w, h = round(u - x, 6), round(v - y, 6)
            hits = [
                q
                for q in intersections
                if x - 0.5 <= q["point_mm"][0] <= u + 0.5 and y - 0.5 <= q["point_mm"][1] <= v + 0.5
            ]
            if len(hits) == 1:
                cross = hits[0]
                ax, ay = cross["point_mm"]
                cross_labels = list(cross["labels"])
                cross_axes = axes_for(grid, cross)
                axis_mode = "exact_cross"
            elif not hits:
                # 偏轴/副跨柱：记录最近命名轴交点与偏移量（依然以原图 DXF 轮廓实测坐标为准）
                cross = min(intersections, key=lambda q: math.dist(mid, q["point_mm"]))
                ax, ay = cross["point_mm"]
                cross_labels = ["OFF", *cross["labels"]]
                cross_axes = axes_for(grid, cross)
                axis_mode = "nearest_cross_offset"
            else:
                raise ValueError(f"柱轮廓包含 {len(hits)} 个轴交点")
            offsets = [round(k, 6) for k in [x - ax, u - ax, y - ay, v - ay]]
            center_offset = [round(mid[0] - ax, 6), round(mid[1] - ay, 6)]
            ring = [transform(matrix, q) for q in e["paths_mm"][0]]
            warnings = [
                f"无独立墙柱图，回退自结构平面 {view['sheet_number']} 图层 {layer_name}（source_kind=framing_plan_column）"
            ]
            if axis_mode != "exact_cross":
                warnings.append("柱位未落主轴交点，已按最近轴交点偏移并保留原图轮廓")
            record = dict(
                element_id="-".join([sid, "PC", *cross_labels, e["handle"]]),
                category="column",
                ifc_class="IfcColumn",
                predefined_type="COLUMN",
                unit="mm",
                storey_id=sid,
                pair_id=pair["pair_id"],
                geometry_type="vertical_extrusion",
                profile_mm=ring,
                width_mm=w,
                thickness_mm=h,
                z_bottom_mm=ends[0]["struct_mm"],
                z_top_mm=ends[1]["struct_mm"],
                host_id=None,
                parent_id=None,
                confidence=0.9 if axis_mode == "exact_cross" else 0.8,
                warnings=warnings,
                center_mm=transform(matrix, mid),
                offset_mm=center_offset,
                rotation_rad=0.0,
                edge_distances_mm=offsets,
                axis_point_mm=transform(matrix, [ax, ay]),
                provenance=dict(
                    file=e["file"],
                    handle=e["handle"],
                    insert_path=e["insert_path"],
                    view_id=pair["structure"],
                    source_type="explicit_drawing",
                    adapter="framing_plan_column",
                    source_kind="framing_plan_column",
                    profile_layer=layer_name,
                    profile_id=e["id"],
                    sheet=view["sheet_number"],
                    title_id=view["source"]["id"],
                    label_id=None,
                    table=dict(mark="PC", size_mm=[w, h], bounds_mm=[x, y, u, v]),
                    edges=[],
                    axes=cross_axes,
                    origin=axes_for(grid, origin),
                    levels=ends,
                ),
            )
            found.append(record)
        except ValueError as exc:
            held.append(dict(id=e["id"], bounds_mm=e["bbox_mm"], reason=str(exc)))
    found.sort(key=lambda e: (-math.hypot(*e["offset_mm"]), e["element_id"]))
    return found, held


def survey_plan_column(doc, record: dict) -> dict:
    """针对 `framing_plan_column` 的独立 DXF 原图顶点复量（不使用 P04/P07 坐标）。"""
    prov = record["provenance"]
    ref = axis_point(doc, prov["origin"])
    axis = axis_point(doc, prov["axes"])
    poly, xy = original(doc, prov["profile_id"])
    check(poly.dxftype() == "LWPOLYLINE" and poly.closed and len(poly) == 4 and not poly.has_arc, "轮廓类型")
    points = [xy(p) for p in poly.vertices_in_wcs()]
    raw = [[min(k), max(k)] for k in zip(*points)]
    expected_edges = [round(c - axis[i], 6) for i, pair in enumerate(raw) for c in pair]
    widths = [round(b - a, 6) for a, b in raw]
    z = [float(level["struct_mm"]) for level in prov["levels"]]
    check(len(z) == 2 and z[1] > z[0], "柱上下标高")
    lo, hi = ([round(pair[j] - ref[i], 6) for i, pair in enumerate(raw)] + [z[j]] for j in (0, 1))
    return dict(
        element_id=record["element_id"],
        ifc_class="IfcColumn",
        storey_id=record["storey_id"],
        min_mm=lo,
        max_mm=hi,
        volume_m3=widths[0] * widths[1] * (z[1] - z[0]) / 1e9,
        axis_point_mm=[round(a - b, 6) for a, b in zip(axis, ref)],
        edge_distances_mm=expected_edges,
        source_profile_mm=[[round(p[i] - ref[i], 6) for i in (0, 1)] for p in points],
    )
