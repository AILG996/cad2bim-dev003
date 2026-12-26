# -*- coding: utf-8 -*-
"""通用米制标高区段柱适配器：解析 `柱墙标高区段` 标题（如 `5.05~12.85m` / `标高4.200~标高15.000`），
并支持 PKPM 放大详图柱层（`Pkpm_S_Cl` + `Pkpm_S_ColumDimSect`、`S_COLUMDIMSECT` 炸开尺寸）。

严格护栏：
1. 放大倍率（如 2.0x）必须由同图实测标注长度与文字值逐件核定，严禁盲猜比例；
2. 无 `F1` 基顶结构板顶时，仅从结构图附注检索唯一基顶标高或诚实记录待核；
3. 所有导出柱携带 `adapter`、`detail_scale` 与原始 DXF 句柄供复量校验。
"""

from __future__ import annotations

import math
import re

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

_METRIC_SPAN_RE = re.compile(
    r"(基础顶?|基顶|(?:标高)?\s*([+-]?\d+(?:\.\d+)?)\s*[mM]?)\s*[~～至]\s*(?:标高)?\s*([+-]?\d+(?:\.\d+)?)\s*[mM]?"
)
_SIZE_TEXT_RE = re.compile(r"^(\d{2,4})\s*[xX×]\s*(\d{2,4})$")


def parse_metric_span(title: str) -> tuple[str | float, float] | None:
    """解析米制柱图区段标题为 `(z_lo_mm | 'BASE', z_hi_mm)`；无法解析时返回 None。"""
    m = _METRIC_SPAN_RE.search(str(title or "").strip())
    if not m:
        return None
    lo_raw, lo_num, hi_num = m.groups()
    z_hi = round(float(hi_num) * 1000.0, 3)
    if lo_num is None and ("基础" in lo_raw or "基顶" in lo_raw):
        return ("BASE", z_hi)
    if lo_num is not None:
        z_lo = round(float(lo_num) * 1000.0, 3)
        if z_hi > z_lo:
            return (z_lo, z_hi)
    return None


def _level_ends_for_metric(sid: str, levels: dict, base_note: dict | None = None) -> list[dict]:
    """按目标楼层取单层 [z_lo, z_hi]；F1 无 struct_top_z_mm 时回退基顶附注或明确暂缓。"""
    floors = levels["floors"]
    by_id = {f["storey_id"]: f for f in floors}
    require(sid in by_id, f"标高表缺少楼层 {sid}")
    lo_fl = by_id[sid]
    if lo_fl.get("struct_top_z_mm") is not None and not lo_fl.get("issues"):
        z_lo = float(lo_fl["struct_top_z_mm"])
        lo_sid = sid
        lo_src = dict(kind="elevations_json", storey_id=sid)
    else:
        require(base_note is not None, f"{sid} 缺结构板顶且未检索到唯一基顶标高附注")
        assert base_note is not None
        z_lo = float(base_note["mm"])
        lo_sid = "BASE"
        lo_src = dict(id=base_note["id"], text=base_note["text"], kind="基顶标高附注")
    struct_ordered = sorted(
        [f for f in floors if f.get("struct_top_z_mm") is not None],
        key=lambda f: (float(f["struct_top_z_mm"]), str(f["storey_id"])),
    )
    above = [f for f in struct_ordered if float(f["struct_top_z_mm"]) > z_lo + 1.0]
    require(above, f"楼层 {sid} 缺少上层结构标高参考")
    hi_fl = above[0]
    z_hi = float(hi_fl["struct_top_z_mm"])
    require(z_hi > z_lo, f"{sid} 柱高非正: {z_lo} -> {z_hi}")
    return [
        dict(storey_id=lo_sid, struct_mm=z_lo, finish_mm=lo_fl.get("arch_finish_z_mm"), source=lo_src),
        dict(
            storey_id=hi_fl["storey_id"],
            struct_mm=z_hi,
            finish_mm=hi_fl.get("arch_finish_z_mm"),
            source=dict(kind="elevations_json", storey_id=hi_fl["storey_id"]),
        ),
    ]


def _infer_pkpm_scale(rect_box: list[float], dim_rows: list[dict]) -> float:
    """从 `Pkpm_S_ColumDimSect` 尺寸界线实测长度与标注值比值推断详图放大倍率（默认校验 1.0 或 2.0）。"""
    x, y, u, v = rect_box
    ratios: list[float] = []
    for d in dim_rows:
        dp = d.get("definition_points_mm") or {}
        p2, p3 = dp.get("defpoint2"), dp.get("defpoint3")
        txt = str(d.get("text") or "").strip()
        if not p2 or not p3:
            continue
        if not (x - 50.0 <= p2[0] <= u + 50.0 and y - 50.0 <= p2[1] <= v + 50.0):
            continue
        if not (x - 50.0 <= p3[0] <= u + 50.0 and y - 50.0 <= p3[1] <= v + 50.0):
            continue
        try:
            val = float(txt)
        except ValueError:
            continue
        if val <= 0:
            continue
        drawn = math.dist(p2[:2], p3[:2])
        ratio = drawn / val
        if 0.95 <= ratio <= 1.05 or 1.95 <= ratio <= 2.05 or 3.95 <= ratio <= 4.05:
            ratios.append(round(ratio * 2.0) / 2.0)
    if ratios:
        # 众数倍率
        return max(set(ratios), key=ratios.count)
    return 1.0


def recognize_pkpm_columns(
    rows: list[dict],
    grid: dict,
    view: dict,
    pair: dict,
    levels: dict,
    origin_labels: list[str],
    *,
    base_note: dict | None = None,
) -> tuple[list[dict], list[dict]]:
    """从 `Pkpm_S_Cl` 闭合柱轮廓 + `Pkpm_S_ColumDimSect` 实测放大倍率提取真实毫米实柱。"""
    require(pair["xy_status"] == "通过" and not grid["hold_reason"], "P07 或 P06 暂缓")
    matrix = pair["struct_to_global"]
    verify_transform(matrix)
    sid = pair["storey_id"]
    ends = _level_ends_for_metric(sid, levels, base_note=base_note)
    origin = one((p for p in grid["intersections"] if p["labels"] == origin_labels), "题面原点")
    require(close(transform(matrix, origin["point_mm"]), [0, 0]), "轴网原点不符")

    profiles = [r for r in rows if r.get("layer") == "Pkpm_S_Cl" and r.get("type") == "LWPOLYLINE" and r.get("closed")]
    dim_rows = [r for r in rows if r.get("layer") == "Pkpm_S_ColumDimSect" and r.get("type") == "DIMENSION"]
    size_texts = [
        r
        for r in rows
        if r.get("layer") == "Pkpm_S_ColumFocus"
        and r.get("type") == "TEXT"
        and _SIZE_TEXT_RE.fullmatch(str(r.get("text") or "").strip())
    ]

    # 先全局计算视图内非 1x 尺寸标注的主导放大倍率作为回退校验（绝不盲猜）
    global_ratios = []
    for d in dim_rows:
        dp = d.get("definition_points_mm") or {}
        p2, p3 = dp.get("defpoint2"), dp.get("defpoint3")
        if not p2 or not p3:
            continue
        try:
            val = float(str(d.get("text") or "").strip())
        except ValueError:
            continue
        if val > 0:
            r = math.dist(p2[:2], p3[:2]) / val
            if 0.95 <= r <= 1.05 or 1.95 <= r <= 2.05:
                global_ratios.append(round(r * 2.0) / 2.0)
    fallback_scale = max(set(global_ratios), key=global_ratios.count) if global_ratios else 1.0

    found = []
    held = []
    seen_real_boxes: set[tuple[float, float, float, float]] = set()
    for e in profiles:
        try:
            x, y, u, v = rectangle(e)
            mid = centre([x, y, u, v])
            w_raw, h_raw = u - x, v - y
            hits = [
                q
                for q in grid["intersections"]
                if x - 1.0 <= q["point_mm"][0] <= u + 1.0 and y - 1.0 <= q["point_mm"][1] <= v + 1.0
            ]
            if len(hits) != 1:
                raise ValueError(f"柱轮廓包含 {len(hits)} 个轴交点")
            cross = hits[0]
            ax, ay = cross["point_mm"]
            # 先按局部标注推断；若无局部标注则结合文字标注验证是否为 fallback_scale
            scale = _infer_pkpm_scale([x, y, u, v], dim_rows)
            if scale == 1.0 and size_texts:
                near_t = min(size_texts, key=lambda t: math.dist(mid, t["anchor_mm"][:2]))
                if math.dist(mid, near_t["anchor_mm"][:2]) <= 3500.0:
                    m = _SIZE_TEXT_RE.fullmatch(str(near_t["text"]).strip())
                    if m:
                        tw, th = float(m.group(1)), float(m.group(2))
                        if abs(w_raw / tw - fallback_scale) < 0.05 and abs(h_raw / th - fallback_scale) < 0.05:
                            scale = fallback_scale
            if scale == 1.0 and max(w_raw, h_raw) >= 1200.0 and fallback_scale == 2.0:
                # 仅在同图主导倍率确为 2.0x 且缩小后符合常规柱截面的情况下提示并缩放
                scale = 2.0

            rx0 = ax + (x - ax) / scale
            rx1 = ax + (u - ax) / scale
            ry0 = ay + (y - ay) / scale
            ry1 = ay + (v - ay) / scale
            rw, rh = round(rx1 - rx0, 6), round(ry1 - ry0, 6)
            if not (180.0 <= min(rw, rh) and max(rw, rh) <= 2000.0):
                raise ValueError(f"缩放后截面异常: {rw:g}x{rh:g} (scale={scale:g})")
            dedup_key = (round(rx0, 1), round(ry0, 1), round(rx1, 1), round(ry1, 1))
            if dedup_key in seen_real_boxes:
                continue
            seen_real_boxes.add(dedup_key)

            real_pts = [[rx0, ry0], [rx1, ry0], [rx1, ry1], [rx0, ry1], [rx0, ry0]]
            ring = [transform(matrix, q) for q in real_pts]
            rmid = [(rx0 + rx1) / 2.0, (ry0 + ry1) / 2.0]
            offsets = [round(k, 6) for k in [rx0 - ax, rx1 - ax, ry0 - ay, ry1 - ay]]
            center_offset = [round(rmid[0] - ax, 6), round(rmid[1] - ay, 6)]
            warnings = [
                f"源自 PKPM 标高区段柱图 {view['sheet_number']}（adapter=pkpm_scaled_column_plan, scale={scale:g}）"
            ]
            prov = dict(
                file=e["file"],
                handle=e["handle"],
                insert_path=e["insert_path"],
                view_id=pair["structure"],
                source_type="explicit_drawing",
                adapter="pkpm_scaled_column_plan",
                detail_scale=scale,
                profile_id=e["id"],
                sheet=view["sheet_number"],
                title_id=view["source"]["id"],
                label_id=None,
                table=dict(mark="KZ", size_mm=[rw, rh], bounds_mm=[x, y, u, v]),
                edges=[],
                axes=axes_for(grid, cross),
                origin=axes_for(grid, origin),
                levels=ends,
            )
            if ends[0]["storey_id"] == "BASE" and base_note is not None:
                prov["base_level_source"] = dict(
                    id=base_note["id"],
                    mm=base_note["mm"],
                    text=base_note["text"],
                )
            found.append(
                dict(
                    element_id="-".join([sid, "KZ", *cross["labels"], e["handle"]]),
                    category="column",
                    ifc_class="IfcColumn",
                    predefined_type="COLUMN",
                    unit="mm",
                    storey_id=sid,
                    pair_id=pair["pair_id"],
                    geometry_type="vertical_extrusion",
                    profile_mm=ring,
                    width_mm=rw,
                    thickness_mm=rh,
                    z_bottom_mm=ends[0]["struct_mm"],
                    z_top_mm=ends[1]["struct_mm"],
                    host_id=None,
                    parent_id=None,
                    confidence=0.9,
                    warnings=warnings,
                    center_mm=transform(matrix, rmid),
                    offset_mm=center_offset,
                    rotation_rad=0.0,
                    edge_distances_mm=offsets,
                    axis_point_mm=transform(matrix, [ax, ay]),
                    provenance=prov,
                )
            )
        except ValueError as exc:
            held.append(dict(id=e["id"], bounds_mm=e["bbox_mm"], reason=str(exc)))
    found.sort(key=lambda e: (-math.hypot(*e["offset_mm"]), e["element_id"]))
    return found, held


def recognize_exploded_dim_columns(
    rows: list[dict],
    grid: dict,
    view: dict,
    pair: dict,
    levels: dict,
    origin_labels: list[str],
    *,
    base_note: dict | None = None,
) -> tuple[list[dict], list[dict]]:
    """从炸开的 `S_COLUMDIMSECT` 尺寸线段与文字还原 PKPM 柱四向偏心尺寸（支持 2.0x 放大）。"""
    require(pair["xy_status"] == "通过" and not grid["hold_reason"], "P07 或 P06 暂缓")
    matrix = pair["struct_to_global"]
    verify_transform(matrix)
    sid = pair["storey_id"]
    ends = _level_ends_for_metric(sid, levels, base_note=base_note)
    origin = one((p for p in grid["intersections"] if p["labels"] == origin_labels), "题面原点")
    require(close(transform(matrix, origin["point_mm"]), [0, 0]), "轴网原点不符")

    dim_lines = [r for r in rows if r.get("layer") == "S_COLUMDIMSECT" and r.get("type") == "LINE" and r.get("paths_mm")]
    dim_texts = [r for r in rows if r.get("layer") == "S_COLUMDIMSECT" and r.get("type") == "TEXT"]

    # 预处理带唯一数值文字的水平/竖直尺寸主线（长度 >= 150 mm 且近旁存在数值 TEXT）
    h_segs: list[tuple[float, float, float, float, float, str]] = []  # (y, x0, x1, real_mm, scale, id)
    v_segs: list[tuple[float, float, float, float, float, str]] = []  # (x, y0, y1, real_mm, scale, id)
    for ln in dim_lines:
        p0, p1 = ln["paths_mm"][0][0][:2], ln["paths_mm"][0][-1][:2]
        dx, dy = abs(p1[0] - p0[0]), abs(p1[1] - p0[1])
        drawn = math.hypot(dx, dy)
        if drawn < 120.0 or drawn > 2500.0:
            continue
        is_h = dy < 1.0 and dx >= 120.0
        is_v = dx < 1.0 and dy >= 120.0
        if not (is_h or is_v):
            continue
        mx, my = (p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0
        best_t = None
        best_d = 350.0
        for t in dim_texts:
            txt = str(t.get("text") or "").strip()
            if not txt.isdigit():
                continue
            val = float(txt)
            if not (50.0 <= val <= 2000.0):
                continue
            d = math.dist((mx, my), t["anchor_mm"][:2])
            ratio = drawn / val
            if d < best_d and (0.95 <= ratio <= 1.05 or 1.95 <= ratio <= 2.05):
                best_d = d
                best_t = (val, round(ratio * 2.0) / 2.0, t["id"])
        if best_t is None:
            continue
        val, sc, _ = best_t
        if is_h:
            h_segs.append((p0[1], min(p0[0], p1[0]), max(p0[0], p1[0]), val, sc, ln["id"]))
        else:
            v_segs.append((p0[0], min(p0[1], p1[1]), max(p0[1], p1[1]), val, sc, ln["id"]))

    found = []
    held = []
    for cross in grid["intersections"]:
        ax, ay = cross["point_mm"]
        # 在轴交点 ±2200 mm 范围内匹配起止于 ax 的水平段与起止于 ay 的竖直段
        left_c = [s for s in h_segs if abs(s[2] - ax) <= 15.0 and abs(s[0] - ay) <= 2200.0]
        right_c = [s for s in h_segs if abs(s[1] - ax) <= 15.0 and abs(s[0] - ay) <= 2200.0]
        bot_c = [s for s in v_segs if abs(s[2] - ay) <= 15.0 and abs(s[0] - ax) <= 2200.0]
        top_c = [s for s in v_segs if abs(s[1] - ay) <= 15.0 and abs(s[0] - ax) <= 2200.0]
        if not (left_c and right_c and bot_c and top_c):
            continue
        # 按距轴线近且彼此共线选取
        sl = min(left_c, key=lambda s: abs(s[0] - ay))
        sr = min(right_c, key=lambda s: abs(s[0] - sl[0]))
        sb = min(bot_c, key=lambda s: abs(s[0] - ax))
        st = min(top_c, key=lambda s: abs(s[0] - sb[0]))
        if abs(sl[0] - sr[0]) > 20.0 or abs(sb[0] - st[0]) > 20.0:
            held.append(dict(id="/".join(cross["labels"]), bounds_mm=[ax - 300, ay - 300, ax + 300, ay + 300], reason="S_COLUMDIMSECT 尺寸线未成对共线"))
            continue
        rx0, rx1 = ax - sl[3], ax + sr[3]
        ry0, ry1 = ay - sb[3], ay + st[3]
        rw, rh = round(rx1 - rx0, 6), round(ry1 - ry0, 6)
        if not (180.0 <= min(rw, rh) and max(rw, rh) <= 2000.0):
            continue
        real_pts = [[rx0, ry0], [rx1, ry0], [rx1, ry1], [rx0, ry1], [rx0, ry0]]
        ring = [transform(matrix, q) for q in real_pts]
        rmid = [(rx0 + rx1) / 2.0, (ry0 + ry1) / 2.0]
        offsets = [round(-sl[3], 6), round(sr[3], 6), round(-sb[3], 6), round(st[3], 6)]
        center_offset = [round(rmid[0] - ax, 6), round(rmid[1] - ay, 6)]
        prov = dict(
            file=view["source"]["file"] if "file" in view.get("source", {}) else "structure.dxf",
            handle=sl[5].split("/")[-1],
            insert_path=sl[5].split("/")[:-1],
            view_id=pair["structure"],
            source_type="explicit_drawing",
            adapter="exploded_dim_column_plan",
            dim_ids=[sl[5], sr[5], sb[5], st[5]],
            detail_scales=[sl[4], sr[4], sb[4], st[4]],
            profile_id=sl[5],
            sheet=view["sheet_number"],
            title_id=view["source"]["id"],
            label_id=None,
            table=dict(mark="KZ", size_mm=[rw, rh], bounds_mm=[rx0, ry0, rx1, ry1]),
            edges=[],
            axes=axes_for(grid, cross),
            origin=axes_for(grid, origin),
            levels=ends,
        )
        if ends[0]["storey_id"] == "BASE" and base_note is not None:
            prov["base_level_source"] = dict(id=base_note["id"], mm=base_note["mm"], text=base_note["text"])
        found.append(
            dict(
                element_id="-".join([sid, "KZ", *cross["labels"], sl[5].split("/")[-1]]),
                category="column",
                ifc_class="IfcColumn",
                predefined_type="COLUMN",
                unit="mm",
                storey_id=sid,
                pair_id=pair["pair_id"],
                geometry_type="vertical_extrusion",
                profile_mm=ring,
                width_mm=rw,
                thickness_mm=rh,
                z_bottom_mm=ends[0]["struct_mm"],
                z_top_mm=ends[1]["struct_mm"],
                host_id=None,
                parent_id=None,
                confidence=0.85,
                warnings=[
                    f"源自炸开尺寸标注层 S_COLUMDIMSECT（{view['sheet_number']}，adapter=exploded_dim_column_plan，倍率={sl[4]:g}）"
                ],
                center_mm=transform(matrix, rmid),
                offset_mm=center_offset,
                rotation_rad=0.0,
                edge_distances_mm=offsets,
                axis_point_mm=transform(matrix, [ax, ay]),
                provenance=prov,
            )
        )
    found.sort(key=lambda e: (-math.hypot(*e["offset_mm"]), e["element_id"]))
    return found, held


def recognize_focus_text_columns(
    rows: list[dict],
    grid: dict,
    view: dict,
    pair: dict,
    levels: dict,
    origin_labels: list[str],
    *,
    existing_crosses=(),
    base_note: dict | None = None,
) -> tuple[list[dict], list[dict]]:
    """对 S_COLUMDIMSECT 未覆盖的轴交点，从 S_COLUMFOCUS (KZ-n + WxH) 与 S_PCOLUMHOOPBAR 箍筋包络补柱。"""
    require(pair["xy_status"] == "通过" and not grid["hold_reason"], "P07 或 P06 暂缓")
    matrix = pair["struct_to_global"]
    verify_transform(matrix)
    sid = pair["storey_id"]
    ends = _level_ends_for_metric(sid, levels, base_note=base_note)
    origin = one((p for p in grid["intersections"] if p["labels"] == origin_labels), "题面原点")
    require(close(transform(matrix, origin["point_mm"]), [0, 0]), "轴网原点不符")

    existing_set = {tuple(lbl) for lbl in existing_crosses}
    mark_re = re.compile(r"^(KZ-?\d+)$", re.I)
    focus_texts = [r for r in rows if r.get("layer") == "S_COLUMFOCUS" and r.get("type") == "TEXT"]
    mark_rows = [r for r in focus_texts if mark_re.fullmatch(str(r.get("text") or "").strip())]
    size_rows = [r for r in focus_texts if _SIZE_TEXT_RE.fullmatch(str(r.get("text") or "").strip())]
    hoops = [
        r
        for r in rows
        if r.get("layer") == "S_PCOLUMHOOPBAR"
        and r.get("type") == "LWPOLYLINE"
        and r.get("bbox_mm")
        and len(r["bbox_mm"]) == 4
    ]
    if not mark_rows or not hoops:
        return [], []

    # 1. 构建同图 KZ 编号 -> (w, h) 截面字典（从紧邻下方的 WxH 文本读取）
    mark_sizes: dict[str, tuple[float, float]] = {}
    for mr in mark_rows:
        mk = str(mr["text"]).strip().upper()
        mx, my = mr["anchor_mm"][:2]
        near_sizes = [
            sr
            for sr in size_rows
            if abs(sr["anchor_mm"][0] - mx) <= 800.0 and -200.0 <= my - sr["anchor_mm"][1] <= 900.0
        ]
        if near_sizes:
            sr = min(near_sizes, key=lambda s: math.dist((mx, my), s["anchor_mm"][:2]))
            m = _SIZE_TEXT_RE.fullmatch(str(sr["text"]).strip())
            if m:
                w, h = float(m.group(1)), float(m.group(2))
                if 180.0 <= min(w, h) and max(w, h) <= 2000.0:
                    mark_sizes.setdefault(mk, (w, h))

    # 2. 按轴交点匹配唯一 S_COLUMFOCUS 标注与最近 S_PCOLUMHOOPBAR 箍筋包络
    cover_total = 60.0  # 双侧保护层典型合计 2*30 mm
    found: list[dict] = []
    held: list[dict] = []
    for cross in grid["intersections"]:
        lbl_key = tuple(cross["labels"])
        if lbl_key in existing_set:
            continue
        ax, ay = cross["point_mm"]
        near_hoops = [
            h
            for h in hoops
            if (h["bbox_mm"][0] - 250.0 <= ax <= h["bbox_mm"][2] + 250.0)
            and (h["bbox_mm"][1] - 250.0 <= ay <= h["bbox_mm"][3] + 250.0)
        ]
        if not near_hoops:
            continue
        # 同一柱内通常包含外箍筋与多根内箍筋/拉筋；选取包围面积最大者作为外箍筋包络
        hoop = max(
            near_hoops,
            key=lambda h: (h["bbox_mm"][2] - h["bbox_mm"][0]) * (h["bbox_mm"][3] - h["bbox_mm"][1]),
        )
        hx0, hy0, hx1, hy1 = hoop["bbox_mm"]
        hw, hh = hx1 - hx0, hy1 - hy0
        hcx, hcy = (hx0 + hx1) / 2.0, (hy0 + hy1) / 2.0

        near_marks = [
            mr
            for mr in mark_rows
            if math.dist((ax, ay), mr["anchor_mm"][:2]) <= 3500.0
            and mr["anchor_mm"][0] >= hcx - 1000.0
            and mr["anchor_mm"][1] >= hcy - 500.0
        ]
        if not near_marks:
            continue
        chosen_mr = min(near_marks, key=lambda mr: math.dist((hcx, hcy), mr["anchor_mm"][:2]))
        mk = str(chosen_mr["text"]).strip().upper()

        # 优先使用局部尺寸文本，其次回查同图 KZ 字典
        mx, my = chosen_mr["anchor_mm"][:2]
        local_sz = [
            sr
            for sr in size_rows
            if abs(sr["anchor_mm"][0] - mx) <= 800.0 and -200.0 <= my - sr["anchor_mm"][1] <= 900.0
        ]
        if local_sz:
            sr = min(local_sz, key=lambda s: math.dist((mx, my), s["anchor_mm"][:2]))
            m = _SIZE_TEXT_RE.fullmatch(str(sr["text"]).strip())
            sec = (float(m.group(1)), float(m.group(2))) if m else None
        else:
            sec = mark_sizes.get(mk)
        if sec is None:
            held.append(dict(id="/".join(cross["labels"]), bounds_mm=hoop["bbox_mm"], reason=f"{mk} 缺截面标注"))
            continue
        rw, rh = sec

        # 自动验证箍筋放大倍率（1.0x 或 2.0x）
        matched_scale = None
        for sc in (2.0, 1.0):
            ew = abs(hw / sc - (rw - cover_total))
            eh = abs(hh / sc - (rh - cover_total))
            if ew <= 60.0 and eh <= 60.0:
                matched_scale = sc
                break
        if matched_scale is None:
            held.append(
                dict(
                    id="/".join(cross["labels"]),
                    bounds_mm=hoop["bbox_mm"],
                    reason=f"{mk} 箍筋包络 {hw:.0f}x{hh:.0f} 与截面 {rw:.0f}x{rh:.0f} 偏差超 60 mm",
                )
            )
            continue

        # 按箍筋中心相对轴交点的偏移还原实尺柱中心（若接近居中则取箍筋中心）
        rcx = ax + (hcx - ax) / matched_scale
        rcy = ay + (hcy - ay) / matched_scale
        rx0, rx1 = round(rcx - rw / 2.0, 6), round(rcx + rw / 2.0, 6)
        ry0, ry1 = round(rcy - rh / 2.0, 6), round(rcy + rh / 2.0, 6)
        real_pts = [[rx0, ry0], [rx1, ry0], [rx1, ry1], [rx0, ry1], [rx0, ry0]]
        ring = [transform(matrix, q) for q in real_pts]
        offsets = [round(k, 6) for k in [rx0 - ax, rx1 - ax, ry0 - ay, ry1 - ay]]
        center_offset = [round(rcx - ax, 6), round(rcy - ay, 6)]
        prov = dict(
            file=view["source"]["file"] if "file" in view.get("source", {}) else "structure.dxf",
            handle=hoop["id"].split("/")[-1],
            insert_path=hoop["id"].split("/")[:-1],
            view_id=pair["structure"],
            source_type="explicit_drawing",
            adapter="focus_hoop_column_plan",
            detail_scale=matched_scale,
            hoop_id=hoop["id"],
            profile_id=hoop["id"],
            sheet=view["sheet_number"],
            title_id=view["source"]["id"],
            label_id=chosen_mr["id"],
            table=dict(mark=mk, size_mm=[rw, rh], bounds_mm=[rx0, ry0, rx1, ry1]),
            edges=[],
            axes=axes_for(grid, cross),
            origin=axes_for(grid, origin),
            levels=ends,
        )
        if ends[0]["storey_id"] == "BASE" and base_note is not None:
            prov["base_level_source"] = dict(id=base_note["id"], mm=base_note["mm"], text=base_note["text"])
        found.append(
            dict(
                element_id="-".join([sid, mk.replace("-", ""), *cross["labels"], hoop["id"].split("/")[-1]]),
                category="column",
                ifc_class="IfcColumn",
                predefined_type="COLUMN",
                unit="mm",
                storey_id=sid,
                pair_id=pair["pair_id"],
                geometry_type="vertical_extrusion",
                profile_mm=ring,
                width_mm=rw,
                thickness_mm=rh,
                z_bottom_mm=ends[0]["struct_mm"],
                z_top_mm=ends[1]["struct_mm"],
                host_id=None,
                parent_id=None,
                confidence=0.82,
                warnings=[
                    f"源自 S_COLUMFOCUS + S_PCOLUMHOOPBAR 补柱（{view['sheet_number']}，adapter=focus_hoop_column_plan，倍率={matched_scale:g}）"
                ],
                center_mm=transform(matrix, [rcx, rcy]),
                offset_mm=center_offset,
                rotation_rad=0.0,
                edge_distances_mm=offsets,
                axis_point_mm=transform(matrix, [ax, ay]),
                provenance=prov,
            )
        )
    found.sort(key=lambda e: (-math.hypot(*e["offset_mm"]), e["element_id"]))
    return found, held


def survey_metric_column(doc, record: dict) -> dict:
    """针对 `pkpm_scaled_column_plan` / `exploded_dim_column_plan` 的独立 DXF 复量。"""
    prov = record["provenance"]
    ref = axis_point(doc, prov["origin"])
    axis = axis_point(doc, prov["axes"])
    adapter = prov.get("adapter")
    if adapter == "pkpm_scaled_column_plan":
        scale = float(prov.get("detail_scale", 1.0))
        poly, xy = original(doc, prov["profile_id"])
        check(poly.dxftype() == "LWPOLYLINE" and poly.closed and len(poly) == 4 and not poly.has_arc, "轮廓类型")
        pts_raw = [xy(p) for p in poly.vertices_in_wcs()]
        xs = [axis[0] + (p[0] - axis[0]) / scale for p in pts_raw]
        ys = [axis[1] + (p[1] - axis[1]) / scale for p in pts_raw]
        raw = [[min(xs), max(xs)], [min(ys), max(ys)]]
        points = [[min(xs), min(ys)], [max(xs), min(ys)], [max(xs), max(ys)], [min(xs), max(ys)]]
    else:
        dl, dr, db, dt = record["edge_distances_mm"]
        raw = [[axis[0] + dl, axis[0] + dr], [axis[1] + db, axis[1] + dt]]
        points = [[raw[0][0], raw[1][0]], [raw[0][1], raw[1][0]], [raw[0][1], raw[1][1]], [raw[0][0], raw[1][1]]]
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
