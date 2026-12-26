# -*- coding: utf-8 -*-
"""通用柱平面适配器：支持 `柱墙至屋面` 单图跨全楼视图（FSK_DIM/TAB_TEXT/WCOL_DE_DIM/DIM）。

不硬编码任何题号、坐标、楼层数或标高值；所有尺寸与基顶标高均保留原始 DXF 句柄供复量校验。
"""

from __future__ import annotations

import math
import re

from cad2bim.geo.column_audit import axis_point, check, measured_dim, original, text_of
from cad2bim.geo.column_sections import (
    MARK,
    anchor,
    centre,
    close,
    dimensions,
    nearest,
    one,
    rectangle,
    require,
    transform,
    verify_transform,
)
from cad2bim.geo.storey_helpers import ordered_arch_storeys

_BASE_NOTE_RE = re.compile(r"未注明基顶标高为[：:]\s*([+-]?\d+(?:\.\d+)?)\s*[mM]?")
_ALT_BASE_NOTE_RE = re.compile(r"基顶标高[^0-9+-]{0,8}([+-]?\d+(?:\.\d+)?)\s*[mM]?")


def parse_base_elevation_note(all_rows: list[dict]) -> dict | None:
    """从结构图纸全集检索唯一可追溯的默认基顶标高附注（米 -> 毫米）。"""
    strict_hits = []
    alt_hits = []
    for row in all_rows:
        if row.get("type") not in ("TEXT", "MTEXT"):
            continue
        text = str(row.get("text") or "").strip()
        if "基顶标高" not in text:
            continue
        m_strict = _BASE_NOTE_RE.search(text)
        if m_strict:
            val_mm = round(float(m_strict.group(1)) * 1000.0, 6)
            if val_mm <= 0.0:
                strict_hits.append(dict(id=row["id"], text=text, mm=val_mm, layer=row.get("layer"), file=row.get("file", "structure.dxf")))
            continue
        if "相对标高" in text or "正负零" in text:
            continue
        m_alt = _ALT_BASE_NOTE_RE.search(text)
        if m_alt:
            val_mm = round(float(m_alt.group(1)) * 1000.0, 6)
            if val_mm < 0.0:
                alt_hits.append(dict(id=row["id"], text=text, mm=val_mm, layer=row.get("layer"), file=row.get("file", "structure.dxf")))
    hits = strict_hits or alt_hits
    if not hits:
        return None
    # 若多条附注给出相同数值，取首条并保留句柄；若数值冲突则暂缓
    unique_vals = {round(h["mm"], 3) for h in hits}
    require(len(unique_vals) == 1, f"基顶标高附注存在冲突: {sorted(unique_vals)}")
    return hits[0]


def _whole_building_level_ends(
    target_sid: str,
    levels: dict,
    frame_id: str,
    base_note: dict | None,
) -> list[dict]:
    """将跨全楼柱图按目标楼层切分为单层 [z_lo, z_hi]（均取自 elevations.json 或基顶附注）。"""
    floors = levels["floors"]
    by_id = {f["storey_id"]: f for f in floors}
    ordered = ordered_arch_storeys(floors)
    require(target_sid in by_id, f"标高表缺少楼层 {target_sid}")
    idx = ordered.index(target_sid)
    require(idx + 1 < len(ordered), f"楼层 {target_sid} 缺少上层标高参考")
    upper_sid = ordered[idx + 1]
    lower_fl = by_id[target_sid]
    upper_fl = by_id[upper_sid]
    require(not upper_fl.get("issues") and upper_fl.get("struct_top_z_mm") is not None, f"{upper_sid} 结构板顶未就绪")

    def _ev_for(fl_row: dict, sid: str) -> dict:
        val = fl_row["struct_top_z_mm"]
        srcs = fl_row.get("sources", {}).get("struct_top_z_mm", [])
        same_frame = [t["source"] for t in srcs if t["source"].get("frame_id") == frame_id and t["mm"] == val]
        if len(same_frame) == 1:
            return same_frame[0]
        matching = [t["source"] for t in srcs if t["mm"] == val]
        if matching:
            return matching[0]
        return dict(id=None, text=str(val / 1000.0), kind="elevations_json", storey_id=sid)

    if lower_fl.get("struct_top_z_mm") is not None and not lower_fl.get("issues"):
        z_lo = float(lower_fl["struct_top_z_mm"])
        lo_ev = _ev_for(lower_fl, target_sid)
        lo_sid = target_sid
    else:
        require(base_note is not None, f"{target_sid} 缺结构板顶且未检索到基顶标高附注")
        assert base_note is not None
        z_lo = float(base_note["mm"])
        lo_ev = dict(id=base_note["id"], text=base_note["text"], kind="基顶标高附注", layer=base_note.get("layer"))
        lo_sid = "BASE"

    z_hi = float(upper_fl["struct_top_z_mm"])
    hi_ev = _ev_for(upper_fl, upper_sid)
    require(z_hi > z_lo, f"{target_sid} 柱高非正: {z_lo} -> {z_hi}")
    return [
        dict(storey_id=lo_sid, struct_mm=z_lo, finish_mm=lower_fl.get("arch_finish_z_mm"), source=lo_ev),
        dict(storey_id=upper_sid, struct_mm=z_hi, finish_mm=upper_fl.get("arch_finish_z_mm"), source=hi_ev),
    ]


def _tab_wcol_table(rows: list[dict], mark: str) -> dict:
    """读取 `TAB_TEXT` 编号与上方 `WCOL_DE_DIM` 水平/竖直详图尺寸，返回方向明确的截面。"""
    tab_texts = [r for r in rows if r["layer"] == "TAB_TEXT" and r["type"] == "TEXT"]
    label = one((r for r in tab_texts if str(r.get("text") or "").strip() == mark), f"TAB_TEXT 柱号 {mark}")
    lx, ly = anchor(label)
    span_rows = [
        r
        for r in tab_texts
        if abs(anchor(r)[0] - lx) < 2500.0 and 0 < ly - anchor(r)[1] < 1500.0 and "~" in str(r.get("text") or "")
    ]
    span_id = span_rows[0]["id"] if span_rows else label["id"]
    span_txt = str(span_rows[0]["text"]).strip() if span_rows else ""

    wdims = [r for r in rows if r["layer"] == "WCOL_DE_DIM" and r["type"] == "DIMENSION"]
    local_dims = [
        d
        for d in wdims
        if abs((d["definition_points_mm"]["defpoint2"][0] + d["definition_points_mm"]["defpoint3"][0]) / 2 - lx) < 2500.0
        and 0 < d["definition_points_mm"]["defpoint2"][1] - ly < 5500.0
    ]
    h_dims = []
    v_dims = []
    for d in local_dims:
        p2, p3 = d["definition_points_mm"]["defpoint2"], d["definition_points_mm"]["defpoint3"]
        if abs(p2[0] - p3[0]) > abs(p2[1] - p3[1]):
            h_dims.append(d)
        else:
            v_dims.append(d)
    hd = one(h_dims, f"{mark} WCOL_DE_DIM H")
    vd = one(v_dims, f"{mark} WCOL_DE_DIM V")
    w = float(hd["text"])
    h = float(vd["text"])
    require(math.isfinite(w) and w > 0 and math.isfinite(h) and h > 0, f"{mark} 详图截面非正")

    # 估计详图包围框（供 p11_review 展示）
    xs = [
        d["definition_points_mm"][k][0]
        for d in (hd, vd)
        for k in ("defpoint2", "defpoint3")
    ]
    ys = [
        d["definition_points_mm"][k][1]
        for d in (hd, vd)
        for k in ("defpoint2", "defpoint3")
    ]
    return dict(
        label_id=label["id"],
        mark=mark,
        span=span_txt,
        span_id=span_id,
        section_id=hd["id"],
        dims=[dict(id=hd["id"], mm=w), dict(id=vd["id"], mm=h)],
        scale=1.0,
        size_mm=[w, h],
        bounds_mm=[min(xs), min(ys), max(xs), max(ys)],
    )


def recognize_whole_building_columns(
    rows: list[dict],
    grid: dict,
    view: dict,
    pair: dict,
    levels: dict,
    origin_labels: list[str],
    *,
    base_note: dict | None = None,
) -> tuple[list[dict], list[dict]]:
    """从 `柱墙至屋面` 视图提取当前楼层实柱，复用严格轴边标注闭合与原图复量。"""
    require(pair["xy_status"] == "通过" and not grid["hold_reason"], "P07 或 P06 暂缓")
    matrix = pair["struct_to_global"]
    verify_transform(matrix)
    sid = pair["storey_id"]
    ends = _whole_building_level_ends(sid, levels, view["frame_id"], base_note)
    origin = one((p for p in grid["intersections"] if p["labels"] == origin_labels), "题面原点")
    require(close(transform(matrix, origin["point_mm"]), [0, 0]), "轴网原点不符")

    profiles = [r for r in rows if r["layer"] == "COLU" and r["type"] == "LWPOLYLINE"]
    marks = [r for r in rows if r["layer"] == "FSK_DIM" and r["type"] == "TEXT" and MARK.fullmatch(str(r.get("text") or "").strip())]
    dims = [r for r in rows if r["layer"] in ("COLU_DIM", "DIM") and r["type"] == "DIMENSION"]
    table_cache: dict[str, dict] = {}
    found = []
    held = []

    from cad2bim.geo.column_sections import axes_for

    for e in profiles:
        try:
            x, y, u, v = rectangle(e)
            mid = centre([x, y, u, v])
            require(180 <= min(u - x, v - y) and max(u - x, v - y) <= 1800, "柱截面尺寸超出本版筛选范围")
            label = nearest(mid, marks, anchor, 2500.0, "FSK_DIM 柱集中标注")
            mk = str(label["text"]).strip()
            if mk not in table_cache:
                table_cache[mk] = _tab_wcol_table(rows, mk)
            table = table_cache[mk]
            require(close([u - x, v - y], table["size_mm"]), f"平面截面 {u-x:g}x{v-y:g} 与柱表 {table['size_mm']} 不符")
            named_hits = [
                q for q in grid["intersections"] if x - 0.01 <= q["point_mm"][0] <= u + 0.01 and y - 0.01 <= q["point_mm"][1] <= v + 0.01
            ]
            cross = one(named_hits, "柱内已命名轴交点")
            ax, ay = cross["point_mm"]
            mirror_segs = [
                ([x, v], [ax, v]),
                ([ax, v], [u, v]),
                ([u, y], [u, ay]),
                ([u, ay], [u, v]),
            ]
            edges = dimensions(
                dims,
                [([x, y], [ax, y]), ([ax, y], [u, y]), ([x, y], [x, ay]), ([x, ay], [x, v])],
                "轴边标注",
                mirror_segments=mirror_segs,
            )
            offsets = [round(k, 6) for k in [x - ax, u - ax, y - ay, v - ay]]
            require(close([abs(k) for k in offsets], [d["mm"] for d in edges]), "轴边标注与柱边冲突")
            center_offset = [round(mid[0] - ax, 6), round(mid[1] - ay, 6)]
            ring = [transform(matrix, q) for q in e["paths_mm"][0]]
            warnings = [f"源自跨全楼柱图 {view['sheet_number']}（adapter=whole_building_column_plan）"]
            if ends[0]["storey_id"] == "BASE" and base_note is not None:
                warnings.append(f"基顶标高取自附注 {base_note['id']}: {ends[0]['struct_mm']:g} mm")
            if any(d.get("mirrored") for d in edges):
                warnings.append("部分轴边标注位于柱顶/右边，已与原图轮廓逐边闭合")
            prov = dict(
                file=e["file"],
                handle=e["handle"],
                insert_path=e["insert_path"],
                view_id=pair["structure"],
                source_type="explicit_drawing",
                adapter="whole_building_column_plan",
                profile_id=e["id"],
                sheet=view["sheet_number"],
                title_id=view["source"]["id"],
                label_id=label["id"],
                table=table,
                edges=edges,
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
            record = dict(
                element_id="-".join([sid, mk, *cross["labels"], e["handle"]]),
                category="column",
                ifc_class="IfcColumn",
                predefined_type="COLUMN",
                unit="mm",
                storey_id=sid,
                pair_id=pair["pair_id"],
                geometry_type="vertical_extrusion",
                profile_mm=ring,
                width_mm=table["size_mm"][0],
                thickness_mm=table["size_mm"][1],
                z_bottom_mm=ends[0]["struct_mm"],
                z_top_mm=ends[1]["struct_mm"],
                host_id=None,
                parent_id=None,
                confidence=1.0,
                warnings=warnings,
                center_mm=transform(matrix, mid),
                offset_mm=center_offset,
                rotation_rad=0.0,
                edge_distances_mm=offsets,
                axis_point_mm=transform(matrix, [ax, ay]),
                provenance=prov,
            )
            found.append(record)
        except ValueError as exc:
            held.append(dict(id=e["id"], bounds_mm=e["bbox_mm"], reason=str(exc)))
    found.sort(key=lambda e: (-math.hypot(*e["offset_mm"]), e["element_id"]))
    return found, held


def survey_whole_building(doc, record: dict) -> dict:
    """针对 `whole_building_column_plan` 的独立 DXF 复量（不读 P04/P07 坐标）。"""
    prov = record["provenance"]
    table = prov["table"]
    mark = text_of(doc, prov["label_id"])
    check(mark == text_of(doc, table["label_id"]) == table["mark"], "柱号与柱表冲突")
    ref = axis_point(doc, prov["origin"])
    axis = axis_point(doc, prov["axes"])
    poly, xy = original(doc, prov["profile_id"])
    check(poly.dxftype() == "LWPOLYLINE" and poly.closed and len(poly) == 4 and not poly.has_arc, "轮廓类型")
    points = [xy(p) for p in poly.vertices_in_wcs()]
    raw = [[min(k), max(k)] for k in zip(*points)]
    expected_edges = [round(c - axis[i], 6) for i, pair in enumerate(raw) for c in pair]
    widths = [round(b - a, 6) for a, b in raw]
    check(
        all(abs(abs(d) - measured_dim(doc, k["id"])) <= 0.01 for d, k in zip(expected_edges, prov["edges"])),
        "四向标注与原轮廓不一致",
    )
    check(
        all(abs(v - measured_dim(doc, t["id"])) <= 0.01 for v, t in zip(widths, table["dims"])),
        "柱表详图尺寸不一致",
    )
    z = []
    for level in prov["levels"]:
        src = level["source"]
        if src.get("kind") == "基顶标高附注" and src.get("id"):
            note_txt = text_of(doc, src["id"])
            m = _BASE_NOTE_RE.search(note_txt) or _ALT_BASE_NOTE_RE.search(note_txt)
            check(m is not None and abs(float(m.group(1)) * 1000.0 - level["struct_mm"]) <= 0.01, "基顶标高附注复量不符")
        elif src.get("id") and src.get("kind") == "结构层高表":
            check(abs(1000.0 * float(text_of(doc, src["id"])) - level["struct_mm"]) <= 0.01, "结构层高表标高复量不符")
        z.append(float(level["struct_mm"]))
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
