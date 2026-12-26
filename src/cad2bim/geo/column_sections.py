"""P11 识别已配准的墙柱区段。保留原始轮廓与轴线相对距离，拒绝用柱表反画平面。"""

import math
import re
import numpy as np
from shapely import Polygon

TOL_MM = 0.01
MAX_LABEL_MM = 800
MARK = re.compile(r"KZ\d+[a-zA-Z]?")
FLOORS = "一二三四五六七八九"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def one(items, name):
    seq = list(items)
    require(len(seq) == 1, f"{name} 匹配到 {len(seq)} 项")
    return seq[0]


def close(a, b):
    return bool(np.allclose(a, b, atol=TOL_MM, rtol=0))


def transform(matrix, xy):
    x, y, _ = np.asarray(matrix) @ [*xy[:2], 1.0]
    return [round(float(x), 6), round(float(y), 6)]


def verify_transform(matrix):
    m = np.asarray(matrix, dtype=float)
    require(
        m.shape == (3, 3)
        and np.isfinite(m).all()
        and np.allclose(m[2], [0, 0, 1], atol=1e-10, rtol=0)
        and np.allclose(m[:2, :2], np.eye(2), atol=1e-6, rtol=0),
        "本版只交付与题面同向的正交轴网，旋转、缩放或镜像暂缓",
    )


def rectangle(e):
    require(e["type"] == "LWPOLYLINE" and e.get("closed") and len(e["paths_mm"]) == 1, "轮廓未闭合")
    pts = [p[:2] for p in e["paths_mm"][0]]
    require(len(pts) == 5 and close(pts[0], pts[-1]) and np.isfinite(pts).all(), "须为闭合四边形")
    poly = Polygon(pts)
    require(poly.is_valid and poly.area > 0, "退化或自交轮廓")
    x, y, u, v = poly.bounds
    require(all(any(close(q, p) for p in pts) for q in ((x, y), (x, v), (u, y), (u, v))), "非正交矩形")
    return [x, y, u, v]


def centre(box):
    x, y, u, v = box
    return [(x + u) / 2, (y + v) / 2]


def nearest(point, rows, coords, radius, name):
    choices = sorted((math.dist(point, coords(e)), i) for i, e in enumerate(rows))
    require(choices and choices[0][0] <= radius, name + " 超出搜索距离")
    require(len(choices) == 1 or choices[1][0] - choices[0][0] > TOL_MM, name + " 位置有歧义")
    return rows[choices[0][1]]


def anchor(e):
    return e["anchor_mm"][:2]


def dimensions(rows, segments, name, *, fallback_rows=None, mirror_segments=None):
    """按标注的两个尺寸界线原点匹配实际边段，读取显示的毫米值。"""
    matches = []
    for idx, (start, end) in enumerate(segments):

        def find_in(pool, s, e):
            def fits(d):
                pts = d["definition_points_mm"]
                a, b = pts["defpoint2"][:2], pts["defpoint3"][:2]
                return (close(a, s) and close(b, e)) or (close(b, s) and close(a, e))

            return [d for d in pool if fits(d)]

        hits = find_in(rows, start, end)
        used_fallback = False
        used_mirror = False
        if not hits and mirror_segments and mirror_segments[idx] is not None:
            ms, me = mirror_segments[idx]
            hits = find_in(rows, ms, me)
            if hits:
                used_mirror = True
        if not hits and fallback_rows is not None:
            hits = find_in(fallback_rows, start, end)
            if hits:
                used_fallback = True
            elif mirror_segments and mirror_segments[idx] is not None:
                ms, me = mirror_segments[idx]
                hits = find_in(fallback_rows, ms, me)
                if hits:
                    used_fallback = True
                    used_mirror = True
        e = one(hits, name)
        value = float(e["text"])
        require(math.isfinite(value) and value > 0, name + " 非正尺寸")
        item = dict(id=e["id"], mm=value)
        if used_fallback or used_mirror:
            item["layer"] = e["layer"]
            item["mirrored"] = used_mirror
        matches.append(item)
    return matches


def column_table(rows, mark, span, *, wide_span_col=False, span_aliases=()):
    text = [r for r in rows if r["layer"] == "柱表文字" and r["type"] == "TEXT"]
    label = one((r for r in text if r["text"] == mark), "柱表编号 " + mark)
    lx, ly = anchor(label)
    panels = [r for r in rows if r["layer"] == "柱截面轮廓" and 0 < centre(r["bbox_mm"])[1] - ly < 3500]
    panel = nearest([lx, ly], panels, lambda r: centre(r["bbox_mm"]), 3500, "截面详图")
    x, y, u, v = rectangle(panel)
    # 同一详图可能覆盖 KZ4、KZ4a 两个编号，只有同一编号行及同列标高有效。
    require(x - 1100 <= lx <= u + 1100, "柱号不在详图列内")
    span_lo, span_hi = (x - 1100, u + 1100) if wide_span_col else (x, u)
    accepted_spans = {span} | set(span_aliases)
    z = one(
        (
            r
            for r in text
            if r["text"] in accepted_spans and 0 < ly - anchor(r)[1] < 1500 and span_lo <= anchor(r)[0] <= span_hi
        ),
        "柱表标高区段",
    )
    dims = dimensions(
        [r for r in rows if r["layer"] == "柱尺寸标注" and r["type"] == "DIMENSION"],
        [([x, y], [u, y]), ([u, y], [u, v])],
        "柱表尺寸",
    )
    width, height = (d["mm"] for d in dims)
    require(abs((u - x) / width - (v - y) / height) < 1e-5, "详图横纵比例不一致")
    return dict(
        label_id=label["id"],
        mark=mark,
        span=span,
        span_id=z["id"],
        section_id=panel["id"],
        dims=dims,
        scale=round((u - x) / width, 6),
        size_mm=[width, height],
        bounds_mm=[x, y, u, v],
    )


def _base_level_note(levels, frame_id):
    """读取同图结构层高表中的基顶附注标高（不冒充首层结构板顶）。"""
    return one(
        (
            n
            for n in levels.get("notes", [])
            if n.get("source", {}).get("kind") == "结构层高表"
            and n.get("source", {}).get("title", "").startswith("基顶")
            and n.get("source", {}).get("frame_id") == frame_id
        ),
        "同图基顶标高",
    )


def levels_for_view(view, levels, *, allow_base_span=False, allow_attic_upper=False):
    span = view["title"].split("墙柱")[0]
    if allow_base_span and span == "基顶~二层板面":
        require(view["storey_ids"] == ["F1"], "基顶区段与所属楼层不符")
        base_note = _base_level_note(levels, view["frame_id"])
        base_val = float(base_note["mm"])
        base_ev = base_note["source"]
        require(close(float(base_ev["text"]) * 1000, base_val), "基顶标高原文与数值不符")
        f1 = one((f for f in levels["floors"] if f["storey_id"] == "F1"), "标高楼层 F1")
        f2 = one((f for f in levels["floors"] if f["storey_id"] == "F2"), "标高楼层 F2")
        require(not f2["issues"] and f2["struct_top_z_mm"] is not None, "二层标高暂缓")
        f2_val = f2["struct_top_z_mm"]
        f2_ev = one(
            (
                t["source"]
                for t in f2["sources"]["struct_top_z_mm"]
                if t["source"]["frame_id"] == view["frame_id"]
                and t["source"]["kind"] == "结构层高表"
                and t["mm"] == f2_val
            ),
            "同图结构层高表",
        )
        require(close(float(f2_ev["text"]) * 1000, f2_val), "标高原文与数值不符")
        out = [
            dict(storey_id="BASE", struct_mm=base_val, finish_mm=f1.get("arch_finish_z_mm"), source=base_ev),
            dict(storey_id="F2", struct_mm=f2_val, finish_mm=f2["arch_finish_z_mm"], source=f2_ev),
        ]
        require(out[1]["struct_mm"] > out[0]["struct_mm"], "区段高度非正")
        return span, out

    if allow_attic_upper and span == "三层板面~屋面层板面":
        require(view["storey_ids"] == ["F3"], "三层至屋面区段与所属楼层不符")
        out = []
        for sid in ("F3", "ATTIC"):
            floor = one((f for f in levels["floors"] if f["storey_id"] == sid), "标高楼层 " + sid)
            require(not floor["issues"] and floor["struct_top_z_mm"] is not None, sid + " 标高暂缓")
            val = floor["struct_top_z_mm"]
            evidence = one(
                (
                    t["source"]
                    for t in floor["sources"]["struct_top_z_mm"]
                    if t["source"]["frame_id"] == view["frame_id"]
                    and t["source"]["kind"] == "结构层高表"
                    and t["mm"] == val
                ),
                "同图结构层高表 " + sid,
            )
            require(close(float(evidence["text"]) * 1000, val), "标高原文与数值不符")
            out.append(
                dict(storey_id=sid, struct_mm=val, finish_mm=floor["arch_finish_z_mm"], source=evidence)
            )
        require(out[1]["struct_mm"] > out[0]["struct_mm"], "区段高度非正")
        return "三层板面~闷顶层板面", out

    nums = re.fullmatch(
        r"([首一二三四五六七八九十\d]+)层板面[~～至]([首一二三四五六七八九十\d]+)层板面",
        span,
    )
    if nums is None:
        raise ValueError("需明确的楼层板面区间，基顶、屋面或跨层另核")

    def _cn_to_int(tok: str) -> int:
        if tok.isdigit():
            return int(tok)
        if tok == "首":
            return 1
        if tok == "十":
            return 10
        if tok.startswith("十"):
            return 10 + FLOORS.index(tok[1]) + 1
        if "十" in tok:
            tens_c, ones_c = tok.split("十", 1)
            tens = FLOORS.index(tens_c) + 1
            return tens * 10 + (FLOORS.index(ones_c) + 1 if ones_c else 0)
        return FLOORS.index(tok) + 1

    indices = [_cn_to_int(c) for c in nums.groups()]
    require(indices[1] == indices[0] + 1 and view["storey_ids"] == [f"F{indices[0]}"], "区段与所属楼层不符")
    out = []
    for i in indices:
        floor = one((f for f in levels["floors"] if f["storey_id"] == f"F{i}"), "标高楼层")
        require(not floor["issues"] and floor["struct_top_z_mm"] is not None, "该层标高暂缓")
        val = floor["struct_top_z_mm"]
        evidence = one(
            (
                t["source"]
                for t in floor["sources"]["struct_top_z_mm"]
                if t["source"]["frame_id"] == view["frame_id"]
                and t["source"]["kind"] == "结构层高表"
                and t["mm"] == val
            ),
            "同图结构层高表",
        )
        require(close(float(evidence["text"]) * 1000, val), "标高原文与数值不符")
        out.append(
            dict(storey_id=f"F{i}", struct_mm=val, finish_mm=floor["arch_finish_z_mm"], source=evidence)
        )
    require(out[1]["struct_mm"] > out[0]["struct_mm"], "区段高度非正")
    return span, out


def _aux_intersections(grid, x, y, u, v):
    """在柱轮廓 [x,y,u,v] 内查找由已绑定主轴与未编号正交辅助轴组成的唯一交点。"""
    vert_axes = [a for a in grid["axes"] if a["direction"] == "竖" and a["pieces"]]
    horz_axes = [a for a in grid["axes"] if a["direction"] == "横" and a["pieces"]]
    hits = []
    for va in vert_axes:
        vx = (va["a_mm"][0] + va["b_mm"][0]) / 2
        if not (x < vx < u):
            continue
        for ha in horz_axes:
            hy = (ha["a_mm"][1] + ha["b_mm"][1]) / 2
            if not (y < hy < v):
                continue
            if va["status"] == "已绑定" and ha["status"] == "已绑定":
                continue
            va_label = va["label"] if va["status"] == "已绑定" else va["id"].split("/")[-1]
            ha_label = ha["label"] if ha["status"] == "已绑定" else ha["id"].split("/")[-1]
            hits.append(
                dict(
                    point_mm=[vx, hy],
                    labels=[va_label, ha_label],
                    axis_ids=[va["id"], ha["id"]],
                    auxiliary=True,
                )
            )
    return hits


def axes_for(grid, intersection):
    axes = []
    for key in intersection["axis_ids"]:
        a = one((v for v in grid["axes"] if v["id"] == key), "轴线")
        if a["status"] == "已绑定":
            bubbles = [b for b in grid["bubbles"] if b["axis_id"] == key and b["label"] == a["label"]]
            texts = [t["id"] for b in bubbles for t in b["texts"] if t["label"] == a["label"]]
            require(texts and a["pieces"], "缺少轴号或轴线原始对象")
            axes.append(dict(label=a["label"], line_id=a["pieces"][0]["id"], text_ids=texts))
        else:
            require(intersection.get("auxiliary") and a["pieces"], "未绑定轴线不得冒充主轴")
            axes.append(
                dict(
                    label=a["id"].split("/")[-1],
                    line_id=a["pieces"][0]["id"],
                    text_ids=[],
                    auxiliary=True,
                )
            )
    if not intersection.get("auxiliary"):
        require([a["label"] for a in axes] == intersection["labels"], "轴号顺序异常")
    return axes


def recognize(
    rows,
    grid,
    view,
    pair,
    levels,
    origin_labels,
    *,
    allow_aux_axes=False,
    allow_top_dim_fallback=False,
    allow_base_span=False,
    allow_attic_upper=False,
    wide_span_col=False,
):
    xy_ok = pair["xy_status"] == "通过" and (pair["ready_3d"] or (allow_base_span and pair["storey_id"] == "F1"))
    require(xy_ok and not grid["hold_reason"], "P07 或 P06 暂缓")
    matrix = pair["struct_to_global"]
    verify_transform(matrix)
    span, ends = levels_for_view(
        view, levels, allow_base_span=allow_base_span, allow_attic_upper=allow_attic_upper
    )
    origin = one((p for p in grid["intersections"] if p["labels"] == origin_labels), "题面原点")
    require(close(transform(matrix, origin["point_mm"]), [0, 0]), "轴网原点不符")
    profiles = [r for r in rows if r["layer"] == "COLU" and r["type"] == "LWPOLYLINE"]
    marks = [r for r in rows if r["layer"] == "柱集中标注" and MARK.fullmatch(r.get("text", ""))]
    dims = [r for r in rows if r["layer"] == "COLU_DIM" and r["type"] == "DIMENSION"]
    fallback_dims = (
        [r for r in rows if r["layer"] == "DIM" and r["type"] == "DIMENSION"]
        if allow_top_dim_fallback
        else None
    )
    found = []
    held = []
    for e in profiles:
        try:
            x, y, u, v = rectangle(e)
            mid = centre([x, y, u, v])
            require(180 <= min(u - x, v - y) and max(u - x, v - y) <= 1800, "柱截面尺寸超出本版筛选范围")
            label = nearest(mid, marks, anchor, MAX_LABEL_MM, "柱集中标注")
            require(
                nearest(anchor(label), profiles, lambda t: centre(t["bbox_mm"]), MAX_LABEL_MM, "反查轮廓")
                is e,
                "标注与轮廓非互为最近",
            )
            raw_title_span = view["title"].split("墙柱")[0]
            span_aliases = (raw_title_span,) if (allow_attic_upper and raw_title_span != span) else ()
            table = column_table(rows, label["text"], span, wide_span_col=wide_span_col, span_aliases=span_aliases)
            require(close([u - x, v - y], table["size_mm"]), "平面截面与柱表不符")
            named_hits = [
                q for q in grid["intersections"] if x < q["point_mm"][0] < u and y < q["point_mm"][1] < v
            ]
            if named_hits:
                cross = one(named_hits, "柱内已命名轴交点")
            elif allow_aux_axes:
                cross = one(_aux_intersections(grid, x, y, u, v), "柱内辅助轴交点")
            else:
                cross = one(named_hits, "柱内已命名轴交点")
            ax, ay = cross["point_mm"]
            mirror_segs = (
                [
                    ([x, v], [ax, v]),
                    ([ax, v], [u, v]),
                    ([u, y], [u, ay]),
                    ([u, ay], [u, v]),
                ]
                if allow_top_dim_fallback
                else None
            )
            edges = dimensions(
                dims,
                [([x, y], [ax, y]), ([ax, y], [u, y]), ([x, y], [x, ay]), ([x, ay], [x, v])],
                "轴边标注",
                fallback_rows=fallback_dims,
                mirror_segments=mirror_segs,
            )
            offsets = [round(k, 6) for k in [x - ax, u - ax, y - ay, v - ay]]
            require(close([abs(k) for k in offsets], [d["mm"] for d in edges]), "轴边标注与柱边冲突")
            center_offset = [round(mid[0] - ax, 6), round(mid[1] - ay, 6)]
            ring = [transform(matrix, q) for q in e["paths_mm"][0]]
            warnings = []
            if cross.get("auxiliary"):
                warnings.append("使用未编号辅助轴交点 " + "/".join(cross["labels"]) + "，四向边距标注已闭合")
            if any(d.get("layer") == "DIM" or d.get("mirrored") for d in edges):
                warnings.append("部分轴边标注位于 DIM 层或柱顶/右边，已与原图轮廓逐边闭合")
            if allow_base_span and pair["storey_id"] == "F1":
                warnings.append("首层无结构楼板，柱底取基顶 -800 mm，柱顶取二层结构板面 3800 mm")
            record = dict(
                element_id="-".join([pair["storey_id"], label["text"], *cross["labels"], e["handle"]]),
                category="column",
                ifc_class="IfcColumn",
                predefined_type="COLUMN",
                unit="mm",
                storey_id=pair["storey_id"],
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
                provenance=dict(
                    file=e["file"],
                    handle=e["handle"],
                    insert_path=e["insert_path"],
                    view_id=pair["structure"],
                    source_type="explicit_drawing",
                    profile_id=e["id"],
                    sheet=view["sheet_number"],
                    title_id=view["source"]["id"],
                    label_id=label["id"],
                    table=table,
                    edges=edges,
                    axes=axes_for(grid, cross),
                    origin=axes_for(grid, origin),
                    levels=ends,
                ),
            )
            found.append(record)
        except ValueError as exc:
            held.append(dict(id=e["id"], bounds_mm=e["bbox_mm"], reason=str(exc)))
    found.sort(key=lambda e: (-math.hypot(*e["offset_mm"]), e["element_id"]))
    return found, held
