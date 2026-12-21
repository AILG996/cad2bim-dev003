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
        and np.allclose(m[:2, :2], np.eye(2), atol=1e-8, rtol=0),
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


def dimensions(rows, segments, name):
    """按标注的两个尺寸界线原点匹配实际边段，读取显示的毫米值。"""
    matches = []
    for start, end in segments:

        def fits(e):
            pts = e["definition_points_mm"]
            a, b = pts["defpoint2"][:2], pts["defpoint3"][:2]
            return (close(a, start) and close(b, end)) or (close(b, start) and close(a, end))

        e = one((d for d in rows if fits(d)), name)
        value = float(e["text"])
        require(math.isfinite(value) and value > 0, name + " 非正尺寸")
        matches.append(dict(id=e["id"], mm=value))
    return matches


def column_table(rows, mark, span):
    text = [r for r in rows if r["layer"] == "柱表文字" and r["type"] == "TEXT"]
    label = one((r for r in text if r["text"] == mark), "柱表编号 " + mark)
    lx, ly = anchor(label)
    panels = [r for r in rows if r["layer"] == "柱截面轮廓" and 0 < centre(r["bbox_mm"])[1] - ly < 3500]
    panel = nearest([lx, ly], panels, lambda r: centre(r["bbox_mm"]), 3500, "截面详图")
    x, y, u, v = rectangle(panel)
    # 同一详图可能覆盖 KZ4、KZ4a 两个编号，只有同一编号行及同列标高有效。
    require(x - 1100 <= lx <= u + 1100, "柱号不在详图列内")
    z = one(
        (r for r in text if r["text"] == span and 0 < ly - anchor(r)[1] < 1500 and x <= anchor(r)[0] <= u),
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


def levels_for_view(view, levels):
    span = view["title"].split("墙柱")[0]
    nums = re.fullmatch(r"([一二三四五六七八九1-9])层板面[~～]([一二三四五六七八九1-9])层板面", span)
    if nums is None:
        raise ValueError("需明确的楼层板面区间，基顶、屋面或跨层另核")
    indices = [int(c) if c.isdigit() else FLOORS.index(c) + 1 for c in nums.groups()]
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


def axes_for(grid, intersection):
    axes = []
    for key in intersection["axis_ids"]:
        a = one((v for v in grid["axes"] if v["id"] == key and v["status"] == "已绑定"), "轴号")
        bubbles = [b for b in grid["bubbles"] if b["axis_id"] == key and b["label"] == a["label"]]
        texts = [t["id"] for b in bubbles for t in b["texts"] if t["label"] == a["label"]]
        require(texts and a["pieces"], "缺少轴号或轴线原始对象")
        axes.append(dict(label=a["label"], line_id=a["pieces"][0]["id"], text_ids=texts))
    require([a["label"] for a in axes] == intersection["labels"], "轴号顺序异常")
    return axes


def recognize(rows, grid, view, pair, levels, origin_labels):
    require(pair["ready_3d"] and pair["xy_status"] == "通过" and not grid["hold_reason"], "P07 或 P06 暂缓")
    matrix = pair["struct_to_global"]
    verify_transform(matrix)
    span, ends = levels_for_view(view, levels)
    origin = one((p for p in grid["intersections"] if p["labels"] == origin_labels), "题面原点")
    require(close(transform(matrix, origin["point_mm"]), [0, 0]), "轴网原点不符")
    profiles = [r for r in rows if r["layer"] == "COLU" and r["type"] == "LWPOLYLINE"]
    marks = [r for r in rows if r["layer"] == "柱集中标注" and MARK.fullmatch(r.get("text", ""))]
    dims = [r for r in rows if r["layer"] == "COLU_DIM" and r["type"] == "DIMENSION"]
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
            table = column_table(rows, label["text"], span)
            require(close([u - x, v - y], table["size_mm"]), "平面截面与柱表不符")
            cross = one(
                (q for q in grid["intersections"] if x < q["point_mm"][0] < u and y < q["point_mm"][1] < v),
                "柱内已命名轴交点",
            )
            ax, ay = cross["point_mm"]
            edges = dimensions(
                dims, [([x, y], [ax, y]), ([ax, y], [u, y]), ([x, y], [x, ay]), ([x, ay], [x, v])], "轴边标注"
            )
            offsets = [round(k, 6) for k in [x - ax, u - ax, y - ay, v - ay]]
            require(close([abs(k) for k in offsets], [d["mm"] for d in edges]), "轴边标注与柱边冲突")
            center_offset = [round(mid[0] - ax, 6), round(mid[1] - ay, 6)]
            ring = [transform(matrix, q) for q in e["paths_mm"][0]]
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
                warnings=[],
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
