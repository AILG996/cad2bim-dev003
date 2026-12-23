"""P13 输入只从已核准的 P11 批次及其关联的原图读取。"""

from collections import defaultdict
from math import dist
from pathlib import Path
import re

import ezdxf
from shapely import LineString, Point, Polygon
from cad2bim.p02 import load
from cad2bim.geo.column_sections import (
    axes_for,
    close,
    one,
    require,
    transform,
    verify_transform,
)
from cad2bim.geo.column_audit import axis_point, text_of
from cad2bim.geo.framing_audit import raw_path, reference
from cad2bim.geo.framing_sources import DrawingSet
from cad2bim.geo.subroof import facets, foundation, roof


def inputs(folder, *, allow_xy_only=False):
    r = load(folder / "report.json")
    require(
        r["version"] == "P11.1"
        and r["ok"]
        and r["run_id"] == folder.name
        and r["unit"] == "mm",
        "P11 批次不符",
    )
    ds = DrawingSet(Path(r["p07_report"]), r["case_id"], r["storey_id"], allow_xy_only=allow_xy_only)
    cols = load(folder / "batch/parts_columns.json")["elements"]
    checks = load(folder / "batch/edge_checks.json")
    require(
        ds.hashes["struct_dxf"] == r["sha256"]
        and cols == load(Path(r["batch"]["p08"]) / "canonical_elements.json")
        and len(cols) == len(checks) == r["accepted"]
        and len(cols) >= 3
        and all(
            c["element_id"] == t["element_id"] and t["max_error_mm"] <= 0.01
            for c, t in zip(cols, checks)
        ),
        "P11 柱位未放行",
    )
    pair = one(
        (
            p
            for p in ds.fr["pairs"]
            if p["pair_id"] == r["pair_id"] and p["structure"] == r["view_id"]
        ),
        "柱图",
    )
    require(
        pair["xy_status"] == "通过" and (pair["ready_3d"] or (allow_xy_only and r["storey_id"] == "F1")),
        "P07 柱图暂缓",
    )
    for role in ("structure", "architecture"):
        path = ds.roots["p04"] / role / "flat_geometry.json"
        index = load(ds.roots["p05"] / role / "views.json")
        require(
            index["case_key"] == ds.key
            and index["unit"] == "mm"
            and index["p04_run"] == ds.fr["p04_run"]
            and Path(index["source"]).resolve() == path.resolve(),
            "P05 来源不符",
        )
        ds.cache[role] = load(path)
    return ds, cols


def frame(rows, view):
    a, b, c, d = view["bbox_mm"]
    require(not view.get("exclusion") and not view.get("hold_reason"), "视图被排除")
    return [
        e
        for e in rows
        if a <= e["bbox_mm"][0] <= e["bbox_mm"][2] <= c
        and b <= e["bbox_mm"][1] <= e["bbox_mm"][3] <= d
        and not close(e["bbox_mm"], view["bbox_mm"])
    ]


def raft_level(rows):
    row = one((e for e in rows if "筏板顶面标高" in e.get("text", "")), "筏板标高说明")
    x, y = row["bbox_mm"][:2]
    h = row["height_mm"]
    note = one(
        (
            e
            for e in rows
            if re.fullmatch(r"[+-]?\d+(?:\.\d+)?m", e.get("text", ""))
            and abs(e["bbox_mm"][1] - y) < h / 2
            and 0 < e["bbox_mm"][0] - x < 24 * h
        ),
        "同行顶标高",
    )
    return round(float(note["text"][:-1]) * 1000, 6), row, note


def raft(ds, cols, doc):
    views = load(ds.roots["p05"] / "structure/views.json")["views"]
    plan = one((v for v in views if "基础平面" in v["title"]), "基础平面")
    detail = one((v for v in views if "筏板基础说明" in v["title"]), "筏板说明")
    rows = frame(ds.cache["structure"], plan)
    top, rule, note = raft_level(frame(ds.cache["structure"], detail))
    thick = one(
        (e for e in rows if re.search(r"筏板厚度为\d+mm", e.get("text", ""))),
        "筏板默认厚度",
    )
    for e in [rule, note, thick]:
        require(text_of(doc, e["id"]) == e["text"].strip(), "筏板原文不符")
    depth = int(thick["text"].split("筏板厚度为")[1].split("mm")[0])
    # 基础图未编入 P06 楼层，以 P11 原点轴所属的同一块定义匹配新实例。
    template = cols[0]["provenance"]["origin"]
    prefix = one(
        (
            e["insert_path"][0]
            for e in rows
            if e["handle"] == template[0]["line_id"].split("/")[-1]
            and len(e["insert_path"]) == 1
        ),
        "基础轴块",
    )

    def remap(axes):
        return [
            dict(
                label=ax["label"],
                line_id=prefix + "/" + ax["line_id"].split("/", 1)[1],
                text_ids=[prefix + "/" + k.split("/", 1)[1] for k in ax["text_ids"]],
            )
            for ax in axes
        ]

    origin = axis_point(doc, remap(template))
    for col in cols:
        pos = axis_point(doc, remap(col["provenance"]["axes"]))
        require(
            close([a - b for a, b in zip(pos, origin)], col["axis_point_mm"]),
            "轴距与 P11 不符",
        )
    candidates = []
    for e in rows:
        if e["type"] == "LWPOLYLINE" and e.get("closed") and not e["insert_path"]:
            polygon = Polygon(
                [
                    [round(x - origin[0], 6), round(y - origin[1], 6)]
                    for x, y, *_ in e["paths_mm"][0]
                ]
            )
            if polygon.is_valid and all(
                polygon.covers(Polygon(c["profile_mm"])) for c in cols
            ):
                candidates.append((e, polygon))
    ent, shape = one(candidates, "覆盖全部已核柱位的独立基础轮廓")
    outline = raw_path(doc, ent["id"], origin)
    require(
        shape.symmetric_difference(Polygon(outline)).area < 0.01, "原图筏板轮廓不一致"
    )
    ctx = dict(
        sid="BASE",
        sheet=plan["sheet_number"],
        view=plan["view_id"],
        z_source=dict(
            sheet=detail["sheet_number"],
            note=rule["id"],
            level=note["id"],
            depth=thick["id"],
        ),
    )
    items = foundation([(shape, depth, ent["id"])], top - depth, ctx)
    items[0]["provenance"].update(
        axes=remap(template), columns=[c["element_id"] for c in cols]
    )
    items[0]["warnings"] = ["采用图示默认厚度，局部加厚与附属构造待人工确认"]
    return (
        items,
        [reference(items[0], outline, top, depth)],
        dict(
            **ctx,
            origin_mm=origin,
            columns=[c["axis_point_mm"] for c in cols],
            texts=[e["text"] for e in (rule, note, thick)],
        ),
    )


def roof_view(ds, pair, role, doc):
    vid = pair[role]
    v = ds.fr["views"][vid]
    matrix = pair["struct_to_global" if role == "structure" else "arch_to_global"]
    verify_transform(matrix)
    grids = load(ds.roots["p06"] / role / "grids.json")
    require(
        grids["p05_run"] == ds.fr["p05_run"]
        and grids["case_key"] == ds.key
        and grids["unit"] == "mm"
        and grids["p04_run"] == ds.fr["p04_run"],
        "屋面轴网来源不符",
    )
    grid = one(
        (t for t in grids["views"] if t["view_id"] == vid and not t["hold_reason"]),
        "屋面轴网",
    )
    require(
        v["bbox_mm"] == grid["bbox_mm"] and grid["title"] == v["title"], "屋面图框不符"
    )
    cross = one(
        (t for t in grid["intersections"] if t["labels"] == ds.spec["origin_axes"]),
        "屋面原点",
    )
    axes = axes_for(grid, cross)
    origin = axis_point(doc, axes)
    require(close(transform(matrix, origin), [0, 0]), "屋面原点与 P07 不一致")
    rows = [
        dict(e, xy=[transform(matrix, q) for q in e["paths_mm"][0]])
        for e in frame(ds.cache[role], v)
        if e["paths_mm"]
    ]
    return rows, dict(view=vid, sheet=v["sheet_number"], axes=axes, origin_mm=origin)


def common_edges(arch, struct):
    """用两张图完全重合的成组直线识别棱线，图层仅用于分组。"""

    def groups(rows):
        result: defaultdict[str, dict] = defaultdict(dict)
        for e in rows:
            if e["type"] == "LINE":
                key = tuple(sorted(tuple(round(x, 3) for x in q) for q in e["xy"]))
                result[e["layer"]].setdefault(key, []).append(e["id"])
        return result

    candidates = []
    for first in groups(arch).values():
        for second in groups(struct).values():
            shared = sorted(first.keys() & second.keys())
            if len(shared) < 7:
                continue
            try:
                facets(shared)
            except ValueError:
                continue
            candidates.append(
                [
                    dict(
                        xy=k,
                        arch_id=one(first[k], "建筑线"),
                        id=one(second[k], "结构线"),
                    )
                    for k in shared
                ]
            )
    return one(candidates, "双图闭合屋脊檐口网络")


def markers(rows, lines):
    """从两条对称的斜线交点取标高尖端，排除檐外天沟及无关文字。"""
    arms = defaultdict(list)
    for e in rows:
        if e["type"] != "LINE":
            continue
        a, b = sorted(e["xy"], key=lambda p: p[1])
        if 50 <= b[1] - a[1] <= 400 and abs(abs(b[0] - a[0]) - (b[1] - a[1])) < 0.01:
            arms[tuple(a)].append((b, e["id"]))
    controls = []
    for tip, pair in arms.items():
        if len(pair) != 2 or not any(
            LineString(e["xy"]).distance(Point(tip)) < 0.01 for e in lines
        ):
            continue
        (left, first), (right, second) = sorted(pair)
        if abs(left[1] - right[1]) > 0.01 or not left[0] < tip[0] < right[0]:
            continue
        texts = [
            e
            for e in rows
            if re.fullmatch(r"[+-]?\d+\.\d{2,3}", e.get("text", ""))
            and 0 < e["xy"][0][1] - left[1] < 100
            and 0 <= e["xy"][0][0] - left[0] < 100
        ]
        if not texts:
            continue
        e = one(texts, "尖端标高")
        controls.append(
            dict(
                xy_mm=tip,
                z_mm=round(float(e["text"]) * 1000, 6),
                id=e["id"],
                arms=[first, second],
            )
        )
    require(len({e["z_mm"] for e in controls}) >= 3, "缺少独立屋脊复核点")
    return controls


def pitched(ds, doc):
    pair = one(
        (
            p
            for p in ds.fr["pairs"]
            if "屋面层结构平面" in ds.fr["views"][p["structure"]]["title"]
        ),
        "屋面配对",
    )
    require(pair["xy_status"] == "通过", "屋面平面配准暂缓")
    archdoc = ezdxf.readfile(ds.source / "input/architecture.dxf")
    arch, ac = roof_view(ds, pair, "architecture", archdoc)
    struct, sc = roof_view(ds, pair, "structure", doc)
    lines = common_edges(arch, struct)
    for line in lines:
        for src, ctx, key in [(archdoc, ac, "arch_id"), (doc, sc, "id")]:
            pts = raw_path(src, line[key], ctx["origin_mm"])
            require(close(sorted(pts), line["xy"]), "双图复量不一致")
    controls = markers(arch, lines)
    for c in controls:
        require(
            abs(float(text_of(archdoc, c["id"])) * 1000 - c["z_mm"]) < 0.01
            and all(
                min(dist(c["xy_mm"], q) for q in raw_path(archdoc, k, ac["origin_mm"]))
                < 0.01
                for k in c["arms"]
            ),
            "标高引线与原图不符",
        )
    cover, _ = facets([e["xy"] for e in lines])
    labels = [
        e
        for e in struct
        if re.fullmatch(r"h=\d+", e.get("text", ""))
        and cover.contains(Point(e["xy"][0]))
    ]
    depth = one({int(text_of(doc, e["id"])[2:]) for e in labels}, "屋面板厚")
    holes = []
    for e in struct:
        if (
            e["type"] != "LWPOLYLINE"
            or not e.get("closed")
            or not cover.contains(Polygon(e["xy"]))
        ):
            continue
        if any(
            t["type"] == "LWPOLYLINE"
            and not t.get("closed")
            and len(t["xy"]) >= 3
            and close(t["bbox_mm"], e["bbox_mm"])
            for t in struct
        ):
            require(
                close(raw_path(doc, e["id"], sc["origin_mm"]), e["xy"]),
                "洞口原图不一致",
            )
            holes.append(e)
    ctx = dict(
        sid=pair["storey_id"],
        sheet=sc["sheet"],
        view=sc["view"],
        z_source=dict(
            architecture=ac["view"],
            controls=[c["id"] for c in controls],
            thickness=[t["id"] for t in labels],
        ),
    )
    items, refs, diag = roof(
        lines, controls, [Polygon(e["xy"]) for e in holes], depth, ctx
    )
    for row in items:
        row["warnings"] = [
            "P07 仅使用 XY，局部控点求 Z。竖厚取图中 h，待核板厚方向与各片适用范围"
        ]
        row["provenance"]["holes"] = [
            e["id"]
            for e in holes
            if Polygon(row["profile_mm"]).contains(Polygon(e["xy"]))
        ]
    diag.update(
        architecture=ac,
        structure=sc,
        lines=lines,
        thickness_ids=[e["id"] for e in labels],
        hole_ids=[e["id"] for e in holes],
        pair=pair["pair_id"],
        ready_3d=pair["ready_3d"],
    )
    return items, refs, diag
