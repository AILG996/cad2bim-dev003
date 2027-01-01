"""P14 墙边筛选与测厚。交付原始双线、公共段、中线和独立的待核清单。"""

import argparse
from collections import Counter
from datetime import datetime
from math import dist
from pathlib import Path
import re
import sys
import webbrowser

import ezdxf
from shapely import LineString, Polygon, STRtree, box
from cad2bim.geo.column_sections import close, one, require, transform, verify_transform
from cad2bim.geo.column_audit import axis_point, text_of, original
from cad2bim.geo.framing_audit import raw_path
from cad2bim.geo.subroof_sources import inputs
from cad2bim.geo.wall_edges import TOL_MM, measure_pair, search
from cad2bim.geo.wall_adapters import (
    extract_wall_layer_lines,
    filter_parallel_wall_pairs,
    parse_wall_thickness_rules,
)
from cad2bim.p02 import dump, embedded, load


def note_widths(rows, doc):
    start = one(
        (e for e in rows if "未注明的墙体厚度" in e.get("text", "")), "墙厚说明"
    )
    x, y = start["at"]
    words = sorted(
        (
            e
            for e in rows
            if e["type"] == "TEXT"
            and e["insert_path"] == start["insert_path"]
            and abs(e["at"][1] - y) <= TOL_MM
            and x <= e["at"][0]
        ),
        key=lambda e: e["at"][0],
    )
    text = "".join(e["text"] for e in words)
    match = re.search(r"未注明的墙体厚度为(\d+)[，,]窄的为(\d+)", text)
    if match is None:
        raise ValueError("墙厚说明不完整")
    evidence = []
    for e in words:
        require(text_of(doc, e["id"]) == e["text"].strip(), "墙厚原文不一致")
        evidence.append(dict(id=e["id"], text=e["text"]))
        if sum(len(t["text"]) for t in evidence) >= match.end():
            break
    return dict(widths_mm=[int(w) for w in match.groups()], words=evidence)


def brick_zones(rows, doc, origin):
    zones = []
    for e in rows:
        if e["type"] != "HATCH" or e["insert_path"] or len(e["paths"]) != 1:
            continue
        hatch = doc.entitydb[e["handle"]]
        if hatch.dxftype() != "HATCH" or not re.search(
            "砖|砌块|BRICK", hatch.dxf.pattern_name, re.I
        ):
            continue
        shape = Polygon(e["paths"][0])
        require(shape.is_valid and shape.area > 0, "砖填充不闭合 " + e["id"])
        boundary = hatch.paths[0]
        if hasattr(boundary, "vertices"):
            require(
                all(abs(t[2]) < 1e-12 for t in boundary.vertices), "不支持弧形砖填充"
            )
            pts = boundary.vertices
        else:
            require(
                all(type(t).__name__ == "LineEdge" for t in boundary.edges),
                "不支持曲线砖填充",
            )
            pts = [t.start for t in boundary.edges]
        direct = Polygon(
            [(round(t[0] - origin[0], 6), round(t[1] - origin[1], 6)) for t in pts]
        )
        require(
            direct.is_valid and shape.symmetric_difference(direct).area < 0.01,
            "砖填充原图不符 " + e["id"],
        )
        zones.append((e["id"], shape))
    require(zones, "缺少独立的砖墙填充")
    return zones


def classify(layer, kind, on_brick, at_column):
    if kind == "DIMENSION" or re.search(
        r"DIM|标注|尺寸|TEXT|SYMB|GRID|ANNO|轴线", layer, re.I
    ):
        return "尺寸或注释"
    if at_column:
        return "P11 柱边"
    if re.search(r"COLS?|柱边|柱线", layer, re.I):
        return "柱图层待核"
    if re.search(
        "STONE|PRHT|EQPM|EQUIP|D&W|STRS|幕墙|CURTWALL|装饰|饰面|家具|厨卫|阴影|填充",
        layer,
        re.I,
    ):
        return "非墙构造"
    if on_brick or re.search("WALL|墙", layer, re.I):
        return "候选"
    return "缺少墙体证据"


def select_edges(rows, columns, zones, doc, origin):
    candidates = []
    excluded = []
    context = []
    counts: Counter[str] = Counter()
    boundaries = [shape.boundary.buffer(TOL_MM) for _, shape in zones]
    tree = STRtree(boundaries)
    col_borders = [poly.boundary.buffer(TOL_MM) for _, poly in columns]
    col_tree = STRtree(col_borders)
    for e in rows:
        kind = e["type"]
        if kind == "DIMENSION":
            if e["insert_path"]:
                continue
            obj = doc.entitydb[e["handle"]]
            require(obj.dxftype() == "DIMENSION", "标注图元有误")
            paths = [
                [
                    [round(pt.x - origin[0], 6), round(pt.y - origin[1], 6)]
                    for pt in (s.dxf.start, s.dxf.end)
                ]
                for s in obj.virtual_entities()
                if s.dxftype() == "LINE"
            ]
            if paths:
                excluded.append(
                    dict(
                        id=e["id"],
                        layer=e["layer"],
                        kind=kind,
                        reason="尺寸或注释",
                        paths=paths,
                        text=e.get("text", ""),
                        at=e["at"],
                    )
                )
            continue
        if kind not in ("LINE", "LWPOLYLINE"):
            continue
        for path_no, path in enumerate(e["paths"]):
            if len(path) < 2:
                continue
            context.append(path)
            for index, (a, b) in enumerate(zip(path, path[1:])):
                if dist(a, b) <= 1e-6:
                    counts["零长线"] += 1
                    continue
                line = LineString([a, b])
                on_brick = any(
                    boundaries[k].intersection(line).length >= 99.99
                    for k in tree.query(line)
                )
                match = [
                    columns[k][0]
                    for k in col_tree.query(line)
                    if col_borders[k].covers(line)
                ]
                role = classify(e["layer"], kind, on_brick, bool(match))
                key = e["id"] if kind == "LINE" else f"{e['id']}:{path_no}:{index}"
                row = dict(
                    id=key,
                    source=e["id"],
                    kind=kind,
                    layer=e["layer"],
                    index=index,
                    xy_mm=[a, b],
                )
                if role == "候选":
                    entity, _ = original(doc, e["id"])
                    if entity.dxftype() == "LWPOLYLINE" and entity.has_arc:
                        excluded.append(dict(row, reason="含弧线段待核"))
                        continue
                    direct = raw_path(doc, e["id"], origin)
                    raw_index = len(direct) - 2 - index if e.get("reversed") else index
                    row.update(raw_index=raw_index, reversed=bool(e.get("reversed")))
                    ends = direct[raw_index : raw_index + 2]
                    require(
                        path_no == 0
                        and len(ends) == 2
                        and close(ends[::-1] if row["reversed"] else ends, [a, b]),
                        "原图墙边不一致 " + key,
                    )
                    candidates.append(row)
                elif role in ("P11 柱边", "柱图层待核", "尺寸或注释") and (
                    match or "柱" in role or on_brick
                ):
                    excluded.append(dict(row, reason=role, columns=match))
                else:
                    counts[role] += 1
    return candidates, excluded, context, dict(counts)


def demos():
    a = [[0, 0], [4000, 0]]
    b = [[1000, 200], [5000, 200]]
    c = [[0, 0], [3000, 4000]]
    d = [[-160, 120], [2840, 4120]]
    rows = []
    for title, first, second in [
        ("部分重合", a, b),
        ("端点反转", a[::-1], b[::-1]),
        ("斜平行线", c, d),
        ("完全错开", a, [[4500, 200], [6500, 200]]),
        ("相交", a, [[800, -800], [3000, 800]]),
        ("零长", a, [[2000, 200], [2000, 200]]),
    ]:
        rows.append(
            dict(
                title=title,
                segments=[first, second],
                result=measure_pair(first, second),
            )
        )
    require(
        rows[0]["result"] == rows[1]["result"]
        and rows[0]["result"]["centerline_mm"] == [[1000, 100], [4000, 100]]
        and rows[2]["result"]["thickness_mm"] == 200
        and not any(e["result"] for e in rows[3:]),
        "手算样例不符",
    )
    return rows


def pending_columns(ds, p11, ctx):
    """未获放行的结构柱只作风险区。绝不据此猜测墙端位置。"""
    pair = one((q for q in ds.fr["pairs"] if q["pair_id"] == ctx["pair"]), "墙柱配准")
    matrix = pair["struct_to_global"]
    verify_transform(matrix)
    pending = load(p11 / "held.json")
    require(len(pending) == load(p11 / "report.json")["held"], "P11 待核柱清单不符")
    result = []
    for col in pending:
        b = col["bounds_mm"]
        shape = box(*transform(matrix, b[:2]), *transform(matrix, b[2:]))
        require(shape.is_valid and shape.area > 0, "待核柱边界无效")
        result.append((col["id"], shape))
    return result


def reserve(rows, unknown):
    confirmed = []
    deferred = []
    for row in rows:
        band = Polygon(row["profile_mm"])
        hits = [
            k for k, poly in unknown if band.intersection(poly).area > TOL_MM * TOL_MM
        ]
        if hits:
            deferred.append(dict(row, reason="与 P11 待核柱重叠", pending=hits))
        else:
            confirmed.append(row)
    return confirmed, deferred


def process(p11, root=Path("artifacts"), *, allow_xy_only=False, allow_adapted_enclosure=False):
    p11 = p11.resolve()
    ds, cols = inputs(p11, allow_xy_only=allow_xy_only)
    report = Path(load(p11 / "report.json")["p07_report"])
    view_id = load(p11 / "report.json")["view_id"]
    rows, ctx = ds.view(ds.fr["views"][view_id]["title"], "architecture")
    require(ctx["pair"] == load(p11 / "report.json")["pair_id"], "同层柱图串批")
    doc = ezdxf.readfile(ds.source / "input/architecture.dxf")
    origin = axis_point(doc, ctx["axes"])
    columns = [(c["element_id"], Polygon(c["profile_mm"])) for c in cols]
    if allow_adapted_enclosure:
        # 优先尝试说明文本在当前图或全建筑图集中解析多句式墙厚规则
        settings = parse_wall_thickness_rules(rows, doc)
        if not settings["widths_mm"]:
            arch_all = load(ds.roots["p04"] / "architecture/flat_geometry.json")
            settings = parse_wall_thickness_rules(arch_all, doc)
        try:
            zones = brick_zones(rows, doc, origin)
        except ValueError:
            zones = []
        if zones and settings["widths_mm"]:
            edges, excluded, context, counts = select_edges(rows, columns, zones, doc, origin)
            good, held, rejected = search(edges, columns, zones, settings["widths_mm"])
        else:
            edges = extract_wall_layer_lines(rows)
            excluded = []
            context = [e["xy_mm"] for e in edges]
            counts = {"no_brick_hatch_fallback": len(edges)}
            good = filter_parallel_wall_pairs(
                edges,
                columns,
                allowed_widths_mm=settings["widths_mm"],
            )
            held, rejected = [], []
    else:
        settings = note_widths(rows, doc)
        zones = brick_zones(rows, doc, origin)
        edges, excluded, context, counts = select_edges(rows, columns, zones, doc, origin)
        good, held, rejected = search(edges, columns, zones, settings["widths_mm"])
    pending = pending_columns(ds, p11, ctx)
    good, unclear = reserve(good, pending)
    held.extend(unclear)
    require(good, "未找到有原图支持的双线墙")
    run = (
        root.resolve()
        / "p14"
        / ds.key.split(":")[0]
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    require(
        run.resolve() == run
        and not any(
            run.is_relative_to(t)
            for t in (
                p11,
                ds.p1,
                report.parent,
                *(p.parent for p in ds.roots.values()),
                Path("data").resolve(),
            )
        ),
        "输出与输入冲突",
    )
    run.mkdir(parents=True)
    meta = dict(
        version="P14.1",
        unit="mm",
        case_key=ds.key,
        storey_id=ds.sid,
        run_id=run.name,
        p11=str(p11),
        p07=str(report),
        frame=ctx,
        origin_mm=origin,
        sha256=ds.hashes,
        settings=settings,
    )
    index = {e["id"]: e for e in edges}
    used = {key for t in good for s in [t, *t.get("aliases", [])] for key in s["edges"]}
    dump(
        run / "wall_edge_pairs.json",
        dict(meta, pairs=good, sources={k: index[k] for k in sorted(used)}),
    )
    dump(
        run / "held.json",
        dict(meta, pairs=held, unpaired=[e for e in edges if e["id"] not in used]),
    )
    dump(
        run / "rejected.json",
        dict(meta, pairs=rejected, excluded=excluded, background_counts=counts),
    )
    detail = dict(
        edges=edges,
        excluded=excluded,
        context=context,
        pending=[dict(id=k, ring=list(poly.exterior.coords)) for k, poly in pending],
        columns=[dict(id=k, ring=list(poly.exterior.coords)) for k, poly in columns],
        zones=[dict(id=k, ring=list(poly.exterior.coords)) for k, poly in zones],
    )
    dump(run / "drawing.json", detail)
    demo = demos()
    dump(run / "demo.json", demo)
    summary = dict(
        meta,
        pending_column_pairs=len(unclear),
        accepted=len(good),
        held=len(held),
        rejected=len(rejected),
        edge_count=len(edges),
        widths=dict(Counter(str(round(q["thickness_mm"], 2)) for q in good)),
        cuts=sum(bool(t["cuts"]) for t in good),
        column_edges=sum(e["reason"] == "P11 柱边" for e in excluded),
        dimensions=sum(e["kind"] == "DIMENSION" for e in excluded),
        ok=True,
    )
    web = dict(
        detail, report=summary, pairs=good, held=held, rejected=rejected, demo=demo
    )
    template = Path(__file__).with_suffix(".html").read_text("utf8")
    (run / "index.html").write_text(template.replace("/*DATA*/", embedded(web)), "utf8")
    dump(run / "report.json", summary)
    return run, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p11", type=Path)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    try:
        folder = args.p11 or max(
            (
                p.parent
                for p in Path("artifacts/p11").glob("*/*/report.json")
                if load(p).get("ok")
            ),
            key=lambda p: p.name,
        )
        run, status = process(folder, args.root)
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        RuntimeError,
        OSError,
        ezdxf.DXFError,
    ) as exc:
        print("P14 暂缓", exc, file=sys.stderr)
        return 2
    print(
        "P14",
        status["case_key"],
        "通过",
        status["accepted"],
        "待核",
        status["held"],
        run / "index.html",
    )
    if args.open:
        webbrowser.open((run / "index.html").as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
