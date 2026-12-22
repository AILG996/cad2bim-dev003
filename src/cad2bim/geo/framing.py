"""P12 横竖框架梁支座分跨与楼板闭环。计算域为题面全局毫米。"""

import math
import re
from shapely import LineString, Point, Polygon, box, set_precision
from shapely.ops import polygonize, unary_union
from cad2bim.geo.column_sections import one, require

EPS = 0.01
SPEC = r"([1-9]\d{1,3})\s*[xX×]\s*([1-9]\d{1,3})"


def section(text):
    m = re.fullmatch(SPEC, text.strip())
    if not m:
        return None
    w, h = map(int, m.groups())
    return (w, h) if 100 <= w <= 1200 and 150 <= h <= 3000 else None


def beam_mark(text):
    m = re.fullmatch(r"(KL\d+)\((\d+)([AB]?)\)\s*(.+)", text.strip())
    if m and section(m[4]) and int(m[2]) > 0:
        return m[1], int(m[2]), m[3], section(m[4])
    return None


def ring(coords):
    return [[round(x, 6), round(y, 6)] for x, y in coords]


def part(eid, category, poly, top_mm, depth_mm, ctx, source, **extra):
    require(
        poly.geom_type == "Polygon" and poly.is_valid and poly.area > 0 and depth_mm > 0, "轮廓或高度无效"
    )
    trail = source.split("/")
    row = dict(
        element_id=eid,
        category=category,
        ifc_class="IfcBeam" if category == "beam" else "IfcSlab",
        predefined_type="BEAM" if category == "beam" else "FLOOR",
        unit="mm",
        storey_id=ctx["sid"],
        geometry_type="vertical_extrusion",
        profile_mm=ring(poly.exterior.coords),
        holes_mm=[ring(h.coords) for h in poly.interiors],
        z_bottom_mm=top_mm - depth_mm,
        z_top_mm=top_mm,
        host_id=None,
        parent_id=None,
        confidence=1.0,
        warnings=[],
        provenance=dict(
            file=ctx.get("file", "structure.dxf"),
            handle=trail[-1],
            insert_path=trail[:-1],
            source_type="computed",
            view_id=ctx["view"],
            sheet=ctx["sheet"],
            source_id=source,
            z_source=ctx.get("z_source"),
            **extra,
        ),
    )
    if ctx.get("pair"):
        row["pair_id"] = ctx["pair"]
    row["height_mm" if category == "beam" else "thickness_mm"] = depth_mm
    return row


def beam_polygon(a, b, w):
    require(w > 0 and math.dist(a, b) > EPS, "梁轴退化")
    return LineString([a, b]).buffer(w / 2, cap_style="flat")


def span_section(default, local):
    require(len(local) <= 1, "同跨有多个规格")
    if not local:
        return default
    spec = section(local[0]["text"])
    require(spec and spec[0] == default[0], "原位宽度与梁边不符")
    return spec


def drawing_roles(rows, columns):
    """图层改名时，用柱轴、成组矩形和双向梁边的接触关系还原结构图块。"""
    groups: dict[tuple, list] = {}
    for r in rows:
        if r["insert_path"]:
            groups.setdefault(tuple(r["insert_path"]), []).append(r)
    anchors = [Point(c["axis_point_mm"]) for c in columns]
    roles = {}
    supports = []
    for members in groups.values():
        rects = []
        for r in members:
            if r["type"] != "LWPOLYLINE" or not r.get("closed") or len(r["paths"][0]) < 4:
                continue
            p = Polygon(r["paths"][0])
            if (
                p.is_valid
                and p.area > 0
                and p.equals(p.envelope)
                and sum(p.contains(a) for a in anchors) <= 1
            ):
                rects.append((r["id"], p))
        if sum(any(p.contains(a) for _, p in rects) for a in anchors) >= 2:
            for rid, p in rects:
                roles[rid] = "COLU"
                supports.append(p.boundary)
    if supports:
        network = unary_union(supports)
        for members in groups.values():
            lines = [
                e
                for e in members
                if e["type"] == "LINE" and min(abs(a - b) for a, b in zip(*e["paths"][0])) < EPS
            ]
            linked = [e for e in lines if any(network.distance(Point(q)) < EPS for q in e["paths"][0])]
            if (
                len(linked) < 4
                or len({abs(e["paths"][0][0][0] - e["paths"][0][1][0]) < EPS for e in linked}) != 2
            ):
                continue
            roles.update({e["id"]: "BEAM" for e in lines})
            # 洞口折线两端是对角点。同框闭合线与标记同时保留，后续仅扣一次。
            markers = [
                e
                for e in members
                if e["type"] == "LWPOLYLINE"
                and not e.get("closed")
                and len(e["paths"][0]) == 3
                and box(*LineString(e["paths"][0]).bounds).area > 0
            ]
            for m in markers:
                pts = m["paths"][0]
                bounds = LineString(pts).bounds
                if bounds != LineString([pts[0], pts[-1]]).bounds:
                    continue
                roles[m["id"]] = "S-HOLE"
                for e in members:
                    if (
                        e["type"] == "LWPOLYLINE"
                        and e.get("closed")
                        and Polygon(e["paths"][0]).equals(box(*bounds))
                    ):
                        roles[e["id"]] = "S-HOLE"
    return [dict(r, role=roles.get(r["id"], r["layer"])) for r in rows]


def support_faces(rows, columns):
    """按 P11 的轴交点关联本图实际支座面。未绑定柱仍参与分跨，禁止跨越。"""
    result = []
    for r in rows:
        if r.get("role", r["layer"]) != "COLU" or r["type"] != "LWPOLYLINE" or not r["closed"]:
            continue
        p = Polygon(r["paths"][0])
        matches = [c for c in columns if p.contains(Point(c["axis_point_mm"]))]
        require(len(matches) <= 1, "一处支座关联多个 P11 柱")
        result.append((r["id"], p.bounds, matches[0]["element_id"] if matches else None))
    return result


def beam_edges(rows):
    edges = []
    for r in rows:
        if r.get("role", r["layer"]) not in ("BEAM", "BEAM_CON") or r["type"] != "LINE":
            continue
        a, b = r["paths"][0]
        k = int(abs(b[1] - a[1]) > abs(b[0] - a[0]))
        if abs(a[1 - k] - b[1 - k]) < EPS:
            edges.append((k, a[1 - k], min(a[k], b[k]), max(a[k], b[k]), r["id"]))
    return edges


def pair_edges(edges, k, axis, width, start, end):
    ids = []
    for v in (axis - width / 2, axis + width / 2):
        runs = sorted(
            (max(a, start), min(b, end), key)
            for d, y, a, b, key in edges
            if d == k and abs(y - v) < EPS and min(b, end) - max(a, start) > EPS
        )
        last = start
        for a, b, key in runs:
            if a > last + EPS:
                # 仅允许有两条正交梁边接入的交叉节点打断一侧边线。
                require(
                    a - last <= width + EPS
                    and all(
                        any(
                            d != k and abs(y - x) < EPS and lo - EPS <= v <= hi + EPS
                            for d, y, lo, hi, _ in edges
                        )
                        for x in (last, a)
                    ),
                    "无正交节点的断边",
                )
            last = max(last, b)
            ids.append(key)
        require(last >= end - EPS, "缺连续梁边")
    return ids


def leader_axis(label, leaders, k):
    hits = []
    p = label["at"]
    for e in leaders:
        a, b = e["paths"][0]
        if (
            abs(a[k] - b[k]) < EPS
            and abs(a[k] - p[k]) <= 100
            and min(a[1 - k], b[1 - k]) - EPS <= p[1 - k] <= max(a[1 - k], b[1 - k]) + EPS
        ):
            hits.append((a[1 - k], e["id"]))
    return one(hits, "梁编号引线")


def beams(rows, columns, ctx, hold_zones=()):
    supports = support_faces(rows, columns)
    edges = beam_edges(rows)
    leaders = [
        e for e in rows if e["type"] == "LINE" and e.get("role", e["layer"]) not in ("BEAM", "BEAM_CON")
    ]
    labels = [e for e in rows if e["type"] == "TEXT" and beam_mark(e["text"])]
    locals_ = [e for e in rows if e["type"] == "TEXT" and section(e["text"])]
    out = []
    held = []
    for label in labels:
        mark, count, tail, spec = beam_mark(label["text"])
        k = int(abs(math.sin(label["rotation_rad"])) > 0.99)
        try:
            axis, leader = leader_axis(label, leaders, k)
            stations = sorted(
                (b[k], b[k + 2], key, col) for key, b, col in supports if b[1 - k] < axis < b[3 - k]
            )
            if count == 1 and len(stations) > 2:
                pos = next(r["paths"][0][0][k] for r in leaders if r["id"] == leader)
                stations = list(
                    one(((a, b) for a, b in zip(stations, stations[1:]) if a[1] < pos < b[0]), "引线所属单跨")
                )
            require(len(stations) == count + 1, "支座数与标注跨数不符")
        except ValueError as exc:
            held.append(dict(name=mark, reason=str(exc)))
            continue
        for i, (left, right) in enumerate(zip(stations, stations[1:]), 1):
            a, b = left[1], right[0]
            try:
                require(left[3] and right[3], "缺 P11 支座身份")
                require(b > a, "支座范围重叠")
                ids = pair_edges(edges, k, axis, spec[0], a, b)
                local = [
                    e
                    for e in locals_
                    if int(abs(math.sin(e["rotation_rad"])) > 0.99) == k
                    and a < e["at"][k] < b
                    and abs(e["at"][1 - k] - axis) < 950
                ]
                w, h = span_section(spec, local)
                ends = [[axis, t] if k else [t, axis] for t in (a, b)]
                poly = beam_polygon(ends[0], ends[1], w)
                require(
                    not any(poly.intersection(z).length > EPS for z in hold_zones),
                    "相邻板有特殊标高，梁顶待核",
                )
                r = part(
                    f"{ctx['sid']}-{mark}-{i}",
                    "beam",
                    poly,
                    ctx["top"],
                    h,
                    ctx,
                    label["id"],
                    name=mark,
                    ordinal=i,
                    count=count,
                    cantilever=tail,
                    global_text=label["text"],
                    leader=leader,
                    local_id=local[0]["id"] if local else None,
                    edges=ids,
                    axis_mm=ends,
                    supports=[left[3], right[3]],
                    faces=[left[2], right[2]],
                )
                r.update(width_mm=w, length_mm=b - a)
                out.append(r)
            except ValueError as exc:
                held.append(dict(name=f"{mark}-{i}", reason=str(exc)))
        if tail:
            held.append(dict(name=mark + " 悬挑", reason="仅取有双支座的净跨"))
    return out, held


def cut_holes(face, holes):
    seen: list[Polygon] = []
    for hole in holes:
        require(hole.is_valid and hole.area > 0 and face.covers(hole), "板洞越界或退化")
        if any(hole.equals(h) for h in seen):
            continue
        require(not any(h.intersection(hole).area > 0 for h in seen), "板洞重叠")
        seen.append(hole)
    return face.difference(unary_union(seen)) if seen else face


def floor_faces(rows):
    lines = [
        (r["id"], LineString(r["paths"][0]))
        for r in rows
        if r["type"] == "LINE" and r.get("role", r["layer"]) in ("BEAM", "BEAM_CON")
    ]
    cols = [
        (r["id"], Polygon(r["paths"][0]))
        for r in rows
        if r.get("role", r["layer"]) == "COLU" and r.get("closed")
    ]
    require(lines and cols, "缺梁柱边界")
    cols = [(k, set_precision(p, EPS)) for k, p in cols]
    lines = [(k, set_precision(p, EPS)) for k, p in lines]
    network = unary_union([p for _, p in lines] + [unary_union([p for _, p in cols]).boundary])
    faces = []
    for geom in polygonize(network):
        f = geom.simplify(0)
        x, y, u, v = f.bounds
        if min(u - x, v - y) < 1000 or f.area < 0.90 * (u - x) * (v - y) or f.interiors:
            continue
        keys = [key for key, p in lines + cols if p.intersection(f.boundary).length > EPS]
        # 半截内梁会让两块板在断点处连通，这种闭环不能放行。
        if not any(p.intersection(f.buffer(-EPS)).length > EPS for _, p in lines):
            faces.append((f, keys))
    return sorted(faces, key=lambda t: t[0].bounds)


def slabs(rows, ctx):
    note = one((r for r in rows if re.search(r"未注明板厚均为\d+mm", r.get("text", ""))), "默认板厚")
    thickness = int(one(re.findall(r"未注明板厚均为(\d+)mm", note["text"]), "默认板厚数值"))
    holes = [e for e in rows if e.get("role", e["layer"]) == "S-HOLE" and e["type"] == "LWPOLYLINE"]
    # 未闭合区域内沿梁方向标注的局部高差，同向邻梁也不得直接用默认高度。
    zones = [Point(e["at"]).buffer(500) for e in rows if re.fullmatch(r"\(H[+-][0-9.]+\)", e.get("text", ""))]
    out = []
    skip = []
    for i, (face, keys) in enumerate(floor_faces(rows), 1):
        texts = [r for r in rows if r.get("text") and r["type"] == "TEXT" and face.contains(Point(r["at"]))]
        if any("楼梯" in e["text"] for e in texts):
            skip.append(dict(name=f"板区 {i}", reason="楼梯区留空", ring=ring(face.exterior.coords)))
            continue
        if any(re.search(r"H[+-]", e["text"]) for e in texts):
            skip.append(
                dict(name=f"板区 {i}", reason="局部高差及外围不明，暂缓", ring=ring(face.exterior.coords))
            )
            zones.append(face)
            continue
        cutters = []
        void_ids = []
        markers = []
        conflict = False
        for e in holes:
            coords = e["paths"][0]
            area = Polygon(coords) if e.get("closed") else box(*LineString(coords).bounds)
            if area.area > 0 and face.intersection(area).area > 0:
                if not face.covers(area):
                    conflict = True
                    continue
                void_ids.append(e["id"])
                if e.get("closed") or face.equals(area):
                    cutters.append(area)
                else:
                    markers.append(area)
        if any(face.equals(h) for h in cutters):
            skip.append(
                dict(name=f"板区 {i}", reason="整区永久洞口", ring=ring(face.exterior.coords), ids=void_ids)
            )
            continue
        if conflict or any(not any(m.equals(h) for h in cutters) for m in markers):
            skip.append(
                dict(name=f"板区 {i}", reason="洞边未闭合或跨板区，暂缓", ring=ring(face.exterior.coords))
            )
            continue
        shape = cut_holes(face, cutters)
        local = [r for r in texts if re.fullmatch(r"h=\d+", r["text"])]
        require(len(local) <= 1, "同板区多处板厚标注待核")
        t = int(local[0]["text"][2:]) if local else thickness
        out.append(
            part(
                f"{ctx['sid']}-S-{i:02}",
                "slab",
                shape,
                ctx["top"],
                t,
                ctx,
                keys[0],
                bounds_ids=keys,
                thickness_id=(local[0] if local else note)["id"],
                hole_ids=void_ids,
                removed_mm2=face.area - shape.area,
            )
        )
    return out, skip, zones
