"""P15 墙段连接与缺口检查。全局 XY 毫米，只吃 P14 交付墙边对。"""

from collections import Counter, defaultdict
from itertools import combinations
import math

from shapely import LineString, Point, Polygon, STRtree

from cad2bim.geo.column_sections import require

TOL_MM = 0.01
NODE_TOL_MM = 1.0
RIGHT_ANGLE_TOL_DEG = 1.0
DOOR_MM = 900.0
DOOR_TOL_MM = 20.0
OPENING_MIN_MM = 600.0
LONG_GAP_MM = 3000.0
SHORT_WALL_MM = 200.0
PARALLEL_DOT = 1e-6


def unit(a, b):
    length = math.dist(a, b)
    require(length > TOL_MM, "墙段长度必须大于零")
    return (b[0] - a[0]) / length, (b[1] - a[1]) / length, length


def point(seg, along, side):
    """沿墙段轴向取点，side 为相对中线的法向偏移。"""
    ux, uy, off = seg["ux"], seg["uy"], seg["off"]
    return [
        round(along * ux + (off + side) * (-uy), 6),
        round(along * uy + (off + side) * ux, 6),
    ]


def line_key(seg):
    return (round(seg["ux"], 6), round(seg["uy"], 6), round(seg["off"], 2))


def build(pairs, sources):
    """把交付墙边对转成墙段，并沿 edges 回查 sources。aliases 只登记不建段。"""
    require(isinstance(pairs, list) and pairs, "缺少 P14 交付墙边对")
    segments = []
    seen = set()
    for pair in pairs:
        require(isinstance(pair, dict), "墙边对格式不对")
        key = pair.get("id")
        require(isinstance(key, str) and key and key not in seen, "墙段编号重复")
        seen.add(key)
        thickness = float(pair["thickness_mm"])
        require(thickness > 0, "墙厚必须为正")
        a, b = pair["centerline_mm"]
        ux, uy, length = unit(a, b)
        # 方向归一，便于共线分段按同一根轴排序。
        if ux < -PARALLEL_DOT or (abs(ux) <= PARALLEL_DOT and uy < 0):
            ux, uy = -ux, -uy
        off = a[0] * (-uy) + a[1] * ux
        # 统一轴向后取较小投影，原始端点顺序保留给自由端和来源追溯。
        start = min(a[0] * ux + a[1] * uy, b[0] * ux + b[1] * uy)
        require(
            abs(length - float(pair["overlap_length_mm"])) <= TOL_MM,
            "中线长度与净公共长度不一致 " + key,
        )
        sides = [LineString(side) for side in pair["sides_mm"]]
        profile = Polygon(pair["profile_mm"])
        require(profile.is_valid, "墙带轮廓无效 " + key)
        require(
            abs(profile.area - thickness * length) <= TOL_MM,
            "墙带面积与厚度不符 " + key,
        )
        for q in LineString(pair["centerline_mm"]).coords:
            for side in sides:
                require(
                    abs(side.distance(Point(q)) - thickness / 2) <= TOL_MM,
                    "中线不在两侧等距位置 " + key,
                )
        edges = pair["edges"]
        require(
            isinstance(edges, list) and len(edges) == 2 and len(set(edges)) == 2,
            "墙边对须有两个来源编号 " + key,
        )
        lines = {}
        for edge in edges:
            require(edge in sources, "来源线缺失 " + edge)
            lines[edge] = LineString(sources[edge]["xy_mm"])
        for side in sides:
            require(
                any(line.buffer(TOL_MM).covers(side) for line in lines.values()),
                "交付边无法回查原线 " + key,
            )
        for edge, line in lines.items():
            require(
                any(line.buffer(TOL_MM).covers(side) for side in sides),
                "来源线与交付边不对应 " + edge,
            )
        aliases = []
        for alias in pair.get("aliases", []):
            for edge in alias["edges"]:
                require(edge in sources, "重合来源缺失 " + edge)
            aliases.append(dict(alias))
        segments.append(
            dict(
                id=key,
                thickness_mm=thickness,
                centerline_mm=pair["centerline_mm"],
                sides_mm=pair["sides_mm"],
                profile_mm=pair["profile_mm"],
                edges=edges,
                cuts=pair.get("cuts", []),
                aliases=aliases,
                ux=ux,
                uy=uy,
                off=off,
                start=start,
                end=start + length,
                length_mm=round(length, 6),
                line=line_key(dict(ux=ux, uy=uy, off=off)),
                shape=profile,
            )
        )
    return sorted(segments, key=lambda row: row["id"])


def meeting(a, b):
    """两段中线延长后相交，且两条墙带确有接触。"""
    cross = a["ux"] * b["uy"] - a["uy"] * b["ux"]
    if abs(cross) <= PARALLEL_DOT:
        return None
    if a["shape"].distance(b["shape"]) > NODE_TOL_MM:
        return None
    origin_a, origin_b = a["centerline_mm"][0], b["centerline_mm"][0]
    dx, dy = origin_b[0] - origin_a[0], origin_b[1] - origin_a[1]
    along = (dx * b["uy"] - dy * b["ux"]) / cross
    x, y = origin_a[0] + along * a["ux"], origin_a[1] + along * a["uy"]
    ta = x * a["ux"] + y * a["uy"] - a["start"]
    tb = x * b["ux"] + y * b["uy"] - b["start"]
    ext_a = max(0.0, -ta, ta - a["length_mm"])
    ext_b = max(0.0, -tb, tb - b["length_mm"])
    if ext_a > b["thickness_mm"] / 2 + NODE_TOL_MM:
        return None
    if ext_b > a["thickness_mm"] / 2 + NODE_TOL_MM:
        return None
    angle = math.degrees(
        math.acos(min(1.0, abs(a["ux"] * b["ux"] + a["uy"] * b["uy"])))
    )
    return dict(
        point=[round(x, 6), round(y, 6)],
        angle=round(angle, 6),
        members=[
            dict(
                id=a["id"],
                extension_mm=round(ext_a, 6),
                through=TOL_MM < ta < a["length_mm"] - TOL_MM,
            ),
            dict(
                id=b["id"],
                extension_mm=round(ext_b, 6),
                through=TOL_MM < tb < b["length_mm"] - TOL_MM,
            ),
        ],
    )


def node_type(members, angle, by_id):
    """两个轴上的段数与端头角色共同决定节点类型。"""
    lines = defaultdict(set)
    for item in members:
        lines[by_id[item["id"]]["line"]].add(item["id"])
    counts = sorted(len(value) for value in lines.values())
    through = sum(item["through"] for item in members)
    if len(lines) == 2:
        if counts == [1, 1]:
            if through == 2:
                return "cross"
            if through == 1:
                return "tee"
            return "corner" if abs(angle - 90) <= RIGHT_ANGLE_TOL_DEG else "skew"
        if counts == [1, 2]:
            return "cross" if through == 1 else "tee"
        if counts == [2, 2]:
            return "cross"
    return "multi"


def nodes(segments):
    """两两求延长交点，再按毫米级聚点。轴数与端头角色共同决定节点类型。"""
    by_id = {row["id"]: row for row in segments}
    found = []
    for a, b in combinations(segments, 2):
        hit = meeting(a, b)
        if hit:
            found.append(hit)
    clusters: list[dict] = []
    for hit in found:
        for cluster in clusters:
            if math.dist(hit["point"], cluster["point"]) <= NODE_TOL_MM:
                cluster["hits"].append(hit)
                break
        else:
            clusters.append(dict(point=hit["point"], hits=[hit]))
    result = []
    for cluster in clusters:
        merged: dict[str, dict] = {}
        for hit in cluster["hits"]:
            for item in hit["members"]:
                old = merged.get(item["id"])
                if old is None:
                    merged[item["id"]] = dict(item)
                else:
                    old["extension_mm"] = min(
                        old["extension_mm"], item["extension_mm"]
                    )
                    old["through"] = old["through"] or item["through"]
        members = sorted(merged.values(), key=lambda item: item["id"])
        angles = [hit["angle"] for hit in cluster["hits"]]
        angle = max(angles)
        result.append(
            dict(
                point=cluster["point"],
                angle_deg=round(angle, 6),
                degree=sum(2 if item["through"] else 1 for item in members),
                members=members,
                type=node_type(members, angle, by_id),
            )
        )
    result.sort(key=lambda row: (round(row["point"][1], 3), round(row["point"][0], 3)))
    for number, row in enumerate(result, 1):
        row["id"] = f"N{number:03d}"
    for row in result:
        for item in row["members"]:
            by_id[item["id"]].setdefault("node_ids", []).append(row["id"])
    return result


def gap_profile(a, b, thickness):
    start, end = a["end"], b["start"]
    return Polygon(
        [
            point(a, start, -thickness / 2),
            point(b, end, -thickness / 2),
            point(b, end, thickness / 2),
            point(a, start, thickness / 2),
        ]
    )


def contacts(shape, thickness, segments, skip):
    """缺口两端是否有横墙贴边，用于识别丁字、十字里的交接缝。"""
    hits = []
    for row in segments:
        if row["id"] in skip:
            continue
        if abs(row["ux"] * shape["ux"] + row["uy"] * shape["uy"]) > 0.01:
            continue
        overlap = shape["shape"].intersection(row["shape"])
        if overlap.area > TOL_MM:
            continue
        if overlap.length >= min(row["thickness_mm"], thickness) / 2 - TOL_MM:
            hits.append(dict(id=row["id"], contact_mm=round(overlap.length, 6)))
    return hits


def seam_node(a, b, length, junctions, by_id):
    """两端必须接入同一节点，且横墙厚度能解释整个缺口。"""
    for node in junctions:
        if node["type"] not in ("tee", "cross"):
            continue
        members = {item["id"] for item in node["members"]}
        if not {a["id"], b["id"]} <= members:
            continue
        for key in members - {a["id"], b["id"]}:
            transverse = by_id[key]
            dot = a["ux"] * transverse["ux"] + a["uy"] * transverse["uy"]
            if abs(dot) <= 0.01 and abs(length - transverse["thickness_mm"]) <= NODE_TOL_MM:
                return node["id"]
    return None


def gaps(segments, junctions=None):
    """同一根直线上相邻墙段之间的空当。缺口不填，只编号和分类。"""
    if junctions is None:
        junctions = nodes(segments)
    by_id = {row["id"]: row for row in segments}
    lines = defaultdict(list)
    for row in segments:
        lines[row["line"]].append(row)
    result = []
    for rows in lines.values():
        rows.sort(key=lambda row: row["start"])
        for a, b in zip(rows, rows[1:]):
            length = b["start"] - a["end"]
            if length < -TOL_MM:
                result.append(
                    dict(
                        type="overlap",
                        length_mm=round(length, 6),
                        before=a["id"],
                        after=b["id"],
                        line=a["line"],
                    )
                )
                continue
            if length <= TOL_MM:
                continue
            thickness = max(a["thickness_mm"], b["thickness_mm"])
            shape = gap_profile(a, b, thickness)
            require(shape.is_valid and shape.area > 0, "缺口轮廓无效")
            hit = contacts(
                dict(shape=shape, ux=a["ux"], uy=a["uy"]),
                thickness,
                segments,
                {a["id"], b["id"]},
            )
            joint = seam_node(a, b, length, junctions, by_id)
            if joint is not None:
                kind = "seam"
            elif abs(length - DOOR_MM) <= DOOR_TOL_MM:
                kind = "door"
            elif length > LONG_GAP_MM:
                kind = "long"
            elif length >= OPENING_MIN_MM:
                kind = "opening"
            else:
                kind = "small"
            result.append(
                dict(
                    type=kind,
                    length_mm=round(length, 6),
                    before=a["id"],
                    after=b["id"],
                    line=a["line"],
                    thickness_mm=thickness,
                    start=point(a, a["end"], 0),
                    end=point(b, b["start"], 0),
                    profile_mm=list(shape.exterior.coords),
                    contacts=hit,
                    node_id=joint,
                )
            )
    result.sort(
        key=lambda row: (
            round((row.get("start") or [0, 0])[1], 3),
            round((row.get("start") or [0, 0])[0], 3),
            row["type"],
        )
    )
    for number, row in enumerate(result, 1):
        row["id"] = f"G{number:03d}"
    return result


def runs(segments, gaps):
    """共线且只隔交接缝的墙段合成一条墙跑。门洞和断线两侧不合并。"""
    seams = {(row["before"], row["after"]): row for row in gaps if row["type"] == "seam"}
    lines = defaultdict(list)
    for row in segments:
        lines[row["line"]].append(row)
    groups = []
    for rows in lines.values():
        rows.sort(key=lambda row: row["start"])
        group = [rows[0]]
        bridge = []
        for previous, current in zip(rows, rows[1:]):
            match = seams.get((previous["id"], current["id"]))
            if match:
                group.append(current)
                bridge.append(match["id"])
            else:
                groups.append((group, bridge))
                group, bridge = [current], []
        groups.append((group, bridge))
    groups.sort(key=lambda item: (item[0][0]["line"], item[0][0]["start"]))
    result = []
    for number, (group, bridge) in enumerate(groups, 1):
        first, last = group[0], group[-1]
        result.append(
            dict(
                id=f"R{number:03d}",
                segments=[row["id"] for row in group],
                seam_gaps=bridge,
                thickness_mm=sorted({row["thickness_mm"] for row in group}),
                line=first["line"],
                start=point(first, first["start"], 0),
                end=point(last, last["end"], 0),
                span_mm=round(last["end"] - first["start"], 6),
                length_mm=round(sum(row["length_mm"] for row in group), 6),
            )
        )
    by_id = {row["id"]: row for row in segments}
    for row in result:
        for segment in row["segments"]:
            by_id[segment]["run_id"] = row["id"]
    return result


def free_ends(segments, nodes, gaps):
    attached = set()
    by_id = {row["id"]: row for row in segments}
    for node in nodes:
        for item in node["members"]:
            if item["through"]:
                continue
            segment = by_id[item["id"]]
            end = min(
                range(2),
                key=lambda index: math.dist(
                    segment["centerline_mm"][index], node["point"]
                ),
            )
            attached.add((item["id"], end))
    for gap in gaps:
        if gap["type"] != "seam":
            continue
        for key, target in ((gap["before"], gap["start"]), (gap["after"], gap["end"])):
            segment = by_id[key]
            end = min(
                range(2),
                key=lambda index: math.dist(segment["centerline_mm"][index], target),
            )
            attached.add((key, end))
    result = []
    for segment in segments:
        for end in range(2):
            if (segment["id"], end) in attached:
                continue
            result.append(
                dict(
                    segment=segment["id"],
                    end=end,
                    point=segment["centerline_mm"][end],
                    short=segment["length_mm"] < SHORT_WALL_MM,
                )
            )
    return result


def overlaps(segments):
    shapes = [row["shape"] for row in segments]
    tree = STRtree(shapes)
    result = []
    for index, shape in enumerate(shapes):
        for other in sorted(tree.query(shape)):
            if other <= index:
                continue
            area = shape.intersection(shapes[other]).area
            if area > TOL_MM:
                result.append(
                    dict(
                        a=segments[index]["id"],
                        b=segments[other]["id"],
                        area_mm2=round(area, 6),
                    )
                )
    return result


def analyze(pairs, sources):
    segments = build(pairs, sources)
    node_rows = nodes(segments)
    gap_rows = gaps(segments, node_rows)
    run_rows = runs(segments, gap_rows)
    end_rows = free_ends(segments, node_rows, gap_rows)
    clash = overlaps(segments)
    for gap in gap_rows:
        if gap["type"] in ("overlap", "seam"):
            continue
        shape = Polygon(gap["profile_mm"])
        found = [
            row["id"]
            for row in node_rows
            if shape.buffer(NODE_TOL_MM).covers(Point(row["point"]))
        ]
        gap["node_id"] = found[0] if found else None
    for row in segments:
        row.pop("shape", None)
        row["node_ids"] = sorted(set(row.get("node_ids", [])))
        row["short"] = row["length_mm"] < SHORT_WALL_MM
    summary = dict(
        version="P15.1",
        unit="mm",
        segments=len(segments),
        centerline_mm=round(sum(row["length_mm"] for row in segments), 6),
        thickness=dict(Counter(str(row["thickness_mm"]) for row in segments)),
        nodes=len(node_rows),
        node_types=dict(Counter(row["type"] for row in node_rows)),
        node_degree=dict(Counter(str(row["degree"]) for row in node_rows)),
        gaps=len(gap_rows),
        gap_types=dict(Counter(row["type"] for row in gap_rows)),
        door_gaps=[
            dict(id=row["id"], length_mm=row["length_mm"])
            for row in gap_rows
            if row["type"] == "door"
        ],
        gap_total_mm=round(
            sum(row["length_mm"] for row in gap_rows if row["type"] != "overlap"), 6
        ),
        door_total_mm=round(
            sum(row["length_mm"] for row in gap_rows if row["type"] == "door"), 6
        ),
        runs=len(run_rows),
        run_segments=dict(Counter(str(len(row["segments"])) for row in run_rows)),
        free_ends=len(end_rows),
        short_walls=sum(row["short"] for row in segments),
        overlaps=clash,
        filled_mm=0,
        ok=True,
    )
    require(not clash, "墙带之间存在重叠")
    return dict(
        segments=segments,
        nodes=node_rows,
        gaps=gap_rows,
        runs=run_rows,
        free_ends=end_rows,
        report=summary,
    )
