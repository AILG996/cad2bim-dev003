"""独立读取 P14 墙边对，逐项复算 P15 的节点、缺口、墙跑与自由端。"""

from collections import defaultdict
from itertools import combinations
import math
from pathlib import Path
import sys

from shapely import LineString, Polygon

from cad2bim.p02 import load

TOL = 0.01
NODE_TOL = 1.0


def canon(centerline):
    (ax, ay), (bx, by) = centerline
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    ux, uy = dx / length, dy / length
    if ux < -1e-9 or (abs(ux) <= 1e-9 and uy < 0):
        ux, uy = -ux, -uy
        ax, ay = bx, by
    off = ax * (-uy) + ay * ux
    start = ax * ux + ay * uy
    return dict(ux=ux, uy=uy, off=off, start=start, end=start + length, length=length)


def on_line(seg, distance):
    return [
        round(distance * seg["ux"] + (seg["off"] + 0) * (-seg["uy"]), 6),
        round(distance * seg["uy"] + (seg["off"] + 0) * seg["ux"], 6),
    ]


def side_point(seg, along, side):
    return [
        round(along * seg["ux"] + (seg["off"] + side) * (-seg["uy"]), 6),
        round(along * seg["uy"] + (seg["off"] + side) * seg["ux"], 6),
    ]


def line_distance(seg, point):
    return abs((point[0] - 0) * (-seg["uy"]) + (point[1] - 0) * seg["ux"] - seg["off"])


def cross(a, b):
    return a["ux"] * b["uy"] - a["uy"] * b["ux"]


def intersect(a, b):
    if abs(cross(a, b)) <= 1e-9:
        return None
    ax, ay = on_line(a, a["start"])
    bx, by = on_line(b, b["start"])
    along = ((bx - ax) * b["uy"] - (by - ay) * b["ux"]) / cross(a, b)
    x, y = ax + along * a["ux"], ay + along * a["uy"]
    ta = (x - ax) * a["ux"] + (y - ay) * a["uy"]
    tb = (x - bx) * b["ux"] + (y - by) * b["uy"]
    ext_a = max(0.0, -ta, ta - a["length"])
    ext_b = max(0.0, -tb, tb - b["length"])
    if ext_a > b["thickness_mm"] / 2 + NODE_TOL or ext_b > a["thickness_mm"] / 2 + NODE_TOL:
        return None
    return dict(
        point=[round(x, 6), round(y, 6)],
        angle=math.degrees(math.acos(min(1.0, abs(a["ux"] * b["ux"] + a["uy"] * b["uy"])))),
        a=dict(
            id=a["id"],
            extension_mm=round(ext_a, 6),
            through=TOL < ta < a["length"] - TOL,
        ),
        b=dict(
            id=b["id"],
            extension_mm=round(ext_b, 6),
            through=TOL < tb < b["length"] - TOL,
        ),
    )


def classify(members, angle, by_id):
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
            return "corner" if abs(angle - 90) <= 1 else "skew"
        if counts == [1, 2]:
            return "cross" if sum(1 + m["through"] for m in members) == 4 else "tee"
        if counts == [2, 2]:
            return "cross"
    return "multi"


def expected_nodes(rows):
    found: list[dict] = []
    for a, b in combinations(rows, 2):
        if abs(cross(a, b)) <= 1e-9:
            continue
        if Polygon(a["profile_mm"]).distance(Polygon(b["profile_mm"])) > NODE_TOL:
            continue
        hit = intersect(a, b)
        if not hit:
            continue
        for cluster in found:
            if math.dist(hit["point"], cluster["point"]) <= NODE_TOL:
                cluster["hits"].append(hit)
                break
        else:
            found.append(dict(point=hit["point"], hits=[hit]))
    result = []
    for cluster in found:
        merged: dict[str, dict] = {}
        for hit in cluster["hits"]:
            for item in (hit["a"], hit["b"]):
                old = merged.get(item["id"])
                if old is None:
                    merged[item["id"]] = dict(item)
                else:
                    old["extension_mm"] = min(old["extension_mm"], item["extension_mm"])
                    old["through"] = old["through"] or item["through"]
        members = sorted(merged.values(), key=lambda row: row["id"])
        angle = max(hit["angle"] for hit in cluster["hits"])
        result.append(
            dict(
                point=cluster["point"],
                angle_deg=round(angle, 6),
                degree=sum(2 if item["through"] else 1 for item in members),
                members=members,
                type=classify(members, angle, {row["id"]: row for row in rows}),
            )
        )
    return result


def is_seam(a, b, rows):
    """独立核对横墙两侧是否各自贴到一个断口端面。"""
    left = LineString([side_point(a, a["end"], d * a["thickness_mm"]) for d in (-0.5, 0.5)])
    right = LineString([side_point(b, b["start"], d * b["thickness_mm"]) for d in (-0.5, 0.5)])
    span = b["start"] - a["end"]
    for row in rows:
        if abs(row["ux"] * a["ux"] + row["uy"] * a["uy"]) > 0.01:
            continue
        if abs(row["thickness_mm"] - span) > NODE_TOL:
            continue
        shape = Polygon(row["profile_mm"])
        if max(left.distance(shape), right.distance(shape)) <= NODE_TOL:
            return True
    return False


def audit(run):
    src = load(run / "wall_segments.json")
    node_rows = load(run / "nodes.json")["nodes"]
    gap_rows = load(run / "gaps.json")
    run_rows = load(run / "wall_runs.json")["runs"]
    summary = load(run / "report.json")
    wall = load(Path(src["p14"]) / "wall_edge_pairs.json")
    pairs = {row["id"]: row for row in wall["pairs"]}
    assert summary["version"] == "P15.1" and summary["unit"] == "mm"
    assert summary["case_key"] == "sample:001" and src["storey_id"] == "F2"
    assert src["p14_run_id"] == "20261222-125856-386106"
    assert summary["segments"] == len(src["segments"]) == len(pairs) == 80
    assert {row["id"] for row in src["segments"]} == set(pairs)
    rows = {}
    for row in src["segments"]:
        pair = pairs[row["id"]]
        assert row["thickness_mm"] == pair["thickness_mm"]
        assert row["centerline_mm"] == pair["centerline_mm"]
        assert row["edges"] == pair["edges"]
        assert row["cuts"] == pair.get("cuts", [])
        assert row["aliases"] == pair.get("aliases", [])
        assert abs(row["length_mm"] - pair["overlap_length_mm"]) < TOL
        source_lines = [
            LineString(src["sources"][source]["xy_mm"]) for source in pair["edges"]
        ]
        for side in pair["sides_mm"]:
            assert any(
                line.buffer(TOL).covers(LineString(side)) for line in source_lines
            )
        for line in source_lines:
            assert any(line.buffer(TOL).covers(LineString(side)) for side in pair["sides_mm"])
        calc = canon(row["centerline_mm"])
        rows[row["id"]] = dict(
            row,
            **calc,
            line=(
                round(calc["ux"], 6),
                round(calc["uy"], 6),
                round(calc["off"], 2),
            ),
        )
    for row in rows.values():
        row["poly"] = Polygon(row["profile_mm"])
    # 节点：独立枚举、聚点、分类，再与交付逐点比对。
    expected = expected_nodes(list(rows.values()))
    assert len(expected) == len(node_rows) == summary["nodes"]
    used = set()
    residual = []
    for node in node_rows:
        matches = [i for i, row in enumerate(expected) if math.dist(row["point"], node["point"]) < TOL]
        assert len(matches) == 1, node["id"]
        used.add(matches[0])
        item = expected[matches[0]]
        assert node["type"] == item["type"] and node["degree"] == item["degree"]
        assert abs(node["angle_deg"] - item["angle_deg"]) < TOL
        assert [m["id"] for m in node["members"]] == [m["id"] for m in item["members"]]
        for got, want in zip(node["members"], item["members"]):
            assert abs(got["extension_mm"] - want["extension_mm"]) < TOL
            assert got["through"] == want["through"]
            seg = rows[got["id"]]
            assert line_distance(seg, node["point"]) < TOL
            residual.append(line_distance(seg, node["point"]))
    assert len(used) == len(expected), "存在未交付节点"
    # 缺口：按同一根直线上相邻区间独立重算。
    lines = defaultdict(list)
    for row in rows.values():
        lines[row["line"]].append(row)
    expected_gaps = []
    for group in lines.values():
        group.sort(key=lambda row: row["start"])
        for a, b in zip(group, group[1:]):
            length = b["start"] - a["end"]
            if length > TOL:
                expected_gaps.append((a["id"], b["id"], round(length, 6)))
    assert len(expected_gaps) == len(gap_rows["gaps"]) == summary["gaps"]
    got_gaps = {(row["before"], row["after"], row["length_mm"]) for row in gap_rows["gaps"]}
    assert got_gaps == set(expected_gaps), "缺口集合不一致"
    for row in gap_rows["gaps"]:
        a, b = rows[row["before"]], rows[row["after"]]
        assert math.dist(row["start"], side_point(a, a["end"], 0)) < TOL
        assert math.dist(row["end"], side_point(b, b["start"], 0)) < TOL
        assert (row["type"] == "seam") == is_seam(a, b, rows.values()), row["id"]
        if row["type"] == "door":
            assert abs(row["length_mm"] - 900) <= 20
        elif row["type"] == "long":
            assert row["length_mm"] > 3000
        elif row["type"] == "opening":
            assert 600 <= row["length_mm"] <= 3000
        elif row["type"] == "small":
            assert row["length_mm"] < 600
        else:
            assert row["type"] == "seam"
            joint = next(n for n in node_rows if n["id"] == row["node_id"])
            assert {a["id"], b["id"]} <= {m["id"] for m in joint["members"]}
    assert summary["door_total_mm"] == sum(
        row["length_mm"] for row in gap_rows["gaps"] if row["type"] == "door"
    )
    assert summary["filled_mm"] == 0
    # 墙跑：同一根轴上只跨交接缝。
    seams = {(row["before"], row["after"]) for row in gap_rows["gaps"] if row["type"] == "seam"}
    expected_runs = []
    for group in lines.values():
        group.sort(key=lambda row: row["start"])
        current = [group[0]]
        for previous, following in zip(group, group[1:]):
            if (previous["id"], following["id"]) in seams:
                current.append(following)
            else:
                expected_runs.append(current)
                current = [following]
        expected_runs.append(current)
    assert len(expected_runs) == len(run_rows) == summary["runs"]
    assert {tuple(sorted(row["segments"])) for row in run_rows} == {
        tuple(sorted(row["id"] for row in group)) for group in expected_runs
    }
    for row in run_rows:
        group = [rows[key] for key in row["segments"]]
        assert abs(row["length_mm"] - sum(item["length"] for item in group)) < TOL
        assert abs(row["span_mm"] - (group[-1]["end"] - group[0]["start"])) < TOL
        for previous, following in zip(group, group[1:]):
            assert (previous["id"], following["id"]) in seams
    # 自由端：未被节点或交接缝占用的端头。
    attached = set()
    for node in node_rows:
        for item in node["members"]:
            seg = rows[item["id"]]
            # 独立按端点投影判断交点是否处于墙段内部。
            x, y = node["point"]
            along = x * seg["ux"] + y * seg["uy"]
            if seg["start"] + TOL < along < seg["end"] - TOL:
                continue
            attached.add(
                (
                    item["id"],
                    min(range(2), key=lambda i: math.dist(seg["centerline_mm"][i], node["point"])),
                )
            )
    for row in gap_rows["gaps"]:
        if row["type"] == "seam":
            for key, point in ((row["before"], row["start"]), (row["after"], row["end"])):
                seg = rows[key]
                attached.add(
                    (
                        key,
                        min(range(2), key=lambda i: math.dist(seg["centerline_mm"][i], point)),
                    )
                )
    expected_ends = {
        (row["id"], i)
        for row in rows.values()
        for i in range(2)
        if (row["id"], i) not in attached
    }
    got_ends = {(row["segment"], row["end"]) for row in gap_rows["free_ends"]}
    assert got_ends == expected_ends and summary["free_ends"] == len(expected_ends)
    print(
        "已复核",
        len(rows),
        "段，",
        len(expected),
        "个节点，",
        len(expected_gaps),
        "个缺口，",
        len(expected_runs),
        "条墙跑，",
        len(expected_ends),
        "个自由端。最大节点在线偏差 mm",
        max(residual),
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
