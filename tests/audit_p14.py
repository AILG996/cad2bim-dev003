"""独立读取建筑原图，逐条复算 P14 已交付的公段、厚度和中线。"""

from copy import deepcopy
from itertools import combinations
from pathlib import Path
import sys
from math import dist

import ezdxf
from ezdxf.entities import Line, LWPolyline, Hatch
from shapely import Polygon, LineString, Point
from shapely.ops import polygonize, unary_union

from cad2bim.p02 import load
from cad2bim.geo.wall_edges import search


def verify(row, lines, columns):
    a, b = [lines[k] for k in row["edges"]]
    mid = LineString(row["centerline_mm"])
    poly = Polygon(row["profile_mm"])
    delta = [
        abs(a.distance(b) - row["thickness_mm"]),
        abs(mid.length - row["overlap_length_mm"]),
    ]
    for q in mid.coords:
        for side in (a, b):
            delta.append(abs(side.distance(Point(q)) - row["thickness_mm"] / 2))
    assert max(delta) <= 0.01, (row["id"], delta)
    assert poly.intersection(columns).area < 0.01, row["id"]
    # 独立通过有限线段交集求公段，不调用识别器的局部坐标。
    for side in (a, b):
        assert any(
            side.buffer(0.01).covers(LineString(part)) for part in row["sides_mm"]
        )
    x, y = a.coords[0]
    u, v = a.coords[-1]
    j = 0 if abs(x - u) > abs(y - v) else 1
    assert abs(a.coords[0][1 - j] - a.coords[-1][1 - j]) < 0.01
    assert abs(b.coords[0][1 - j] - b.coords[-1][1 - j]) < 0.01
    low = max(a.bounds[j], b.bounds[j])
    high = min(a.bounds[j + 2], b.bounds[j + 2])
    assert abs(high - low - row["original_overlap_mm"]) < 0.01
    axis = (a.coords[0][1 - j] + b.coords[0][1 - j]) / 2
    pts = [[low, axis], [high, axis]] if j == 0 else [[axis, low], [axis, high]]
    expected = LineString(pts).difference(columns)
    assert expected.hausdorff_distance(mid) < 0.01, (row["id"], expected, mid)
    return max(delta)


def audit(run):
    src = load(run / "wall_edge_pairs.json")
    drawing = load(run / "drawing.json")
    held = load(run / "held.json")["pairs"]
    assert src["case_key"] == "sample:001" and src["frame"]["sheet"] == "A-04"
    doc = ezdxf.readfile("data/sample/001/input/architecture.dxf")
    db = doc.entitydb
    x, y = db["AF07"].dxf.start.x, db["AF11"].dxf.start.y
    assert dist([x, y], src["origin_mm"]) < 0.01
    lines = {}
    for k, r in src["sources"].items():
        entity = db[r["source"]]
        if isinstance(entity, Line):
            pts = [entity.dxf.start, entity.dxf.end]
        else:
            assert isinstance(entity, LWPolyline) and not entity.has_arc
            pts = list(entity.vertices_in_wcs())
            if entity.closed:
                pts.append(pts[0])
            i = r["raw_index"]
            pts = pts[i : i + 2]
        lines[k] = LineString([(q.x - x, q.y - y) for q in pts])
        assert lines[k].hausdorff_distance(LineString(r["xy_mm"])) < 0.01
    reject = load(run / "rejected.json")["excluded"]
    assert db["904B"].dxftype() == "DIMENSION" and "904B" not in lines
    assert any(q["id"] == "904B" and q["text"] == "240" for q in reject)
    col_lines = [LineString(r["xy_mm"]) for r in reject if "柱" in r["reason"]]
    masks = list(polygonize(col_lines))
    assert len(masks) == 15, len(masks)
    # 核对建筑图的柱框与结构柱，净长复量使用结构图放行的坐标。
    columns = [
        (c["element_id"], Polygon(c["profile_mm"]))
        for c in load(Path(src["p11"]) / "batch/parts_columns.json")["elements"]
    ]
    for _, c in columns:
        assert min(c.hausdorff_distance(m) for m in masks) < 0.01
    all_cols = unary_union(
        [c for _, c in columns] + [Polygon(v["ring"]) for v in drawing["pending"]]
    )
    assert all_cols.geom_type == "MultiPolygon" and len(all_cols.geoms) == len(masks)
    for mask in masks:
        assert min(mask.hausdorff_distance(c) for c in all_cols.geoms) < 0.01
    pairs = src["pairs"]
    assert not {q["id"] for q in pairs}.intersection(t["id"] for t in held)
    residual = []
    for row in pairs:
        hatch = db[row["hatches"][0]]
        assert isinstance(hatch, Hatch) and hatch.dxf.pattern_name == "普通砖"
        assert row["thickness_mm"] in (120, 240)
        residual.append(verify(row, lines, all_cols))
    assert all(
        Polygon(a["profile_mm"]).intersection(Polygon(b["profile_mm"])).area < 0.01
        for a, b in combinations(pairs, 2)
    )
    print(
        "已核对原图",
        len(lines),
        "条，柱框",
        len(masks),
        "处，交付",
        len(pairs),
        "组。最大复量误差 mm",
        max(residual),
    )
    zones = [(e["id"], Polygon(e["ring"])) for e in drawing["zones"]]
    full = search(
        drawing["edges"], columns, zones, src["settings"]["widths_mm"], brute=True
    )[0]
    assert {p["id"] for p in full} == {
        p["id"] for p in pairs + held if "reason" not in p or p.get("pending")
    }
    print("全遍历与空间索引的候选放行集合一致", len(full))
    for row in pairs:
        shifted = deepcopy(row)
        for q in shifted["centerline_mm"]:
            q[0] += 100
        try:
            verify(shifted, lines, all_cols)
        except AssertionError:
            continue
        raise AssertionError("漏报 " + row["id"])
    print("逐件 X 偏移 +100 mm 全部检出", len(pairs))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
