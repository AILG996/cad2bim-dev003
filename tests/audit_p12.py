"""独立核查 IFC 原生放置、内环、实体尺寸和原图标注。"""

import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from cad2bim.ifc_engine.readback import compare

import ezdxf
from ezdxf.entities import Hatch, LWPolyline
import ifcopenshell
import ifcopenshell.validate as validator


def read(path):
    return json.loads(path.read_text("utf8"))


def open_checked(path):
    logger = validator.json_logger()
    validator.validate(str(path), logger, express_rules=True)
    assert not logger.statements, logger.statements
    model = ifcopenshell.open(str(path))
    assert model.schema == "IFC4" and any(
        u.UnitType == "LENGTHUNIT" and u.Prefix == "MILLI" for u in model.by_type("IfcSIUnit")
    )
    return model


def area(curve):
    p = [q.Coordinates for q in curve.Points]
    assert p[0] == p[-1]
    return abs(math.fsum(a[0] * b[1] - b[0] * a[1] for a, b in zip(p, p[1:]))) / 2


def measure(element):
    body = element.Representation.Representations[0].Items[0]
    assert body.is_a("IfcExtrudedAreaSolid") and body.ExtrudedDirection.DirectionRatios == (0, 0, 1)
    pos = list(body.Position.Location.Coordinates)
    placement = element.ObjectPlacement
    while placement:
        local = placement.RelativePlacement
        assert local.Axis is None and local.RefDirection is None
        pos = [a + b for a, b in zip(pos, local.Location.Coordinates)]
        placement = placement.PlacementRelTo
    profile = body.SweptArea
    holes = getattr(profile, "InnerCurves", ())
    net = area(profile.OuterCurve) - sum(map(area, holes))
    xx, yy = zip(*(p.Coordinates for p in profile.OuterCurve.Points))
    return (
        min(xx) + pos[0],
        min(yy) + pos[1],
        max(xx) + pos[0],
        max(yy) + pos[1],
        pos[2],
        pos[2] + body.Depth,
        net,
        len(holes),
    )


def offset(run, report, key, eid, axis, dx):
    src = Path(report["groups"][key]["ifc"])
    model = ifcopenshell.open(str(src))
    obj = next(e for e in model.by_type("IfcElement") if e.Name == eid)
    point = obj.ObjectPlacement.RelativePlacement.Location
    coords = list(point.Coordinates)
    coords[axis] += dx
    point.Coordinates = coords
    table = read(run / key / "expected.json")
    links = read(src.parent / "mapping.json")
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "fault.ifc"
        model.write(str(dest))
        bad = compare(dest, table, links)
    errors = [e for e in bad["elements"] if e["issues"]]
    assert not bad["ok"] and len(errors) == 1 and errors[0]["element_id"] == eid
    deltas = [errors[0][field][axis] for field in ("delta_min_mm", "delta_max_mm")]
    print("两端偏移实测 mm", deltas)
    assert all(abs(d - dx) < 1e-8 for d in deltas)
    assert compare(src, table, links)["ok"]
    print(eid, errors[0]["issues"], "原文件复查通过")


def audit(run):
    report = read(run / "report.json")
    raw = ezdxf.readfile("data/sample/001/input/structure.dxf").entitydb
    assert raw["2686"].dxf.text == "KL9(2) 240x800"
    assert raw["2679"].dxf.text == "KL5(3A) 240x800" and raw["263D"].dxf.text == "240x500"
    assert "@" in raw["2609"].dxf.text and raw["41DD"].dxf.text == "h=150"
    arch = ezdxf.readfile("data/sample/002/input/architecture.dxf").entitydb
    assert [arch[k].dxf.text for k in ("A9DA", "A9DB")] == ["男厕", "女厕"]
    assert "结构标高H-0.400" in arch["E9FA"].dxf.text
    struct = ezdxf.readfile("data/sample/002/input/structure.dxf").entitydb
    hatch = struct["3DD90"]
    assert isinstance(hatch, Hatch) and len(hatch.paths) == 4
    sizes = []
    for key in ("3DD91", "3DD92", "3DD93", "3DD94"):
        line = struct[key]
        assert isinstance(line, LWPolyline) and line.closed and not line.has_arc
        xs, ys = zip(*line.get_points("xy"))
        sizes.append((max(xs) - min(xs), max(ys) - min(ys)))
    print("建筑 E9FA 结构降差 400 mm，结构填充 3DD90 四个闭合分区")
    cases = {}
    for key, (sid, nb, ns) in dict(
        frame=("F2", 11, 11), drop=("F5", 0, 4), before=("T1", 3, 1), demo=("T1", 3, 1)
    ).items():
        path = Path(report["groups"][key]["ifc"])
        model = open_checked(path)
        assert len(model.by_type("IfcBeam")) == nb and len(model.by_type("IfcSlab")) == ns
        objects = model.by_type("IfcElement")
        table = {e.Name: measure(e) for e in objects}
        assert len(table) == len(objects) == nb + ns
        assert all(o.ContainedInStructure[0].RelatingStructure.Name == sid for o in objects)
        refs = read(run / key / "expected.json")["elements"]
        for r in refs:
            x, y, u, v, z, t, net, _ = table[r["element_id"]]
            assert [x, y, z] == r["min_mm"] and [u, v, t] == r["max_mm"]
            assert abs(net * (t - z) / 1e9 - r["volume_m3"]) < 1e-12
        cases[key] = table
        print(key, "IFC4 EXPRESS、放置、面积及标高通过", len(objects))
    offset(run, report, "frame", "F2-KL9-1", 0, 100.0)
    offset(run, report, "drop", "F5-WC-01", 2, 280.0)
    f = cases["frame"]
    assert f["F2-KL9-1"][:6] == (280, 16460, 7670, 16700, 3000, 3800)
    assert f["F2-KL9-2"][:6] == (8120, 16460, 11530, 16700, 3000, 3800)
    assert f["F2-KL10-1"][:4] == (8020, -120, 11480, 120)
    assert f["F2-KL5-2"][:6] == (11690, 6720, 11930, 11700, 3300, 3800)
    assert f["F2-KL5-3"][:6] == (11690, 12100, 11930, 16350, 3000, 3800)
    assert f["F2-S-02"][:6] == (120, 1020, 7670, 6480, 3650, 3800)
    assert f["F2-S-11"][6] == 3780 * 1660 - 160 * 110 - 160 * 160 - 300 * 300
    wc = [
        (4400, 200, 10650, 3100),
        (10850, 200, 12000, 3100),
        (15200, 200, 17400, 2997.847656),
        (17600, 200, 22200, 2997.847656),
    ]
    assert sorted(v[:6] for v in cases["drop"].values()) == [(*b, 15930, 16050) for b in wc]
    for (w, h), (x, y, u, v) in zip(sizes, wc, strict=True):
        assert abs(w - (u - x)) < 0.01 and abs(h - (v - y)) < 0.01
    a, b = cases["before"], cases["demo"]
    assert [k for k in a if a[k] != b[k]] == ["TEST-B1"]
    assert a["TEST-B1"][4] == 2500 and b["TEST-B1"][4] == 2350
    assert b["TEST-S"] == (0, 0, 4000, 3000, 2880, 3000, 11000000, 1)
    assert b["TEST-S"][6] * 120 / 1e9 == 1.32
    assert b["TEST-D"][6] == 5000 * 200
    slope = open_checked(run / "slope.ifc").by_type("IfcBeam")[0]
    coords = slope.Representation.Representations[0].Items[0].Coordinates.CoordList
    assert [tuple(sum(col) / 4 for col in zip(*q)) for q in (coords[:4], coords[4:])] == [
        (0, 0, 0),
        (3000, 0, 4000),
    ]
    assert (
        math.dist(coords[0], coords[1])
        * math.dist(coords[1], coords[2])
        * math.dist(coords[0], coords[4])
        / 1e9
        == 0.1
    )
    print("仅首跨变化，净板 1.32 m³，空间斜梁 IFC4 EXPRESS 通过，体积 0.1 m³")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
