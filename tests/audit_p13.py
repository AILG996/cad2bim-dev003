"""独立复核公开 001 的源图控制点和四组 IFC。仅在测试中使用固定对照样本。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import math

import ezdxf
from ezdxf.entities import Insert, LWPolyline
import ifcopenshell
import ifcopenshell.validate as validator
import ifcopenshell.util.placement
from shapely import Polygon
from shapely.ops import unary_union

from cad2bim.ifc_engine.readback import compare
from cad2bim.p02 import load


def assert_near(x, y, eps=1e-6):
    assert math.isclose(x, y, rel_tol=0, abs_tol=eps), (x, y)


def original():
    root = Path("data/sample/001/input")
    st = ezdxf.readfile(root / "structure.dxf").entitydb
    ar = ezdxf.readfile(root / "architecture.dxf").entitydb
    assert (
        "筏板厚度为600mm" in st["52C6"].dxf.text
        and st["538A"].dxf.text.strip() == "-0.80m"
    )
    # 用块矩阵直接落到世界坐标，按题规 1/A 轴归零。
    grid, roof_grid = st["54FC"], st["560A"]
    contour, opening = st["52B9"], st["5602"]
    assert isinstance(grid, Insert) and isinstance(roof_grid, Insert)
    assert isinstance(contour, LWPolyline) and isinstance(opening, LWPolyline)
    tr = grid.matrix44()
    x = tr.transform(st["2984"].dxf.start).x
    y = tr.transform(st["297A"].dxf.start).y
    ring = [(round(q.x - x, 6), round(q.y - y, 6)) for q in contour.vertices_in_wcs()]
    assert all(st[h].dxf.text.strip() == "h=140" for h in ("41D7", "41D9"))
    assert [float(ar[h].dxf.text) for h in ("CF1A", "CF21", "CF2D")] == [
        10.5,
        11.698,
        12.055,
    ]
    # 仅用建筑 DXF 外檐六条边，独立构造 L 型投影，另减结构图一个留洞。
    x = ar["67F2"].dxf.start.x
    y = ar["67FC"].dxf.start.y
    lines = [ar[h] for h in ("66F4", "66F7", "66F8", "66F9", "66FA", "66FC")]
    from shapely.ops import polygonize

    polys = list(
        polygonize(
            [
                [
                    (round(q.x - x, 3), round(q.y - y, 3))
                    for q in [line.dxf.start, line.dxf.end]
                ]
                for line in lines
            ]
        )
    )
    assert len(polys) == 1
    hole = Polygon(
        [
            (
                round(pt.x - roof_grid.matrix44().transform(st["2984"].dxf.start).x, 3),
                round(pt.y - roof_grid.matrix44().transform(st["297A"].dxf.start).y, 3),
            )
            for pt in opening.vertices_in_wcs()
        ]
    )
    assert hole.area == 90000
    return Polygon(ring), polys[0].difference(hole)


def audit(run):
    report = load(run / "report.json")
    assert report["case_key"] == "sample:001"
    raft, roof = original()
    for group, info in report["groups"].items():
        path = Path(info["ifc"])
        log = validator.json_logger()
        validator.validate(str(path), log, express_rules=True)
        assert not log.statements, log.statements
        model = ifcopenshell.open(str(path))
        assert model.schema == "IFC4" and any(
            u.UnitType == "LENGTHUNIT" and u.Prefix == "MILLI"
            for u in model.by_type("IfcSIUnit")
        )
        table = load(run / group / "expected.json")
        rows = compare(path, table)
        assert (
            rows["ok"]
            and len(rows["elements"])
            == {"raft": 1, "roof": 6, "steps": 2, "gable": 2}[group]
        )
        if group == "raft":
            footing = model.by_type("IfcFooting")[0]
            body = footing.Representation.Representations[0].Items[0]
            assert body.Depth == 600
            z = ifcopenshell.util.placement.get_local_placement(
                footing.ObjectPlacement
            )[2, 3]
            assert_near(z + body.Position.Location.Coordinates[2], -1400)
            actual = Polygon(
                [pt.Coordinates for pt in body.SweptArea.OuterCurve.Points]
            )
            assert actual.symmetric_difference(raft).area < 0.01
        if group == "roof":
            projections = []
            for slab in model.by_type("IfcSlab"):
                assert slab.PredefinedType == "ROOF"
                body = slab.Representation.Representations[0].Items[0]
                assert body.Closed
                z0 = ifcopenshell.util.placement.get_local_placement(
                    slab.ObjectPlacement
                )[2, 3]
                coords = body.Coordinates.CoordList
                for tri in body.CoordIndex:
                    face = Polygon([coords[i - 1][:2] for i in tri])
                    if face.area > 1e-6:
                        projections.append(face)
                for x, y, z in coords:
                    if (x, y) in [(7880, 3930), (7880, 14050)]:
                        assert (
                            min(abs(z + z0 - level) for level in [12055, 11915]) < 0.01
                        )
                    if (x, y) in [(3000, 14980), (6950, 14980)]:
                        assert min(abs(z + z0 - level) for level in [11698, 11558]) < 1
            assert unary_union(projections).symmetric_difference(roof).area < 0.01
        vol = sum(o["volume_m3"] for o in rows["elements"])
        assert_near(
            vol,
            dict(
                raft=raft.area * 600 / 1e9,
                roof=roof.area * 140 / 1e9,
                steps=3.3,
                gable=3.6,
            )[group],
            1e-12,
        )
        print(group, "IFC4 EXPRESS、尺寸与体积通过", vol)
        # 改独立临时副本的单个实例，所有同组邻件必须不受影响。
        obj = model.by_type("IfcElement")[0]
        placement = obj.ObjectPlacement.RelativePlacement.Location
        x, y, z = placement.Coordinates
        placement.Coordinates = (x, y, z + 100.0)
        with TemporaryDirectory() as temp:
            altered = Path(temp) / "shift.ifc"
            model.write(str(altered))
            result = compare(altered, table)
            hits = [e for e in result["elements"] if e["issues"]]
            assert (
                not result["ok"]
                and len(hits) == 1
                and hits[0]["element_id"] == obj.Name
            )
            assert_near(hits[0]["delta_min_mm"][2], 100)
            assert compare(path, table)["ok"]
            print(obj.Name, hits[0]["issues"], "原件复查通过")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
