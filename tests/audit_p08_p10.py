"""独立复核。只用 IFC 明文实体、放置链和鞋带公式，不用生产网格读写函数。"""

import json
from pathlib import Path
import sys
import ifcopenshell
import ifcopenshell.validate as validator


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def inspect_column(path, dx_mm, z_mm):
    f = ifcopenshell.open(str(path))
    assert len(f.by_type("IfcElement")) == 1 and f.schema == "IFC4"
    units = f.by_type("IfcProject")[0].UnitsInContext.Units
    assert [(u.Prefix, u.Name) for u in units if u.UnitType == "LENGTHUNIT"] == [("MILLI", "METRE")]
    column = f.by_type("IfcColumn")[0]
    assert column.Name == "C-001"
    parent = column.ContainedInStructure[0].RelatingStructure
    assert parent.Name == ("F2" if z_mm else "F1") and parent.Elevation == z_mm
    solid = column.Representation.Representations[0].Items[0]
    assert solid.ExtrudedDirection.DirectionRatios == (0, 0, 1)
    offset = list(solid.Position.Location.Coordinates)
    link = column.ObjectPlacement
    while link:
        frame = link.RelativePlacement
        assert frame.Axis is None and frame.RefDirection is None
        offset = [a + b for a, b in zip(offset, frame.Location.Coordinates)]
        link = link.PlacementRelTo
    points = [p.Coordinates for p in solid.SweptArea.OuterCurve.Points]
    area_mm2 = abs(sum(x * v - y * u for (x, y), (u, v) in zip(points, points[1:]))) / 2
    assert area_mm2 == 160000 and solid.Depth == 3900 and points[0] == points[-1]
    lo = [min(p[i] for p in points) + offset[i] for i in (0, 1)] + [offset[2]]
    hi = [max(p[i] for p in points) + offset[i] for i in (0, 1)] + [offset[2] + solid.Depth]
    assert lo == [dx_mm, 0, z_mm] and hi == [dx_mm + 400, 400, z_mm + 3900]
    return dict(min_mm=lo, max_mm=hi, volume_m3=area_mm2 * solid.Depth / 1e9, global_id=column.GlobalId)


def audit(run):
    report = load(run / "report.json")
    assert report["ok"] and report["demo"]
    model = Path(report["model"])
    folder = model.parent
    p8 = Path(load(folder / "report.json")["p08"])
    assert [r["element_id"] for r in load(p8 / "canonical_elements.json")] == ["C-001"]
    assert [r["element_id"] for r in load(p8 / "errors.json")] == ["C-002", "C-003", "C-004"]
    files = [
        model,
        folder / "empty.ifc",
        folder / "slope.ifc",
        folder / "elevated" / "empty.ifc",
        folder / "elevated" / "model.ifc",
        run / "shifted.ifc",
    ]
    for path in files:
        logger = validator.json_logger()
        validator.validate(str(path), logger, express_rules=True)
        assert not logger.statements, logger.statements
    print("IFC4 结构及 EXPRESS 规则检查通过", len(files))
    for key, path, dx, z in [
        ("original", model, 0, 0),
        ("shifted", run / "shifted.ifc", 100, 0),
        ("restored", model, 0, 0),
        ("elevated", folder / "elevated" / "model.ifc", 0, 3000),
    ]:
        actual = inspect_column(path, dx, z)
        row = load(run / (key + ".json"))["elements"][0]
        assert all(row[k] == v for k, v in actual.items())
        print(key, actual)
    assert load(run / "original.json") == load(run / "restored.json")
    assert (
        load(run / "shifted.json")["elements"][0]["global_id"]
        == load(run / "original.json")["elements"][0]["global_id"]
    )
    print("原始实体、手算值和三角网回读逐项相同")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
