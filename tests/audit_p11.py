"""独立验算 001 的 GS-09。直接读取原图尺寸字样与 IFC 放置链，不调用生产测量算法。"""

from pathlib import Path
import sys
import json
from hashlib import sha256

import ezdxf
from ezdxf.entities import Dimension, Text, MText
import ifcopenshell
import ifcopenshell.validate as validator


def read(path):
    return json.loads(path.read_text("utf8"))


def audit(run):
    info = read(run / "report.json")
    original = Path("data/sample/001/input/structure.dxf")
    assert sha256(original.read_bytes()).hexdigest() == info["sha256"]
    db = ezdxf.readfile(original).entitydb
    assert db["46BE"].dxf.text == db["4F2B"].dxf.text == "KZ6"
    assert db["4F2A"].dxf.text == "二层板面~三层板面"
    assert db["2837"].dxf.text == "2" and db["281C"].dxf.text == "3"
    zb, zt = [float(db[k].dxf.text) * 1000 for k in ("2838", "281D")]
    assert (zb, zt) == (3800, 7100)

    def dim(key):
        entity = db[key]
        assert isinstance(entity, Dimension)
        block = entity.get_geometry_block()
        assert block is not None
        values = []
        for e in block:
            if isinstance(e, (Text, MText)):
                label = e.plain_text()
                assert isinstance(label, str)
                values.append(float(label))
        assert len(values) == 1
        return values[0]

    left, right, below, above = map(dim, ["489E", "488F", "48BC", "48AD"])
    assert (left, right, below, above) == (230, 120, 280, 120)
    assert left + right == dim("4EAF") == 350 and below + above == dim("4EA2") == 400
    assert (left + right) * (below + above) * (zt - zb) / 1e9 == 0.462
    # 从题面两段轴距及图上四个标注另算，另两柱抽查不同轴号与截面。
    controls = {
        "F2-KZ6-3-A-A6C": [7790 + 4020 - left, -below, 7790 + 4020 + right, above],
        "F2-KZ1-1-B-A6E": [-120, 900 - 250, 230, 900 + 120],
        "F2-KZ4-2-A-A65": [7790 - 120, -120, 7790 + 230, 180],
    }
    for label, total in (("single", 1), ("batch", 12)):
        path = Path(info[label]["ifc"])
        logger = validator.json_logger()
        validator.validate(str(path), logger, express_rules=True)
        assert not logger.statements, logger.statements
        model = ifcopenshell.open(str(path))
        assert model.schema == "IFC4"
        assert len(model.by_type("IfcElement")) == len(model.by_type("IfcColumn")) == total
        assert any(u.UnitType == "LENGTHUNIT" and u.Prefix == "MILLI" for u in model.by_type("IfcSIUnit"))
        links = read(path.parent / "mapping.json")
        columns = {o.Name: o for o in model.by_type("IfcColumn")}
        assert len(columns) == len(links) == total
        for link in links:
            column = columns[link["element_id"]]
            assert model.by_guid(link["global_id"]) == column
            floor = column.ContainedInStructure[0].RelatingStructure
            assert floor.Name == "F2" and floor.Elevation == 3900
            body = column.Representation.Representations[0].Items[0]
            assert body.is_a("IfcExtrudedAreaSolid") and body.ExtrudedDirection.DirectionRatios == (0, 0, 1)
            pos = list(body.Position.Location.Coordinates)
            placement = column.ObjectPlacement
            while placement is not None:
                local = placement.RelativePlacement
                assert local.Axis is None and local.RefDirection is None
                pos = [a + b for a, b in zip(pos, local.Location.Coordinates)]
                placement = placement.PlacementRelTo
            assert pos[2] == zb and pos[2] + body.Depth == zt
            if column.Name in controls:
                corners = [p.Coordinates for p in body.SweptArea.OuterCurve.Points]
                xx, yy = zip(*corners)
                actual = [min(xx) + pos[0], min(yy) + pos[1], max(xx) + pos[0], max(yy) + pos[1]]
                assert actual == controls[column.Name]
                print(label, column.Name, actual, zb, zt)
        assert set(list(controls)[: min(total, 3)]) <= columns.keys()
        print(label, "IFC4 EXPRESS 检查通过，编号、楼层与绝对标高通过", total)
    print("KZ6 四向原始注记", left, right, below, above, "mm，体积 0.462 m³")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
