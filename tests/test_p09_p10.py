"""独立对照毫米放置、编号、剖面、错例、偏移和容差。"""

import ifcopenshell
import pytest

from cad2bim import p08, p09, p10
from cad2bim.ifc_engine.readback import read_model, compare, digest
from cad2bim.p02 import dump, load


@pytest.fixture(scope="module")
def batch(tmp_path_factory):
    return p09.process(root=tmp_path_factory.mktemp("p09"))


def test_one_column_and_spatial_tree(batch):
    for folder, base in [(batch, 0), (batch / "elevated", 3000)]:
        empty = ifcopenshell.open(str(folder / "empty.ifc"))
        assert not empty.by_type("IfcElement") and len(empty.by_type("IfcBuildingStorey")) == 2
        f = ifcopenshell.open(str(folder / "model.ifc"))
        assert f.schema == "IFC4" and len(f.by_type("IfcElement")) == 1
        obj = f.by_type("IfcColumn")[0]
        link = load(folder / "mapping.json")[0]
        assert f.by_guid(link["global_id"]) == obj and obj.Name == "C-001"
        floor = obj.ContainedInStructure[0].RelatingStructure
        assert obj.ObjectPlacement.PlacementRelTo == floor.ObjectPlacement
        assert floor.ObjectPlacement.RelativePlacement.Location.Coordinates == (0, 0, base)
        solid = obj.Representation.Representations[0].Items[0]
        assert solid.Position.Location.Coordinates == (0, 0, 0) and solid.Depth == 3900
        assert obj.ObjectPlacement.RelativePlacement.Location.Coordinates == (0, 0, 0)


def test_missing_and_slope(batch):
    for key in ("body", "storey"):
        check = read_model(batch / f"missing_{key}.ifc")
        assert not check["ok"] and check["elements"][0]["element_id"] == "C-001"
    slope = load(batch / "slope.json")
    assert slope["centres_mm"] == [[0, 0, 0], [3000, 0, 4000]]
    assert slope["elements"][0]["volume_m3"] == pytest.approx(0.1, abs=1e-12)
    assert len(slope["damaged"]["open_edges"]) == 3 and slope["damaged"]["volume_m3"] is None


def test_reopen_and_restore(batch, tmp_path):
    original = digest(batch / "model.ifc")
    run, r = p10.process(batch, tmp_path)
    assert r["ok"] and r["checks"] == dict(model=True, elevated=True, shifted=False, restored=True)
    assert load(run / "original.json") == load(run / "restored.json")
    assert original == digest(batch / "model.ifc")
    assert load(run / "shifted.json")["elements"][0]["delta_min_mm"] == [100, 0, 0]
    assert load(run / "elevated.json")["elements"][0]["max_mm"] == [400, 400, 6900]


@pytest.mark.parametrize("dx,ok", [(0, True), (1, True), (-1, True), (1.001, False), (-100, False)])
def test_distance_limit(batch, tmp_path, dx, ok):
    shifted = tmp_path / "copy.ifc"
    p10.shifted_copy(batch / "model.ifc", shifted, dx)
    result = compare(shifted, load(p10.CONFIG / "p10_column.json"))
    assert result["ok"] == ok and result["elements"][0]["delta_max_mm"][0] == pytest.approx(dx, abs=1e-9)


def test_mapping_volume_count(batch):
    expected = load(p10.CONFIG / "p10_column.json")
    path = batch / "model.ifc"
    assert not compare(path, expected, [])["ok"]
    expected["elements"][0]["volume_m3"] += 2e-12
    assert not compare(path, expected)["ok"]
    assert not compare(batch / "empty.ifc", expected)["ok"]
    expected["elements"] *= 2
    with pytest.raises(ValueError):
        compare(path, expected)


def test_spoofed_model(batch, tmp_path):
    f = ifcopenshell.open(str(batch / "model.ifc"))
    u = next(u for u in f.by_type("IfcSIUnit") if u.UnitType == "LENGTHUNIT")
    u.Prefix = None
    path = tmp_path / "metres.ifc"
    f.write(str(path))
    assert not read_model(path)["ok"]


def test_input_and_tamper(tmp_path):
    doc = p08.example()
    doc["elements"] = doc["elements"][:1]
    doc["elements"][0].update(z_bottom_mm=-200, z_top_mm=3700)
    doc["storeys"][0]["elevation_mm"] = -500
    source = tmp_path / "sample.json"
    dump(source, doc)
    folder, _ = p08.process(source, tmp_path / "p08")
    run = p09.process(folder, tmp_path)
    assert read_model(run / "model.ifc")["elements"][0]["min_mm"] == [0, 0, -200]
    with pytest.raises(ValueError):
        p10.process(run, tmp_path)
    (folder / "canonical_elements.json").write_text("[]", "utf8")
    with pytest.raises(ValueError, match="变动"):
        p09.process(folder, tmp_path)


def test_refusal_of_missing_table(tmp_path):
    source = tmp_path / "single.json"
    dump(source, p08.example()["elements"][0])
    folder, _ = p08.process(source, tmp_path)
    with pytest.raises(ValueError, match="storeys"):
        p09.process(folder, tmp_path)
