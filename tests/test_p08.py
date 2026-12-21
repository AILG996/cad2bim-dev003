"""P08 字段、几何、引用及批次隔离。"""

from copy import deepcopy
import pytest
from cad2bim import p08
from cad2bim.ifc_engine.record_schema import example
from cad2bim.ifc_engine.records import validate_batch
from cad2bim.p02 import dump, load


def test_sample_contract(tmp_path):
    folder, r = p08.process(None, tmp_path)
    assert (r["total"], r["accepted"], r["rejected"]) == (4, 1, 3)
    rows = load(folder / "validation.json")
    assert rows[0]["metrics"] == dict(height_mm=3900, area_mm2=160000, volume_m3=0.624)
    assert [row["issues"][0]["field"] for row in rows[1:]] == ["z_top_mm", "thickness_mm", "profile_mm"]
    crossing = rows[-1]["issues"][0]
    assert crossing["edges"] == [1, 3] and crossing["point_mm"] == [200, 200]
    assert load(folder / "canonical_elements.json") == example()["elements"][:1]


@pytest.mark.parametrize(
    "k,value,code",
    [
        ("z_bottom_mm", None, "type"),
        ("z_top_mm", 0, "height"),
        ("z_top_mm", float("inf"), "nonfinite"),
        ("height_mm", 3901, "height_mismatch"),
        ("width_mm", True, "type"),
        ("thickness_mm", 300, "section_dimensions"),
        ("unit", "m", "const"),
        ("confidence", 1.1, "maximum"),
        ("ifc_class", "IfcBeam", "category_mismatch"),
        ("profile_mm", [[0, 0], [1, 0], [1, 0], [0, 1]], "repeated_vertex"),
        ("holes_mm", [[[0, 0], [30, 0], [30, 30]]], "hole_outside"),
        ("parent_id", "missing", "unresolved"),
        ("host_id", "C-001", "self_reference"),
        ("provenance", {}, "missing"),
    ],
)
def test_bad_field(k, value, code):
    e = example()["elements"][0]
    e[k] = value
    accepted, entries = validate_batch([e])
    assert not accepted and code in [i["code"] for i in entries[0]["issues"]]


def test_closure_and_hole():
    e = example()["elements"][0]
    e.pop("unit")
    e["profile_mm"].pop()
    e.update(z_bottom_mm=-3900, z_top_mm=0, holes_mm=[[[10, 10], [20, 10], [20, 20], [10, 20]]])
    original = deepcopy(e)
    accepted, entries = validate_batch([e], unit="mm")
    assert e == original and len(accepted[0]["profile_mm"]) == 5 and len(accepted[0]["holes_mm"][0]) == 5
    assert entries[0]["metrics"]["volume_m3"] == pytest.approx((400 * 400 - 100) * 3900 / 1e9, abs=1e-12)


def test_bad_chain_and_cycles():
    a = example()["elements"][0]
    b = dict(a, element_id="B", parent_id="C-001")
    c = dict(a, element_id="C", parent_id="B")
    assert not validate_batch([a, a, b, c])[0]
    assert not validate_batch([dict(a, parent_id="C"), b, c])[0]
    assert not validate_batch([dict(a, z_top_mm=None), b, c])[0]
    assert len(validate_batch([c, b, a])[0]) == 3


def test_input_shapes(tmp_path):
    e = example()["elements"][0]
    for i, doc in enumerate([e, [e], dict(elements=[e])]):
        source = tmp_path / f"{i}.json"
        dump(source, doc)
        folder, _ = p08.process(source, tmp_path)
        assert load(folder / "canonical_elements.json") == [e]
    with pytest.raises(ValueError):
        p08.strict_object([("a", 1), ("a", 2)])
    with pytest.raises(ValueError):
        p08.unpack(dict(unit="m", elements=[e]))
    assert p08.main(["--input", str(tmp_path / "absent")]) == 2


def test_inert_input(tmp_path):
    e = example()["elements"][0]
    e["element_id"] = "</script><script>alert(1)</script>"
    source = tmp_path / "x.json"
    dump(source, [e, None])
    run, r = p08.process(source, tmp_path)
    assert (
        r["accepted"] == 1
        and r["rejected"] == 1
        and e["element_id"] not in (run / "index.html").read_text("utf8")
    )
