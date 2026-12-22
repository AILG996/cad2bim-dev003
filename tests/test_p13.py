"""P13 独立手算、边界退回和故障注入。"""

import pytest
from shapely import box, LineString
from cad2bim.geo.subroof import facets, foundation, mesh, roof
from cad2bim.geo.subroof_sources import common_edges, frame, raft_level
from cad2bim.p13 import check_roof, steps_demo, gable_demo
from cad2bim.ifc_engine.readback import measure

CTX = dict(view="测试", sid="T1", sheet="手算")
A, B, C, D, PEAK = (0, 0), (4000, 0), (4000, 4000), (0, 4000), (2000, 2000)
EDGES = [[A, B], [B, C], [C, D], [D, A], [A, PEAK], [B, PEAK], [C, PEAK], [D, PEAK]]
LINES = [dict(id=str(i), xy=line) for i, line in enumerate(EDGES)]
CONTROLS = [dict(xy_mm=A, z_mm=3100), dict(xy_mm=PEAK, z_mm=4100)]


def test_steps():
    rows, refs, _ = steps_demo()
    assert [(e["z_bottom_mm"], e["z_top_mm"]) for e in rows] == [
        (-1600, -1200),
        (-1200, -900),
    ]
    assert sum(r["volume_m3"] for r in refs) == pytest.approx(3.3)


@pytest.mark.parametrize("height", [0, -20, float("nan"), float("inf")])
def test_invalid_steps(height):
    with pytest.raises(ValueError):
        foundation([(box(0, 0, 4, 4), height, "1")], -20, CTX)


def test_shift_upper():
    with pytest.raises(ValueError, match="越出"):
        foundation([(box(0, 0, 4, 4), 1, "1"), (box(2, 2, 5, 5), 2, "2")], -4, CTX)


def test_signed_note():
    t = dict(text="筏板顶面标高___", bbox_mm=[0, 0], height_mm=250)
    note = dict(text="-0.80m", bbox_mm=[2500, 55])
    assert raft_level([t, note])[0] == -800
    for rows in [[t], [t, note, note], [t, dict(note, bbox_mm=[2500, 499])]]:
        with pytest.raises(ValueError):
            raft_level(rows)


def test_no_frame():
    outline = dict(bbox_mm=[10, 20, 80, 90])
    mark = dict(bbox_mm=[0, 0, 100, 100])
    assert frame([outline, mark], mark) == [outline]
    with pytest.raises(ValueError):
        frame([outline], dict(mark, exclusion="非本题"))


def test_topology_layer_independent():
    a = [dict(e, type="LINE", layer="改名甲") for e in LINES]
    b = [dict(e, type="LINE", layer="改名乙", xy=e["xy"][::-1]) for e in LINES]
    assert len(common_edges(a, b)) == 8
    with pytest.raises(ValueError):
        common_edges(a, b[:-1])


@pytest.mark.parametrize("extra", [[A, B], [A, (-100, 0)], [B, B]])
def test_bad_network(extra):
    with pytest.raises(ValueError):
        facets(EDGES + [extra])


def test_pyramid():
    rows, refs, info = roof(LINES, CONTROLS, [box(1600, 200, 2200, 500)], 120, CTX)
    assert len(rows) == 4 and info["slope"] == 0.5
    assert sum(len(e["holes_mm"]) for e in rows) == 1
    assert sum(r["volume_m3"] for r in refs) == pytest.approx(1.8984, abs=1e-12, rel=0)
    for e, r in zip(rows, refs):
        obj = measure(e["vertices_mm"], e["faces"])
        assert obj["volume_m3"] == pytest.approx(r["volume_m3"], abs=1e-12, rel=0)


@pytest.mark.parametrize(
    "holes",
    [
        [box(1900, 1900, 2100, 2100)],
        [box(0, -20, 10, 0)],
        [box(1200, 100, 1500, 200)] * 2,
    ],
)
def test_bad_holes(holes):
    with pytest.raises(ValueError, match="洞口"):
        roof(LINES, CONTROLS, holes, 100, CTX)


@pytest.mark.parametrize(
    "point,z", [(PEAK, 4200), (A, 3000), ((200, 300), 3300), ((1000, 1000), 3900)]
)
def test_inconsistent_controls(point, z):
    with pytest.raises(ValueError):
        roof(LINES, CONTROLS + [dict(xy_mm=point, z_mm=z)], [], 100, CTX)


def test_negative_thickness():
    with pytest.raises(ValueError):
        mesh(box(0, 0, 20, 20), LineString([A, B]), 1000, 0.5, -10)


def test_inverse_slope_same_bounds():
    items, refs, _ = gable_demo()
    for item, ref in zip(items, refs):
        obj = measure(item["vertices_mm"], item["faces"])
        obj.update(global_id="test", step_id=1)
        assert check_roof(item, ref, obj)["max_z_error_mm"] < 1e-8
        obj["vertices_mm"] = [[x, y, 7050 - z] for x, y, z in obj["vertices_mm"]]
        with pytest.raises(ValueError, match="实测坡向"):
            check_roof(item, ref, obj)
