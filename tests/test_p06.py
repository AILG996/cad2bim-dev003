"""P06 的可解析算例、错误输入、引线与交点保护。"""

from copy import deepcopy
from itertools import combinations
from math import cos, sin, pi

import pytest

from cad2bim import p06
from cad2bim.geo.axes import (
    axis_groups,
    bind,
    center_type,
    check_spacing,
    clip,
    crossing,
    extension_hints,
    pair_texts,
    solve,
)
from cad2bim.p06_demo import sample


def segment(id, a, b):
    return dict(id=id, key=id, layer="GRID", dotted=True, a_mm=a, b_mm=b)


def bubble(id, label, point):
    return dict(
        id=id,
        label=label,
        center_mm=point,
        radius_mm=250,
        layer="GRID-NOTE",
        leader=None,
        axis_id=None,
        reason=None,
    )


def axis_data(a, b):
    return dict(a_mm=a, b_mm=b)


def test_manual_origin_and_wall():
    v = sample("base")
    assert v["counts"]["segments"] == 3 and v["counts"]["named"] == 2
    assert {s["id"] for g in v["axes"] for s in g["pieces"]} == {"AX", "BX", "AY"}
    assert v["intersections"][0]["point_mm"] == [3000, 2000]
    assert v["intersections"][0]["labels"] == ["1", "A"]
    assert sum(len(g["gaps_mm"]) for g in v["axes"]) == 1


def test_shifted_bubble_cannot_change_position():
    v = sample("move")
    c = next(b for b in v["bubbles"] if b["id"] == "CT")
    assert c["center_mm"] == [3900, 7400] and c["leader"]["points_mm"][-1] == [3000, 6000]
    assert v["intersections"] == sample("base")["intersections"]
    assert all(g["reason"] == "两端同号" for g in v["axes"])


@pytest.mark.parametrize("mode", ["mask", "conflict"])
def test_ambiguous_or_absent(mode):
    v = sample(mode)
    g = next(a for a in v["axes"] if a["direction"] == "竖")
    assert g["status"] == "待核" and g["label"] is None and not v["intersections"]
    assert g["reason"] == ("两端轴号冲突" if mode == "conflict" else "未绑定有效轴号")


def test_parallel_demo():
    v = sample("parallel")
    assert {tuple(p["point_mm"]) for p in v["intersections"]} == {(3000, 2000), (7600, 2000)}
    assert all("A" in p["labels"] for p in v["intersections"])


@pytest.mark.parametrize("deg", [0, 10, 45, 83, 100, 179, 220])
def test_arbitrary_rotation_and_large_translation(deg):
    angle = deg * pi / 180

    def pt(x, y):
        return [1000000 + cos(angle) * x - sin(angle) * y, -2180000 + sin(angle) * x + cos(angle) * y]

    a = axis_data(pt(3000, 0), pt(3000, 4000))
    b = axis_data(pt(-1000, 2000), pt(5000, 2000))
    c = axis_data(pt(5000, 0), pt(5000, 4000))
    assert crossing(a, b) == pytest.approx(pt(3000, 2000), abs=1e-6, rel=0)
    assert crossing(a, c) is None


def test_nonparallel_but_outside():
    assert crossing(axis_data([3, 4], [3, 9]), axis_data([0, 0], [7, 0])) is None
    assert crossing(axis_data([0, 0], [5000, 0]), axis_data([100, 1], [5100, 1.0000001])) is None
    assert clip([0, 0], [10, 0], [2, -1, 4, 1]) == ([2, 0], [4, 0])
    assert clip([0, 3], [10, 3], [2, -1, 4, 1]) is None


def test_parallel_fragments_and_reverse_direction():
    parts = [
        segment("a", [1, 6000], [1, 3000]),
        segment("b", [0, -9000], [0, 0]),
        segment("c", [4, 0], [4, 3000]),
        segment("d", [1, 19000], [1, 27000]),
    ]
    groups = axis_groups(parts)
    assert sorted(len(a["pieces"]) for a in groups) == [1, 1, 2]
    assert len([g for g in groups if g["gaps_mm"]]) == 1


def test_pairing_dense_circles():
    circles = [bubble("a", None, [0, 0]), bubble("b", None, [520, 0])]
    texts = [
        dict(id="x", point_mm=[0, 0], label="A", layer="TEXT"),
        dict(id="y", point_mm=[520, 0], label="B", layer="TEXT"),
    ]
    assert [c["label"] for c in pair_texts(circles, texts)] == ["A", "B"]
    texts[1]["point_mm"] = [60, 0]
    assert not any(b["label"] for b in pair_texts(circles, texts))
    circles[1]["center_mm"] = [110, 0]
    assert not any(b["label"] for b in pair_texts(circles, texts[:1]))


def test_multi_entity_leader_wins_over_nearer_line():
    axes = axis_groups([segment("a", [0, 0], [0, 6000]), segment("b", [400, 0], [400, 6000])])
    c = bubble("ref", "1", [400, 7500])
    links = [
        dict(id="l1", points_mm=[[150, 7500], [0, 7500]]),
        dict(id="l2", points_mm=[[0, 7500], [0, 6000]]),
    ]
    bind(axes, [c], links, [-1000, -1000, 3000, 9000])
    assert c["leader"]["source_ids"] == ["l1", "l2"]
    assert [g["label"] for g in axes] == ["1", None]


def test_duplicate_names_across_axes():
    gs = axis_groups([segment("a", [0, 0], [0, 5000]), segment("b", [1200, 0], [1200, 5000])])
    cs = [bubble("C1", "1", [0, -500]), bubble("C2", "1", [1200, -500])]
    bind(gs, cs, [], [-500, -1000, 2000, 6000])
    assert all(g["label"] is None and "同名" in g["reason"] for g in gs)


def test_annotated_extension_is_not_entity_axis():
    a = bubble("a", "A", [-5000, 400])
    b = bubble("b", "A", [5000, 400])
    a["leader"] = dict(points_mm=[[-4750, 400], [-3000, 400]])
    b["leader"] = dict(points_mm=[[4750, 400], [3000, 400]])
    assert extension_hints([], [a, b])[0]["label_hint"] == "A"
    assert not extension_hints([], [a])
    g = sample("base")
    for key in ("axes", "intersections", "issues", "counts", "bubbles"):
        g.pop(key)
    result = solve(g, [], [], [], [])
    assert not result["intersections"]


def test_conflicting_spacing_inhibits_handoff():
    d = sample("parallel")
    check = dict(from_axis="1", to_axis="2", distance_mm=4589)
    copy = deepcopy(d)
    transfer = p06.summarize(d, [check])
    assert transfer["hold_reason"] and not transfer["intersections"]
    assert copy["intersections"] == d["intersections"]
    assert check_spacing(d["axes"], [dict(check, distance_mm=4590)], d["bubbles"])[0]["status"] == "通过"


def test_dashes_and_center_patterns():
    assert center_type("2", [1200, -300, 50, -300])
    assert not center_type("DASH", [10, -2])
    assert not center_type("Continuous", [])
    assert center_type("CENTER2", [])


def test_unique_intersection_for_each_pair():
    g = sample("parallel")
    assert sum(crossing(a, b) is not None for a, b in combinations(g["axes"], 2)) == len(g["intersections"])


def test_mixed_unit_guard(tmp_path):
    f = tmp_path / "sample" / "run"
    f.mkdir(parents=True)
    p = f / "report.json"
    p06.dump(p, dict(pack_id="sample", run_id="run", version="P05.1", unit="m", coordinate_system="WCS"))
    with pytest.raises(ValueError, match="坐标系"):
        p06.inputs(p, None)


def test_tick_layer_does_not_extend_body():
    v = sample("base")
    s = segment("BODY", [1000, 0], [1000, 6000])
    extension = dict(segment("DIM", [1000, -1700], [1000, 0]), layer="AXIS", dotted=False)
    ticks = [dict(id=f"t{i}", layer="AXIS", points_mm=[[i * 500, -1600], [i * 500, -1400]]) for i in range(7)]
    r = solve(v, [s, extension], ticks, [], [])
    assert r["axes"][0]["a_mm"] == [1000, 0]
    assert len(r["axes"][0]["pieces"]) == 1


def test_paper_edge_assigns_same_sheet_bubble_by_leader_tip():
    gs = axis_groups([segment("body", [0, 0], [0, 3000])])
    inside = bubble("a", "1", [0, 4250])
    other = bubble("b", "2", [0, 5500])
    leads = [dict(id="a", points_mm=[[0, 4000], [0, 3000]]), dict(id="b", points_mm=[[0, 5750], [0, 8000]])]
    labels = [inside, other]
    bind(gs, labels, leads, [-400, -500, 500, 3500])
    assert [c["id"] for c in labels] == ["a"] and gs[0]["label"] == "1"
