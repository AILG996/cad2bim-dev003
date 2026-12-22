"""P14 解析几何、消歧、柱裁切和误选回归。"""

from itertools import product
from math import cos, sin
import pytest
from shapely import box
from cad2bim.geo.wall_edges import (
    measure_pair,
    project,
    clear_columns,
    search,
    split_conflicts,
)
from cad2bim.p14 import classify, demos, reserve

A = [[0, 0], [4000, 0]]
B = [[1000, 200], [5000, 200]]


def test_public_contract():
    result = demos()[0]["result"]
    assert result["thickness_mm"] == 200
    assert result["overlap_length_mm"] == 3000
    assert result["centerline_mm"] == [[1000, 100], [4000, 100]]


@pytest.mark.parametrize("theta", [0, 0.34, 1.3, 2.7, 3.14159, 4.2, 5.5])
def test_rotation_and_direction(theta):
    def rotate(p):
        x, y = p
        return [
            590000 + x * cos(theta) - y * sin(theta),
            240000 + x * sin(theta) + y * cos(theta),
        ]

    a, b = [[rotate(q) for q in seg] for seg in (A, B)]
    result = measure_pair(a, b)
    assert result["thickness_mm"] == 200
    assert result["overlap_length_mm"] == 3000
    assert sorted(result["centerline_mm"])[0] == pytest.approx(
        min(rotate([1000, 100]), rotate([4000, 100])), abs=1e-5, rel=0
    )
    for i, j in product([1, -1], repeat=2):
        assert measure_pair(b[::i], a[::j]) == measure_pair(a[::i], b[::j]) == result


@pytest.mark.parametrize(
    "line",
    [
        [[4010, 200], [5010, 200]],
        [[4000, 200], [5000, 200]],
        [[3000, 0], [3000, 800]],
        [[0, 180], [4000, 181]],
        [[0, 20], [4000, 20]],
        [[0, 501], [4000, 501]],
        [[400, 200], [400, 200]],
        [[0, 120], [99, 120]],
        A,
    ],
)
def test_no_pair(line):
    assert measure_pair(A, line) is None


@pytest.mark.parametrize(
    "bad", [[[0, 0], [float("nan"), 0]], [[1, 2, 3], [3, 4]], [[1, 2]]]
)
def test_invalid(bad):
    with pytest.raises(ValueError):
        measure_pair(A, bad)


def test_column_split_and_touch():
    local, _ = project(A, B)
    parts, cuts = clear_columns(
        local, [("柱", box(2000, -50, 2200, 180)), ("贴边", box(3100, 200, 3300, 380))]
    )
    assert [p["overlap_length_mm"] for p in parts] == [1000, 1800]
    assert cuts == [dict(column_id="柱", range_mm=[1000, 1200])]
    assert clear_columns(local, [("跨柱", box(0, -10, 4500, 350))])[0] == []


def edge(key, y, x=0, end=4000):
    return dict(id=key, xy_mm=[[x, y], [end, y]])


def test_independent_of_layer_name():
    assert classify("改名", "LINE", True, False) == "候选"
    assert classify("WALL", "DIMENSION", True, False) == "尺寸或注释"
    assert classify("WALL-DIM", "LINE", True, False) == "尺寸或注释"
    assert classify("WALL", "LINE", True, True) == "P11 柱边"
    assert classify("0A-O-EQPM", "LINE", True, False) == "非墙构造"


def test_alternatives():
    edges = [edge("a", 0), edge("b", 120), edge("c", 240)]
    zones = [("窄", box(0, 0, 4000, 120)), ("宽", box(0, 0, 4000, 240))]
    good, held, rej = search(edges, [], zones, [120, 240])
    assert not good and len(held) == 2 and len(rej) == 1
    assert all(e["conflicts"] for e in held)


def test_contained_duplicate_tracks_source():
    edges = [edge("a", 0), edge("b", 240), edge("c", 240, 300, 1200), edge("d", 240)]
    zones = [("砖", box(0, 0, 4000, 240))]
    good, held, _ = search(edges, [], zones, [120, 240])
    assert len(good) == 1 and not held and good[0]["overlap_length_mm"] == 4000
    assert {t["edges"][1] for t in good[0]["aliases"]} == {"c", "d"}


def test_non_overlapping_windows():
    good, held = split_conflicts(
        [
            dict(id=str(i), profile_mm=list(box(i, 0, i + 1, 1).exterior.coords))
            for i in range(3)
        ]
    )
    assert len(good) == 3 and not held


def test_unsupported():
    edges = [edge("a", 0), edge("b", 180)]
    assert search(edges, [], [], [120, 240])[2][0]["reason"].startswith("无共同")
    assert (
        search(edges, [], [("砖", box(0, 0, 4000, 180))], [120, 240])[1][0][
            "thickness_mm"
        ]
        == 180
    )
    assert not search(
        edges, [], [("砖", box(0, 0, 4000, 180)), ("另", box(0, 0, 4000, 180))], [180]
    )[0]


def test_small_column_overlap():
    local, _ = project(A, B)
    parts, cuts = clear_columns(local, [("微偏柱", box(3999.998601, -20, 4200, 230))])
    assert cuts and parts[0]["centerline_mm"][1][0] == 3999.998601


def test_pending_column_intersection():
    pair = dict(id="t", profile_mm=list(box(0, 0, 2000, 120).exterior.coords))
    assert reserve([pair], [("贴边", box(2000, 0, 2300, 300))]) == ([pair], [])
    good, held = reserve([pair], [("暂缓柱", box(1990, 0, 2300, 300))])
    assert good == [] and held[0]["pending"] == ["暂缓柱"]


def test_tree_vs_all():
    edges = [edge(str(i), 120 * i) for i in range(20)]
    zones = [(str(i), box(0, 120 * i, 4000, 120 * (i + 1))) for i in range(0, 20, 2)]
    assert (
        search(edges, [], zones, [120])[:2]
        == search(edges[::-1], [], zones, [120], brute=True)[:2]
    )
