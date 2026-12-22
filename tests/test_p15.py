"""P15 墙段连接、缺口分类、墙跑归并与输入校验。"""

from copy import deepcopy
import pytest

from cad2bim.geo.wall_topology import analyze, build, gaps, nodes
from cad2bim.p15 import demos, synthetic


def make(items):
    pairs, sources = [], {}
    for pair, source in items:
        pairs.append(pair)
        sources.update(source)
    return pairs, sources


def test_demos_hand_checked():
    rows = demos()
    assert [row["title"] for row in rows] == [
        "直角转角",
        "丁字单横墙",
        "十字四段",
        "900 疑似门洞",
        "交接缝与丁字",
        "远距离不相接",
        "百毫米短墙",
    ]


def test_corner_node_and_extension():
    pairs, sources = make(
        [
            synthetic("A", [0, 120], [0, 4000], 240),
            synthetic("B", [120, 0], [4000, 0], 240),
        ]
    )
    result = analyze(pairs, sources)
    assert result["report"]["node_types"] == {"corner": 1}
    assert result["nodes"][0]["point"] == [0, 0]
    assert result["nodes"][0]["degree"] == 2
    assert [m["extension_mm"] for m in result["nodes"][0]["members"]] == [120, 120]


def test_tee_single_through_wall():
    pairs, sources = make(
        [
            synthetic("A", [-2000, 0], [2000, 0], 240),
            synthetic("B", [0, 120], [0, 2000], 240),
        ]
    )
    result = analyze(pairs, sources)
    node = result["nodes"][0]
    assert node["type"] == "tee"
    assert node["degree"] == 3
    through = [m for m in node["members"] if m["through"]]
    assert len(through) == 1 and through[0]["id"] == "A"


def test_cross_two_through_segments():
    pairs, sources = make(
        [
            synthetic("A", [-2000, 0], [2000, 0], 240),
            synthetic("B", [0, -2000], [0, 2000], 240),
        ]
    )
    rows = nodes(build(pairs, sources))
    assert len(rows) == 1 and rows[0]["type"] == "cross" and rows[0]["degree"] == 4
    with pytest.raises(ValueError, match="重叠"):
        analyze(pairs, sources)


def test_cross_four_stitches():
    pairs, sources = make(
        [
            synthetic("L", [-2000, 0], [-120, 0], 240),
            synthetic("R", [120, 0], [2000, 0], 240),
            synthetic("B", [0, -2000], [0, -120], 240),
            synthetic("T", [0, 120], [0, 2000], 240),
        ]
    )
    result = analyze(pairs, sources)
    assert result["report"]["node_types"] == {"cross": 1}
    assert result["report"]["gap_types"] == {"seam": 2}
    assert result["report"]["runs"] == 2


def test_900_door_preserved():
    pairs, sources = make(
        [
            synthetic("A", [-2000, 0], [-100, 0], 240),
            synthetic("B", [800, 0], [2000, 0], 240),
        ]
    )
    result = analyze(pairs, sources)
    assert result["report"]["gap_types"] == {"door": 1}
    assert result["report"]["door_total_mm"] == 900
    assert result["report"]["runs"] == 2
    assert result["report"]["filled_mm"] == 0
    assert result["report"]["free_ends"] == 4
    gap = result["gaps"][0]
    assert gap["start"] == [-100, 0] and gap["end"] == [800, 0]
    assert not any(row["seam_gaps"] for row in result["runs"])


def test_seam_merges_wall_run():
    pairs, sources = make(
        [
            synthetic("A", [0, -2000], [0, -120], 240),
            synthetic("B", [0, 120], [0, 2000], 240),
            synthetic("C", [120, 0], [2000, 0], 240),
        ]
    )
    result = analyze(pairs, sources)
    assert result["report"]["gap_types"] == {"seam": 1}
    assert result["report"]["runs"] == 2
    merged = max(result["runs"], key=lambda row: len(row["segments"]))
    assert merged["segments"] == ["A", "B"]
    assert len(merged["seam_gaps"]) == 1
    assert result["report"]["filled_mm"] == 0


def test_small_and_long_gaps():
    pairs, sources = make(
        [
            synthetic("A", [0, 0], [1000, 0], 240),
            synthetic("B", [1270, 0], [2000, 0], 240),
            synthetic("C", [6000, 0], [7000, 0], 240),
        ]
    )
    result = analyze(pairs, sources)
    kinds = {row["before"] + "->" + row["after"]: row["type"] for row in result["gaps"]}
    assert kinds["A->B"] == "small"
    assert kinds["B->C"] == "long"


def test_door_tolerance():
    cases = {860: "opening", 880: "door", 900: "door", 920: "door", 921: "opening"}
    for length, kind in cases.items():
        pairs, sources = make(
            [
                synthetic("A", [0, 0], [1000, 0], 240),
                synthetic("B", [1000 + length, 0], [3000 + length, 0], 240),
            ]
        )
        result = analyze(pairs, sources)
        assert result["gaps"][0]["type"] == kind, length


def test_seam_needs_perpendicular_contact():
    pairs, sources = make(
        [
            synthetic("A", [0, -1000], [0, -60], 120),
            synthetic("B", [0, 60], [0, 1000], 120),
        ]
    )
    cold = analyze(pairs, sources)
    assert cold["gaps"][0]["type"] == "small"
    pairs, sources = make(
        [
            synthetic("A", [0, -1000], [0, -60], 120),
            synthetic("B", [0, 60], [0, 1000], 120),
            synthetic("C", [60, 0], [2000, 0], 120),
        ]
    )
    warm = analyze(pairs, sources)
    assert [row["type"] for row in warm["gaps"] if row["before"] == "A"] == ["seam"]


def test_no_false_connection():
    pairs, sources = make(
        [
            synthetic("A", [0, 0], [4000, 0], 240),
            synthetic("B", [0, 1000], [0, 3000], 240),
        ]
    )
    assert analyze(pairs, sources)["report"]["nodes"] == 0


def test_parallel_walls_do_not_connect():
    pairs, sources = make(
        [
            synthetic("A", [0, 0], [4000, 0], 240),
            synthetic("B", [0, 500], [4000, 500], 240),
        ]
    )
    result = analyze(pairs, sources)
    assert result["report"]["nodes"] == 0 and result["report"]["gaps"] == 0


def test_short_wall_is_flagged_not_merged():
    pairs, sources = make([synthetic("A", [0, 0], [100, 0], 240)])
    result = analyze(pairs, sources)
    assert result["segments"][0]["short"] is True
    assert result["report"]["short_walls"] == 1
    assert result["report"]["runs"] == 1


def test_alias_is_trace_only():
    pair, source = synthetic("A", [0, 0], [4000, 0], 240)
    extra = deepcopy(source["A-A"])
    extra["id"] = "ALIAS"
    pair["aliases"] = [dict(edges=["ALIAS"], centerline_mm=[[1000, 0], [2000, 0]])]
    source["ALIAS"] = extra
    result = analyze([pair], source)
    assert result["report"]["segments"] == 1
    assert result["segments"][0]["aliases"][0]["edges"] == ["ALIAS"]
    assert result["report"]["gaps"] == 0


def test_input_validation():
    pair, source = synthetic("A", [0, 0], [4000, 0], 240)
    bad = deepcopy(pair)
    bad["overlap_length_mm"] = 3000
    with pytest.raises(ValueError, match="中线长度"):
        build([bad], source)
    bad = deepcopy(pair)
    bad["edges"] = ["A-A", "missing"]
    with pytest.raises(ValueError, match="来源线缺失"):
        build([bad], source)
    bad = deepcopy(pair)
    bad["profile_mm"] = [[0, 0], [0, 1], [1, 1], [1, 0]]
    with pytest.raises(ValueError, match="面积"):
        build([bad], source)
    with pytest.raises(ValueError, match="编号重复"):
        build([pair, deepcopy(pair)], source)


def test_gap_ids_are_independent():
    pairs, sources = make(
        [
            synthetic("A", [0, 0], [1000, 0], 240),
            synthetic("B", [1900, 0], [2500, 0], 240),
            synthetic("C", [3400, 0], [4000, 0], 240),
        ]
    )
    rows = gaps(build(pairs, sources))
    assert [row["id"] for row in rows] == ["G001", "G002"]
    assert all(row["type"] == "door" for row in rows)


def test_runs_never_cross_door():
    pairs, sources = make(
        [
            synthetic("A", [0, 0], [1000, 0], 240),
            synthetic("B", [1900, 0], [3000, 0], 240),
        ]
    )
    result = analyze(pairs, sources)
    door = next(row for row in result["gaps"] if row["type"] == "door")
    for run in result["runs"]:
        assert not (run["start"][0] < door["end"][0] and run["end"][0] > door["start"][0])
    assert result["report"]["filled_mm"] == 0


def test_node_point_is_on_both_axes():
    pairs, sources = make(
        [
            synthetic("A", [0, 120], [0, 4000], 240),
            synthetic("B", [120, 0], [4000, 0], 240),
        ]
    )
    node = analyze(pairs, sources)["nodes"][0]
    assert node["point"] == [0, 0]
    assert node["angle_deg"] == 90


@pytest.mark.parametrize("reverse", [{"A"}, {"B"}, {"A", "B", "C"}])
def test_reversed_wall_topology(reverse):
    """同一门洞和直角不依赖 CAD 的画线方向，原始端点编号须保留。"""
    walls = [
        ("A", [120, 0], [1000, 0]),
        ("B", [1900, 0], [2900, 0]),
        ("C", [0, 120], [0, 4000]),
    ]
    result = analyze(*make([
        synthetic(k, b, a, 240) if k in reverse else synthetic(k, a, b, 240)
        for k, a, b in walls
    ]))
    assert result["report"]["gap_types"] == {"door": 1}
    assert result["report"]["node_types"] == {"corner": 1}
    gap = result["gaps"][0]
    assert gap["start"] == [1000, 0] and gap["end"] == [1900, 0]
    assert result["nodes"][0]["point"] == [0, 0]
    assert all(m["extension_mm"] == 120 for m in result["nodes"][0]["members"])
    assert all(r["span_mm"] == r["length_mm"] for r in result["runs"])
    assert {(e["segment"], e["end"]) for e in result["free_ends"]} == {
        ("A", 0 if "A" in reverse else 1), ("C", 0 if "C" in reverse else 1),
        ("B", 0), ("B", 1),
    }


def test_tee_preserves_through_wall_ends():
    """丁字中间交点不占用贯通墙的任何端点。"""
    result = analyze(*make([
        synthetic("A", [-3000, 0], [1000, 0], 240),
        synthetic("B", [0, 120], [0, 2000], 240),
    ]))
    assert result["report"]["node_types"] == {"tee": 1}
    assert {(e["segment"], e["end"]) for e in result["free_ends"]} == {
        ("A", 0), ("A", 1), ("B", 1),
    }


@pytest.mark.parametrize(
    "width, gap, x0, y, kind, junction",
    [
        (240, 200, 120, 0, "small", None),
        (240, 200, 120, 40, "small", "corner"),
        (120, 240, 60, 0, "seam", "tee"),
        (120, 240, -2000, 0, "seam", "cross"),
    ],
)
def test_junction_coverage(width, gap, x0, y, kind, junction):
    # 前两例中横墙只覆盖部分断口，最后一例中横墙连续穿过节点。
    result = analyze(*make([
        synthetic("A", [0, -2000], [0, -gap / 2], width),
        synthetic("B", [0, gap / 2], [0, 2000], width),
        synthetic("C", [x0, y], [2000, y], 360 - width),
    ]))
    assert result["report"]["gap_types"] == {kind: 1}
    assert result["report"]["node_types"] == ({junction: 1} if junction else {})
    assert result["report"]["runs"] == (2 if kind == "seam" else 3)
    assert result["report"]["filled_mm"] == 0
    if junction == "cross":
        assert result["nodes"][0]["degree"] == 4
        assert result["report"]["free_ends"] == 4
    if kind == "seam":
        assert result["gaps"][0]["node_id"] == result["nodes"][0]["id"]
