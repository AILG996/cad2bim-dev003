"""覆盖分框、图签、楼层、标高、跨图保护及引用断链。"""

import json

import pytest

from cad2bim import p05
from cad2bim.views.catalog import (
    catalog,
    flat_records,
    is_frame,
    outer_frames,
    plan_info,
    joined_title,
    sub_box,
)
from cad2bim.views.view_index import align_grid, build_index, demo, pair, resolve_heights, references


def rect(id="R", x=0, y=0, w=32000, h=22000):
    return dict(
        type="LWPOLYLINE",
        layer="图框",
        id=id,
        bbox_mm=[x, y, x + w, y + h],
        closed=True,
        paths_mm=[[[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]]],
    )


def text(id, s, x=12000, y=2000, layer="标题"):
    return dict(
        type="TEXT", id=id, layer=layer, bbox_mm=[x, y, x, y], anchor_mm=[x, y, 0], text=s, height_mm=380
    )


def raw(title="一层平面图"):
    rows = [
        rect(),
        text("T", title),
        text("K", title, 29000, 2500, "TK"),
        text("N", "A-01", 30000, 900, "TK"),
    ]
    for i in range(3):
        a = i * 5000 + 4000
        for k, p in enumerate([[a, 6000, a, 17000], [3000, a, 17500, a]]):
            rows.append(dict(type="LINE", id=f"G{i}{k}", layer="AXIS", bbox_mm=p, paths_mm=[[p[:2], p[2:]]]))
    return rows


def result(rows, name="architecture", rules=None):
    return catalog(rows, "pack:001", name, rules or [])[0]


def test_rectangles_and_inside_border():
    top = rect()
    assert is_frame(top)
    bad = rect()
    bad["paths_mm"][0][2] = [12000, 4000]
    assert not is_frame(bad)
    assert outer_frames([rect("I", 200, 200, 30000, 21000), top, rect("R2", 34000)]) == [
        top,
        rect("R2", 34000),
    ]


def test_stamp_and_directory_have_no_storeys():
    d = result(raw() + [text("C", "图纸目录")])
    assert d["frames"][0]["kind"] == "目录" and not d["views"][0]["storey_ids"]
    d = result(raw())
    assert [(a["id"], a["role"]) for a in d["frames"][0]["title_evidence"]] == [
        ("T", "主标题"),
        ("K", "图签"),
    ]
    assert d["views"][0]["storey_ids"] == ["F1"]
    assert not result(raw()[:4])["views"][0]["storey_ids"]


def test_notes_do_not_exclude_neighbors():
    rule = [dict(keyword="生化池", line=2)]
    assert result(raw("生化池大样图"), rules=rule)["frames"][0]["exclusion"] == rule[0]
    assert not result(raw() + [text("P", "生化池在室外")], rules=rule)["frames"][0]["exclusion"]


def test_detail_stamp_disqualifies_stair_plan():
    rows = raw("顶层平面布置图")
    rows[2]["text"] = "楼梯详图"
    assert result(rows)["views"][0]["kind"] == "详图"


@pytest.mark.parametrize(
    "s,ids",
    [
        ("三层~五层结构平面及板配筋图", ["F3", "F4", "F5"]),
        ("二~四层结构平面图", ["F2", "F3", "F4"]),
        ("首层结构平面图", ["F1"]),
        ("基顶~二层板面墙柱结构平面图", ["F1"]),
        ("闷顶层板配筋图", ["ATTIC"]),
        ("三层板面~屋面层板面墙柱结构平面图", ["F3"]),
        ("屋面层空心板结构施工图", ["RF"]),
    ],
)
def test_structure(s, ids):
    assert plan_info(s, "structure")[1] == ids


def test_nearby_heights_only():
    assert plan_info("标高7.800、11.400结构平面图", "structure")[2] == [7800, 11400]
    a = dict(text="梁结构平面图", x=10000, y=10000, height=600)
    b = dict(a, text="5.05m", x=8000)
    assert joined_title(a, [a, b], [0, 0, 30000, 20000])[0] == "5.05m梁结构平面图"
    assert not joined_title(a, [a, b, dict(b, x=7000)], [0, 0, 30000, 20000])[1]
    assert not joined_title(a, [a, dict(b, y=12000)], [0, 0, 30000, 20000])[1]


def test_split_two_titles():
    upper = dict(x=20000, y=36000)
    lower = dict(x=19000, y=2000)
    both = [lower, upper]
    box = [0, 0, 60000, 65000]
    assert sub_box(box, lower, both)[3] == sub_box(box, upper, both)[1] == 34000


def test_pair_rejects_different_floors_professions_and_missing_grid():
    a = result(raw())["views"][0]
    b = result(raw("一层结构平面图"), "structure")["views"][0]
    assert pair(a, b, "F1")["grid"]["X"]["count"] == 3
    changes: list[dict] = [
        dict(case_key="other"),
        dict(storey_ids=["F2"]),
        dict(exclusion=True),
        dict(discipline="architecture"),
        dict(grid={"X": [], "Y": []}),
    ]
    for changed in changes:
        assert pair(a, {**b, **changed}, "F1") is None


def test_spacing_disagreement_and_translation():
    def g(d):
        return {axis: [dict(id="u", mm=200), dict(id="v", mm=200 + d)] for axis in ("X", "Y")}

    assert not align_grid(g(5000), g(5020))
    assert align_grid(g(5000), g(5004))["Y"]["struct_span_mm"] == 5004


def test_elevation_ambiguity_and_tolerance():
    v = dict(kind="结构平面", storey_ids=[], heights_mm=[5050])
    a: dict = dict(
        storey_ids=["F2"], levels=[dict(storey_id="F2", mm=5100, source=dict(id="a"))], exclusion=None
    )
    resolve_heights([a], [v])
    assert v["storey_ids"] == ["F2"]
    a["levels"].append(dict(storey_id="F3", mm=5300, source=dict(id="b")))
    resolve_heights([a], [v])
    assert v["storey_ids"] == [] and v["unmatched_mm"] == [5050]


def test_broken_link_has_precise_origin_and_no_fallback():
    data = demo()
    assert data["original"][0]["target"] == "A003"
    broken = data["removed"][0]
    assert broken["target"] is None and broken["source_sheet"] == "A-01" and broken["source"]["id"] == "T0"
    a, b = data["views"][:2]
    assert a["title"] == b["title"] and a["bbox_mm"] != b["bbox_mm"] and a["storey_ids"] != b["storey_ids"]


def test_same_number_and_excluded_target_unresolved():
    doc = result(raw() + [text("REF", "详见A-09")])
    source = doc["frames"][0]
    target = dict(source, frame_id="A002", kind="详图", sheet_number="A-09", references=[])
    assert references([source, target, dict(target, frame_id="A003")], doc["views"])[0]["target"] is None
    assert references([source, dict(target, exclusion=True)], doc["views"])[0]["target"] is None


def test_two_discipline_guard():
    doc = result(raw())
    with pytest.raises(ValueError, match="专业"):
        build_index(doc, doc)


def test_corrupt_or_mixed_rows(tmp_path):
    path = tmp_path / "flat_geometry.json"
    item = dict(file="a", counts={"LINE": 1}, objects=1)
    row = dict(id="B/1", handle="1", insert_path=["B"], type="LINE", file="a")
    for value in [
        json.dumps([row])[:-1],
        json.dumps([dict(row, file="b")]),
        json.dumps([row, row]),
        json.dumps([dict(row, id="X")]),
    ]:
        path.write_text(value, encoding="utf8")
        with pytest.raises(ValueError):
            list(flat_records(path, item))
    path.write_text(json.dumps([row]), encoding="utf8")
    assert list(flat_records(path, item)) == [row]


def test_version_and_unit_guards(tmp_path):
    folder = tmp_path / "sample" / "run"
    folder.mkdir(parents=True)
    path = folder / "report.json"
    path.write_text(
        json.dumps(dict(version="P04.1", run_id="run", pack_id="sample", unit="m", coordinate_system="WCS")),
        encoding="utf8",
    )
    with pytest.raises(ValueError, match="单位"):
        p05.inputs(path)


def test_column_span_requires_both_endpoints():
    s = "标高4.200~标高15.000柱配筋平面图"
    kind, ids, heights = plan_info(s, "structure")
    assert kind == "柱墙标高区段"
    a = dict(
        storey_ids=["F2", "F3", "F4", "F5"],
        exclusion=None,
        levels=[dict(storey_id=f"F{i}", mm=h) for i, h in enumerate([4200, 7800, 11400, 15000], 2)],
    )
    v = dict(kind=kind, storey_ids=ids, heights_mm=heights)
    resolve_heights([a], [v])
    assert v["storey_ids"] == ["F2", "F3", "F4"]
    v["heights_mm"] = [4200, 16200]
    resolve_heights([a], [v])
    assert not v["storey_ids"] and v["unmatched_mm"]


def test_note_instructions_are_not_detail_sheets():
    doc = result(raw("设计说明（一）") + [text("Q", "节点大样")])
    assert doc["frames"][0]["kind"] == "其他"


def test_separate_offset_titles_in_the_gap_between_grids():
    a, b = dict(x=34000, y=7800), dict(x=83000, y=7800)
    g = {"X": [{"mm": x} for x in (35000, 44000, 53000, 65000, 74000, 83000)], "Y": []}
    assert sub_box([0, 0, 126000, 59500], a, [a, b], g)[2] == 59000
