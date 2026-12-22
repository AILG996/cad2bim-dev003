"""P16 门窗表解析、同宽匹配、开洞范围与未决边界。"""

import json

import pytest

from cad2bim.p02 import dump, load
from cad2bim.p15 import process as build_walls, synthetic
from cad2bim.p16 import read_handoff

from cad2bim.geo.openings import (
    build,
    category,
    demos,
    parse_schedule,
    sill,
)


def text(key, value, x, y, layer="0A-A-TAB"):
    return dict(id=key, type="TEXT", layer=layer, text=value, anchor_mm=[x, y, 0])


def schedule():
    return dict(
        by_code={
            "M0924": dict(
                code="M0924",
                raw_code="M0924",
                width_mm=900,
                height_mm=2400,
                category="door",
                sill_mm=0,
                code_id="C-M",
                size_id="S-M",
            ),
            "C0815.09": dict(
                code="C0815.09",
                raw_code="C0815.09",
                width_mm=800,
                height_mm=1500,
                category="window",
                sill_mm=900,
                code_id="C-C",
                size_id="S-C",
            ),
            "TLM2727": dict(
                code="TLM2727",
                raw_code="TLM2727",
                width_mm=2700,
                height_mm=2700,
                category="door",
                sill_mm=0,
                code_id="C-T",
                size_id="S-T",
            ),
            "C2424.03": dict(
                code="C2424.03",
                raw_code="C2424.03",
                width_mm=2400,
                height_mm=2400,
                category="window",
                sill_mm=300,
                code_id="C-W",
                size_id="S-W",
            ),
        }
    )


def block(key, code, bbox):
    return dict(
        id=key,
        handle=key,
        name="$DorLib2D$TEST",
        layer="0A-B-D&W",
        insert_path=[key],
        attribs={"A": code},
        code=code,
        bbox_mm=bbox,
    )


def gap(key, length, kind="opening", thickness=240):
    return dict(
        id=key,
        type=kind,
        length_mm=length,
        thickness_mm=thickness,
        start=[0, -length / 2],
        end=[0, length / 2],
        before="W1",
        after="W2",
    )


def walls():
    return {
        "W1": dict(
            id="W1",
            thickness_mm=240,
            length_mm=10000,
            centerline_mm=[[0, -5000], [0, 5000]],
            run_id="R1",
        ),
        "W2": dict(
            id="W2",
            thickness_mm=240,
            length_mm=10000,
            centerline_mm=[[0, -5000], [0, 5000]],
            run_id="R1",
        ),
    }


def test_schedule_parser():
    rows = [
        text("N", "平面图中门窗编号表示门窗洞口宽度、高度、窗台高度", 0, 0, "A-Anno-Note"),
        text("C1", "M0924", 100, 100),
        text("S1", "900X2400", 1000, 100),
        text("C2", "C0815.09", 100, 200),
        text("S2", "800X1500", 1000, 200),
        text("C3", "C2424.03'", 100, 300),
        text("S3", "2400X2400", 1000, 300),
        text("C4", "C0815.09", 100, 400),
        text("S4", "800X1500", 1000, 400),
        text("C5", "M0000", 100, 500),
    ]
    result = parse_schedule(rows)
    assert result["note"]["id"] == "N"
    assert len(result["entries"]) == 4
    assert result["by_code"]["M0924"]["width_mm"] == 900
    assert result["by_code"]["C2424.03"]["height_mm"] == 2400
    assert result["issues"][0]["code"] == "M0000"


def test_code_category_and_sill():
    assert category("M0924") == "door" and sill("M0924", "door") == 0
    assert category("TLM2727") == "door" and sill("TLM2727", "door") == 0
    assert category("ZDM1024") == "door" and sill("ZDM1024", "door") == 0
    assert category("C0815.09") == "window" and sill("C0815.09", "window") == 900
    assert category("C2424.03'") == "window" and sill("C2424.03'", "window") == 300
    assert category("DK1024") == "opening" and sill("DK1024", "opening") == 0
    assert category("X1") is None and sill("C0815", "window") is None


def test_door_match_and_void():
    rows, summary = build(
        [gap("G1", 900, "door")],
        [block("B1", "M0924", [-180, -450, 180, 450])],
        schedule(),
        3900,
        walls(),
    )
    row = rows[0]
    assert row["category"] == "door" and row["width_mm"] == 900
    assert row["height_mm"] == 2400 and row["sill_mm"] == 0
    assert row["z_bottom_mm"] == 3900 and row["z_top_mm"] == 6300
    assert row["jamb_mm"] == [0.0, 0.0]
    assert row["void_depth_mm"] == 280
    assert summary["filled_mm"] == 0 and summary["wall_added_mm"] == 0
    assert summary["voids"] == 1


def test_window_jamb_and_sill():
    rows, _ = build(
        [gap("G2", 920, "door")],
        [block("B2", "C0815.09", [-120, -460, 120, 340])],
        schedule(),
        3900,
        walls(),
    )
    row = rows[0]
    assert row["category"] == "window" and row["width_mm"] == 800
    assert row["jamb_mm"] == [0.0, 120.0]
    assert row["sill_mm"] == 900 and row["z_bottom_mm"] == 4800
    assert "判为窗" in row["warnings"][0]


def test_sliding_door_with_jamb():
    rows, _ = build(
        [gap("G3", 2820)],
        [block("B3", "TLM2727", [-120, -1290, 120, 1410])],
        schedule(),
        3900,
        walls(),
    )
    row = rows[0]
    assert row["category"] == "door" and row["width_mm"] == 2700
    assert row["jamb_mm"] == [120.0, 0.0]


def test_perpendicular_window_rejected():
    rows, _ = build(
        [gap("G4", 640)],
        [block("B4", "C2424.03", [-180, -120, 180, 320])],
        schedule(),
        3900,
        walls(),
    )
    assert rows[0]["category"] == "unresolved" and rows[0]["width_mm"] is None


def test_too_wide_block_rejected():
    rows, _ = build(
        [gap("G5", 1140)],
        [block("B5", "TLM2727", [-180, -1350, 180, 1350])],
        schedule(),
        3900,
        walls(),
    )
    assert rows[0]["category"] == "unresolved"


def test_unknown_code_rejected():
    rows, _ = build(
        [gap("G6", 1000)],
        [block("B6", "UNKNOWN", [-120, -500, 120, 500])],
        schedule(),
        3900,
        walls(),
    )
    assert rows[0]["category"] == "unresolved"


def test_only_door_and_opening_enter():
    rows, summary = build(
        [
            gap("G1", 900, "door"),
            gap("G2", 1000),
            gap("G3", 120, "seam"),
            gap("G4", 4000, "long"),
            gap("G5", 300, "small"),
        ],
        [],
        schedule(),
        3900,
        walls(),
    )
    assert len(rows) == 2
    assert summary["excluded"] == {"seam": 1, "long": 1, "small": 1}
    assert all(row["category"] == "unresolved" for row in rows)


def test_host_wall_must_match():
    bad = walls()
    bad["W1"]["thickness_mm"] = 120
    with pytest.raises(ValueError, match="厚度"):
        build([gap("G1", 900, "door")], [], schedule(), 3900, bad)
    bad = walls()
    bad["W1"]["centerline_mm"] = [[100, -5000], [100, 5000]]
    with pytest.raises(ValueError, match="中线"):
        build([gap("G1", 900, "door")], [], schedule(), 3900, bad)


def test_missing_wall():
    with pytest.raises(ValueError, match="墙段"):
        build([gap("G1", 900)], [], schedule(), 3900, {"W1": walls()["W1"]})


def test_duplicate_opening_ids_not_reused():
    rows, _ = build(
        [gap("G1", 900, "door"), gap("G2", 900, "door")],
        [
            block("B1", "M0924", [-180, -450, 180, 450]),
            block("B2", "M0924", [-180, 900 - 450, 180, 900 + 450]),
        ],
        schedule(),
        3900,
        walls(),
    )
    assert [row["opening_id"] for row in rows] == ["O001", "O002"]


def test_demos():
    assert len(demos()) == 6
    with pytest.raises(ValueError, match="门窗表"):
        parse_schedule([])


@pytest.fixture
def wall_batch(tmp_path):
    """两段墙夹一个 900 mm 缺口，不依赖样题文件。"""
    p14 = tmp_path / "input"
    p14.mkdir()
    meta = dict(
        version="P14.1", unit="mm", run_id=p14.name, case_key="sample:test",
        storey_id="F2", p07="alignment", p11="columns", frame={"sheet": "TEST"},
        origin_mm=[0, 0], sha256={"arch_dxf": "test"}, settings={"widths_mm": [240]},
    )
    a, sa = synthetic("A", [0, 0], [1000, 0], 240)
    b, sb = synthetic("B", [1900, 0], [3000, 0], 240)
    dump(p14 / "report.json", dict(meta, accepted=2, ok=True))
    dump(p14 / "wall_edge_pairs.json", dict(meta, pairs=[a, b], sources={**sa, **sb}))
    p15, _ = build_walls(p14, tmp_path / "out")
    return p14, p15


def test_handoff_roundtrip(wall_batch):
    _, p15 = wall_batch
    report, _, gaps, walls = read_handoff(p15)
    assert report["filled_mm"] == 0 and set(walls) == {"A", "B"}
    assert [(g["type"], g["length_mm"]) for g in gaps] == [("door", 900)]


@pytest.mark.parametrize(
    "source, filename, keys, value",
    [
        (0, "report.json", ["run_id"], "other"),
        (0, "report.json", ["unit"], "m"),
        (0, "wall_edge_pairs.json", ["origin_mm", 0], 100),
        (1, "report.json", ["p14_sha256"], "other"),
        (1, "wall_segments.json", ["segments", 0, "run_id"], "R999"),
        (1, "wall_segments.json", ["segments", 0, "centerline_mm", 1, 0], 900),
        (1, "gaps.json", ["run_id"], "different"),
        (1, "gaps.json", ["gaps", 0, "type"], "seam"),
        (1, "gaps.json", ["gaps", 0, "start", 0], 1100),
    ],
)
def test_handoff_rejects_mixed_batches(wall_batch, source, filename, keys, value):
    path = wall_batch[source] / filename
    data = load(path)
    pos = data
    for key in keys[:-1]:
        pos = pos[key]
    pos[keys[-1]] = value
    path.write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError, match="P14|P15"):
        read_handoff(wall_batch[1])
