"""P04 合成、跨批次、单位与索引验收。所有坏例只写入临时目录。"""

import json
import math
import random

import ezdxf
import pytest

from cad2bim import p02, p03, p04
from cad2bim.geo.spatial import SpatialIndex
from cad2bim.io.blocks import BlockReader
from cad2bim.p04_demo import sample_document
from demo_p02 import fixture


def read(doc, factor=1, depth=16):
    rows: list[dict] = []
    reader = BlockReader(rows.append, "synthetic.dxf", factor, max_depth=depth)
    reader.read(doc)
    return reader, rows


def test_demo_transforms_and_cycle():
    reader, rows = read(sample_document())
    assert len(rows) == 18 and len(set(r["id"] for r in rows)) == 18
    assert reader.counts["ATTRIB"] == 4
    assert math.dist(rows[0]["paths_mm"][0][-1], [200, 100, 0]) < 0.01
    first, second = [r for r in rows if r.get("text") == "门"]
    assert first["handle"] == second["handle"] and first["id"] != second["id"]
    assert first["insert_path"][1] == second["insert_path"][1]
    assert first["is_mirrored"] is False and second["is_mirrored"] is True
    assert first["anchor_mm"] == [388, 30, 0] and second["anchor_mm"] == [682, 30, 0]
    assert abs(abs(second["rotation_rad"]) - math.pi) < 1e-10
    assert first["attribs"] == {"编号": "M01"}
    assert [r["anchor_mm"] for r in rows if r.get("tag") == "编号"] == [[376, -40, 0], [694, -40, 0]]
    assert [r["status"] for r in reader.issues] == ["CYCLE"]
    assert rows[-1]["type"] == "POINT"
    assert [r["type"] for r in reader.unsupported] == ["XLINE"]
    dim = next(r for r in rows if r["type"] == "DIMENSION")
    assert (dim["raw_text"], dim["text"], dim["measurement_mm"]) == ("<>", "350", 350)
    assert dim["anchor_mm"][0] == 535


def test_compound_mirror():
    doc = ezdxf.new()
    leaf = doc.blocks.new("S", base_point=(1, 2))
    leaf.add_line((1, 2), (4, 6))
    leaf.add_lwpolyline([(1, 2), (2, 2), (2, 3)], close=True)
    parent = doc.blocks.new("P")
    parent.add_blockref("S", (4, 5), dxfattribs={"rotation": 90, "xscale": -2})
    doc.modelspace().add_blockref("P", (7, 2), dxfattribs={"rotation": 90, "yscale": 3, "layer": "层一"})
    _, rows = read(doc, 1000)
    # (3,4) 缩放为 (-6,4)，旋转平移后为 (0,-1)，再缩放旋转平移为 (10,2)。
    assert math.dist(rows[0]["paths_mm"][0][0], [-8000, 6000, 0]) < 0.01
    assert math.dist(rows[0]["paths_mm"][0][1], [10000, 2000, 0]) < 0.01
    assert rows[1]["reversed"] and rows[1]["layer"] == "层一"
    assert rows[1]["source_layer"] == "0"
    arcs = [r for r in read(sample_document())[1] if r["type"] == "ARC"]
    assert not arcs[0]["reversed"] and arcs[1]["reversed"]
    assert math.dist(arcs[1]["source_start_mm"], [610, 0, 0]) < 0.01
    assert math.dist(arcs[1]["paths_mm"][0][0], [710, 100, 0]) < 0.01


def test_minsert_attached_attr():
    doc = ezdxf.new()
    obj = doc.blocks.new("P")
    obj.add_line((0, 0), (1, 0))
    obj.add_attdef("ABC", insert=(0, 0))
    ins = doc.modelspace().add_blockref(
        "P", (10, 20), dxfattribs={"column_count": 2, "column_spacing": 100, "rotation": 90}
    )
    ins.add_attrib("ABC", "编号", (11, 22))
    reader, rows = read(doc)
    assert len(reader.instances) == 2 and len(reader.templates) == 2
    assert [r["type"] for r in rows] == ["ATTRIB", "LINE", "ATTRIB", "LINE"]
    assert math.dist(rows[2]["anchor_mm"], [11, 122, 0]) < 0.01
    assert math.dist(rows[3]["paths_mm"][0][-1], [10, 121, 0]) < 0.01
    assert rows[1]["handle"] == rows[3]["handle"] and rows[1]["id"] != rows[3]["id"]


def test_alignment_and_ocs():
    doc = ezdxf.new()
    b = doc.blocks.new("B")
    from ezdxf.enums import TextEntityAlignment

    b.add_text("中", height=1).set_placement((5, 7), align=TextEntityAlignment.MIDDLE_CENTER)
    b.add_mtext(r"第1行\P下一行", dxfattribs={"insert": (1, 1)})
    doc.modelspace().add_blockref("B", (10, 20), dxfattribs={"extrusion": (0, 0, -1)})
    _, rows = read(doc)
    assert rows[0]["is_mirrored"] and rows[0]["anchor_mm"] == [-15, 27, 0]
    assert rows[1]["anchor_mm"] == [-11, 21, 0] and rows[1]["text"] == "第1行\n下一行"


def test_degenerate_and_whole_ellipse():
    doc = ezdxf.new()
    msp = doc.modelspace()
    msp.add_ellipse((50, 50), major_axis=(10, 0), ratio=0.5, start_param=4, end_param=4 + math.tau - 1e-13)
    msp.add_circle((10, 0), 0)
    msp.add_line((2, 3), (3, 5))
    reader, rows = read(doc)
    assert len(reader.issues) == 1 and reader.issues[0]["reason"] == "GEOMETRY"
    assert len(rows) == 2 and rows[0]["closed"]
    assert rows[0]["bbox_mm"][0] < 41 and rows[0]["bbox_mm"][2] > 59


def test_depth_missing_and_reuse():
    doc = ezdxf.new()
    msp = doc.modelspace()
    doc.blocks.new("inner").add_point((1, 2))
    outer = doc.blocks.new("outer")
    outer.add_blockref("inner", (1, 2))
    msp.add_blockref("outer", (0, 0))
    msp.add_blockref("missing", (0, 0))
    msp.add_blockref("inner", (10, 10))
    reader, rows = read(doc, depth=1)
    assert [r["status"] for r in reader.issues] == ["DEPTH", "MISSING"]
    assert rows[0]["paths_mm"] == [[[11, 12, 0]]]


def test_queries():
    _, rows = read(sample_document())
    index = SpatialIndex(rows)
    assert len(index.query([345, -49, 475, 111])) == 5
    assert rows[0]["id"] in index.query([200, 100, 201, 101])
    assert rows[0]["id"] not in index.query([200.001, 100, 201, 101])
    rnd = random.Random(7)
    for _ in range(200):
        x, y = rnd.uniform(150, 720), rnd.uniform(-125, 160)
        q = [x, y, x + 65, y + 36]
        assert index.query(q) == index.query(q, scan=True)
    with pytest.raises(ValueError):
        index.query([0, 0, 0, 0])
    assert SpatialIndex().query([0, 0, 1, 1]) == []


def test_pipeline_and_tamper(tmp_path):
    manifest, _ = fixture(tmp_path / "raw", tmp_path / "p01")
    p2, _ = p02.process(manifest, tmp_path / "p02")
    p3, _ = p03.process(p2 / "report.json", tmp_path / "p03")
    path = p3 / "report.json"
    run, report = p04.process(path, tmp_path / "p04")
    assert report["complete_cases"] == ["synthetic:901"]
    p04.build_viewer(run, report)
    assert (run / "index.html").exists()
    f = run / "901/architecture"
    flat = p02.load(f / "flat_geometry.json")
    assert len(flat) == 7
    # 块内 (10,10,0) 先减基点 (1,2,3)，再加插入点 (8,9,0)。
    assert flat[-2]["type"] == "LINE" and flat[-2]["paths_mm"][0] == [[17, 17, -3], [19, 19, -3]]
    assert p02.load(f / "spatial_index.json")["ids"] == [r["id"] for r in flat]
    assert len(p02.load(f / "expanded_inserts.json")["entities"]) == 1
    with pytest.raises(ValueError):
        p04.process(path, p3 / "out")
    with pytest.raises(ValueError):
        p04.inputs(path, ["004"])
    audit = p3 / "901/architecture/unit_audit.json"
    audit.write_text(json.dumps({**p02.load(audit), "factor_to_mm": 1000}), encoding="utf8")
    failed, report = p04.process(path, tmp_path / "p04")
    assert not report["complete_cases"] and len(report["errors"]) == 1
    assert not (failed / "901/architecture/flat_geometry.json").exists()
    path.write_text(json.dumps({**p02.load(path), "p01_run": "错批次"}), encoding="utf8")
    with pytest.raises(ValueError):
        p04.inputs(path)
