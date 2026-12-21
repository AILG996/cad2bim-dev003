# -*- coding: utf-8 -*-
"""PR #1 选择性合入部分的纯合成回归测试（不依赖公开题原图）。

覆盖：
1. spec_parser：初赛单位文案与带 `/`、`-` 的轴号；
2. builder：共享原点 IfcLocalPlacement + 按楼层批量空间包含后的独立水密回读；
3. batch_v01.package_submission：zip 根目录结构与缺题拦截；
4. dxf_utils.iter_grid_entities：无关图元过滤与文档级缓存。
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import ezdxf
import ifcopenshell
import pytest

from cad2bim.batch_v01 import package_submission
from cad2bim.ifc_engine.builder import export_elements_to_ifc
from cad2bim.ifc_engine.verifier import verify_ifc_independent
from cad2bim.io.spec_parser import parse_instruction
from cad2bim.views.dxf_utils import is_grid_line_layer, iter_grid_entities


# ---------------------------------------------------------------- spec_parser
def test_spec_parser_prelim_unit_and_compound_axis_labels(tmp_path: Path):
    md = tmp_path / "instruction.md"
    md.write_text(
        "# 合成题\n"
        "文件仅支持 IFC2X3 或 IFC4。\n"
        "输入 DXF 按 1:1 绘制，单位为毫米。\n"
        "以首层建筑平面 2-1 轴与 D-1 轴的交点为平面原点 (0, 0)。\n"
        "正 X 由 2-1 轴指向 1/01 轴，正 Y 由 D-1 轴指向 E 轴。\n",
        encoding="utf-8",
    )
    spec = parse_instruction(md)
    assert spec["unit"] == "mm"
    assert spec["unit_info"]["factor_to_mm"] == 1.0
    assert spec["unit_info"]["source_line"] == 3
    assert spec["origin_axes"] == ["2-1", "D-1"]
    assert spec["pos_x_axes"] == ["2-1", "1/01"]
    assert spec["pos_y_axes"] == ["D-1", "E"]


def test_spec_parser_legacy_unit_sentence_still_supported(tmp_path: Path):
    md = tmp_path / "instruction.md"
    md.write_text(
        "图纸单位为毫米。\n"
        "以首层建筑平面 1 轴与 A 轴的交点为平面原点 (0, 0)。\n"
        "正 X 由 1 轴指向 2 轴，两轴间距 4.400 米。正 Y 由 A 轴指向 B 轴。\n",
        encoding="utf-8",
    )
    spec = parse_instruction(md)
    assert spec["unit"] == "mm"
    assert spec["origin_axes"] == ["1", "A"]


# ---------------------------------------------------------------- builder
def _column(eid: str, storey: str, x0: float, z0: float, z1: float) -> dict:
    return {
        "element_id": eid,
        "category": "column",
        "ifc_class": "IfcColumn",
        "predefined_type": "COLUMN",
        "storey_id": storey,
        "profile_mm": [[x0, 0], [x0 + 400, 0], [x0 + 400, 500], [x0, 500]],
        "z_bottom_mm": z0,
        "z_top_mm": z1,
        "provenance": {"source_type": "synthetic", "view_id": "SYN", "handles": []},
    }


def test_builder_shared_placement_and_batched_containment_readback(tmp_path: Path):
    storeys = [
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0},
        {"storey_id": "F2", "storey_name": "二层", "elevation_mm": 3900.0},
    ]
    elems = [
        _column("C-F1-1", "F1", 0.0, 0.0, 3900.0),
        _column("C-F1-2", "F1", 6000.0, 0.0, 3900.0),
        _column("C-F2-1", "F2", 0.0, 3900.0, 7200.0),
    ]
    ifc_path = tmp_path / "cols.ifc"
    export_elements_to_ifc(elems, storeys, ifc_path)

    rep = verify_ifc_independent(ifc_path, expected_count=3)
    assert rep["valid_element_count"] == 3
    assert rep["failed_element_count"] == 0
    # 0.4 × 0.5 × 3.9 × 2 + 0.4 × 0.5 × 3.3 = 1.56 + 0.66 = 2.22 m³（手算）
    assert abs(rep["total_watertight_volume_m3"] - 2.22) < 1e-3
    assert rep["global_bbox_min_mm"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-3)
    assert rep["global_bbox_max_mm"] == pytest.approx([6400.0, 500.0, 7200.0], abs=1e-3)

    f = ifcopenshell.open(str(ifc_path))
    cols = f.by_type("IfcColumn")
    assert len(cols) == 3
    # 每个楼层只建一条空间包含关系，且每根柱恰好归属一个楼层
    rels = f.by_type("IfcRelContainedInSpatialStructure")
    by_storey = {r.RelatingStructure.Name: {e.Name for e in r.RelatedElements} for r in rels if r.RelatedElements}
    contained = [n for names in by_storey.values() for n in names]
    assert sorted(contained) == ["C-F1-1", "C-F1-2", "C-F2-1"]
    assert len(rels) == len({r.RelatingStructure.id() for r in rels})


# ---------------------------------------------------------------- packaging
def _fake_ifc(root: Path, cid: str, size: int = 512) -> None:
    d = root / cid
    d.mkdir(parents=True)
    (d / f"{cid}.ifc").write_bytes(b"ISO-10303-21;" + b"x" * size)


def test_package_submission_root_layout(tmp_path: Path):
    out_root = tmp_path / "out"
    for cid in ("001", "002"):
        _fake_ifc(out_root, cid)
    res = package_submission(out_root, tmp_path / "sub.zip", ["001", "002"])
    assert res["files"] == 2
    with zipfile.ZipFile(res["zip_path"]) as zf:
        assert zf.namelist() == ["001.ifc", "002.ifc"]


def test_package_submission_rejects_missing_and_tiny(tmp_path: Path):
    out_root = tmp_path / "out"
    _fake_ifc(out_root, "001")
    with pytest.raises(ValueError, match="002"):
        package_submission(out_root, tmp_path / "a.zip", ["001", "002"])
    _fake_ifc(out_root, "003", size=1)
    with pytest.raises(ValueError, match="003"):
        package_submission(out_root, tmp_path / "b.zip", ["001", "003"])


# ---------------------------------------------------------------- dxf_utils
def test_iter_grid_entities_filters_and_caches():
    assert is_grid_line_layer("AXIS")
    doc = ezdxf.new()
    msp = doc.modelspace()
    for name in ("AXIS", "WALL"):
        doc.layers.add(name)
    msp.add_line((0, 0), (0, 10000), dxfattribs={"layer": "AXIS"})
    msp.add_line((0, 0), (5000, 0), dxfattribs={"layer": "WALL"})
    msp.add_arc((0, 0), 500, 0, 90, dxfattribs={"layer": "AXIS"})
    msp.add_circle((0, 10500), 400, dxfattribs={"layer": "AXIS"})
    msp.add_text("1", dxfattribs={"layer": "AXIS"})

    first = list(iter_grid_entities(doc))
    types = sorted(e.dxftype() for e in first)
    assert types == ["CIRCLE", "LINE", "TEXT"]
    assert all(e.dxf.layer == "AXIS" for e in first)

    second = list(iter_grid_entities(doc))
    assert [id(e) for e in second] == [id(e) for e in first]
