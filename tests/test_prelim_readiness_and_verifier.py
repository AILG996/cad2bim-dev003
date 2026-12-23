# -*- coding: utf-8 -*-
"""阶段一优化回归测试：多线程 IFC 独立回读、通用视图分幅、多级标高提取。"""

from __future__ import annotations

from pathlib import Path

import ezdxf
import ifcopenshell
import pytest

from cad2bim.exceptions import InvalidGeometryError
from cad2bim.geo.elevation_extractor import extract_storey_elevations
from cad2bim.ifc_engine.builder import export_elements_to_ifc
from cad2bim.ifc_engine.verifier import verify_ifc_independent
from cad2bim.views.plan_splitter import detect_floor_plan_views, parse_floor_plan_title

ROOT = Path(__file__).resolve().parents[1]
SHOWCASE_001 = ROOT / "showcase" / "case_001" / "001.ifc"


# ------------------------------------------------------------------ verifier
def _make_col(eid: str, storey: str, x0: float, y0: float, dx: float, dy: float, z0: float, z1: float) -> dict:
    return {
        "element_id": eid,
        "category": "column",
        "ifc_class": "IfcColumn",
        "predefined_type": "COLUMN",
        "storey_id": storey,
        "profile_mm": [[x0, y0], [x0 + dx, y0], [x0 + dx, y0 + dy], [x0, y0 + dy]],
        "z_bottom_mm": z0,
        "z_top_mm": z1,
        "provenance": {"source_type": "synthetic", "view_id": "SYN", "handles": []},
    }


def test_verifier_synthetic_multi_element_hand_calc(tmp_path: Path):
    storeys = [
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0},
        {"storey_id": "F2", "storey_name": "二层", "elevation_mm": 3600.0},
    ]
    elems = [
        _make_col("C-1", "F1", 0, 0, 400, 500, 0, 3600),       # 0.4*0.5*3.6 = 0.72
        _make_col("C-2", "F1", 5000, 0, 300, 300, 0, 3600),    # 0.3*0.3*3.6 = 0.324
        _make_col("C-3", "F2", 0, 0, 400, 500, 3600, 6900),    # 0.4*0.5*3.3 = 0.66
    ]
    ifc_path = tmp_path / "multi.ifc"
    export_elements_to_ifc(elems, storeys, ifc_path)

    rep = verify_ifc_independent(ifc_path, expected_count=3)
    assert rep["valid_element_count"] == 3
    assert rep["failed_element_count"] == 0
    assert rep["count_matches_expected"] is True
    assert abs(rep["total_watertight_volume_m3"] - (0.72 + 0.324 + 0.66)) < 1e-4
    assert rep["global_bbox_min_mm"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-2)
    assert rep["global_bbox_max_mm"] == pytest.approx([5300.0, 500.0, 6900.0], abs=1e-2)
    # 顺序须与 IFC 内构件定义顺序一致
    assert [s["name"] for s in rep["sample_elements"]] == ["C-1", "C-2", "C-3"]


def test_verifier_empty_ifc(tmp_path: Path):
    f = ifcopenshell.file(schema="IFC4")
    ifc_path = tmp_path / "empty.ifc"
    f.write(str(ifc_path))

    rep = verify_ifc_independent(ifc_path, expected_count=0)
    assert rep["valid_element_count"] == 0
    assert rep["failed_element_count"] == 0
    assert rep["count_matches_expected"] is True
    assert rep["global_bbox_min_mm"] is None
    assert rep["global_bbox_max_mm"] is None
    assert rep["total_watertight_volume_m3"] == 0.0

    rep_mismatch = verify_ifc_independent(ifc_path, expected_count=1)
    assert rep_mismatch["count_matches_expected"] is False


def test_verifier_reports_element_without_geometry(tmp_path: Path):
    storeys = [{"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0}]
    ifc_path = tmp_path / "broken.ifc"
    export_elements_to_ifc([_make_col("C-OK", "F1", 0, 0, 400, 400, 0, 3000)], storeys, ifc_path)

    f = ifcopenshell.open(str(ifc_path))
    f.create_entity("IfcColumn", GlobalId=ifcopenshell.guid.new(), Name="C-BROKEN")
    f.write(str(ifc_path))

    rep = verify_ifc_independent(ifc_path, expected_count=2)
    assert rep["valid_element_count"] == 1
    assert rep["failed_element_count"] == 1
    assert rep["count_matches_expected"] is False
    assert rep["failed_elements"][0]["name"] == "C-BROKEN"
    assert abs(rep["total_watertight_volume_m3"] - 0.48) < 1e-4


def test_verifier_showcase_001_exact_match():
    if not SHOWCASE_001.is_file():
        pytest.skip("showcase/case_001/001.ifc 不存在")
    rep = verify_ifc_independent(SHOWCASE_001)
    assert rep["valid_element_count"] == 611
    assert rep["failed_element_count"] == 0
    assert abs(rep["total_watertight_volume_m3"] - 593.4097) < 1e-4
    assert rep["global_bbox_min_mm"] == pytest.approx([-520.0, -870.0, -1400.0], abs=0.05)
    assert rep["global_bbox_max_mm"] == pytest.approx([12330.0, 18500.0, 12055.05], abs=0.05)


# -------------------------------------------------------------- plan_splitter
def test_parse_floor_plan_title_prelim_extensions():
    assert parse_floor_plan_title("12层平面图")["view_id"] == "F12"
    assert parse_floor_plan_title("十二层平面图")["view_id"] == "F12"
    assert parse_floor_plan_title("二十三层建筑平面图")["view_id"] == "F23"
    r11_18 = parse_floor_plan_title("11~18层建筑平面图")
    assert r11_18["view_id"] == "F11-F18"
    assert r11_18["storey_ids"] == [f"F{i}" for i in range(11, 19)]

    assert parse_floor_plan_title("1F平面图")["storey_ids"] == ["F1"]
    assert parse_floor_plan_title("F2建筑平面图")["storey_ids"] == ["F2"]
    assert parse_floor_plan_title("B1平面图")["view_id"] == "B1"
    assert parse_floor_plan_title("B2F建筑平面布置图")["view_id"] == "B2"
    assert parse_floor_plan_title("-1层平面图")["view_id"] == "B1"
    r3_5 = parse_floor_plan_title("3~5F平面图")
    assert r3_5["view_id"] == "F3-F5"
    assert r3_5["storey_ids"] == ["F3", "F4", "F5"]

    assert parse_floor_plan_title("1#楼首层建筑平面图")["storey_ids"] == ["F1"]
    assert parse_floor_plan_title("A栋十二层平面布置图 (1:100)")["view_id"] == "F12"
    assert parse_floor_plan_title("主楼二层建筑平面图(A区)")["view_id"] == "F2"
    assert parse_floor_plan_title("屋面构架层平面图")["is_roof"] is True

    # 既有排除红线必须保持
    assert parse_floor_plan_title("标准层平面布置图") is None
    assert parse_floor_plan_title("底层平面布置图") is None
    assert parse_floor_plan_title("1#楼梯一层平面图") is None
    assert parse_floor_plan_title("总平面布置图") is None


def test_unclosed_5pt_frame_and_insert_attrib_title():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # 5 点首尾重合但 closed=False 的矩形图框
    msp.add_lwpolyline(
        [(0, 0), (40000, 0), (40000, 30000), (0, 30000), (0.5, 0.5)],
        close=False,
        dxfattribs={"layer": "FRAME_LINE"},
    )
    # 图签块 ATTRIB 存储图名
    blk = doc.blocks.new(name="TITLE_BLOCK_SYN")
    attdef = blk.add_attdef("TITLE", insert=(0, 0), height=500, dxfattribs={"layer": "TEXT"})
    attdef.dxf.text = ""
    ins = msp.add_blockref("TITLE_BLOCK_SYN", insert=(20000, 3000))
    ins.add_auto_attribs({"TITLE": "1#楼1F建筑平面图"})

    for x in (8000, 14000, 20000):
        msp.add_line((x, 6000), (x, 24000), dxfattribs={"layer": "AXIS"})
        msp.add_circle((x, 5200), radius=400, dxfattribs={"layer": "AXIS"})

    views = detect_floor_plan_views(doc, discipline="arch", min_grid_lines=4)
    assert [v["view_id"] for v in views] == ["F1"]
    assert views[0]["title_text"] == "1#楼1F建筑平面图"


def test_frameless_grid_cluster_fallback():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # 完全无图框：两幅水平错开的裸轴网簇
    for ox, title in ((0.0, "首层建筑平面图"), (60000.0, "二层建筑平面图")):
        for x in (ox, ox + 6000.0, ox + 12000.0):
            msp.add_line((x, 5000.0), (x, 20000.0), dxfattribs={"layer": "AXIS"})
            msp.add_circle((x, 4200.0), radius=400.0, dxfattribs={"layer": "AXIS"})
        msp.add_text(title, height=500.0, dxfattribs={"layer": "TEXT", "insert": (ox + 6000.0, 1500.0)})

    views = detect_floor_plan_views(doc, discipline="arch", min_grid_lines=4)
    assert [v["view_id"] for v in views] == ["F1", "F2"]
    assert all(v["frame_layer"] == "GRID_CLUSTER_FALLBACK" for v in views)


# ------------------------------------------------------- elevation_extractor
def test_elevation_extractor_one_and_two_storey_and_attrib():
    # 1 层建筑（±0.000 与 3.600 仅有 1 个正标高）
    doc1 = ezdxf.new("R2010")
    msp1 = doc1.modelspace()
    blk = doc1.blocks.new(name="BG_MARK")
    blk.add_attdef("ELEV", insert=(0, 0), height=250, dxfattribs={"layer": "DIM_ELEV"})
    for val_txt, y in (("±0.000", 10000.0), ("3.600", 13600.0)):
        ins = msp1.add_blockref("BG_MARK", insert=(5000.0, y))
        ins.add_auto_attribs({"ELEV": val_txt})

    views1 = [{"view_id": "F1", "storey_ids": ["F1"], "is_roof": False}]
    res1 = extract_storey_elevations(doc1, views1, spec={"elevations_mm": []})
    assert [(e["storey_id"], e["elevation_mm"]) for e in res1] == [("F1", 0.0), ("RF", 3600.0)]

    # 2 层建筑（±0.000, 3.600, 7.200 仅有 2 个正标高）
    doc2 = ezdxf.new("R2010")
    msp2 = doc2.modelspace()
    for val_txt, y in (("%%p0.000", 10000.0), ("3.600", 13600.0), ("7.200", 17200.0)):
        msp2.add_text(val_txt, height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (8000.0, y)})

    views2 = [
        {"view_id": "F1", "storey_ids": ["F1"], "is_roof": False},
        {"view_id": "F2", "storey_ids": ["F2"], "is_roof": False},
    ]
    res2 = extract_storey_elevations(doc2, views2, spec={"elevations_mm": []})
    assert [(e["storey_id"], e["elevation_mm"]) for e in res2] == [("F1", 0.0), ("F2", 3600.0), ("RF", 7200.0)]


def test_elevation_extractor_doc_struct_column_and_table_fallback():
    doc_arch = ezdxf.new("R2010")  # 空建筑图（模拟无 1:1 立剖面）
    views = [
        {"view_id": "F1", "storey_ids": ["F1"], "is_roof": False},
        {"view_id": "F2", "storey_ids": ["F2"], "is_roof": False},
        {"view_id": "F3", "storey_ids": ["F3"], "is_roof": False},
    ]

    # 回退 3a：结构图有 1:1 标高列
    doc_struct_col = ezdxf.new("R2010")
    msps = doc_struct_col.modelspace()
    for val_txt, y in (("0.000", 5000.0), ("3.800", 8800.0), ("7.100", 12100.0), ("10.500", 15500.0)):
        msps.add_text(val_txt, height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (4000.0, y)})
    res_col = extract_storey_elevations(doc_arch, views, spec={"elevations_mm": []}, doc_struct=doc_struct_col)
    assert [(e["storey_id"], e["elevation_mm"]) for e in res_col] == [
        ("F1", 0.0), ("F2", 3800.0), ("F3", 7100.0), ("RF", 10500.0)
    ]
    assert all(e["source_type"] == "struct_elevation_column_consensus" for e in res_col)

    # 回退 3b：结构图仅有层高/标高表文字
    doc_struct_tbl = ezdxf.new("R2010")
    mspt = doc_struct_tbl.modelspace()
    for row_y, lbl, elev in (
        (20000.0, "首层", "±0.000"),
        (19000.0, "二层", "3.900"),
        (18000.0, "三层", "7.200"),
        (17000.0, "屋面层", "10.500"),
    ):
        mspt.add_text(lbl, height=250.0, dxfattribs={"layer": "TEXT", "insert": (1000.0, row_y)})
        mspt.add_text(elev, height=250.0, dxfattribs={"layer": "TEXT", "insert": (4000.0, row_y)})
    res_tbl = extract_storey_elevations(doc_arch, views, spec={"elevations_mm": []}, doc_struct=doc_struct_tbl)
    assert [(e["storey_id"], e["elevation_mm"]) for e in res_tbl] == [
        ("F1", 0.0), ("F2", 3900.0), ("F3", 7200.0), ("RF", 10500.0)
    ]
    assert all(e["source_type"] == "struct_elevation_table_fallback" for e in res_tbl)

    # 建筑与结构均为 1:3 缩放列时仍须严格拦截
    doc_scaled = ezdxf.new("R2010")
    mspc = doc_scaled.modelspace()
    for val_txt, y in (("0.000", 0.0), ("3.600", 10800.0), ("7.200", 21600.0), ("10.800", 32400.0)):
        mspc.add_text(val_txt, height=250.0, dxfattribs={"layer": "DIM_ELEV", "insert": (1000.0, y)})
    with pytest.raises(InvalidGeometryError):
        extract_storey_elevations(doc_scaled, views, spec={"elevations_mm": []}, doc_struct=doc_scaled)
