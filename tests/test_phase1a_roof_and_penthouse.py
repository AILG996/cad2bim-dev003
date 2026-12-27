# -*- coding: utf-8 -*-
"""
Phase 1A 回归与单元测试：
1. plan_splitter.py：拒绝包住多张带标题图框的外围大框，防止 RF 巨型 bbox 吞噬下游图纸；
2. wall_detector.py：split_rf_walls_parapet_vs_penthouse 区分屋顶女儿墙与出屋面机房/楼梯间通高墙，并保留门窗与高程；
3. beam_detector.py：
   - 伴生隐藏梁图层自动发现（如 S_BEAM 仅有外边，另一虚线/同色非标注层承载内边与内梁，零图层名硬编码）；
   - 坡屋面梁计划与闷顶平梁去重桶隔离；
   - project_sloped_roof_beams_to_facets 将跨越双坡屋脊的平梁弯折为水密闭合三角网格（正有符号体积、零边界边、屋脊处顶高匹配）；
4. pipeline_v01.py：M1 顶墙向显式 M1 盖板收口，且 RF 网格坡梁可无报错通过 IFC4 导出与独立回读。
"""

from __future__ import annotations

import ezdxf
import numpy as np
import pytest

from cad2bim.elements.beam_detector import (
    _is_sloped_roof_beam_plan,
    detect_beams_from_struct,
    project_sloped_roof_beams_to_facets,
)
from cad2bim.elements.wall_detector import split_rf_walls_parapet_vs_penthouse
from cad2bim.ifc_engine.builder import export_elements_to_ifc
from cad2bim.ifc_engine.verifier import verify_ifc_independent
from cad2bim.pipeline_v01 import _clamp_m1_walls_to_cap_slabs
from cad2bim.views.plan_splitter import detect_floor_plan_views


def _add_rect(msp, x0: float, y0: float, x1: float, y1: float, layer: str) -> None:
    msp.add_lwpolyline(
        [(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
        close=True,
        dxfattribs={"layer": layer},
    )


def _add_mock_grid(msp, x0: float, y0: float, w: float = 12000.0, h: float = 8000.0) -> None:
    for dx in (0.0, 4000.0, 8000.0, w):
        msp.add_line((x0 + dx, y0), (x0 + dx, y0 + h), dxfattribs={"layer": "S_AXIS"})
        msp.add_circle((x0 + dx, y0 - 800.0), radius=400.0, dxfattribs={"layer": "S_AXIS_NUM"})
    for dy in (0.0, 4000.0, h):
        msp.add_line((x0, y0 + dy), (x0 + w, y0 + dy), dxfattribs={"layer": "S_AXIS"})


def _make_rect_wall(
    eid: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    zb: float = 18600.0,
    zt: float = 21600.0,
    thick: float = 200.0,
) -> dict:
    dx, dy = x1 - x0, y1 - y0
    ln = float(np.hypot(dx, dy))
    nx, ny = -dy / ln * (thick * 0.5), dx / ln * (thick * 0.5)
    return {
        "element_id": eid,
        "category": "wall",
        "ifc_class": "IfcWall",
        "predefined_type": None,
        "storey_id": "RF",
        "storey_name": "屋顶层",
        "geometry_type": "vertical_extrusion",
        "profile_mm": [
            [x0 - nx, y0 - ny],
            [x1 - nx, y1 - ny],
            [x1 + nx, y1 + ny],
            [x0 + nx, y0 + ny],
        ],
        "centerline_mm": [[x0, y0], [x1, y1]],
        "thickness_mm": thick,
        "length_mm": ln,
        "z_bottom_mm": zb,
        "z_top_mm": zt,
        "host_id": None,
        "parent_id": None,
        "provenance": {
            "file": "architecture.dxf",
            "view_id": "RF",
            "handles": [f"H_{eid}"],
            "layers": ["WALL"],
            "source_type": "computed_double_line",
        },
        "confidence": 0.7,
        "warnings": [],
    }


def _check_closed_manifold_and_signed_volume(verts_mm: list, faces: list) -> tuple[int, float]:
    """返回 (非流形边数量, 有符号体积 mm³)。"""
    verts = np.asarray(verts_mm, dtype=float)
    fcs = np.asarray(faces, dtype=int)
    edge_counts: dict[tuple[int, int], int] = {}
    dir_counts: dict[tuple[int, int], int] = {}
    for a, b, c in fcs:
        assert a != b and b != c and c != a
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            key = (u, v) if u < v else (v, u)
            edge_counts[key] = edge_counts.get(key, 0) + 1
            dir_counts[(u, v)] = dir_counts.get((u, v), 0) + 1
    bad_edges = sum(1 for cnt in edge_counts.values() if cnt != 2)
    # 一致定向：每条有向边应恰好出现 1 次且其反向边也出现 1 次
    for (u, v), cnt in dir_counts.items():
        if cnt != 1 or dir_counts.get((v, u), 0) != 1:
            bad_edges += 1
    tris = verts[fcs]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2]))) / 6.0)
    return bad_edges, signed_vol


def test_plan_splitter_rejects_mega_outer_wrapper_frame():
    """外围包住全部纵向图框的大矩形不得经 #split 吞噬下游图纸成为 RF 视图。"""
    doc = ezdxf.new("R2010")
    doc.layers.add("S_AXIS")
    doc.layers.add("S_AXIS_NUM")
    doc.layers.add("图框")
    msp = doc.modelspace()

    # 巨型外包框，纵跨 5 张标准图框 + 2 张下游大样/立面图框（类似 005 的 0 图层外框）
    _add_rect(msp, -10000.0, -320000.0, 110000.0, 20000.0, "0")

    sheet_specs = [
        (0.0, "一层平面布置图", True),
        (-50000.0, "二层平面布置图", True),
        (-100000.0, "屋顶平面布置图", True),
        (-150000.0, "南立面图", True),
        (-200000.0, "北立面图", True),
    ]
    for y_top, title, with_grid in sheet_specs:
        _add_rect(msp, 0.0, y_top - 42000.0, 84000.0, y_top, "图框")
        # 内部装订边矩形（每张图框内嵌 1 个）
        _add_rect(msp, 1500.0, y_top - 40500.0, 82500.0, y_top - 1500.0, "图框")
        if with_grid:
            _add_mock_grid(msp, 10000.0, y_top - 30000.0, w=24000.0, h=14000.0)
        msp.add_text(title, height=500.0, dxfattribs={"layer": "PUB_TEXT", "insert": (42000.0, y_top - 38000.0)})

    views = detect_floor_plan_views(doc, discipline="arch")
    by_vid = {v["view_id"]: v for v in views}
    assert {"F1", "F2", "RF"}.issubset(by_vid.keys())
    rf = by_vid["RF"]
    assert rf["frame_layer"] == "图框"
    assert rf["width_mm"] == pytest.approx(84000.0, abs=1.0)
    assert rf["height_mm"] == pytest.approx(42000.0, abs=1.0)
    assert rf["bbox_mm"][1] == pytest.approx(-142000.0, abs=1.0)
    assert rf["bbox_mm"][3] == pytest.approx(-100000.0, abs=1.0)


def test_split_rf_walls_parapet_vs_penthouse():
    """出屋面机房/楼梯间墙（被高程盖板覆盖或挂门窗或围合短墙）升至盖板底，外圈女儿墙保持 1100mm。"""
    rf_z = 18600.0
    # 外圈暴露女儿墙（30m 长）
    pp_south = _make_rect_wall("W-RF-001", 0.0, 0.0, 30000.0, 0.0, rf_z, rf_z + 3000.0)
    pp_north = _make_rect_wall("W-RF-002", 0.0, 18000.0, 30000.0, 18000.0, rf_z, rf_z + 3000.0)
    # 屋面机房 4 道围墙（位于 x=[8000,16000], y=[4000,10000]）
    ph_s = _make_rect_wall("W-RF-003", 8000.0, 4000.0, 16000.0, 4000.0, rf_z, rf_z + 3000.0)
    ph_n = _make_rect_wall("W-RF-004", 8000.0, 10000.0, 16000.0, 10000.0, rf_z, rf_z + 3000.0)
    ph_w = _make_rect_wall("W-RF-005", 8000.0, 4000.0, 8000.0, 10000.0, rf_z, rf_z + 3000.0)
    ph_e = _make_rect_wall("W-RF-006", 16000.0, 4000.0, 16000.0, 10000.0, rf_z, rf_z + 3000.0)

    # 仅有一侧挂出屋面门，另一独立小房间无盖板但挂门窗
    rf_door = {
        "element_id": "DW-RF-001",
        "category": "door",
        "ifc_class": "IfcDoor",
        "storey_id": "RF",
        "host_id": "W-RF-003",
        "profile_mm": [[11000.0, 3900.0], [12000.0, 3900.0], [12000.0, 4100.0], [11000.0, 4100.0]],
        "z_bottom_mm": rf_z,
        "z_top_mm": rf_z + 2100.0,
        "provenance": {"handles": ["H_D1"], "source_type": "insert_block"},
    }
    stair_wall = _make_rect_wall("W-RF-007", 20000.0, 6000.0, 24000.0, 6000.0, rf_z, rf_z + 3000.0)
    rf_win = {
        "element_id": "DW-RF-002",
        "category": "window",
        "ifc_class": "IfcWindow",
        "storey_id": "RF",
        "host_id": "W-RF-007",
        "profile_mm": [[21500.0, 5900.0], [22500.0, 5900.0], [22500.0, 6100.0], [21500.0, 6100.0]],
        "z_bottom_mm": rf_z + 900.0,
        "z_top_mm": rf_z + 2100.0,
        "provenance": {"handles": ["H_W1"], "source_type": "insert_block"},
    }
    # 机房盖板位于 rf_z + 2880..3000（或单独测试 20400 无高门情况）
    penthouse_slab = {
        "element_id": "S-PENTHOUSE-ROOF-1",
        "category": "slab",
        "ifc_class": "IfcSlab",
        "predefined_type": "ROOF",
        "storey_id": "RF",
        "profile_mm": [[7800.0, 3800.0], [16200.0, 3800.0], [16200.0, 10200.0], [7800.0, 10200.0]],
        "z_bottom_mm": 21480.0,
        "z_top_mm": 21600.0,
        "provenance": {"source_type": "penthouse_high_beam_roof", "handles": ["H_SL1"]},
    }
    # 坡屋面三角片不应将女儿墙误抬高为机房墙
    pitched_roof_facet = {
        "element_id": "RF-RF-FACET-01",
        "category": "slab",
        "ifc_class": "IfcRoof",
        "predefined_type": "FREEFORM",
        "storey_id": "RF",
        "geometry_type": "triangulated_mesh",
        "vertices_mm": [[0, 0, 18600], [30000, 0, 18600], [15000, 9000, 22000], [0, 0, 18450]],
        "faces": [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]],
        "z_bottom_mm": 18450.0,
        "z_top_mm": 22000.0,
        "provenance": {"source_type": "straight_skeleton_roof_facet", "handles": ["H_RF1"]},
    }

    parapets, penthouses = split_rf_walls_parapet_vs_penthouse(
        [pp_south, pp_north, ph_s, ph_n, ph_w, ph_e, stair_wall],
        rf_z,
        rf_openings=[rf_door, rf_win],
        overhead_slabs=[penthouse_slab, pitched_roof_facet],
        parapet_h_mm=1100.0,
        default_penthouse_h_mm=3000.0,
    )

    pp_ids = {w["element_id"] for w in parapets}
    ph_ids = {w["element_id"] for w in penthouses}
    assert pp_ids == {"W-RF-001", "W-RF-002"}
    assert ph_ids == {"W-RF-003", "W-RF-004", "W-RF-005", "W-RF-006", "W-RF-007"}

    for w in parapets:
        assert w["z_bottom_mm"] == pytest.approx(18600.0)
        assert w["z_top_mm"] == pytest.approx(19700.0)
        assert w["provenance"]["source_type"] == "roof_parapet_wall"

    ph_map = {w["element_id"]: w for w in penthouses}
    for eid in ("W-RF-003", "W-RF-004", "W-RF-005", "W-RF-006"):
        assert ph_map[eid]["z_bottom_mm"] == pytest.approx(18600.0)
        assert ph_map[eid]["z_top_mm"] == pytest.approx(21480.0)
        assert ph_map[eid]["provenance"]["source_type"] == "computed_double_line"
    # 无盖板的门窗墙应保留全高并诚实标注 fallback_reasons
    assert ph_map["W-RF-007"]["z_top_mm"] >= 21000.0
    assert "penthouse_height_default_fallback" in ph_map["W-RF-007"].get("fallback_reasons", [])

    # 额外验证：005 式 18600->20400 低矮机房屋盖（无高门）墙顶精确收口至 20280
    low_ph_slab = {**penthouse_slab, "z_bottom_mm": 20280.0, "z_top_mm": 20400.0}
    pp2, ph2 = split_rf_walls_parapet_vs_penthouse(
        [pp_south, ph_s, ph_n, ph_w, ph_e],
        rf_z,
        overhead_slabs=[low_ph_slab],
    )
    assert {w["element_id"] for w in pp2} == {"W-RF-001"}
    assert all(w["z_top_mm"] == pytest.approx(20280.0) for w in ph2)


def test_project_sloped_roof_beams_to_gable_ridge_watertight_and_ifc_roundtrip(tmp_path):
    """跨越双坡屋脊的平梁应按两个坡面弯折为单一水密闭合网格（正体积、零边界边），并可通过 IFC4 导出与回读。"""
    # 双坡屋面：x in [0, 5000] 向东爬升 10500->13000；x in [5000, 10000] 向西爬升 13000->10500；y in [0, 6000]，厚 150
    def _make_facet(eid: str, x0: float, x1: float, z0: float, z1: float) -> dict:
        top = [[x0, 0.0, z0], [x1, 0.0, z1], [x1, 6000.0, z1], [x0, 6000.0, z0]]
        bot = [[v[0], v[1], v[2] - 150.0] for v in top]
        verts = top + bot
        faces = [
            [0, 1, 2], [0, 2, 3],
            [4, 6, 5], [4, 7, 6],
            [0, 4, 5], [0, 5, 1],
            [1, 5, 6], [1, 6, 2],
            [2, 6, 7], [2, 7, 3],
            [3, 7, 4], [3, 4, 0],
        ]
        return {
            "element_id": eid,
            "category": "slab",
            "ifc_class": "IfcRoof",
            "predefined_type": "FREEFORM",
            "storey_id": "ATTIC",
            "storey_name": "闷顶层",
            "geometry_type": "triangulated_mesh",
            "vertices_mm": verts,
            "faces": faces,
            "z_bottom_mm": min(v[2] for v in bot),
            "z_top_mm": max(v[2] for v in top),
            "provenance": {"file": "architecture.dxf", "view_id": "RF", "handles": [f"H_{eid}"], "source_type": "straight_skeleton_roof_facet"},
        }

    roof_w = _make_facet("RF-ATTIC-FACET-01", 0.0, 5000.0, 10500.0, 13000.0)
    roof_e = _make_facet("RF-ATTIC-FACET-02", 5000.0, 10000.0, 13000.0, 10500.0)

    # 跨越屋脊 x=5000 的折梁（宽 240，高 500）
    ridge_beam = {
        "element_id": "B-ATTIC-0001",
        "category": "beam",
        "ifc_class": "IfcBeam",
        "predefined_type": None,
        "storey_id": "ATTIC",
        "storey_name": "闷顶层",
        "geometry_type": "vertical_extrusion",
        "profile_mm": [[1000.0, 2880.0], [9000.0, 2880.0], [9000.0, 3120.0], [1000.0, 3120.0]],
        "centerline_mm": [[1000.0, 3000.0], [9000.0, 3000.0]],
        "width_mm": 240.0,
        "height_mm": 500.0,
        "z_bottom_mm": 10000.0,
        "z_top_mm": 10500.0,
        "host_id": None,
        "parent_id": None,
        "provenance": {
            "file": "structure.dxf",
            "view_id": "ST-07",
            "handles": ["H_B1", "H_B2"],
            "source_type": "struct_double_line_beam",
            "is_sloped_roof_beam": True,
        },
        "confidence": 0.72,
        "warnings": [],
    }
    # 未重叠屋面的远端梁应原样保留
    far_beam = {
        **ridge_beam,
        "element_id": "B-ATTIC-0002",
        "profile_mm": [[30000.0, 0.0], [34000.0, 0.0], [34000.0, 240.0], [30000.0, 240.0]],
        "centerline_mm": [[30000.0, 120.0], [34000.0, 120.0]],
        "provenance": {**ridge_beam["provenance"]},
    }

    projected_count = project_sloped_roof_beams_to_facets([ridge_beam, far_beam], [roof_w, roof_e])
    assert projected_count == 1
    assert ridge_beam["geometry_type"] == "triangulated_mesh"
    assert ridge_beam["provenance"]["sloped_projected_to_roof"] is True
    assert ridge_beam["z_top_mm"] == pytest.approx(13000.0, abs=1.0)
    # x=1000 -> z=10500 + (1000/5000)*2500 = 11000; bottom = 10500
    assert ridge_beam["z_bottom_mm"] == pytest.approx(10500.0, abs=1.0)
    assert far_beam["geometry_type"] == "vertical_extrusion"

    bad_edges, signed_vol = _check_closed_manifold_and_signed_volume(ridge_beam["vertices_mm"], ridge_beam["faces"])
    assert bad_edges == 0
    assert signed_vol > 0.0
    # 理论体积：8000 * 240 * 500 = 960,000,000 mm³（每个水平切片沿 Z 平移 500mm，斜梁截面竖向高恒为 500mm）
    assert signed_vol == pytest.approx(8000.0 * 240.0 * 500.0, rel=0.01)

    # 端到端 IFC4 导出与独立回读校验
    ifc_path = tmp_path / "sloped_beam_test.ifc"
    export_elements_to_ifc(
        [roof_w, roof_e, ridge_beam],
        [{"storey_id": "ATTIC", "storey_name": "闷顶层", "elevation_mm": 10500.0}],
        ifc_path,
    )
    report = verify_ifc_independent(ifc_path, expected_count=3)
    assert report["failed_element_count"] == 0
    assert report["valid_element_count"] == 3


def test_companion_dashed_beam_layer_discovery_and_sloped_bucket_isolation():
    """
    模拟 005 ST-14/16/18 情况（S_BEAM 仅绘连续外边，另一非标注虚线层且同 S_BEAMDASH 色号绘内边与内梁）
    以及 001 ST-07 屋面折梁与 ST-13 闷顶层梁同标高不互相去重剔除。
    """
    doc = ezdxf.new("R2010")
    doc.linetypes.add("DASHED", pattern=[10.0, 5.0, -5.0])
    doc.layers.add("S_BEAM", color=4, linetype="CONTINUOUS")
    doc.layers.add("S_BEAMDASH", color=134, linetype="DASHED")
    # 故意使用任意数字图层名模拟设计院自定义图层（严禁代码硬编码该名字）
    doc.layers.add("CUSTOM_999", color=134, linetype="DASHED")
    doc.layers.add("S_AXIS", color=1, linetype="CONTINUOUS")

    msp = doc.modelspace()
    # Plan A: 模拟 ST-18 缺配对梁图（4 条 S_BEAM 外边 + 4 条 CUSTOM_999 配对内边 + 2 对 CUSTOM_999 内梁 = 6 根梁）
    for (ax, ay, bx, by) in [
        (0, -100, 10000, -100),
        (0, 6100, 10000, 6100),
        (-100, 200, -100, 5800),
        (10100, 200, 10100, 5800),
    ]:
        msp.add_line((ax, ay), (bx, by), dxfattribs={"layer": "S_BEAM"})
    for (ax, ay, bx, by) in [
        (0, 200, 10000, 200),
        (0, 5800, 10000, 5800),
        (200, 200, 200, 5800),
        (9800, 200, 9800, 5800),
        # 两根纯虚线内梁
        (3000, 200, 3000, 5800),
        (3250, 200, 3250, 5800),
        (6500, 200, 6500, 5800),
        (6750, 200, 6750, 5800),
    ]:
        msp.add_line((ax, ay), (bx, by), dxfattribs={"layer": "CUSTOM_999"})
    # 干扰轴线不得被配成梁
    msp.add_line((0, 0), (10000, 0), dxfattribs={"layer": "S_AXIS"})
    msp.add_line((0, 250), (10000, 250), dxfattribs={"layer": "S_AXIS"})

    # Plan B: 模拟 ST-13 闷顶层平梁 与 ST-07 屋面层折梁同在 y-offset 处完全重合坐标
    def _add_pair(ox: float, oy: float) -> None:
        msp.add_line((ox, oy), (ox + 5000, oy), dxfattribs={"layer": "S_BEAM"})
        msp.add_line((ox, oy + 240), (ox + 5000, oy + 240), dxfattribs={"layer": "S_BEAM"})

    _add_pair(30000, 0)
    _add_pair(60000, 0)

    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    struct_info = {
        "beam_plans": [
            {
                "view_id": "ST-COMP",
                "target_storey_ids": ["F1"],
                "titles": ["标高-0.060处梁结构平面图"],
                "bbox_mm": [-2000, -2000, 15000, 10000],
                "frame": {"transform_2d": eye},
            },
            {
                "view_id": "ST-ATTIC",
                "target_storey_ids": ["ATTIC"],
                "titles": ["闷顶层梁配筋图"],
                "bbox_mm": [28000, -2000, 38000, 5000],
                "frame": {"transform_2d": [[1.0, 0.0, -30000.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
            },
            {
                "view_id": "ST-ROOF",
                "target_storey_ids": ["ATTIC"],
                "titles": ["屋面层梁配筋图", "折梁 高度随坡"],
                "bbox_mm": [58000, -2000, 68000, 5000],
                "frame": {"transform_2d": [[1.0, 0.0, -60000.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
            },
        ],
        "beam_struct_drop_mm": 0.0,
    }
    storey_elev_map = {
        "F1": {"storey_id": "F1", "storey_name": "一层", "z_bottom_mm": 0.0, "z_top_mm": 3600.0},
        "ATTIC": {"storey_id": "ATTIC", "storey_name": "闷顶层", "z_bottom_mm": 10500.0, "z_top_mm": 12000.0},
    }

    assert _is_sloped_roof_beam_plan(struct_info["beam_plans"][1]) is False
    assert _is_sloped_roof_beam_plan(struct_info["beam_plans"][2]) is True
    # 引用注记“配筋详闷顶层同位置处”不得屏蔽坡屋面折梁识别；说明“屋面女儿墙构造柱”不得把平屋面误判为坡屋面
    assert _is_sloped_roof_beam_plan({"titles": ["屋面层梁配筋图", "折梁 高度随坡", "配筋详闷顶层同位置处"]}) is True
    assert _is_sloped_roof_beam_plan({"titles": ["标高18.600结构平面图", "屋面女儿墙构造柱(GZ5),间距不大于2000"]}) is False

    beams = detect_beams_from_struct(doc, struct_info, storey_elev_map)
    comp_beams = [b for b in beams if b["provenance"]["view_id"] == "ST-COMP"]
    attic_beams = [b for b in beams if b["provenance"]["view_id"] == "ST-ATTIC"]
    roof_beams = [b for b in beams if b["provenance"]["view_id"] == "ST-ROOF"]

    assert len(comp_beams) == 6
    assert all(b["provenance"].get("handles") for b in comp_beams)
    assert any("CUSTOM_999" in (b["provenance"].get("companion_beam_layers") or []) for b in comp_beams)
    assert len(attic_beams) == 1
    assert len(roof_beams) == 1
    assert roof_beams[0]["provenance"].get("is_sloped_roof_beam") is True
    assert not attic_beams[0]["provenance"].get("is_sloped_roof_beam")


def test_clamp_m1_walls_to_cap_slabs():
    """M1 机房层非女儿墙若越过显式 S-M1-CAP 盖板底，应收口至盖板底标高。"""
    m1_wall = _make_rect_wall("W-M1-001", 0.0, 0.0, 6000.0, 0.0, zb=28500.0, zt=32400.0)
    m1_wall["storey_id"] = "M1"
    m1_wall["storey_name"] = "机房层"
    cap_slab = {
        "element_id": "S-M1-CAP",
        "category": "slab",
        "ifc_class": "IfcSlab",
        "predefined_type": "ROOF",
        "storey_id": "M1",
        "profile_mm": [[-200.0, -200.0], [6200.0, -200.0], [6200.0, 4000.0], [-200.0, 4000.0]],
        "z_bottom_mm": 31830.0,
        "z_top_mm": 31950.0,
    }
    clamped = _clamp_m1_walls_to_cap_slabs([m1_wall], [cap_slab])
    assert clamped == 1
    assert m1_wall["z_top_mm"] == pytest.approx(31830.0)
    assert m1_wall["provenance"]["clamped_to_cap_slab"] == "S-M1-CAP"


def test_fix_r1_clamp_m1_respects_opening_head():
    m1_wall = _make_rect_wall("W-M1-002", 0.0, 0.0, 6000.0, 0.0, zb=28500.0, zt=32400.0)
    m1_wall["storey_id"] = "M1"
    cap_slab = {
        "element_id": "S-M1-CAP",
        "category": "slab",
        "ifc_class": "IfcSlab",
        "predefined_type": "ROOF",
        "storey_id": "M1",
        "profile_mm": [[-200.0, -200.0], [6200.0, -200.0], [6200.0, 4000.0], [-200.0, 4000.0]],
        "z_bottom_mm": 31830.0,
        "z_top_mm": 31950.0,
    }
    tall_op = {"element_id": "DW-M1-001", "host_id": "W-M1-002", "z_top_mm": 32000.0}
    assert _clamp_m1_walls_to_cap_slabs([m1_wall], [cap_slab], openings=[tall_op]) == 0
    assert m1_wall["z_top_mm"] == pytest.approx(32400.0)


def test_fix_r1_sloped_beam_z_guard_skips_lower_floor_beam():
    low_beam = {
        "element_id": "B-F2-0001",
        "category": "beam",
        "storey_id": "F2",
        "geometry_type": "vertical_extrusion",
        "profile_mm": [[0.0, 1000.0], [4000.0, 1000.0], [4000.0, 1240.0], [0.0, 1240.0]],
        "z_bottom_mm": 3300.0,
        "z_top_mm": 3800.0,
        "height_mm": 500.0,
        "provenance": {"is_sloped_roof_beam": True},
        "warnings": [],
    }
    roof_slab = {
        "element_id": "RF-1",
        "category": "slab",
        "ifc_class": "IfcRoof",
        "geometry_type": "triangulated_mesh",
        "vertices_mm": [
            [0.0, 0.0, 10500.0], [4000.0, 0.0, 10500.0], [4000.0, 3000.0, 12000.0], [0.0, 3000.0, 12000.0],
            [0.0, 0.0, 10300.0], [4000.0, 0.0, 10300.0], [4000.0, 3000.0, 11800.0], [0.0, 3000.0, 11800.0],
        ],
        "faces": [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]],
    }
    assert project_sloped_roof_beams_to_facets([low_beam], [roof_slab]) == 0
    assert low_beam["geometry_type"] == "vertical_extrusion"
    assert "sloped_roof_projection_skipped_z_mismatch" in low_beam["warnings"]

