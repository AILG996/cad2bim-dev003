# -*- coding: utf-8 -*-
"""WP1 回归测试：结构图标题显式标高保留、冲突拦截、双轨标高补齐与高层/ATTRIB 分幅。"""

from __future__ import annotations

import ezdxf
import pytest

from cad2bim.pipeline_v01 import _backfill_struct_elevs_from_plans
from cad2bim.views.struct_splitter import (
    _infer_target_storeys_and_elevs,
    _infer_target_storeys_and_explicit_z,
    detect_and_align_struct_views,
)


def _sample_storeys() -> list[dict]:
    return [
        {"storey_id": "B1", "storey_name": "负一层", "elevation_mm": -4500.0},
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0},
        {"storey_id": "F2", "storey_name": "二层", "elevation_mm": 5100.0},
        {"storey_id": "F3", "storey_name": "三层", "elevation_mm": 9000.0},
        {"storey_id": "F12", "storey_name": "12层", "elevation_mm": 40000.0},
    ]


def test_infer_retains_explicit_z_by_storey_for_tie_beam():
    storeys = _sample_storeys()
    sids, ez, ez_map = _infer_target_storeys_and_elevs(["-0.05m 系梁结构平面图"], storeys)
    assert sids == ["F1"]
    assert ez is None
    assert ez_map == {"F1": -50.0}

    # 兼容旧 2-tuple 签名
    sids2, ez2 = _infer_target_storeys_and_explicit_z(["-0.05m 系梁结构平面图"], storeys)
    assert sids2 == ["F1"]
    assert ez2 is None


def test_infer_skips_stamp_title_and_detects_conflict():
    storeys = _sample_storeys()
    # 右下角图签文字不应混入显式标高
    sids, ez, ez_map = _infer_target_storeys_and_elevs(
        ["5.05m 梁结构平面图", "图 名 -0.05m 系梁结构平面图"], storeys
    )
    assert sids == ["F2"]
    assert ez is None
    assert ez_map == {"F2": 5050.0}

    # 同一标题出现冲突标高时严禁猜测写入
    sids_c, _, ez_map_c = _infer_target_storeys_and_elevs(
        ["-0.05m 系梁结构平面图", "-0.12m 梁结构平面图"], storeys
    )
    assert sids_c == ["F1"]
    assert "F1" not in ez_map_c


def test_infer_supports_high_rise_and_basement():
    storeys = _sample_storeys()
    assert _infer_target_storeys_and_elevs(["12层梁配筋图"], storeys)[0] == ["F12"]
    assert _infer_target_storeys_and_elevs(["十二层梁结构平面图"], storeys)[0] == ["F12"]
    assert _infer_target_storeys_and_elevs(["B1梁结构平面图"], storeys)[0] == ["B1"]
    assert _infer_target_storeys_and_elevs(["地下一层梁结构平面图"], storeys)[0] == ["B1"]
    # 柱图竖向区间不写入板顶显式标高
    _, _, col_map = _infer_target_storeys_and_elevs(
        ["-0.05m~5.05m 柱结构平面图"], storeys, is_col_only=True
    )
    assert col_map == {}


def test_backfill_only_updates_fallback_storeys():
    elev_map = {
        "F1": {
            "storey_name": "首层",
            "z_bottom_mm": 0.0,
            "z_top_mm": 5100.0,
            "arch_finish_z_mm": 0.0,
            "struct_top_z_mm": 0.0,
            "raw_struct_top_z_mm": None,
            "struct_level_fallback": True,
            "struct_next_top_z_mm": 5050.0,
            "struct_next_level_fallback": False,
            "level_drop_mm": 0.0,
            "dual_level_status": "待查",
        },
        "F2": {
            "storey_name": "二层",
            "z_bottom_mm": 5100.0,
            "z_top_mm": 9000.0,
            "arch_finish_z_mm": 5100.0,
            "struct_top_z_mm": 5050.0,
            "raw_struct_top_z_mm": 5050.0,
            "struct_level_fallback": False,
            "struct_next_top_z_mm": 9000.0,
            "struct_next_level_fallback": True,
            "level_drop_mm": 50.0,
            "dual_level_status": "双值齐全",
            "cap_storey_id": "F3",
            "cap_struct_top_z_mm": 9000.0,
            "cap_struct_level_fallback": True,
        },
        "F3": {
            "storey_name": "三层",
            "z_bottom_mm": 9000.0,
            "z_top_mm": 10500.0,
            "arch_finish_z_mm": 9000.0,
            "struct_top_z_mm": 9000.0,
            "raw_struct_top_z_mm": None,
            "struct_level_fallback": True,
            "level_drop_mm": 0.0,
            "dual_level_status": "待查",
        },
    }
    updated = _backfill_struct_elevs_from_plans(
        elev_map,
        {"F1": -50.0, "F2": 4999.0, "F3": 8950.0},
    )
    assert set(updated) == {"F1", "F3"}
    assert elev_map["F1"]["struct_top_z_mm"] == -50.0
    assert elev_map["F1"]["struct_level_fallback"] is False
    assert elev_map["F1"]["struct_level_source"] == "struct_plan_title"
    assert elev_map["F1"]["level_drop_mm"] == 50.0
    # 已有实测值 F2 不可被覆盖
    assert elev_map["F2"]["struct_top_z_mm"] == 5050.0
    # 前一层 F2 的 next/cap 须同步更新
    assert elev_map["F2"]["struct_next_top_z_mm"] == 8950.0
    assert elev_map["F2"]["struct_next_level_fallback"] is False
    assert elev_map["F2"]["cap_struct_top_z_mm"] == 8950.0
    assert elev_map["F2"]["cap_struct_level_fallback"] is False


def test_struct_splitter_conflict_across_aligned_frames_and_attrib_title():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    blk = doc.blocks.new(name="STB_SYN")
    blk.add_attdef("TITLE", insert=(0, 0), height=500, dxfattribs={"layer": "TEXT"})

    # 两幅已配准普通梁图对 F2 给出冲突显式标高 5.05m vs 4.95m -> 冲突拦截不写入 struct_plan_elevs_mm
    for ox, title in [(0.0, "5.05m 梁结构平面图"), (50000.0, "4.95m 梁结构平面图")]:
        msp.add_lwpolyline(
            [(ox, 0), (ox + 30000, 0), (ox + 30000, 25000), (ox, 25000)],
            close=True,
            dxfattribs={"layer": "TK"},
        )
        ins = msp.add_blockref("STB_SYN", insert=(ox + 15000, 2000))
        ins.add_auto_attribs({"TITLE": title})
        for x, lbl in ((ox + 5000, "1"), (ox + 15000, "2")):
            msp.add_line((x, 5000), (x, 20000), dxfattribs={"layer": "AXIS"})
            msp.add_circle((x, 4200), radius=400, dxfattribs={"layer": "AXIS"})
            msp.add_text(lbl, height=400, dxfattribs={"layer": "AXIS", "insert": (x, 4200)})
        for y, lbl in ((8000, "A"), (16000, "B")):
            msp.add_line((ox + 4000, y), (ox + 17000, y), dxfattribs={"layer": "AXIS"})
            msp.add_circle((ox + 3200, y), radius=400, dxfattribs={"layer": "AXIS"})
            msp.add_text(lbl, height=400, dxfattribs={"layer": "AXIS", "insert": (ox + 3200, y)})
        for bx in range(6):
            msp.add_line((ox + 5000 + bx * 1000, 8000), (ox + 5000 + bx * 1000, 16000), dxfattribs={"layer": "BEAM"})
            msp.add_line((ox + 5000, 8000 + bx * 1000), (ox + 15000, 8000 + bx * 1000), dxfattribs={"layer": "BEAM"})

    spec = {
        "origin_axes": ["1", "A"],
        "origin_dxf_mm": [5000.0, 8000.0],
        "pos_x_axes": ["1", "2"],
        "pos_y_axes": ["A", "B"],
        "unit": "mm",
        "elevations_mm": [],
        "axis_spacings": [],
    }
    f1_frame = {
        "global_x_axes_mm": {"1": 0.0, "2": 10000.0},
        "global_y_axes_mm": {"A": 0.0, "B": 8000.0},
        "origin_dxf_mm": [5000.0, 8000.0],
        "transform_2d": [[1.0, 0.0, -5000.0], [0.0, 1.0, -8000.0]],
    }
    info = detect_and_align_struct_views(
        doc,
        f1_frame,
        [{"storey_id": "F2", "storey_name": "二层", "elevation_mm": 5100.0}],
        spec,
    )
    assert len(info["beam_plans"]) == 2
    assert "F2" not in info["struct_plan_elevs_mm"]
    assert any("冲突" in w for w in info["warnings"])


def test_tie_beam_elevation_decoupled_from_floor_slab():
    from cad2bim.elements.beam_detector import detect_beams_from_struct

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (30000, 0), (30000, 25000), (0, 25000)], close=True, dxfattribs={"layer": "TK"})
    msp.add_text("-0.05m 系梁结构平面图", height=500, dxfattribs={"layer": "TEXT", "insert": (15000, 2000)})
    for x, lbl in ((5000, "1"), (15000, "2")):
        msp.add_line((x, 5000), (x, 20000), dxfattribs={"layer": "AXIS"})
        msp.add_circle((x, 4200), radius=400, dxfattribs={"layer": "AXIS"})
        msp.add_text(lbl, height=400, dxfattribs={"layer": "AXIS", "insert": (x, 4200)})
    for y, lbl in ((8000, "A"), (16000, "B")):
        msp.add_line((4000, y), (17000, y), dxfattribs={"layer": "AXIS"})
        msp.add_circle((3200, y), radius=400, dxfattribs={"layer": "AXIS"})
        msp.add_text(lbl, height=400, dxfattribs={"layer": "AXIS", "insert": (3200, y)})
    # 两对宽 300 mm 的双线系梁（满足 struct_splitter >=4 特征图元门槛）
    msp.add_line((5000, 7850), (15000, 7850), dxfattribs={"layer": "BEAM"})
    msp.add_line((5000, 8150), (15000, 8150), dxfattribs={"layer": "BEAM"})
    msp.add_line((5000, 15850), (15000, 15850), dxfattribs={"layer": "BEAM"})
    msp.add_line((5000, 16150), (15000, 16150), dxfattribs={"layer": "BEAM"})
    msp.add_text("DL1(1) 300x500", height=250, dxfattribs={"layer": "BEAM_TEXT", "insert": (10000, 8250)})

    spec = {
        "origin_axes": ["1", "A"],
        "origin_dxf_mm": [5000.0, 8000.0],
        "pos_x_axes": ["1", "2"],
        "pos_y_axes": ["A", "B"],
        "unit": "mm",
        "elevations_mm": [],
        "axis_spacings": [],
    }
    f1_frame = {
        "global_x_axes_mm": {"1": 0.0, "2": 10000.0},
        "global_y_axes_mm": {"A": 0.0, "B": 8000.0},
        "origin_dxf_mm": [5000.0, 8000.0],
        "transform_2d": [[1.0, 0.0, -5000.0], [0.0, 1.0, -8000.0]],
    }
    info = detect_and_align_struct_views(
        doc, f1_frame, [{"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0}], spec
    )
    assert len(info["beam_plans"]) == 1
    # 系梁不写入楼板级 struct_plan_elevs_mm，但保留在梁图自身 explicit_z_by_storey
    assert "F1" not in info["struct_plan_elevs_mm"]
    assert info["beam_plans"][0]["explicit_z_by_storey"]["F1"] == -50.0

    elev_map = {
        "F1": {
            "storey_name": "首层",
            "z_bottom_mm": 0.0,
            "z_top_mm": 5100.0,
            "arch_finish_z_mm": 0.0,
            "struct_top_z_mm": 0.0,
            "struct_level_fallback": True,
        }
    }
    beams = detect_beams_from_struct(doc, info, elev_map)
    assert len(beams) == 2
    assert all(b["z_top_mm"] == -50.0 and b["z_bottom_mm"] == -550.0 for b in beams)
    assert beams[0]["provenance"]["z_source"] == "beam_plan_title"
    assert all("level_fallback:struct_from_arch" not in b["fallback_reasons"] for b in beams)
