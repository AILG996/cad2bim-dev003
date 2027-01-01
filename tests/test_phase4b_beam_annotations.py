# -*- coding: utf-8 -*-
"""
Phase 4B 单元测试：
1. 单线段 `LINE` 梁标注引线（含 PKPM `*BeamDimMass*` 与 `梁标注引线`，以及 `INSERT` 块内嵌套引线）；
2. 文字锚点贴近引线中前段（PKPM `rot=90` / 水平引线偏移 50 mm）时的精确锚定与反向端点选取；
3. 排除非梁引线干扰（`柱标注引线`、`梁原位标注`、过短/过长线、文字位于线段正中二义区）；
4. `Lg` 前缀（如 `Lg1(2A) 200x500`）平法集中标注识别；
5. `_is_sloped_roof_beam_plan` 收紧：平屋面 `"屋面层结构梁配筋图"`（无 `ATTIC` 且无强坡梁词）返回 `False`，
   含 `"折梁"`/`"高度随坡"` 的 `"屋面层梁配筋图"` 及 `ATTIC` 屋面梁图仍返回 `True`。
"""

from __future__ import annotations

import ezdxf
import pytest

from cad2bim.elements.beam_detector import (
    BEAM_LABEL_RE,
    _is_beam_leader_line_layer,
    _is_sloped_roof_beam_plan,
    assign_label_owners,
    detect_beams_from_struct,
    extract_beam_annotations,
    match_labels_to_chains_hungarian,
)

_IDENT = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]


def _add_beam_pair(msp, p0: tuple[float, float], p1: tuple[float, float], width: float = 300.0, layer: str = "S_BEAM") -> None:
    ax, ay = p0
    bx, by = p1
    dx, dy = bx - ax, by - ay
    ln = (dx * dx + dy * dy) ** 0.5
    nx, ny = -dy / ln * (width * 0.5), dx / ln * (width * 0.5)
    msp.add_line((ax - nx, ay - ny), (bx - nx, by - ny), dxfattribs={"layer": layer})
    msp.add_line((ax + nx, ay + ny), (bx + nx, by + ny), dxfattribs={"layer": layer})


def test_beam_leader_line_layer_filter_precision():
    for good in (
        "Pkpm_S_BeamDimMass",
        "Pkpm_S_BeamDimMassVer",
        "S_BEAMDIMMASS",
        "梁标注引线",
        "引线",
        "DIM_LEAD",
        "S-BEAM-LEADER",
        "REF_ABC$0$A-Dim-Lead",
    ):
        assert _is_beam_leader_line_layer(good), f"Should accept leader line layer: {good}"

    for bad in (
        "",
        "S_BEAM",
        "砼梁",
        "柱标注引线",
        "梁原位标注",
        "Pkpm_S_BeamDimLocal",
        "Pkpm_S_SubBeamHoop",
        "S_SUBBEAMHANGER",
        "BEAM_DE_TEXT",
        "梁表",
        "剖切索引细线",
        "REF_X$0$S-ANNO-TEXT",
    ):
        assert not _is_beam_leader_line_layer(bad), f"Should reject non-leader line layer: {bad}"


def test_pkpm_line_leader_anchors_offset_label_to_exact_same_width_beam():
    """模拟 004 PKPM：文字离自身 350mm 梁 2444mm（离无关 450mm 梁仅 603mm），且锚点位于引线旁 50mm。"""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # 目标竖梁 x=9000, w=350, y=0..7300
    _add_beam_pair(msp, (9000.0, 0.0), (9000.0, 7300.0), width=350.0, layer="Pkpm_S_Beam")
    # 干扰横梁 y=8675, w=450（更靠近文字锚点）
    _add_beam_pair(msp, (0.0, 8675.0), (14000.0, 8675.0), width=450.0, layer="Pkpm_S_Beam")
    # 干扰竖梁 x=12000, w=200
    _add_beam_pair(msp, (12000.0, 0.0), (12000.0, 7300.0), width=200.0, layer="Pkpm_S_Beam")
    # PKPM 单线段引线 + rot=90 文字（文字锚点距线段仅 50mm，距外端 267mm）
    msp.add_line((9000.0, 5000.0), (6294.0, 5000.0), dxfattribs={"layer": "Pkpm_S_BeamDimMassVer"})
    msp.add_text(
        "KL2(3) 350x750",
        height=300.0,
        dxfattribs={"layer": "Pkpm_S_BeamDimMassVer", "insert": (6556.0, 5050.0), "rotation": 90.0},
    )
    # 干扰柱引线（必须被忽略）
    msp.add_line((12000.0, 5000.0), (6550.0, 5000.0), dxfattribs={"layer": "柱标注引线"})

    ann = extract_beam_annotations(doc, [-1000.0, -1000.0, 16000.0, 12000.0], _IDENT)
    assert len(ann["central"]) == 1
    assert len(ann["leaders"]) == 1

    cls = [
        [[9000.0, 0.0], [9000.0, 7300.0]],
        [[0.0, 8675.0], [14000.0, 8675.0]],
        [[12000.0, 0.0], [12000.0, 7300.0]],
    ]
    ws = [350.0, 450.0, 200.0]
    assign_label_owners(ann, cls, widths=ws)
    assert ann["central"][0]["owner"] == 0
    assert ann["central"][0]["leader_anchored"] is True

    paired = [
        {"res": {"centerline_mm": cls[i], "thickness_mm": ws[i], "overlap_length_mm": 7300.0, "length_mm": 7300.0}}
        for i in range(3)
    ]
    h_match = match_labels_to_chains_hungarian([[0], [1], [2]], paired, ann)
    assert 0 in h_match
    assert h_match[0]["h_mm"] == pytest.approx(750.0)
    assert h_match[0]["leader_anchored"] is True


def test_insert_nested_line_leaders_and_lg_prefix_end_to_end():
    """模拟 002 ST-38：整张梁图（含 梁标注引线 LINE 与 Lg1(2A) 文字）嵌套在 INSERT 块中。"""
    doc = ezdxf.new("R2010")
    blk = doc.blocks.new(name="TYPICAL_BEAM_PLAN")
    # 两跨连续竖梁 x=15050, w=300（间距 500mm 支座净空，可聚合为同一链）
    _add_beam_pair(blk, (15050.0, 0.0), (15050.0, 7000.0), width=300.0, layer="砼梁")
    _add_beam_pair(blk, (15050.0, 7500.0), (15050.0, 14500.0), width=300.0, layer="砼梁")
    # 紧邻另一根平行 300mm 竖梁 x=12150（无引线时容易截胡 KL5(6A)）
    _add_beam_pair(blk, (12150.0, 0.0), (12150.0, 7000.0), width=300.0, layer="砼梁")
    # 另一根 200mm 次梁用于测试 Lg 前缀
    _add_beam_pair(blk, (20000.0, 0.0), (20000.0, 6000.0), width=200.0, layer="砼梁")

    # KL5(6A) 文字更靠近 x=12150，但 梁标注引线 明确指向 x=15050！
    blk.add_line((15050.0, 3500.0), (13213.0, 3500.0), dxfattribs={"layer": "梁标注引线"})
    blk.add_text(
        "KL5(6A) 300x700",
        height=250.0,
        dxfattribs={"layer": "梁名称编号", "insert": (13213.0, 3550.0), "rotation": 90.0},
    )
    # KL9(4) 明确指向 x=12150
    blk.add_line((12150.0, 3500.0), (10500.0, 3500.0), dxfattribs={"layer": "梁标注引线"})
    blk.add_text(
        "KL9(4) 300x900",
        height=250.0,
        dxfattribs={"layer": "梁名称编号", "insert": (10500.0, 3550.0), "rotation": 90.0},
    )
    # Lg1(2A) 200x500（小写 g）
    blk.add_line((20000.0, 3000.0), (18100.0, 3000.0), dxfattribs={"layer": "梁标注引线"})
    blk.add_text(
        "Lg1(2A) 200x500",
        height=250.0,
        dxfattribs={"layer": "梁名称编号", "insert": (18100.0, 3050.0), "rotation": 90.0},
    )
    doc.modelspace().add_blockref("TYPICAL_BEAM_PLAN", (0.0, 0.0), dxfattribs={"layer": "0"})

    assert BEAM_LABEL_RE.search("Lg1(2A) 200x500") is not None

    struct_info = {
        "beam_plans": [{
            "view_id": "ST-T1",
            "titles": ["二~五层结构梁配筋图"],
            "bbox_mm": [-1000.0, -1000.0, 25000.0, 16000.0],
            "frame": {"transform_2d": _IDENT},
            "target_storey_ids": ["F2"],
            "beam_label_count": 3,
        }]
    }
    elev_map = {"F2": {"storey_id": "F2", "storey_name": "二层", "z_bottom_mm": 3600.0, "z_top_mm": 7200.0}}
    beams = detect_beams_from_struct(doc, struct_info, elev_map)
    x15050 = [b for b in beams if abs(b["centerline_mm"][0][0] - 15050.0) < 50.0]
    x12150 = [b for b in beams if abs(b["centerline_mm"][0][0] - 12150.0) < 50.0]
    x20000 = [b for b in beams if abs(b["centerline_mm"][0][0] - 20000.0) < 50.0]
    assert len(x15050) == 2
    assert all(b["height_mm"] == pytest.approx(700.0) for b in x15050)
    assert all("beam_height_fallback" not in (b.get("fallback_reasons") or []) for b in x15050)
    assert len(x12150) == 1 and x12150[0]["height_mm"] == pytest.approx(900.0)
    assert len(x20000) == 1 and x20000[0]["height_mm"] == pytest.approx(500.0)
    assert "beam_height_fallback" not in (x20000[0].get("fallback_reasons") or [])


def test_line_leader_midpoint_text_rejected():
    """文字落在引线正中（距两端均 > max(600, 0.45*L)）时不得盲目锚定到任意一端。"""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_line((0.0, 0.0), (5000.0, 0.0), dxfattribs={"layer": "梁标注引线"})
    msp.add_text("KL1(1) 300x600", height=250.0, dxfattribs={"layer": "梁名称编号", "insert": (2500.0, 50.0)})
    ann = extract_beam_annotations(doc, [-1000.0, -1000.0, 6000.0, 2000.0], _IDENT)
    assert len(ann["central"]) == 1
    assert len(ann["leaders"]) == 1
    assign_label_owners(ann, [[[0.0, -2000.0], [0.0, 2000.0]], [[5000.0, -2000.0], [5000.0, 2000.0]]], widths=[300.0, 300.0])
    assert not ann["central"][0].get("leader_anchored")


def test_is_sloped_roof_beam_plan_tightened():
    """平屋面 '屋面层结构梁配筋图'（无 ATTIC 且无坡梁强关键词）返回 False；含折梁/坡屋/ATTIC 屋面返回 True。"""
    assert _is_sloped_roof_beam_plan({
        "titles": ["屋面层结构梁配筋图", "小屋面层结构梁配筋图", "除注明外，梁顶基准标高为H=21.850"],
        "target_storey_ids": ["RF"],
        "is_sloped_roof_beam_plan": False,
    }) is False
    assert _is_sloped_roof_beam_plan({"titles": ["屋面层结构梁配筋图"]}) is False
    assert _is_sloped_roof_beam_plan({
        "titles": ["屋面层梁配筋图", "折梁", "折梁 高度随坡", "(折梁，斜梁)", "配筋详闷顶层同位置处"],
        "target_storey_ids": ["ATTIC"],
    }) is True
    assert _is_sloped_roof_beam_plan({
        "titles": ["屋面层梁配筋图", "折梁 高度随坡"],
    }) is True
    assert _is_sloped_roof_beam_plan({
        "titles": ["屋面层梁配筋图"],
        "target_storey_ids": ["ATTIC"],
    }) is True
    assert _is_sloped_roof_beam_plan({
        "titles": ["闷顶层梁配筋图"],
        "target_storey_ids": ["ATTIC"],
    }) is False


def test_beam_lead_layer_collected_and_non_beam_leaders_rejected():
    from cad2bim.elements.beam_detector import _is_leader_callout_layer

    for good in ("BEAM_LEAD", "S-Beam-Lead", "DIM_LEAD", "DIM-LEAD", "DIMLEAD"):
        assert _is_leader_callout_layer(good), f"callout filter dropped {good}"
        assert _is_beam_leader_line_layer(good), f"line filter dropped {good}"

    for bad in ("S-COL-LEADER", "WALL_LEADER", "SLAB_LEADER", "钢筋引线", "板负筋引线", "基础引线"):
        assert not _is_beam_leader_line_layer(bad), f"line filter should reject {bad}"

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_line((9000.0, 5000.0), (6500.0, 5000.0), dxfattribs={"layer": "S-BEAM-LEAD"})
    msp.add_text("KL1(2) 300x600", height=250.0, dxfattribs={"layer": "梁名称编号", "insert": (6500.0, 5050.0)})
    ann = extract_beam_annotations(doc, [0.0, 0.0, 12000.0, 10000.0], _IDENT)
    assert len(ann["leaders"]) == 1


def test_short_line_leader_midpoint_rejected_and_real_leader_wins():
    # Short line (L=1000 <= 1333): text exactly at midpoint must be rejected
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_line((0.0, 0.0), (1000.0, 0.0), dxfattribs={"layer": "梁标注引线"})
    msp.add_text("KL1(1) 300x600", height=200.0, dxfattribs={"layer": "梁名称编号", "insert": (500.0, 50.0)})
    ann = extract_beam_annotations(doc, [-500.0, -500.0, 1500.0, 1000.0], _IDENT)
    assign_label_owners(ann, [[[0.0, -2000.0], [0.0, 2000.0]], [[1000.0, -2000.0], [1000.0, 2000.0]]], widths=[300.0, 300.0])
    assert not ann["central"][0].get("leader_anchored")

    # Passing LINE (d_seg=50, d_min_end=267) must NOT shadow genuine endpoint LEADER (d_t=100)
    doc2 = ezdxf.new("R2010")
    msp2 = doc2.modelspace()
    msp2.add_line((2000.0, 5000.0), (4700.0, 5000.0), dxfattribs={"layer": "梁标注引线"})
    msp2.add_leader([(9000.0, 5000.0), (4530.0, 5050.0)], dxfattribs={"layer": "LEADER"})
    msp2.add_text("KL2(2) 300x700", height=200.0, dxfattribs={"layer": "梁名称编号", "insert": (4430.0, 5050.0)})
    ann2 = extract_beam_annotations(doc2, [0.0, 0.0, 12000.0, 8000.0], _IDENT)
    assign_label_owners(
        ann2,
        [[[2000.0, 2000.0], [2000.0, 8000.0]], [[9000.0, 2000.0], [9000.0, 8000.0]]],
        widths=[300.0, 300.0],
    )
    assert ann2["central"][0]["owner"] == 1
    assert ann2["central"][0]["leader_anchored"] is True


def test_is_sloped_roof_beam_plan_respects_explicit_false_and_note_filters():
    assert _is_sloped_roof_beam_plan({
        "titles": ["屋面层梁配筋图", "折梁"],
        "is_sloped_roof_beam_plan": False,
    }) is False
    assert _is_sloped_roof_beam_plan({
        "titles": ["屋面层梁配筋图", "注：本图非折梁说明"],
        "target_storey_ids": ["RF"],
    }) is False
    assert _is_sloped_roof_beam_plan({
        "titles": ["屋面层梁配筋图", "梁高随坡"],
        "target_storey_ids": ["RF"],
    }) is True
