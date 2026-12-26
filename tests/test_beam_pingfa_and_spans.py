# -*- coding: utf-8 -*-
"""Task 4 单元测试：平法梁四路截面解析（XREF 双行拼合 + 梁表 + 折线引线）、支座分跨与匈牙利全局匹配。"""

from __future__ import annotations

import ezdxf
import pytest
from shapely.geometry import MultiPolygon, Polygon, box

from cad2bim.elements.beam_detector import (
    BEAM_LABEL_RE,
    _apply_hungarian_chain_matches,
    assign_label_owners,
    detect_beams_from_struct,
    extract_beam_annotations,
    heal_and_split_beams_at_supports,
    match_labels_to_chains_hungarian,
    pair_split_two_line_beam_labels,
    parse_beam_schedule_table,
    resolve_beam_sections_with_chains,
)

_IDENT = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]


def _mk_horiz_beam(x0: float, x1: float, y: float = 0.0, w: float = 300.0, handles: list[str] | None = None) -> dict:
    prof = [
        [x0, y - w / 2.0],
        [x1, y - w / 2.0],
        [x1, y + w / 2.0],
        [x0, y + w / 2.0],
    ]
    return {
        "res": {
            "centerline_mm": [[x0, y], [x1, y]],
            "thickness_mm": w,
            "overlap_length_mm": abs(x1 - x0),
            "length_mm": abs(x1 - x0),
            "profile_mm": prof,
        },
        "poly": Polygon(prof),
        "handles": list(handles or []),
        "insert_path": [],
    }


def _mk_vert_beam(x: float, y0: float, y1: float, w: float = 200.0, handles: list[str] | None = None) -> dict:
    prof = [
        [x - w / 2.0, y0],
        [x + w / 2.0, y0],
        [x + w / 2.0, y1],
        [x - w / 2.0, y1],
    ]
    return {
        "res": {
            "centerline_mm": [[x, y0], [x, y1]],
            "thickness_mm": w,
            "overlap_length_mm": abs(y1 - y0),
            "length_mm": abs(y1 - y0),
            "profile_mm": prof,
        },
        "poly": Polygon(prof),
        "handles": list(handles or []),
        "insert_path": [],
    }


def test_xref_split_two_line_beam_labels_paired_with_handles():
    """Test 1: XREF 块内分离双行标注（KL2(2) + 300x750）自动展开、配对并保留真实 DXF 句柄。"""
    doc = ezdxf.new("R2010")
    blk = doc.blocks.new(name="REF_TEST")
    t_mark = blk.add_text(
        "KL2(2)",
        height=250.0,
        dxfattribs={"layer": "REF_TEST$0$尺寸标注-梁", "insert": (5000.0, 1400.0), "rotation": 0.0},
    )
    t_sec = blk.add_text(
        "300x750",
        height=250.0,
        dxfattribs={"layer": "REF_TEST$0$尺寸标注-梁", "insert": (5000.0, 1000.0), "rotation": 0.0},
    )
    ins = doc.modelspace().add_blockref("REF_TEST", (0.0, 0.0), dxfattribs={"layer": "0"})
    assert t_mark.dxf.handle is not None
    assert t_sec.dxf.handle is not None
    assert ins.dxf.handle is not None

    ann = extract_beam_annotations(doc, [0.0, 0.0, 10000.0, 5000.0], _IDENT)
    assert len(ann["central"]) == 1
    c = ann["central"][0]
    assert c["b_mm"] == pytest.approx(300.0)
    assert c["h_mm"] == pytest.approx(750.0)
    assert c["span_count"] == 2
    assert c["mark_base"] == "KL2"
    assert c["source_type"] == "paired_two_line"
    assert c["handles"] and len(c["handles"]) >= 2
    assert ann["marks"] == []
    assert ann["bare"] == []

    # 直接验证 pair_split_two_line_beam_labels 拒绝旋转角差 > 15° 的不平行误配
    marks = [
        {"x": 1000.0, "y": 1400.0, "mark_key": "KL1(1)", "mark_base": "KL1", "span_count": 1, "rot_rad": 0.0, "raw_text": "KL1(1)", "handle": "M1"}
    ]
    bare_rot = [
        {"x": 1000.0, "y": 1000.0, "b_mm": 300.0, "h_mm": 600.0, "rot_rad": 1.5707963, "raw_text": "300x600", "handle": "B1"}
    ]
    paired_c, rem_m, rem_b = pair_split_two_line_beam_labels(marks, bare_rot)
    assert paired_c == []
    assert len(rem_m) == 1
    assert len(rem_b) == 1


def test_beam_schedule_table_and_expanded_pingfa_prefixes():
    """Test 2: 梁表解析（含承台梁表 + 通用说明别名）与扩展平法前缀/箍筋角钢过滤。"""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_text("承台梁表", height=350.0, dxfattribs={"layer": "S-表格_文字", "insert": (1000.0, 5000.0)})
    msp.add_text("编号", height=250.0, dxfattribs={"layer": "S-表格_文字", "insert": (1000.0, 4400.0)})
    msp.add_text("截面尺寸", height=250.0, dxfattribs={"layer": "S-表格_文字", "insert": (2500.0, 4400.0)})
    msp.add_text("CTL1", height=250.0, dxfattribs={"layer": "S-表格_文字", "insert": (1000.0, 3800.0)})
    msp.add_text("400x800", height=250.0, dxfattribs={"layer": "S-表格_文字", "insert": (2500.0, 3800.0)})
    msp.add_text("LL1", height=250.0, dxfattribs={"layer": "S-表格_文字", "insert": (1000.0, 3200.0)})
    msp.add_text("200×500", height=250.0, dxfattribs={"layer": "S-表格_文字", "insert": (2500.0, 3200.0)})
    msp.add_text("注：未注明的承台梁均为CTL1；未注明次梁均为200x400。", height=250.0, dxfattribs={"layer": "S-TEXT", "insert": (1000.0, 2000.0)})

    # 另一处分列配筋表（梁编号 / 梁宽 / 梁高）
    msp.add_text("连梁配筋表", height=350.0, dxfattribs={"layer": "S-基本图层-文字", "insert": (15000.0, 5000.0)})
    msp.add_text("梁编号", height=250.0, dxfattribs={"layer": "S-基本图层-文字", "insert": (14000.0, 4400.0)})
    msp.add_text("梁宽", height=250.0, dxfattribs={"layer": "S-基本图层-文字", "insert": (15500.0, 4400.0)})
    msp.add_text("梁高", height=250.0, dxfattribs={"layer": "S-基本图层-文字", "insert": (16800.0, 4400.0)})
    msp.add_text("LL2", height=250.0, dxfattribs={"layer": "S-表格_文字", "insert": (14000.0, 3800.0)})
    msp.add_text("250", height=250.0, dxfattribs={"layer": "S-表格_文字", "insert": (15500.0, 3800.0)})
    msp.add_text("650", height=250.0, dxfattribs={"layer": "S-表格_文字", "insert": (16800.0, 3800.0)})

    table = parse_beam_schedule_table(doc)
    assert table["CTL1"] == (400.0, 800.0)
    assert table["LL1"] == (200.0, 500.0)
    assert table["LL2"] == (250.0, 650.0)
    assert table["CTL"] == (400.0, 800.0)
    assert table["L"] == (200.0, 400.0)

    # 扩展平法前缀支持
    for good in (
        "CTL1 400x800",
        "AKL2(1) 250x600",
        "PTL1 300x700",
        "WL1 200x300",
        "KL-1(3) 300x650",
        "L-2a(2A) 200x450",
        "TCL-2P 250x500",
    ):
        assert BEAM_LABEL_RE.search(good) is not None, f"Should match: {good}"

    # 钢筋/箍筋与角钢拒收
    for bad in ("%%1326@450X400", "L50x5", "L100x10"):
        assert BEAM_LABEL_RE.search(bad) is None, f"Should reject: {bad}"


def test_crossing_healing_and_column_support_splitting():
    """Test 3: 次梁正交交叉愈合 + 中间柱支座精确分跨为 2 跨，同时绝不跨无次梁空洞误并。"""
    # 主梁 y=0, w=300, x=0..12000 被两根次梁 (w=200 at x=3000, x=9000) 及中跨拆为 4 段
    main_segs = [
        _mk_horiz_beam(0.0, 2900.0, y=0.0, w=300.0, handles=["M1"]),
        _mk_horiz_beam(3100.0, 6000.0, y=0.0, w=300.0, handles=["M2"]),
        _mk_horiz_beam(6000.0, 8900.0, y=0.0, w=300.0, handles=["M3"]),
        _mk_horiz_beam(9100.0, 12000.0, y=0.0, w=300.0, handles=["M4"]),
    ]
    # 两根正交次梁（宽 200 mm）
    sec_beams = [
        _mk_vert_beam(3000.0, -3000.0, 3000.0, w=200.0, handles=["S1"]),
        _mk_vert_beam(9000.0, -3000.0, 3000.0, w=200.0, handles=["S2"]),
    ]
    # 另一条 y=5000 的梁存在 600 mm 无交叉次梁的空洞，绝不可误并
    unbridged_segs = [
        _mk_horiz_beam(0.0, 3000.0, y=5000.0, w=300.0, handles=["U1"]),
        _mk_horiz_beam(3600.0, 7000.0, y=5000.0, w=300.0, handles=["U2"]),
    ]
    paired = main_segs + sec_beams + unbridged_segs

    # 3 根柱支座：x=0, x=6000, x=12000 (500x500)
    support_polys = [
        box(-250.0, -250.0, 250.0, 250.0),
        box(5750.0, -250.0, 6250.0, 250.0),
        box(11750.0, -250.0, 12250.0, 250.0),
    ]

    result = heal_and_split_beams_at_supports(paired, support_polys=support_polys)

    # 提取 y≈0 的主梁跨
    main_out = [
        b for b in result
        if abs(b["res"]["centerline_mm"][0][1]) < 50.0 and abs(b["res"]["centerline_mm"][1][1]) < 50.0
    ]
    main_out.sort(key=lambda b: min(b["res"]["centerline_mm"][0][0], b["res"]["centerline_mm"][1][0]))
    assert len(main_out) == 2
    s0_x = sorted([main_out[0]["res"]["centerline_mm"][0][0], main_out[0]["res"]["centerline_mm"][1][0]])
    s1_x = sorted([main_out[1]["res"]["centerline_mm"][0][0], main_out[1]["res"]["centerline_mm"][1][0]])
    assert s0_x == pytest.approx([0.0, 6000.0], abs=1.0)
    assert s1_x == pytest.approx([6000.0, 12000.0], abs=1.0)
    assert main_out[0]["chain_id"] == main_out[1]["chain_id"]
    assert [main_out[0]["span_index"], main_out[1]["span_index"]] == [0, 1]
    assert set(main_out[0]["handles"]).issuperset({"M1", "M2"})

    # 验证 y=5000 无交叉空洞保持分离（2 段未合并）
    unbridged_out = [
        b for b in result
        if abs(b["res"]["centerline_mm"][0][1] - 5000.0) < 50.0 and abs(b["res"]["centerline_mm"][1][1] - 5000.0) < 50.0
    ]
    assert len(unbridged_out) == 2


def test_hungarian_global_matching_with_kl_span_count_tie_breaker():
    """Test 4: 密集平行梁匈牙利全局匹配 + KL(N) 跨数差异惩罚消歧（零串配）。"""
    # 链 0：y=0, w=300, 2 跨
    # 链 1：y=900, w=300, 1 跨
    paired = [
        _mk_horiz_beam(0.0, 5000.0, y=0.0, w=300.0, handles=["A1"]),
        _mk_horiz_beam(5000.0, 10000.0, y=0.0, w=300.0, handles=["A2"]),
        _mk_horiz_beam(0.0, 10000.0, y=900.0, w=300.0, handles=["B1"]),
    ]
    chains = [[0, 1], [2]]

    # 两条标注故意放在两条平行梁中间的二义区（甚至略微偏向错误一侧），依赖 KL(N) 跨数约束唯一消歧
    ann = {
        "central": [
            {
                "x": 5000.0,
                "y": 500.0,  # 离链 1 (y=900) 仅 400 mm，离链 0 (y=0) 500 mm
                "b_mm": 300.0,
                "h_mm": 700.0,
                "mark": "KL1(2)",
                "mark_key": "KL1(2)",
                "mark_base": "KL1",
                "span_count": 2,
                "raw_text": "KL1(2) 300x700",
                "handle": "L1",
            },
            {
                "x": 5200.0,
                "y": 400.0,  # 离链 0 (y=0) 仅 400 mm，离链 1 (y=900) 500 mm
                "b_mm": 300.0,
                "h_mm": 500.0,
                "mark": "KL2(1)",
                "mark_key": "KL2(1)",
                "mark_base": "KL2",
                "span_count": 1,
                "raw_text": "KL2(1) 300x500",
                "handle": "L2",
            },
        ],
        "marks": [],
        "bare": [],
        "leaders": [],
    }

    matched = match_labels_to_chains_hungarian(chains, paired, ann)
    assert set(matched.keys()) == {0, 1}
    assert matched[0]["h_mm"] == pytest.approx(700.0)
    assert matched[0]["mark_base"] == "KL1"
    assert matched[1]["h_mm"] == pytest.approx(500.0)
    assert matched[1]["mark_base"] == "KL2"


def test_polyline_callout_leader_anchors_beam_label():
    """附加验证：3 顶点正交折线引线 LWPOLYLINE 正确解析并锚定集中标注。"""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_text("KL5(1) 300x650", height=250.0, dxfattribs={"layer": "S-BEAM-TEXT", "insert": (5000.0, 1500.0)})
    # 3 顶点折线引线：箭端 (4000, 0) -> 拐点 (4000, 1450) -> 文字底线 (5500, 1450)
    msp.add_lwpolyline([(4000.0, 0.0), (4000.0, 1450.0), (5500.0, 1450.0)], dxfattribs={"layer": "S-BEAM-DIM"})

    ann = extract_beam_annotations(doc, [-1000.0, -1000.0, 8000.0, 3000.0], _IDENT)
    assert len(ann["leaders"]) >= 1
    paired = [
        _mk_horiz_beam(0.0, 6000.0, y=0.0, w=300.0, handles=["C0"]),
        _mk_horiz_beam(0.0, 6000.0, y=1300.0, w=300.0, handles=["C1"]),
    ]
    matched = match_labels_to_chains_hungarian([[0], [1]], paired, ann)
    assert 0 in matched
    assert matched[0]["h_mm"] == pytest.approx(650.0)
    assert matched[0]["leader_anchored"] is True


def test_bare_local_span_section_never_propagates_to_sibling_spans():
    """Fix Round 1 (Critical #1): 原位裸截面 local_span_section 仅作用于命中的单跨，绝不向同链兄弟跨传播。"""
    paired = [
        _mk_horiz_beam(0.0, 4000.0, y=0.0, w=300.0, handles=["S0"]),
        _mk_horiz_beam(4400.0, 8400.0, y=0.0, w=300.0, handles=["S1"]),
        _mk_horiz_beam(8800.0, 12800.0, y=0.0, w=300.0, handles=["S2"]),
    ]
    chains = [[0, 1, 2]]
    ann = {
        "central": [],
        "marks": [],
        "bare": [
            {"x": 6400.0, "y": 50.0, "b_mm": 300.0, "h_mm": 550.0, "raw_text": "300x550", "handle": "B_MID"}
        ],
        "leaders": [],
    }
    hungarian = match_labels_to_chains_hungarian(chains, paired, ann)
    assert 0 in hungarian
    assert hungarian[0]["source"] == "local_span_section"
    assert hungarian[0]["target_beam_idx"] == 1

    resolved: dict[int, dict] = {}
    _apply_hungarian_chain_matches(resolved, hungarian, chains, paired)
    assert set(resolved.keys()) == {1}
    assert resolved[1]["source"] == "local_span_section"
    assert resolved[1]["h_mm"] == pytest.approx(550.0)
    assert 0 not in resolved
    assert 2 not in resolved


def test_hungarian_explicit_match_overrides_plan_note_default():
    """Fix Round 1 (Important #1): 匈牙利显式匹配优先于 plan_note_default（覆盖兜底而非被其遮蔽）。"""
    # 1) 单元测试：即使 resolved 已有 plan_note_default，匈牙利显式匹配也应覆盖之
    paired = [
        _mk_horiz_beam(0.0, 5000.0, y=0.0, w=300.0, handles=["A1"]),
        _mk_horiz_beam(5000.0, 10000.0, y=0.0, w=300.0, handles=["A2"]),
        _mk_horiz_beam(0.0, 10000.0, y=900.0, w=300.0, handles=["B1"]),
        _mk_horiz_beam(0.0, 5000.0, y=8000.0, w=300.0, handles=["C1"]),
    ]
    chains = [[0, 1], [2], [3]]
    ann = {
        "central": [
            {
                "x": 5000.0, "y": 500.0, "b_mm": 300.0, "h_mm": 700.0,
                "mark": "KL1(2)", "mark_key": "KL1(2)", "mark_base": "KL1",
                "span_count": 2, "raw_text": "KL1(2) 300x700", "handle": "L1",
            },
            {
                "x": 5200.0, "y": 400.0, "b_mm": 300.0, "h_mm": 600.0,
                "mark": "KL2(1)", "mark_key": "KL2(1)", "mark_base": "KL2",
                "span_count": 1, "raw_text": "KL2(1) 300x600", "handle": "L2",
            },
        ],
        "marks": [],
        "bare": [],
        "leaders": [],
    }
    note_default = {"b_mm": 300.0, "h_mm": 450.0, "label": "未注明梁均为300x450", "label_handle": "N1", "source": "plan_note_default"}
    # assign_label_owners 对二义标注置 owner=None -> resolve_beam_sections_with_chains 先回退到 plan_note_default
    assign_label_owners(ann, [c["res"]["centerline_mm"] for c in paired], widths=[300.0] * len(paired))
    resolved_pre, _ = resolve_beam_sections_with_chains(paired, ann, None, chains, plan_note_default=note_default)
    assert all(resolved_pre[i]["source"] == "plan_note_default" for i in range(len(paired)))
    hungarian = match_labels_to_chains_hungarian(chains, paired, ann)
    _apply_hungarian_chain_matches(resolved_pre, hungarian, chains, paired)
    assert resolved_pre[0]["h_mm"] == pytest.approx(700.0)
    assert resolved_pre[1]["h_mm"] == pytest.approx(700.0)
    assert resolved_pre[0]["source"] in ("direct_label", "chain_central_propagation")
    assert resolved_pre[2]["h_mm"] == pytest.approx(600.0)
    assert resolved_pre[2]["source"] == "direct_label"
    # 远端无标注梁仍保留 plan_note_default
    assert resolved_pre[3]["h_mm"] == pytest.approx(450.0)
    assert resolved_pre[3]["source"] == "plan_note_default"

    # 2) 端到端 detect_beams_from_struct 验证：密集平行梁 + 默认梁说明时，显式匹配绝不被默认说明遮蔽
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # 梁 0 (y=0, 2 跨: x=0..4600 & 5400..10000, w=300)
    for xa, xb in ((0.0, 4600.0), (5400.0, 10000.0)):
        msp.add_line((xa, -150.0), (xb, -150.0), dxfattribs={"layer": "S_BEAM"})
        msp.add_line((xa, 150.0), (xb, 150.0), dxfattribs={"layer": "S_BEAM"})
    # 梁 1 (y=900, 1 跨: x=0..10000, w=300)
    msp.add_line((0.0, 750.0), (10000.0, 750.0), dxfattribs={"layer": "S_BEAM"})
    msp.add_line((0.0, 1050.0), (10000.0, 1050.0), dxfattribs={"layer": "S_BEAM"})
    # 远端无标注梁 2 (y=8000, 1 跨, w=300)
    msp.add_line((0.0, 7850.0), (5000.0, 7850.0), dxfattribs={"layer": "S_BEAM"})
    msp.add_line((0.0, 8150.0), (5000.0, 8150.0), dxfattribs={"layer": "S_BEAM"})
    # 两条二义区集中标注 + 一条默认梁说明
    msp.add_text("KL1(2) 300x700", height=250.0, dxfattribs={"layer": "S-BEAM-TEXT", "insert": (2500.0, 500.0)})
    msp.add_text("KL2(1) 300x600", height=250.0, dxfattribs={"layer": "S-BEAM-TEXT", "insert": (2800.0, 400.0)})
    msp.add_text("未注明次梁均为300x450", height=250.0, dxfattribs={"layer": "S-TEXT", "insert": (1000.0, 12000.0)})

    struct_info = {
        "beam_plans": [{
            "view_id": "ST-B1",
            "titles": ["二层梁配筋图"],
            "bbox_mm": [-1000.0, -1000.0, 12000.0, 14000.0],
            "frame": {"transform_2d": _IDENT},
            "target_storey_ids": ["F2"],
            "beam_label_count": 2,
        }]
    }
    elev_map = {"F2": {"storey_id": "F2", "storey_name": "二层", "z_bottom_mm": 3600.0, "z_top_mm": 7200.0}}
    beams = detect_beams_from_struct(doc, struct_info, elev_map)
    y0_beams = [b for b in beams if abs(b["centerline_mm"][0][1]) < 50.0]
    y900_beams = [b for b in beams if abs(b["centerline_mm"][0][1] - 900.0) < 50.0]
    y8000_beams = [b for b in beams if abs(b["centerline_mm"][0][1] - 8000.0) < 50.0]
    assert len(y0_beams) == 2 and all(b["height_mm"] == pytest.approx(700.0) for b in y0_beams)
    assert len(y900_beams) == 1 and y900_beams[0]["height_mm"] == pytest.approx(600.0)
    assert len(y8000_beams) == 1 and y8000_beams[0]["height_mm"] == pytest.approx(450.0)
    assert y8000_beams[0]["provenance"]["label_source"] == "plan_note_default"


def test_concave_l_shaped_and_multipolygon_shear_wall_support_splitting():
    """Fix Round 1 (Important #3): 凹形 L 剪力墙（远端翼缘不漂移切点）与 MultiPolygon 支座稳健分跨。"""
    main_beam = [_mk_horiz_beam(0.0, 12000.0, y=0.0, w=300.0, handles=["MB1"])]

    # 凹形 L 剪力墙：竖腹板在 x=5900..6100 穿过主梁 (y=0)，长水平翼缘在 y=2200..2500 延伸至 x=11500（远离主梁）
    l_wall = Polygon([
        (5900.0, -1500.0),
        (6100.0, -1500.0),
        (6100.0, 2200.0),
        (11500.0, 2200.0),
        (11500.0, 2500.0),
        (5900.0, 2500.0),
    ])
    assert l_wall.is_valid
    split_l = heal_and_split_beams_at_supports(main_beam, support_polys=[l_wall])
    split_l.sort(key=lambda b: min(b["res"]["centerline_mm"][0][0], b["res"]["centerline_mm"][1][0]))
    assert len(split_l) == 2
    s0_x = sorted([split_l[0]["res"]["centerline_mm"][0][0], split_l[0]["res"]["centerline_mm"][1][0]])
    s1_x = sorted([split_l[1]["res"]["centerline_mm"][0][0], split_l[1]["res"]["centerline_mm"][1][0]])
    assert s0_x == pytest.approx([0.0, 6000.0], abs=1.0)
    assert s1_x == pytest.approx([6000.0, 12000.0], abs=1.0)

    # MultiPolygon 支座（双肢剪力墙分别在 x=4000 与 x=8000 穿过主梁）：绝不崩溃，精确切为 3 跨
    multi_wall = MultiPolygon([
        box(3900.0, -1000.0, 4100.0, 1000.0),
        box(7900.0, -1000.0, 8100.0, 1000.0),
    ])
    split_m = heal_and_split_beams_at_supports(main_beam, support_polys=[multi_wall])
    split_m.sort(key=lambda b: min(b["res"]["centerline_mm"][0][0], b["res"]["centerline_mm"][1][0]))
    assert len(split_m) == 3
    xs = [
        sorted([b["res"]["centerline_mm"][0][0], b["res"]["centerline_mm"][1][0]])
        for b in split_m
    ]
    assert xs[0] == pytest.approx([0.0, 4000.0], abs=1.0)
    assert xs[1] == pytest.approx([4000.0, 8000.0], abs=1.0)
    assert xs[2] == pytest.approx([8000.0, 12000.0], abs=1.0)

