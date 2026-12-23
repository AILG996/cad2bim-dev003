# -*- coding: utf-8 -*-
"""WP2 回归测试：共线连续梁链集中标注传播、原位变截面隔离、冲突不串跨与 LEADER 引线归属。"""

from __future__ import annotations

import ezdxf

from cad2bim.adapters.codex_bridge import (
    EVIDENCE_TIER_T1,
    EVIDENCE_TIER_T2,
    normalize_provenance_for_p08,
    parse_codex_beam_mark,
    parse_codex_beam_section,
)
from cad2bim.elements.beam_detector import (
    assign_label_owners,
    build_collinear_beam_chains,
    extract_beam_annotations,
    resolve_beam_sections_with_chains,
)


def _mk_beam(x0: float, x1: float, y: float = 0.0, w: float = 250.0) -> dict:
    return {
        "res": {
            "centerline_mm": [[x0, y], [x1, y]],
            "thickness_mm": w,
            "profile_mm": [
                [x0, y - w / 2],
                [x1, y - w / 2],
                [x1, y + w / 2],
                [x0, y + w / 2],
            ],
        }
    }


def test_codex_beam_mark_and_section_adapter():
    assert parse_codex_beam_mark("WKL1(3A) 300x700") == ("WKL1", 3, "A", (300, 700))
    assert parse_codex_beam_mark("KL2(5) 250×600") == ("KL2", 5, "", (250, 600))
    assert parse_codex_beam_section("250x600") == (250, 600)
    assert parse_codex_beam_section("invalid") is None


def test_5_span_chain_propagates_central_label_and_isolates_local_section():
    # 5 跨共线连续梁（跨间 400 mm 柱位）
    paired = [
        _mk_beam(0, 4000),
        _mk_beam(4400, 8400),
        _mk_beam(8800, 12800),
        _mk_beam(13200, 17200),
        _mk_beam(17600, 21600),
    ]
    chains = build_collinear_beam_chains(paired)
    assert len(chains) == 1
    assert chains[0] == [0, 1, 2, 3, 4]

    ann = {
        "central": [
            {
                "x": 6400.0,
                "y": 300.0,
                "raw_text": "KL1(5) 250x600",
                "handle": "AA1",
                "mark_key": "KL1(5)",
                "mark_base": "KL1",
                "span_count": 5,
                "b_mm": 250.0,
                "h_mm": 600.0,
            }
        ],
        "marks": [],
        "bare": [
            # 第 3 跨原位变截面 250x500，绝不可污染其余 4 跨
            {"x": 10800.0, "y": 50.0, "raw_text": "250x500", "handle": "BB2", "b_mm": 250.0, "h_mm": 500.0}
        ],
        "leaders": [],
    }
    assign_label_owners(ann, [c["res"]["centerline_mm"] for c in paired])
    resolved, cid_map = resolve_beam_sections_with_chains(paired, ann, None, chains)
    assert set(resolved.keys()) == {0, 1, 2, 3, 4}
    assert resolved[1]["source"] == "direct_label"
    assert resolved[1]["h_mm"] == 600.0
    assert resolved[2]["source"] == "local_span_section"
    assert resolved[2]["h_mm"] == 500.0
    for idx in (0, 3, 4):
        assert resolved[idx]["source"] == "chain_central_propagation"
        assert resolved[idx]["h_mm"] == 600.0
        assert resolved[idx]["label_handle"] == "AA1"
    assert cid_map[0] == cid_map[4]


def test_conflicting_sections_on_same_axis_do_not_bleed():
    paired = [
        _mk_beam(0, 4000),
        _mk_beam(4400, 8400),
        _mk_beam(8800, 12800),   # 夹在 600 与 700 冲突之间的未知跨 -> 留空
        _mk_beam(13200, 17200),
        _mk_beam(17600, 21600),
    ]
    chains = build_collinear_beam_chains(paired)
    ann = {
        "central": [
            {
                "x": 2000.0, "y": 250.0, "raw_text": "KL1(2) 250x600", "handle": "H1",
                "mark_key": "KL1(2)", "mark_base": "KL1", "span_count": 2, "b_mm": 250.0, "h_mm": 600.0,
            },
            {
                "x": 15200.0, "y": 250.0, "raw_text": "KL2(2) 250x700", "handle": "H2",
                "mark_key": "KL2(2)", "mark_base": "KL2", "span_count": 2, "b_mm": 250.0, "h_mm": 700.0,
            },
        ],
        "marks": [],
        "bare": [],
        "leaders": [],
    }
    assign_label_owners(ann, [c["res"]["centerline_mm"] for c in paired])
    resolved, _ = resolve_beam_sections_with_chains(paired, ann, None, chains)
    assert resolved[0]["h_mm"] == 600.0
    assert resolved[3]["h_mm"] == 700.0
    assert 2 not in resolved


def test_leader_anchors_label_to_arrow_beam():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # 文字紧贴梁 1（y=1000），但 LEADER 箭端指向梁 0（y=0）
    msp.add_text("KL9(1) 250x650", height=250, dxfattribs={"layer": "BEAM_TEXT", "insert": (2000.0, 1200.0)})
    msp.add_leader([(2000.0, 0.0), (2000.0, 1150.0)], dxfattribs={"layer": "BEAM_DIM"})

    paired = [_mk_beam(0, 4000, y=0.0), _mk_beam(0, 4000, y=1000.0)]
    mat = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    ann = extract_beam_annotations(doc, [-1000.0, -1000.0, 6000.0, 3000.0], mat)
    assert len(ann["leaders"]) == 1
    assign_label_owners(ann, [c["res"]["centerline_mm"] for c in paired])
    assert ann["central"][0]["owner"] == 0
    assert ann["central"][0].get("leader_anchored") is True


def test_codex_bridge_tiers_propagated_beam_as_t2():
    elems = [
        {
            "element_id": "B-F2-0001",
            "category": "beam",
            "ifc_class": "IfcBeam",
            "storey_id": "F2",
            "profile_mm": [[0, 0], [1000, 0], [1000, 250], [0, 250]],
            "z_bottom_mm": 3200.0,
            "z_top_mm": 3800.0,
            "confidence": 0.68,
            "provenance": {
                "file": "structure.dxf",
                "view_id": "ST-01",
                "handles": ["A1", "A2"],
                "label": "KL1(5) 250x600",
                "label_source": "chain_central_propagation",
                "source_type": "struct_double_line_beam",
            },
        },
        {
            "element_id": "B-F2-0002",
            "category": "beam",
            "ifc_class": "IfcBeam",
            "storey_id": "F2",
            "profile_mm": [[0, 0], [1000, 0], [1000, 250], [0, 250]],
            "z_bottom_mm": 3200.0,
            "z_top_mm": 3800.0,
            "confidence": 0.72,
            "provenance": {
                "file": "structure.dxf",
                "view_id": "ST-01",
                "handles": ["B1", "B2"],
                "label": "KL1(5) 250x600",
                "label_source": "direct_label",
                "source_type": "struct_double_line_beam",
            },
        },
    ]
    normalize_provenance_for_p08(elems)
    assert elems[0]["evidence_tier"] == EVIDENCE_TIER_T2
    assert "beam_height_chain_propagation" in elems[0]["fallback_reasons"]
    assert elems[1]["evidence_tier"] == EVIDENCE_TIER_T1
