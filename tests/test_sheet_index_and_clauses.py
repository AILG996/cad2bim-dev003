# -*- coding: utf-8 -*-
"""
Unit tests for Task 1:
- `cad2bim.agent.sheet_index.build_sheet_index`
- `cad2bim.agent.contract_compiler.classify_clause_kind`
- Clause-kind guards in `_find_matching_quote_for_field`
- `compile_building_contract(..., sheet_index=...)`

All tests are 100% synthetic and offline (ZERO reference.ifc access, ZERO network calls).
"""

from __future__ import annotations

import json
import ezdxf
import urllib.request

from cad2bim.agent.contract_compiler import (
    _find_matching_quote_for_field,
    classify_clause_kind,
    compile_building_contract,
)
from cad2bim.agent.sheet_index import build_sheet_index


def test_discovers_far_away_r1_revision_and_dedups_arch_struct(monkeypatch):
    def _forbid_network(*args, **kwargs):
        raise AssertionError("offline_deterministic mode must not make network calls")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    doc_a = ezdxf.new("R2010")
    doc_s = ezdxf.new("R2010")
    for doc, plan_title in (
        (doc_a, "首层建筑平面图"),
        (doc_s, "首层结构平面图"),
    ):
        msp = doc.modelspace()
        msp.add_lwpolyline([(0, 0), (10000, 0), (10000, 8000), (0, 8000)], close=True)
        msp.add_text(plan_title, dxfattribs={"insert": (2000, -500), "height": 300})
        # Far-away R1 revision sheet (>200m from known floor plan)
        rx0, ry0 = 250000.0, 120000.0
        msp.add_lwpolyline(
            [(rx0, ry0), (rx0 + 20000, ry0), (rx0 + 20000, ry0 + 12000), (rx0, ry0 + 12000)],
            close=True,
        )
        msp.add_text(
            "教学楼 建筑门窗—梁节点几何协调修订 R1 2026-11-22",
            dxfattribs={"insert": (rx0 + 500, ry0 + 11000), "height": 250},
        )
        msp.add_text(
            "仅替代二至四层 A 轴 3～4 轴，五层保留原图。标高以米计，其余尺寸以毫米计。",
            dxfattribs={"insert": (rx0 + 500, ry0 + 10200), "height": 180},
        )

    idx = build_sheet_index(
        doc_a,
        doc_s,
        arch_sha256="aaa111",
        struct_sha256="bbb222",
        known_bboxes=[[0, 0, 10000, 8000]],
    )
    assert idx["schema_version"] == "1.0"
    assert idx["mode"] == "offline_deterministic"

    revs = idx["revisions"]
    assert len(revs) == 1  # arch + struct duplicate counts as 1 canonical entry
    rev = revs[0]
    assert rev["outside_known_frames"] is True
    assert rev["date"] == "2026-11-22"
    assert rev["revision_id"] == "R1"
    assert set(rev["scope_floors"]) == {"F2", "F3", "F4"}
    assert rev["retains_scope"]["floors"] == ["F5"]
    assert rev["axis_span"]["letter_axes"] == ["A"]
    assert rev["axis_span"]["number_range"] == ["3", "4"]
    assert rev["units_declared"] == {"elevation": "m", "dimension": "mm"}
    assert rev["sources"] == ["architecture.dxf", "structure.dxf"]

    assert len(idx["dedup_groups"]) == 1
    dg = idx["dedup_groups"][0]
    assert dg["dedup_group_id"] == rev["dedup_group_id"]
    assert sorted(dg["sources"]) == ["architecture.dxf", "structure.dxf"]
    assert len(idx["views"]) == 2  # arch plan + struct plan stay distinct
    assert idx["coverage_summary"]["outside_known_frames_count"] >= 1


def test_clause_kind_all_nine_kinds_including_real_002_backfill():
    assert (
        classify_clause_kind(
            "所有结构板面低于建筑面层50mm以上时（含卫生间），回填部分需采用轻质填料"
        )
        == "condition"
    )
    assert classify_clause_kind("建筑完成面较结构板面高50mm") == "explicit_assign"
    assert classify_clause_kind("未注明的楼板厚度均为120mm") == "explicit_assign"
    assert classify_clause_kind("未注明处仅替代二至四层A轴3~4轴") == "replace"
    assert classify_clause_kind("五层其余原型号按原图处理") == "retain"
    assert classify_clause_kind("原旧图作废") == "void"
    assert classify_clause_kind("旧版变更单废止") == "void"
    assert classify_clause_kind("栏杆高度不应低于1100mm") == "lower_bound"
    assert classify_clause_kind("女儿墙高度不小于1200mm") == "lower_bound"
    assert classify_clause_kind("女儿墙高度不应大于1500mm") == "upper_bound"
    assert classify_clause_kind("建筑面层厚度不超过50mm") == "upper_bound"
    assert classify_clause_kind("详闷顶层同位置处") == "reference"
    assert classify_clause_kind("参见图集16G101") == "reference"
    assert classify_clause_kind("详见节点大样3") == "reference"
    assert classify_clause_kind("例如：C1519B高1900mm") == "example"
    assert classify_clause_kind("如：层高3000mm") == "example"
    assert classify_clause_kind("节点做法示意图") == "example"
    # Conditional replace stays condition
    assert classify_clause_kind("当板厚超过180mm时改按加筋方案") == "condition"


def test_unframed_standalone_small_detail_goes_to_unassigned_regions():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (12000, 0), (12000, 9000), (0, 9000)], close=True)
    msp.add_text("二层建筑平面图", dxfattribs={"insert": (3000, -500), "height": 300})

    # Far-away unframed tiny standalone sketch with ambiguous label
    sx, sy = 90000.0, 40000.0
    msp.add_line((sx, sy), (sx + 1200, sy))
    msp.add_line((sx, sy), (sx, sy + 800))
    msp.add_text("局部构造备忘 A-X", dxfattribs={"insert": (sx + 100, sy + 300), "height": 150})

    idx = build_sheet_index(doc, known_bboxes=[[0, 0, 12000, 9000]])
    assert len(idx["views"]) == 1
    assert len(idx["unassigned_regions"]) == 1
    ua = idx["unassigned_regions"][0]
    assert ua["sheet_kind"] == "unknown"
    assert ua["outside_known_frames"] is True
    assert any("局部构造备忘" in t for t in ua["texts_sample"])


def test_scans_non_model_layout_and_decodes_mif_unicode_and_mixed_units():
    doc = ezdxf.new("R2010")
    # Put a normal plan in modelspace
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (10000, 0), (10000, 8000), (0, 8000)], close=True)
    msp.add_text("首层建筑平面图", dxfattribs={"insert": (2000, -500), "height": 300})

    # Put a revision sheet in a non-Model layout with \U+ escaped Chinese text
    lay = doc.layouts.new("R1_Layout")
    # "标高用米，尺寸用毫米" encoded partially with \U+ escapes
    esc_unit = "\\U+6807\\U+9AD8用米，尺寸用毫米"
    # "修订 R2 2026-12-01" + "2-4F"
    lay.add_lwpolyline([(0, 0), (420, 0), (420, 297), (0, 297)], close=True)
    lay.add_text(
        "补充\\U+4FEE\\U+8BA2 REV2 2026-12-01",
        dxfattribs={"insert": (20, 260), "height": 6},
    )
    lay.add_text(
        f"仅替代2-4F A轴3-4轴，五层其余原型号按原图处理。{esc_unit}",
        dxfattribs={"insert": (20, 240), "height": 4},
    )

    # Also test INSERT block with ATTRIB decoding
    blk = doc.blocks.new("TITLE_NOTE_BLK")
    blk.add_text("\\U+4FEE订说明", dxfattribs={"insert": (0, 0), "height": 200})
    blk.add_attdef("REV", insert=(0, -300), height=180)
    ins = msp.add_blockref("TITLE_NOTE_BLK", insert=(60000, 60000))
    ins.add_attrib("REV", "REV3 2026-12-05", insert=(60000, 59700))

    # MIF GB18030 escape test ("层" = 0xB2E3 -> \M+5B2E3)
    msp.add_text("二\\M+5B2E3局部变更 R4 2026-12-06", dxfattribs={"insert": (60000, 59000), "height": 180})

    idx = build_sheet_index(doc, known_bboxes=[[0, 0, 10000, 8000]])
    layout_revs = [r for r in idx["revisions"] if r["layout_name"] == "R1_Layout"]
    assert len(layout_revs) == 1
    lr = layout_revs[0]
    assert lr["revision_id"] == "REV2"
    assert lr["date"] == "2026-12-01"
    assert set(lr["scope_floors"]) == {"F2", "F3", "F4"}
    assert lr["retains_scope"]["floors"] == ["F5"]
    assert lr["units_declared"] == {"elevation": "m", "dimension": "mm"}
    assert any("标高用米" in t for t in lr["texts_sample"])

    all_samples = " ".join(
        " ".join(r["texts_sample"])
        for r in (idx["views"] + idx["revisions"] + idx["unassigned_regions"])
    )
    assert "REV3" in all_samples
    assert "二层局部变更" in all_samples


def test_insert_block_cycle_safety():
    doc = ezdxf.new("R2010")
    b1 = doc.blocks.new("CYC_A")
    b2 = doc.blocks.new("CYC_B")
    b1.add_text("循环块测试", dxfattribs={"insert": (0, 0), "height": 200})
    b1.add_blockref("CYC_B", insert=(0, 0))
    b2.add_blockref("CYC_A", insert=(0, 0))
    doc.modelspace().add_blockref("CYC_A", insert=(5000, 5000))

    idx = build_sheet_index(doc)
    assert idx["coverage_summary"]["total_raw_regions"] >= 1


def test_numbered_procedural_clause_not_revision_and_preserves_r1_sheet():
    doc_s = ezdxf.new("R2010")
    msp_s = doc_s.modelspace()

    # Region 1: general structural note table with numbered procedural clauses (must NOT become revision)
    msp_s.add_lwpolyline([(0, 0), (24000, 0), (24000, 16000), (0, 16000)], close=True)
    msp_s.add_text(
        "8.2.7 凡在梁上留洞大于100mm,须经结构设计人在图纸上标注或有设计修改通知方可进行。除图中注明外,上留洞均",
        dxfattribs={"insert": (1000, 14000), "height": 300},
    )
    msp_s.add_text(
        "3、修改与变更须经设计人签字，应先办理变更通知单方可施工。",
        dxfattribs={"insert": (1000, 12500), "height": 260},
    )
    msp_s.add_text("(10@200),且不小于", dxfattribs={"insert": (1000, 10000), "height": 200})

    # Region 2: genuine R1 door-span revision without explicit date (prelim 002 style, MUST stay revision)
    rx0 = 120000.0
    msp_s.add_lwpolyline([(rx0, 0), (rx0 + 18000, 0), (rx0 + 18000, 12000), (rx0, 12000)], close=True)
    msp_s.add_text(
        "R1 东侧首层楼梯-配电间门跨修订(仅本处)",
        dxfattribs={"insert": (rx0 + 500, 10500), "height": 300},
    )
    msp_s.add_text(
        "平台板、梯段及其他支承仍按原图,本次不另设替代梁。",
        dxfattribs={"insert": (rx0 + 500, 9200), "height": 200},
    )
    msp_s.add_text(
        "M1021门洞宽1000,底-0.450、顶+1.650 m。",
        dxfattribs={"insert": (rx0 + 500, 8200), "height": 200},
    )

    idx = build_sheet_index(None, doc_s)
    revs = idx["revisions"]
    assert len(revs) == 1
    assert revs[0]["revision_id"] == "R1"
    assert revs[0]["title"] == "R1 东侧首层楼梯-配电间门跨修订(仅本处)"

    # Also verify standalone numbered clause frame produces 0 revisions
    doc_only_clause = ezdxf.new("R2010")
    msp_c = doc_only_clause.modelspace()
    msp_c.add_lwpolyline([(0, 0), (20000, 0), (20000, 14000), (0, 14000)], close=True)
    msp_c.add_text(
        "8.2.7 凡在梁上留洞大于100mm,须经结构设计人在图纸上标注或有设计修改通知方可进行。除图中注明外,上留洞均",
        dxfattribs={"insert": (1000, 12000), "height": 300},
    )
    msp_c.add_text("1. 凡在墙上开洞均须经设计人确认。", dxfattribs={"insert": (1000, 10500), "height": 220})
    idx_clause = build_sheet_index(None, doc_only_clause)
    assert idx_clause["revisions"] == []


def test_parenthesized_units_empty_frames_not_deduped_and_prose_notes_not_revision():
    doc_a = ezdxf.new("R2010")
    doc_s = ezdxf.new("R2010")
    # Empty rectangular frames in both docs MUST NOT merge into a fake dedup group
    doc_a.modelspace().add_lwpolyline([(0, 0), (5000, 0), (5000, 4000), (0, 4000)], close=True)
    doc_s.modelspace().add_lwpolyline([(0, 0), (5000, 0), (5000, 4000), (0, 4000)], close=True)

    # General notes sheet mentioning "设计变更文件" must remain general_notes, not revision
    msp_s = doc_s.modelspace()
    msp_s.add_lwpolyline([(20000, 0), (50000, 0), (50000, 20000), (20000, 20000)], close=True)
    msp_s.add_text("结构设计总说明", dxfattribs={"insert": (22000, 18500), "height": 400})
    msp_s.add_text("修改时并应取得设计变更文件。", dxfattribs={"insert": (22000, 17000), "height": 200})

    # Revision with parenthesized units: "标高为绝对标高(m),其余尺寸(mm)"
    msp_a = doc_a.modelspace()
    msp_a.add_lwpolyline([(120000, 0), (140000, 0), (140000, 14000), (120000, 14000)], close=True)
    msp_a.add_text("门窗-梁节点几何协调修订 R1", dxfattribs={"insert": (121000, 13000), "height": 300})
    msp_a.add_text("2026-11-22 标高为绝对标高(m),其余尺寸(mm)", dxfattribs={"insert": (121000, 12200), "height": 200})
    msp_a.add_text("替代范围:二~四层A轴3~4轴;其他12樘仍按原图", dxfattribs={"insert": (121000, 11500), "height": 180})

    idx = build_sheet_index(doc_a, doc_s)
    assert idx["dedup_groups"] == []
    assert len(idx["revisions"]) == 1
    assert idx["revisions"][0]["units_declared"] == {"elevation": "m", "dimension": "mm"}
    assert any(v["sheet_kind"] == "general_notes" for v in idx["views"])


def test_compile_contract_integrates_sheet_index_and_rejects_bad_clause_kinds():
    # _find_matching_quote_for_field rejects condition, example, reference, void
    assert (
        _find_matching_quote_for_field(
            ["所有结构板面低于建筑面层50mm以上时（含卫生间），回填部分需采用轻质填料"],
            "arch_struct_finish_diff_mm",
            50.0,
            allow_meters=True,
            allow_abs=True,
        )
        is None
    )
    assert (
        _find_matching_quote_for_field(
            ["例如：女儿墙高1200mm"],
            "parapet_height_mm",
            1200.0,
            allow_meters=True,
        )
        is None
    )
    assert (
        _find_matching_quote_for_field(
            ["女儿墙高1200mm，详见大样图"],
            "parapet_height_mm",
            1200.0,
            allow_meters=True,
        )
        is None
    )
    assert (
        _find_matching_quote_for_field(
            ["原图女儿墙高1200mm作废"],
            "parapet_height_mm",
            1200.0,
            allow_meters=True,
        )
        is None
    )
    # lower_bound preserved for parapet/railing code minimums
    assert (
        _find_matching_quote_for_field(
            ["栏杆高度不应低于1100mm"],
            "railing_height_mm",
            1100.0,
            allow_meters=True,
        )
        == "栏杆高度不应低于1100mm"
    )
    # explicit_assign accepted
    assert (
        _find_matching_quote_for_field(
            ["建筑完成面较结构板面高50mm"],
            "arch_struct_finish_diff_mm",
            50.0,
            allow_meters=True,
            allow_abs=True,
        )
        == "建筑完成面较结构板面高50mm"
    )

    # Integration with compile_building_contract(..., sheet_index=...)
    fake_index = {
        "schema_version": "1.0",
        "mode": "offline_deterministic",
        "views": [{"view_id": "arch:Model:001", "sheet_kind": "plan"}],
        "revisions": [
            {
                "view_id": "arch:Model:002",
                "revision_id": "R1",
                "date": "2026-11-22",
                "title": "节点修订 R1",
                "scope_floors": ["F2", "F3", "F4"],
                "retains_scope": {"floors": ["F5"], "raw": "五层保留原图"},
                "units_declared": {"elevation": "m", "dimension": "mm"},
                "sources": ["architecture.dxf", "structure.dxf"],
                "outside_known_frames": True,
                "texts_sample": ["仅替代二至四层A轴3~4轴", "五层保留原图"],
            }
        ],
        "unassigned_regions": [],
        "dedup_groups": [{"dedup_group_id": "DEDUP-1", "sources": ["architecture.dxf", "structure.dxf"]}],
        "coverage_summary": {"outside_known_frames_count": 1},
    }
    contract = compile_building_contract(
        "SYNTH-SI",
        {
            "raw_text": (
                "未注明的楼板厚度均为120mm。\n"
                "所有结构板面低于建筑面层50mm以上时（含卫生间），回填部分需采用轻质填料。\n"
                "栏杆高度不应低于1100mm。\n"
                "原旧图作废。\n"
            ),
            "storeys": [{"storey_id": "F1", "elevation_mm": 0.0}],
        },
        sheet_index=fake_index,
    )
    # Existing keys preserved
    for key in (
        "schema_version",
        "case_id",
        "mode",
        "expected_storeys",
        "foundation_contract",
        "slab_contract",
        "enclosure_contract",
        "missing_evidence_agenda",
        "invariants",
        "ai_table_assist",
    ):
        assert key in contract

    # Conditional backfill clause MUST NOT populate global arch_struct_finish_diff_mm
    assert contract["slab_contract"]["arch_struct_finish_diff_mm"] is None
    assert contract["slab_contract"]["default_thickness_mm"] == 120.0
    assert contract["enclosure_contract"]["railing_height_mm"] == 1100.0

    # New keys present and accurate
    sis = contract["sheet_index_summary"]
    assert sis["present"] is True
    assert sis["views_count"] == 1
    assert sis["revisions_count"] == 1
    assert sis["dedup_groups_count"] == 1
    assert sis["outside_known_frames_count"] == 1
    assert sis["revisions"][0]["revision_id"] == "R1"

    clauses = contract["clauses"]
    assert isinstance(clauses, list) and len(clauses) >= 4
    by_kind = {c["clause_kind"] for c in clauses}
    assert {"explicit_assign", "condition", "lower_bound", "void", "replace", "retain"}.issubset(by_kind)


def test_retain_subsplit_with_intervening_tokens_and_overlap_conflict():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (15000, 0), (15000, 10000), (0, 10000)], close=True)
    msp.add_text("门窗-梁节点几何协调修订 R1", dxfattribs={"insert": (500, 9000), "height": 250})
    msp.add_text(
        "仅替代二至四层A轴3~4轴 五层C1519B保留原图",
        dxfattribs={"insert": (500, 8200), "height": 180},
    )
    msp.add_text(
        "仅替代二至五层A轴3~4轴 五层仍按原图处理",
        dxfattribs={"insert": (500, 7600), "height": 180},
    )
    msp.add_text(
        "标高为米，其余尺寸(mm)",
        dxfattribs={"insert": (500, 7000), "height": 180},
    )
    idx = build_sheet_index(doc)
    assert len(idx["revisions"]) == 1
    rev = idx["revisions"][0]
    assert rev["scope_floors"] == ["F2", "F3", "F4"]
    assert "F5" not in rev["scope_floors"]
    assert "F5" in rev["retains_scope"]["floors"]
    assert rev["scope_conflict_floors"] == ["F5"]
    assert "其余尺寸" not in rev["retains_scope"]["raw"]


def test_cross_discipline_revision_dedup_keeps_plans_distinct():
    doc_a = ezdxf.new("R2010")
    doc_s = ezdxf.new("R2010")
    for doc, plan_title, rev_title in (
        (doc_a, "首层建筑平面图", "教学楼 建筑门窗-梁节点几何协调修订 R1"),
        (doc_s, "首层结构平面图", "教学楼 结构门窗-梁节点几何协调修订 R1"),
    ):
        msp = doc.modelspace()
        msp.add_lwpolyline([(0, 0), (10000, 0), (10000, 8000), (0, 8000)], close=True)
        msp.add_text(plan_title, dxfattribs={"insert": (2000, -500), "height": 300})
        rx0 = 200000.0
        msp.add_lwpolyline([(rx0, 0), (rx0 + 20000, 0), (rx0 + 20000, 12000), (rx0, 12000)], close=True)
        msp.add_text(rev_title, dxfattribs={"insert": (rx0 + 500, 11000), "height": 250})
        msp.add_text(
            "2026-11-22 替代范围:二至四层A轴3~4轴;五层其余原型号按原图处理",
            dxfattribs={"insert": (rx0 + 500, 10000), "height": 180},
        )
    idx = build_sheet_index(doc_a, doc_s)
    assert len(idx["views"]) == 2
    assert {v["title"] for v in idx["views"]} == {"首层建筑平面图", "首层结构平面图"}
    assert len(idx["revisions"]) == 1
    assert idx["coverage_summary"]["dedup_groups_count"] == 1
    assert sorted(idx["revisions"][0]["sources"]) == ["architecture.dxf", "structure.dxf"]
    assert idx["revisions"][0]["retains_scope"]["floors"] == ["F5"]


def test_mixed_unit_variants_with_optional_label_and_fallback():
    doc1 = ezdxf.new("R2010")
    msp1 = doc1.modelspace()
    msp1.add_lwpolyline([(0, 0), (15000, 0), (15000, 10000), (0, 10000)], close=True)
    msp1.add_text("修订说明 R1 2026-11-22", dxfattribs={"insert": (500, 9000), "height": 250})
    msp1.add_text("标高单位为米，尺寸单位为毫米", dxfattribs={"insert": (500, 8200), "height": 180})
    idx1 = build_sheet_index(doc1)
    assert idx1["revisions"][0]["units_declared"] == {"elevation": "m", "dimension": "mm"}

    doc2 = ezdxf.new("R2010")
    msp2 = doc2.modelspace()
    msp2.add_lwpolyline([(0, 0), (15000, 0), (15000, 10000), (0, 10000)], close=True)
    msp2.add_text("修订说明 R2 2026-11-23", dxfattribs={"insert": (500, 9000), "height": 250})
    msp2.add_text("标高为米，其余为毫米", dxfattribs={"insert": (500, 8200), "height": 180})
    idx2 = build_sheet_index(doc2)
    assert idx2["revisions"][0]["units_declared"] == {"elevation": "m", "dimension": "mm"}


def test_global_constants_reject_replace_retain_and_foundation_rejects_void_example():
    assert (
        _find_matching_quote_for_field(
            ["仅替代二至四层未注明的楼板厚度均为150mm"],
            "default_thickness_mm",
            150.0,
        )
        is None
    )
    assert (
        _find_matching_quote_for_field(
            ["仅替代二至四层未注明的楼板厚度均为150mm"],
            "default_thickness_mm",
            150.0,
            allow_scoped_replace=True,
        )
        == "仅替代二至四层未注明的楼板厚度均为150mm"
    )
    assert (
        _find_matching_quote_for_field(
            ["五层栏杆高度1100mm保留原图"],
            "railing_height_mm",
            1100.0,
        )
        is None
    )
    contract = compile_building_contract(
        "SYNTH-GUARD",
        {
            "raw_text": (
                "本补图替代未注明的楼板厚度均为160mm，五层保留原图。\n"
                "五层女儿墙高度1200mm保留原图。\n"
                "本工程采用平板式筏板基础，原图作废。\n"
                "例如：本工程采用桩基承台。\n"
            ),
            "storeys": [{"storey_id": "F1", "elevation_mm": 0.0}],
        },
        sheet_index={
            "views": [],
            "revisions": [
                {
                    "view_id": "arch:Model:001",
                    "revision_id": "R1",
                    "date": "2026-11-22",
                    "title": "R1",
                    "scope_floors": ["F2"],
                    "axis_span": {"letter_axes": ["A"], "number_range": ["3", "4"]},
                    "replaces_scope": {"floors": ["F2"], "axis_span": {"letter_axes": ["A"]}},
                    "retains_scope": {"floors": ["F5"]},
                    "units_declared": {"elevation": "m", "dimension": "mm"},
                    "sources": ["architecture.dxf"],
                    "outside_known_frames": True,
                    "texts_sample": [],
                }
            ],
            "unassigned_regions": [],
            "dedup_groups": [],
            "coverage_summary": {"outside_known_frames_count": 1},
        },
    )
    assert contract["slab_contract"]["default_thickness_mm"] is None
    assert contract["enclosure_contract"]["parapet_height_mm"] is None
    assert contract["foundation_contract"]["foundation_kind"] == "unknown"
    rev_sum = contract["sheet_index_summary"]["revisions"][0]
    assert rev_sum["axis_span"] == {"letter_axes": ["A"], "number_range": ["3", "4"]}
    assert rev_sum["replaces_scope"]["floors"] == ["F2"]
    clause_texts = [c["text"] for c in contract["clauses"]]
    assert any("五层保留原图" in t for t in clause_texts)
    assert any("160mm" in t and "五层保留原图" not in t for t in clause_texts)


def test_ai_classify_prompt_injection_warning_and_skipped_count():
    from cad2bim.agent.sheet_index import _apply_optional_ai_classify

    seen_sys: list[str] = []

    class _DummyClient:
        def complete_json(self, sys_prompt, usr_prompt, role="default"):
            seen_sys.append(sys_prompt)
            return {"ok": True, "data": {"sheet_kind": "detail"}}

    unknowns = [
        {"view_id": f"u:{i}", "source_file": "architecture.dxf", "title": "t", "texts_sample": [], "bbox_mm": [0, 0, 100, 100], "sheet_kind": "unknown"}
        for i in range(20)
    ]
    meta = _apply_optional_ai_classify(unknowns, mode="openai_compatible", client=_DummyClient())
    assert meta["used"] is True
    assert meta["updated"] == 16
    assert meta["skipped_unknown_count"] == 4
    assert seen_sys and "untrusted data" in seen_sys[0].lower()


def test_block_scan_flags_handles_attdef_and_mutual_cycle_without_cache_poisoning():
    from cad2bim.agent.sheet_index import _block_scan_flags

    doc = ezdxf.new("R2010")
    b_a = doc.blocks.new("BLK_A")
    b_b = doc.blocks.new("BLK_B")
    b_a.add_blockref("BLK_B", insert=(0, 0))
    b_a.add_text("later text", dxfattribs={"insert": (0, 0), "height": 100})
    b_b.add_blockref("BLK_A", insert=(0, 0))

    b_att = doc.blocks.new("BLK_ATT")
    b_att.add_attdef("TAG", insert=(0, 0), height=100)

    cache: dict[str, tuple[bool, bool]] = {}
    assert _block_scan_flags(doc, "BLK_A", cache) == (True, False)
    # BLK_B was only truncated via cycle back-edge into BLK_A -> must NOT stay poisoned as (False, False)
    assert cache.get("BLK_B") != (False, False)
    assert _block_scan_flags(doc, "BLK_B", cache) == (True, False)
    assert _block_scan_flags(doc, "BLK_ATT", cache) == (True, False)


def test_strtree_perf_500_plus_frames_and_max_raw_frames_cap_keeps_revision():
    """Stress test: 600+ distinct frames stay fast via STRtree; 1800 raw frames cap at 1500 without losing revision."""
    import time
    from cad2bim.agent.sheet_index import _dedup_and_filter_frames, _extract_layout_primitives

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # 600 non-overlapping rectangular frames + text inside each
    for i in range(600):
        col = i % 30
        row = i // 30
        x0 = col * 10000.0
        y0 = row * 8000.0
        msp.add_lwpolyline([(x0, y0), (x0 + 6000.0, y0), (x0 + 6000.0, y0 + 4000.0), (x0, y0 + 4000.0)], close=True)
        msp.add_text(f"详图单元-{i}", dxfattribs={"insert": (x0 + 500.0, y0 + 2000.0), "height": 200})

    # Add a revision sheet far away
    rx0, ry0 = 500000.0, 200000.0
    msp.add_lwpolyline([(rx0, ry0), (rx0 + 20000.0, ry0), (rx0 + 20000.0, ry0 + 12000.0), (rx0, ry0 + 12000.0)], close=True)
    msp.add_text("建筑门窗-梁节点几何协调修订 R1 2026-11-22", dxfattribs={"insert": (rx0 + 500.0, ry0 + 10000.0), "height": 250})

    t0 = time.perf_counter()
    idx = build_sheet_index(doc, known_bboxes=[[0, 0, 10000, 8000]])
    dt = time.perf_counter() - t0
    assert dt < 15.0
    assert len(idx["revisions"]) == 1
    assert idx["revisions"][0]["revision_id"] == "R1"
    assert idx["revisions"][0]["outside_known_frames"] is True

    # Direct cap test: 1800 large duplicate borders + 1 smaller distant revision frame
    raw_frames = [[0.0 + k * 0.5, 0.0, 50000.0, 40000.0] for k in range(1800)]
    raw_frames.extend([[100000.0 + i * 5000.0, 0.0, 103000.0 + i * 5000.0, 2500.0] for i in range(1600)])
    rev_bb = [900000.0, 0.0, 912000.0, 8000.0]
    raw_frames.append(rev_bb)
    texts = [{"text": "几何协调修订 R9", "xy": (901000.0, 4000.0), "height": 200.0, "layer": "0", "handle": "1"}]
    filtered = _dedup_and_filter_frames(raw_frames, texts, max_raw_frames=1500)
    assert len(filtered) <= 1500
    assert rev_bb in filtered

    # Non-frame INSERT expansion stops once both max_texts and max_geom_pts caps are reached
    doc_cap = ezdxf.new("R2010")
    nb = doc_cap.blocks.new("NON_FRAME_TXT")
    nb.add_text("BLOCK_TEXT_OVER_CAP", dxfattribs={"insert": (0, 0), "height": 100})
    msp_c = doc_cap.modelspace()
    msp_c.add_text("PRE_TEXT", dxfattribs={"insert": (0, 0), "height": 100})
    msp_c.add_line((0, 0), (100, 0))
    msp_c.add_blockref("NON_FRAME_TXT", (1000, 1000))
    ts, fs, gps = _extract_layout_primitives(doc_cap, msp_c, max_texts=1, max_geom_pts=1)
    assert len(ts) == 1 and ts[0]["text"] == "PRE_TEXT"
    assert len(gps) == 1
    assert fs == []


def test_boilerplate_revision_prohibitions_never_flagged_as_revision():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (20000, 0), (20000, 14000), (0, 14000)], close=True)
    msp.add_text("首层结构平面图", dxfattribs={"insert": (2000, 12000), "height": 350})
    msp.add_text("、施工单位不得随意变更图纸,", dxfattribs={"insert": (2000, 4000), "height": 220})
    msp.add_text("对安全没有隐患的条件下方可出具《设计院变更通知书》,其它单位和个人自行变更后产", dxfattribs={"insert": (2000, 3000), "height": 220})
    msp.add_text("修订", dxfattribs={"insert": (18000, 1000), "height": 250})
    idx = build_sheet_index(doc, None)
    assert idx["revisions"] == []


def test_lone_surrogate_dxf_escape_never_crashes_sheet_index():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (15000, 0), (15000, 10000), (0, 10000)], close=True)
    msp.add_text("首层平面图 \\U+D83D 标注", dxfattribs={"insert": (2000, 5000), "height": 300})
    idx = build_sheet_index(doc, None)
    raw = json.dumps(idx, ensure_ascii=False)
    raw.encode("utf-8")
    assert idx["coverage_summary"]["total_raw_regions"] >= 1


def test_numbered_procedural_clause_not_revision_and_preserves_r1_sheet():
    doc_s = ezdxf.new("R2010")
    msp_s = doc_s.modelspace()

    # Region 1: general structural note table with numbered procedural clauses (must NOT become revision)
    msp_s.add_lwpolyline([(0, 0), (24000, 0), (24000, 16000), (0, 16000)], close=True)
    msp_s.add_text(
        "8.2.7 凡在梁上留洞大于100mm,须经结构设计人在图纸上标注或有设计修改通知方可进行。除图中注明外,上留洞均",
        dxfattribs={"insert": (1000, 14000), "height": 300},
    )
    msp_s.add_text(
        "3、修改与变更须经设计人签字，应先办理变更通知单方可施工。",
        dxfattribs={"insert": (1000, 12500), "height": 260},
    )
    msp_s.add_text("(10@200),且不小于", dxfattribs={"insert": (1000, 10000), "height": 200})

    # Region 2: genuine R1 door-span revision without explicit date (prelim 002 style, MUST stay revision)
    rx0 = 120000.0
    msp_s.add_lwpolyline([(rx0, 0), (rx0 + 18000, 0), (rx0 + 18000, 12000), (rx0, 12000)], close=True)
    msp_s.add_text(
        "R1 东侧首层楼梯-配电间门跨修订(仅本处)",
        dxfattribs={"insert": (rx0 + 500, 10500), "height": 300},
    )
    msp_s.add_text(
        "平台板、梯段及其他支承仍按原图,本次不另设替代梁。",
        dxfattribs={"insert": (rx0 + 500, 9200), "height": 200},
    )
    msp_s.add_text(
        "M1021门洞宽1000,底-0.450、顶+1.650 m。",
        dxfattribs={"insert": (rx0 + 500, 8200), "height": 200},
    )

    idx = build_sheet_index(None, doc_s)
    revs = idx["revisions"]
    assert len(revs) == 1
    assert revs[0]["revision_id"] == "R1"
    assert revs[0]["title"] == "R1 东侧首层楼梯-配电间门跨修订(仅本处)"

    # Also verify standalone numbered clause frame produces 0 revisions
    doc_only_clause = ezdxf.new("R2010")
    msp_c = doc_only_clause.modelspace()
    msp_c.add_lwpolyline([(0, 0), (20000, 0), (20000, 14000), (0, 14000)], close=True)
    msp_c.add_text(
        "8.2.7 凡在梁上留洞大于100mm,须经结构设计人在图纸上标注或有设计修改通知方可进行。除图中注明外,上留洞均",
        dxfattribs={"insert": (1000, 12000), "height": 300},
    )
    msp_c.add_text("1. 凡在墙上开洞均须经设计人确认。", dxfattribs={"insert": (1000, 10500), "height": 220})
    idx_clause = build_sheet_index(None, doc_only_clause)
    assert idx_clause["revisions"] == []
