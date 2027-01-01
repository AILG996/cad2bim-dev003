# -*- coding: utf-8 -*-
"""Task 5 TDD tests: foundation gap diagnostics & generic footing section elevation-pair parsing."""

from __future__ import annotations

import ezdxf
import pytest

from cad2bim.agent.validators import classify_foundation_gap
from cad2bim.elements.slab_detector import (
    _extract_footings_from_struct,
    _parse_footing_section_details,
)

_IDENT = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _storey_map_f1_f2() -> dict[str, dict]:
    return {
        "F1": {"storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 3600.0},
        "F2": {"storey_name": "二层", "z_bottom_mm": 3600.0, "z_top_mm": 7200.0},
    }


def _storey_map_b1_f1() -> dict[str, dict]:
    return {
        "B1": {"storey_name": "负一层", "z_bottom_mm": -4500.0, "z_top_mm": 0.0},
        "F1": {"storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 3600.0},
    }


def _make_footing(
    eid: str,
    storey_id: str,
    z_bot: float,
    z_top: float,
    *,
    ifc_class: str = "IfcFooting",
    predefined_type: str = "PAD_FOOTING",
    category: str = "slab",
    source_type: str = "struct_foundation_poly",
) -> dict:
    return {
        "element_id": eid,
        "category": category,
        "ifc_class": ifc_class,
        "predefined_type": predefined_type,
        "storey_id": storey_id,
        "z_bottom_mm": z_bot,
        "z_top_mm": z_top,
        "profile_mm": [[0.0, 0.0], [2000.0, 0.0], [2000.0, 2000.0], [0.0, 2000.0]],
        "provenance": {"file": "structure.dxf", "source_type": source_type, "handles": ["H1"]},
    }


# ---------------------------------------------------------------------------
# 1. classify_foundation_gap: all 5 diagnoses
# ---------------------------------------------------------------------------


def test_classify_supported_ifcfooting_baseslab_and_category_footing():
    doc = ezdxf.new("R2010")
    smap = _storey_map_f1_f2()

    # Case A: IfcFooting on lowest storey F1 below datum
    res_ft = classify_foundation_gap(doc, {}, [_make_footing("FT-1", "F1", -2400.0, -1800.0)], smap)
    assert res_ft["diagnosis"] == "supported"
    assert res_ft["evidence"]["footing_count_total"] == 1
    assert res_ft["evidence"]["footing_count_on_lowest"] == 1
    assert res_ft["evidence"]["lowest_storey_id"] == "F1"
    assert res_ft["evidence"]["lowest_elev_mm"] == pytest.approx(0.0)
    assert res_ft["evidence"]["footing_storeys_seen"] == ["F1"]

    # Case B: BASESLAB on FDN (below F1)
    el_base = _make_footing(
        "RAFT-1", "FDN", -2200.0, -1600.0, ifc_class="IfcSlab", predefined_type="BASESLAB"
    )
    res_base = classify_foundation_gap(doc, {}, [el_base], smap)
    assert res_base["diagnosis"] == "supported"
    assert res_base["evidence"]["footing_count_on_lowest"] == 1

    # Case C: category == "footing" on lowest storey
    el_cat = _make_footing(
        "F-CAT-1", "F1", -1500.0, -900.0, ifc_class="IfcBuildingElementProxy", predefined_type="NOTDEFINED", category="footing"
    )
    res_cat = classify_foundation_gap(doc, {}, [el_cat], smap)
    assert res_cat["diagnosis"] == "supported"
    assert res_cat["evidence"]["footing_count_on_lowest"] == 1


def test_classify_wrong_storey_assignment():
    doc = ezdxf.new("R2010")

    # Hung on F1 while lowest storey is B1 (-4500 mm)
    res_b1 = classify_foundation_gap(
        doc,
        {},
        [_make_footing("FT-1", "F1", -2400.0, -1800.0)],
        _storey_map_b1_f1(),
    )
    assert res_b1["diagnosis"] == "wrong_storey_assignment"
    assert res_b1["evidence"]["footing_count_total"] == 1
    assert res_b1["evidence"]["footing_count_on_lowest"] == 0
    assert res_b1["evidence"]["lowest_storey_id"] == "B1"
    assert res_b1["evidence"]["footing_storeys_seen"] == ["F1"]

    # Hung on F2 instead of F1 even when z_top is low
    res_f2 = classify_foundation_gap(
        doc,
        {},
        [_make_footing("FT-2", "F2", -2400.0, -1800.0)],
        _storey_map_f1_f2(),
    )
    assert res_f2["diagnosis"] == "wrong_storey_assignment"
    assert res_f2["evidence"]["footing_count_on_lowest"] == 0

    # On lowest storey F1, but z_top_mm > lowest_elev_mm + 100 mm
    res_high_z = classify_foundation_gap(
        doc,
        {},
        [_make_footing("FT-3", "F1", 100.0, 700.0)],
        _storey_map_f1_f2(),
    )
    assert res_high_z["diagnosis"] == "wrong_storey_assignment"


def test_classify_false_alarm_checker_and_normal_floor_slab_not_false_alarm():
    doc = ezdxf.new("R2010")

    # Unlabeled IfcSlab strictly below lowest storey datum (z_top = -1800 < -200)
    sub_slab = _make_footing(
        "S-SUB-1",
        "F1",
        -2400.0,
        -1800.0,
        ifc_class="IfcSlab",
        predefined_type="FLOOR",
        source_type="computed",
    )
    res_sub = classify_foundation_gap(doc, {}, [sub_slab], _storey_map_f1_f2())
    assert res_sub["diagnosis"] == "false_alarm_checker"
    assert res_sub["evidence"]["footing_count_total"] == 0

    # lowest_storey_id mistakenly set to F2 (3600 mm) while foundation slab sits on B1/FDN
    lower_slab = _make_footing(
        "FT-MISC-1",
        "FDN",
        -1200.0,
        -600.0,
        ifc_class="IfcSlab",
        predefined_type="NOTDEFINED",
        source_type="computed",
    )
    upper_only_map = {"F2": {"storey_name": "二层", "z_bottom_mm": 3600.0, "z_top_mm": 7200.0}}
    res_upper = classify_foundation_gap(doc, {}, [lower_slab], upper_only_map)
    assert res_upper["diagnosis"] == "false_alarm_checker"

    # Normal F1 FLOOR slab at z_top = 0.0 must NOT trigger false_alarm_checker
    normal_floor = _make_footing(
        "S-F1-FLOOR",
        "F1",
        -120.0,
        0.0,
        ifc_class="IfcSlab",
        predefined_type="FLOOR",
        source_type="beam_col_polygonize_slab",
    )
    res_norm = classify_foundation_gap(doc, {}, [normal_floor], _storey_map_f1_f2())
    assert res_norm["diagnosis"] == "missing_in_dxf"


def test_classify_undetected_footing_plan_layers_labels_and_nested_sheet_block():
    smap = _storey_map_f1_f2()

    # Case A: foundation_plans present in struct_info
    doc_empty = ezdxf.new("R2010")
    sinfo = {"foundation_plans": [{"view_id": "ST-03", "titles": ["基础平面布置图"]}]}
    res_plan = classify_foundation_gap(doc_empty, sinfo, [], smap)
    assert res_plan["diagnosis"] == "undetected_footing"
    assert res_plan["evidence"]["dxf_found_plan_count"] == 1

    # Case B: no foundation_plans in struct_info, but genuine footing layer + footing labels in DXF
    doc_geo = ezdxf.new("R2010")
    msp = doc_geo.modelspace()
    msp.add_lwpolyline([(0, 0), (2000, 0), (2000, 2000), (0, 2000)], close=True, dxfattribs={"layer": "S-承台"})
    msp.add_text("CT1", height=250.0, dxfattribs={"layer": "TEXT", "insert": (800, 800)})
    res_geo = classify_foundation_gap(doc_geo, {}, [], smap)
    assert res_geo["diagnosis"] == "undetected_footing"
    assert res_geo["evidence"]["dxf_footing_layer_hits"] >= 1
    assert res_geo["evidence"]["dxf_footing_keyword_hits"] >= 1

    # Case C: footing geometry & labels nested inside a sheet-wrapper INSERT block (like ST_SHEET_01)
    doc_blk = ezdxf.new("R2010")
    sheet_blk = doc_blk.blocks.new(name="ST_SHEET_01")
    sheet_blk.add_lwpolyline([(0, 0), (2000, 0), (2000, 2000), (0, 2000)], close=True, dxfattribs={"layer": "$0$S-BASE_CT"})
    sheet_blk.add_text("CT03", height=250.0, dxfattribs={"layer": "$0$BASE-CT-BH", "insert": (500, 500)})
    doc_blk.modelspace().add_blockref("ST_SHEET_01", (0, 0))
    res_blk = classify_foundation_gap(doc_blk, {}, [], smap)
    assert res_blk["diagnosis"] == "undetected_footing"
    assert res_blk["evidence"]["dxf_footing_layer_hits"] >= 1
    assert res_blk["evidence"]["dxf_footing_keyword_hits"] >= 1


def test_classify_missing_in_dxf_ignores_sheet_index_and_prose_boilerplate():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # Sheet index entry on 图签 + general spec note + detail label + column range '承台顶~4.850' + unrelated layers
    msp.add_text("承台平面布置图", height=300.0, dxfattribs={"layer": "图签", "insert": (0, 0)})
    msp.add_text("基础平面布置图", height=300.0, dxfattribs={"layer": "目录", "insert": (0, 500)})
    msp.add_text("底板或桩承台板", height=250.0, dxfattribs={"layer": "详图-标注", "insert": (0, 800)})
    msp.add_text("承台顶~4.850", height=250.0, dxfattribs={"layer": "TEXT", "insert": (0, 900)})
    msp.add_text("5.7.2 利用桩承台或平板面纵横交叉钢筋做接地极。", height=250.0, dxfattribs={"layer": "图纸说明", "insert": (0, 1000)})
    msp.add_line((0, 0), (5000, 0), dxfattribs={"layer": "STRUCT_SECTION"})
    msp.add_line((0, 1000), (5000, 1000), dxfattribs={"layer": "OBJECT"})
    # 2 stray open lines on 承台 with zero footing marks/short labels
    msp.add_lwpolyline([(1000, 1000), (1600, 1000), (1600, 7000)], close=False, dxfattribs={"layer": "承台"})

    res = classify_foundation_gap(doc, {"foundation_plans": []}, [], _storey_map_f1_f2())
    assert res["diagnosis"] == "missing_in_dxf"
    assert res["evidence"]["dxf_found_plan_count"] == 0
    assert res["evidence"]["dxf_footing_keyword_hits"] == 0


# ---------------------------------------------------------------------------
# 2. Generic slab_detector.py footing detail elevation-pair parsing
# ---------------------------------------------------------------------------


def _add_detail_section(msp, title_x: float, title_y: float, mark: str, scale: str,
                        elev_x: float, elev_y: float, z_bot_str: str, z_top_str: str,
                        pair_dy: float = 2000.0) -> None:
    msp.add_text(mark, height=350.0, dxfattribs={"layer": "TITLE_LY", "insert": (title_x, title_y)})
    msp.add_text(scale, height=250.0, dxfattribs={"layer": "SCALE_LY", "insert": (title_x + 2200.0, title_y)})
    msp.add_text(z_bot_str, height=250.0, dxfattribs={"layer": "ELEV_LY", "insert": (elev_x, elev_y)})
    msp.add_text(z_top_str, height=250.0, dxfattribs={"layer": "ELEV_LY", "insert": (elev_x, elev_y + pair_dy)})


def test_parse_footing_section_details_and_apply_exact_z_and_thickness():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # Plan view with 3 unclosed 5-pt footings on custom numeric layer '层1505' + DJ marks + '-2.100' bottom elev
    plan_specs = [
        (0.0, 0.0, 3700.0, 3700.0, "DJ-1", "-2.100"),
        (9000.0, 0.0, 4000.0, 4000.0, "DJ-2", "-2.100"),
        (18000.0, 0.0, 4800.0, 4800.0, "DJ-3", "-2.100"),
    ]
    for cx, cy, w, h, mark, z_lbl in plan_specs:
        hx, hy = 0.5 * w, 0.5 * h
        pts = [(cx - hx, cy - hy), (cx + hx, cy - hy), (cx + hx, cy + hy), (cx - hx, cy + hy), (cx - hx, cy - hy)]
        msp.add_lwpolyline(pts, close=False, dxfattribs={"layer": "层1505"})
        msp.add_text(mark, height=250.0, dxfattribs={"layer": "层1530", "insert": (cx + 100.0, cy + 100.0)})
        msp.add_text(z_lbl, height=250.0, dxfattribs={"layer": "层1530", "insert": (cx + 100.0, cy - 350.0)})

    # Detail sections to the right (no table header!), including staggered Y for wider footing DJ-4
    _add_detail_section(msp, 40000.0, 0.0, "DJ-1", "1:30", 49000.0, 20000.0, "-2.100", "-1.500")
    _add_detail_section(msp, 62000.0, -1000.0, "DJ-2", "1:30", 71500.0, 21000.0, "-2.100", "-1.400")
    _add_detail_section(msp, 85000.0, -10500.0, "DJ-3", "1:30", 96000.0, 23500.0, "-2.100", "-1.300")
    # Distant unrelated sump pit pair (dx > 20000, dy < 2000) must NOT hijack DJ-3
    msp.add_text("-2.950", height=250.0, dxfattribs={"layer": "PUB_TEXT", "insert": (111000.0, -9500.0)})
    msp.add_text("-2.570", height=250.0, dxfattribs={"layer": "PUB_TEXT", "insert": (111000.0, -7700.0)})

    details = _parse_footing_section_details(doc)
    assert set(details.keys()) == {"DJ1", "DJ2", "DJ3"}
    assert details["DJ1"]["z_bottom_mm"] == pytest.approx(-2100.0)
    assert details["DJ1"]["z_top_mm"] == pytest.approx(-1500.0)
    assert details["DJ1"]["thickness_mm"] == pytest.approx(600.0)
    assert details["DJ2"]["thickness_mm"] == pytest.approx(700.0)
    assert details["DJ3"]["thickness_mm"] == pytest.approx(800.0)

    # Struct info had foundation_top_z_mm = -2100.0 (actually the bottom elevation!)
    struct_info = {
        "foundation_plans": [
            {
                "view_id": "ST-05",
                "titles": ["基础平面布置图"],
                "bbox_mm": [-5000.0, -5000.0, 25000.0, 5000.0],
                "frame": {"transform_2d": _IDENT},
            }
        ],
        "foundation_top_z_mm": -2100.0,
    }
    fts = _extract_footings_from_struct(doc, struct_info, "F1", "首层", 0.0, 120.0)
    assert len(fts) == 3
    by_mark = {f["provenance"]["footing_mark"]: f for f in fts}
    assert by_mark["DJ1"]["z_bottom_mm"] == pytest.approx(-2100.0)
    assert by_mark["DJ1"]["z_top_mm"] == pytest.approx(-1500.0)
    assert by_mark["DJ2"]["z_bottom_mm"] == pytest.approx(-2100.0)
    assert by_mark["DJ2"]["z_top_mm"] == pytest.approx(-1400.0)
    assert by_mark["DJ3"]["z_bottom_mm"] == pytest.approx(-2100.0)
    assert by_mark["DJ3"]["z_top_mm"] == pytest.approx(-1300.0)
    for mk, f in by_mark.items():
        assert f["provenance"]["footing_thickness_source"] == "foundation_section_elev_pair"
        assert "foundation_thickness_default" not in f["fallback_reasons"]
        assert f["provenance"]["handles"], f"missing handles for {mk}"


def test_section_details_multi_zone_guard_does_not_pull_skirt_footing_down():
    """When plan elevation (-2.450) differs from section bottom (-2.950), do not silently shift Z down."""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # Two footings on plan: one in skirt zone marked '-2.450', one in main zone marked '-2.950'
    for cx, z_lbl in ((0.0, "-2.450"), (8000.0, "-2.950")):
        pts = [(cx - 1500, -1500), (cx + 1500, -1500), (cx + 1500, 1500), (cx - 1500, 1500), (cx - 1500, -1500)]
        msp.add_lwpolyline(pts, close=False, dxfattribs={"layer": "层1505"})
        msp.add_text("DJ-1", height=250.0, dxfattribs={"layer": "层1530", "insert": (cx + 100, 100)})
        msp.add_text(z_lbl, height=250.0, dxfattribs={"layer": "层1530", "insert": (cx + 100, -350)})

    # Main building section detail specifies DJ-1 bottom -2.950, top -2.000 (950 mm)
    _add_detail_section(msp, 40000.0, 0.0, "DJ-1", "1:50", 48200.0, 24000.0, "-2.950", "-2.000")

    struct_info = {
        "foundation_plans": [
            {
                "view_id": "ST-03",
                "titles": ["基础平面布置图"],
                "bbox_mm": [-5000.0, -5000.0, 15000.0, 5000.0],
                "frame": {"transform_2d": _IDENT},
            }
        ],
        "foundation_top_z_mm": -1850.0,
    }
    fts = _extract_footings_from_struct(doc, struct_info, "F1", "首层", 0.0, 120.0)
    assert len(fts) == 2
    by_x = sorted(fts, key=lambda f: f["profile_mm"][0][0])
    skirt_ft, main_ft = by_x[0], by_x[1]
    # Main footing matches plan '-2.950' == section bottom '-2.950' -> exact [-2950, -2000]
    assert main_ft["z_bottom_mm"] == pytest.approx(-2950.0)
    assert main_ft["z_top_mm"] == pytest.approx(-2000.0)
    # Skirt footing contradicts section bottom (-2.450 vs -2.950) -> keeps z_top_mm=-1850.0 (not pulled to -2950!)
    assert skirt_ft["z_top_mm"] == pytest.approx(-1850.0)
    assert skirt_ft["z_bottom_mm"] == pytest.approx(-2450.0)


def test_large_footing_edge_elev_lookup_and_conflict_fail_closed():
    """Large 6m x 6m footing finds edge elevation label (>2200 mm from center), and conflicting nearby elevations fail closed."""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # Footing 1: 6000x6000 centered at (0,0), edge elevation '-2.450' at (2900, 0) -> dist 2900 > 2200, <= 4000
    pts1 = [(-3000, -3000), (3000, -3000), (3000, 3000), (-3000, 3000), (-3000, -3000)]
    msp.add_lwpolyline(pts1, close=False, dxfattribs={"layer": "层1505"})
    msp.add_text("DJ-1", height=250.0, dxfattribs={"layer": "层1530", "insert": (100, 100)})
    msp.add_text("-2.450", height=250.0, dxfattribs={"layer": "层1530", "insert": (2900, 0)})

    # Footing 2: 3000x3000 centered at (12000,0) with TWO conflicting nearby elevations (-2.450 & -2.950) -> must fail closed!
    pts2 = [(10500, -1500), (13500, -1500), (13500, 1500), (10500, 1500), (10500, -1500)]
    msp.add_lwpolyline(pts2, close=False, dxfattribs={"layer": "层1505"})
    msp.add_text("DJ-1", height=250.0, dxfattribs={"layer": "层1530", "insert": (12100, 100)})
    msp.add_text("-2.450", height=250.0, dxfattribs={"layer": "层1530", "insert": (12100, -400)})
    msp.add_text("-2.950", height=250.0, dxfattribs={"layer": "层1530", "insert": (12100, 500)})

    _add_detail_section(msp, 40000.0, 0.0, "DJ-1", "1:50", 48200.0, 24000.0, "-2.950", "-2.000")
    struct_info = {
        "foundation_plans": [{
            "view_id": "ST-03",
            "titles": ["基础平面布置图"],
            "bbox_mm": [-5000.0, -5000.0, 18000.0, 5000.0],
            "frame": {"transform_2d": _IDENT},
        }],
        "foundation_top_z_mm": -1850.0,
    }
    fts = _extract_footings_from_struct(doc, struct_info, "F1", "首层", 0.0, 120.0)
    assert len(fts) == 2
    for f in fts:
        # Both contradict/conflict with DJ-1 (-2950..-2000) -> neither pulled down to -2950!
        assert f["z_top_mm"] == pytest.approx(-1850.0)
        assert f["z_bottom_mm"] == pytest.approx(-2450.0)


def test_ambiguous_section_cell_poisons_mark_and_insert_wrapped_detail_works():
    # Cell 1 for DJ-5 has conflicting elev pairs; Cell 2 for DJ-5 is clean -> DJ-5 must be poisoned & dropped
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    _add_detail_section(msp, 10000.0, 0.0, "DJ-5", "1:50", 14000.0, 5000.0, "-2.950", "-2.000")
    msp.add_text("-2.450", height=250.0, dxfattribs={"layer": "ELEV_LY", "insert": (16000.0, 5000.0)})
    msp.add_text("-1.850", height=250.0, dxfattribs={"layer": "ELEV_LY", "insert": (16000.0, 7000.0)})
    _add_detail_section(msp, 35000.0, 0.0, "DJ-5", "1:50", 39000.0, 5000.0, "-2.950", "-2.000")
    details = _parse_footing_section_details(doc)
    assert "DJ5" not in details

    # Wrapped INSERT sheet containing a clean footing detail section
    doc_ins = ezdxf.new("R2010")
    blk = doc_ins.blocks.new("ST_DETAIL_WRAP")
    _add_detail_section(blk, 10000.0, 0.0, "DJ-6", "1:30", 14000.0, 5000.0, "-2.100", "-1.400")
    doc_ins.modelspace().add_blockref("ST_DETAIL_WRAP", (0.0, 0.0))
    det_ins = _parse_footing_section_details(doc_ins)
    assert "DJ6" in det_ins
    assert det_ins["DJ6"]["thickness_mm"] == pytest.approx(700.0)


def test_classify_foundation_gap_tie_beams_non_spatial_sunken_bath_and_custom_storey():
    smap = _storey_map_f1_f2()

    # 1. 基础梁/承台梁 layer + stray label excluded from undetected_footing
    doc_gb = ezdxf.new("R2010")
    doc_gb.modelspace().add_lwpolyline([(0, 0), (5000, 0), (5000, 400), (0, 400)], close=True, dxfattribs={"layer": "基础梁"})
    doc_gb.modelspace().add_text("基础梁", height=250.0, dxfattribs={"layer": "TEXT", "insert": (500, 200)})
    assert classify_foundation_gap(doc_gb, {}, [], smap)["diagnosis"] == "missing_in_dxf"

    # 2. Stray line on 基础 far away (>100m) from unrelated CT1 label -> missing_in_dxf (no spatial pair)
    doc_far = ezdxf.new("R2010")
    doc_far.modelspace().add_line((0, 0), (1000, 0), dxfattribs={"layer": "基础"})
    doc_far.modelspace().add_text("CT1", height=250.0, dxfattribs={"layer": "TEXT", "insert": (200000, 200000)})
    res_far = classify_foundation_gap(doc_far, {}, [], smap)
    assert res_far["diagnosis"] == "missing_in_dxf"
    assert "dxf_footing_layer_and_label_not_spatially_colocated" in res_far["evidence"]["notes"]

    # 3. Legitimately sunken ground-floor bathroom slab (-300mm) must NOT trigger false_alarm_checker
    bath_slab = _make_footing(
        "S-F1-BATH", "F1", -420.0, -300.0, ifc_class="IfcSlab", predefined_type="FLOOR", source_type="slab_drop"
    )
    assert classify_foundation_gap(ezdxf.new("R2010"), {}, [bath_slab], smap)["diagnosis"] == "missing_in_dxf"

    # 4. Custom storey IDs use elevation comparison instead of false wrong_storey_assignment
    custom_map = {
        "L0": {"storey_name": "底层", "z_bottom_mm": 0.0, "z_top_mm": 4000.0},
        "L1": {"storey_name": "上层", "z_bottom_mm": 4000.0, "z_top_mm": 8000.0},
    }
    ft_l0 = _make_footing("FT-L0", "L0", -1500.0, -900.0)
    assert classify_foundation_gap(ezdxf.new("R2010"), {}, [ft_l0], custom_map)["diagnosis"] == "supported"
