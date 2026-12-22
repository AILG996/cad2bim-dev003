# -*- coding: utf-8 -*-
"""P0 反幻觉治理纯合成单元测试（零依赖真实题包与 reference.ifc）。"""

from __future__ import annotations

import ezdxf
import pytest

from cad2bim.adapters.codex_bridge import (
    EVIDENCE_TIER_T1,
    EVIDENCE_TIER_T2,
    EVIDENCE_TIER_T3,
    apply_evidence_policy,
    audit_batch_with_p08,
    normalize_provenance_for_p08,
)
from cad2bim.exceptions import InvalidGeometryError
from cad2bim.geo.grid_aligner import align_floor_view, verify_frame_alignment_p07
from cad2bim.pipeline_v01 import _resolve_storey_elevations
from cad2bim.views.dxf_utils import iter_filtered_entities
from cad2bim.views.plan_splitter import detect_floor_plan_views
from cad2bim.views.struct_splitter import detect_and_align_struct_views


def test_normalize_provenance_no_wash_away_and_real_p08_audit():
    """验证取消洗白后：缺失句柄绝不伪造为 NONE/None，缺 file/confidence 不填默认值，P08 如实拒收。"""
    storeys = [
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0},
        {"storey_id": "F2", "storey_name": "二层", "elevation_mm": 3900.0},
    ]
    elements = [
        # 1. 正常 T1 显式墙
        {
            "element_id": "W-OK",
            "category": "wall",
            "ifc_class": "IfcWall",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": [[0, 0], [3000, 0], [3000, 200], [0, 200]],
            "z_bottom_mm": 0.0,
            "z_top_mm": 3900.0,
            "provenance": {
                "file": "architecture.dxf",
                "view_id": "F1",
                "handles": ["A1B2"],
                "source_type": "computed_double_line",
            },
            "confidence": 0.7,
        },
        # 2. 缺句柄 + 缺 file + 缺 confidence 的柱（旧版会被洗白为 handle="NONE", file="architecture.dxf", confidence=0.7）
        {
            "element_id": "C-NO-SRC",
            "category": "column",
            "ifc_class": "IfcColumn",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": [[0, 0], [400, 0], [400, 400], [0, 400]],
            "z_bottom_mm": 0.0,
            "z_top_mm": 3900.0,
            "provenance": {
                "handles": [None, "NONE", "polygonized"],
                "source_type": "column_contour",
            },
        },
        # 3. 无句柄启发式自动独基（T3）
        {
            "element_id": "FT-AUTO",
            "category": "slab",
            "ifc_class": "IfcFooting",
            "predefined_type": "PAD_FOOTING",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": [[-500, -500], [1000, -500], [1000, 1000], [-500, 1000]],
            "z_bottom_mm": -1550.0,
            "z_top_mm": -800.0,
            "provenance": {
                "file": "structure.dxf",
                "view_id": "F1",
                "source_type": "column_pad_footing_auto",
            },
            "confidence": 0.55,
        },
    ]

    normalize_provenance_for_p08(elements)

    w_ok, c_bad, ft_auto = elements
    assert w_ok["provenance"]["handle"] == "A1B2"
    assert w_ok["evidence_tier"] == EVIDENCE_TIER_T1

    # 绝不能洗白为 NONE / None / architecture.dxf / 0.7
    assert "handle" not in c_bad["provenance"]
    assert c_bad["provenance"]["handles"] == []
    assert "file" not in c_bad["provenance"]
    assert "view_id" not in c_bad["provenance"]
    assert "confidence" not in c_bad
    assert c_bad["evidence_tier"] == EVIDENCE_TIER_T3
    assert "missing_dxf_handle" in c_bad["fallback_reasons"]
    assert "missing_source_file" in c_bad["fallback_reasons"]

    assert ft_auto["evidence_tier"] == EVIDENCE_TIER_T3
    assert "column_pad_footing_auto_heuristic" in ft_auto["fallback_reasons"]
    assert "missing_dxf_handle" in ft_auto["fallback_reasons"]
    assert any(w.startswith("fallback:") for w in ft_auto["warnings"])

    audit = audit_batch_with_p08(elements, storeys)
    assert audit["total_elements"] == 3
    assert audit["missing_handle_count"] == 2
    assert audit["missing_file_count"] == 1
    assert audit["missing_confidence_count"] == 1
    assert audit["rejected_count"] >= 2
    assert audit["tier_counts"][EVIDENCE_TIER_T1] == 1
    assert audit["tier_counts"][EVIDENCE_TIER_T3] == 2
    assert audit["fallback_reason_counts"]["column_pad_footing_auto_heuristic"] == 1
    assert audit["fallback_reason_counts"]["missing_dxf_handle"] == 2


def test_iter_filtered_entities_preserves_real_block_handles():
    """验证块展开虚拟图元保留真实 DXF handle（来自 source_of_copy）与 insert_path。"""
    doc = ezdxf.new("R2010")
    blk = doc.blocks.new(name="COL_BLK")
    poly = blk.add_lwpolyline(
        [(0, 0), (500, 0), (500, 500), (0, 500)],
        close=True,
        dxfattribs={"layer": "0"},
    )
    ins = doc.modelspace().add_blockref("COL_BLK", (2000, 3000), dxfattribs={"layer": "S_COL"})
    real_child_handle = str(poly.dxf.handle)
    real_ins_handle = str(ins.dxf.handle)

    got = [
        e for e in iter_filtered_entities(doc, lambda ly: "COL" in ly.upper(), min_hits=1)
        if e.dxftype() == "LWPOLYLINE"
    ]
    assert len(got) == 1
    ve = got[0]
    assert ve.dxf.handle is not None
    assert str(ve.dxf.handle) == real_child_handle
    assert getattr(ve, "_cad2bim_insert_path", None) == [real_ins_handle]
    assert ve.dxf.layer == "S_COL"


def test_p07_alignment_gate_rejects_mirror_and_holdout_over_10mm():
    """验证 P07 对齐硬门禁拒绝镜像反射（det(R)<0）与留出轴交点超差（>10 mm），放行合格刚体对齐。"""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # 镜像布局：X 轴 1->2 指向 +X，Y 轴 A->B 指向 -Y（左手系 det=-1）
    for x, lbl in [(0.0, "1"), (6000.0, "2")]:
        msp.add_line((x, -1000.0), (x, 10000.0), dxfattribs={"layer": "AXIS"})
        msp.add_circle((x, -1500.0), radius=400.0, dxfattribs={"layer": "AXIS"})
        msp.add_text(lbl, height=250.0, dxfattribs={"layer": "AXIS_TEXT", "insert": (x - 50, -1500)})
    for y, lbl in [(8000.0, "A"), (2000.0, "B")]:
        msp.add_line((-1000.0, y), (7000.0, y), dxfattribs={"layer": "AXIS"})
        msp.add_circle((-1500.0, y), radius=400.0, dxfattribs={"layer": "AXIS"})
        msp.add_text(lbl, height=250.0, dxfattribs={"layer": "AXIS_TEXT", "insert": (-1550, y)})

    view = {"view_id": "F1", "storey_name": "首层", "discipline": "arch", "bbox_mm": [-3000, -3000, 9000, 12000]}
    spec = {
        "origin_axes": ["1", "A"],
        "pos_x_axes": ["1", "2"],
        "pos_y_axes": ["A", "B"],
        "axis_spacings_mm": [{"from_axis": "1", "to_axis": "2", "distance_mm": 6000.0}],
    }
    with pytest.raises(InvalidGeometryError, match="镜像反射"):
        align_floor_view(doc, view, spec)

    # 留出交点残差 > 10 mm 应被 P07 门禁拒收
    ref_frame = {
        "global_x_axes_mm": {"1": 0.0, "2": 6000.0, "3": 12000.0},
        "global_y_axes_mm": {"A": 0.0, "B": 5000.0, "C": 10000.0},
    }
    bad_frame = {
        "transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "shared_axis_max_err_mm": 0.0,
        "v_axes_dxf_mm": {"1": 0.0, "2": 6000.0, "3": 12025.0},  # 25 mm 漂移
        "h_axes_dxf_mm": {"A": 0.0, "B": 5000.0, "C": 10000.0},
        "spacing_checks": [],
    }
    qc_bad = verify_frame_alignment_p07(bad_frame, reference_frame=ref_frame, max_residual_mm=10.0)
    assert qc_bad["passed"] is False
    assert any("holdout_residual_exceeded" in r for r in qc_bad["reasons"])

    # 合法 90° 旋转（det=+1）且留出残差 <= 10 mm 应通过
    good_rot_frame = {
        "transform_2d": [[0.0, -1.0, 10000.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        "shared_axis_max_err_mm": 0.0,
        "v_axes_dxf_mm": {"A": 0.0, "B": 5000.0, "C": 10000.0},
        "h_axes_dxf_mm": {"1": 10000.0, "2": 4000.0, "3": -2000.0},
        "spacing_checks": [],
    }
    qc_good = verify_frame_alignment_p07(good_rot_frame, reference_frame=ref_frame, max_residual_mm=10.0)
    assert qc_good["passed"] is True
    assert qc_good["det_r"] == 1.0
    assert qc_good["holdout_max_residual_mm"] == 0.0


def test_dual_track_levels_record_level_fallback_explicitly():
    """验证双轨标高映射：双值齐全层严格分离 arch/struct，缺值层显式标记 struct_level_fallback=True。"""
    views = [
        {"view_id": "F1", "storey_ids": ["F1"], "is_roof": False},
        {"view_id": "F2", "storey_ids": ["F2"], "is_roof": False},
        {"view_id": "F3", "storey_ids": ["F3"], "is_roof": False},
    ]
    elevs = [
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0, "kind": "arch_finish"},
        {"storey_id": "F2", "storey_name": "二层", "elevation_mm": 3900.0, "kind": "arch_finish"},
        {"storey_id": "F3", "storey_name": "三层", "elevation_mm": 7800.0, "kind": "arch_finish"},
    ]
    dual = {
        "F1": {"arch_finish_z_mm": 0.0, "struct_top_z_mm": None, "drop_mm": None, "status": "待查"},
        "F2": {"arch_finish_z_mm": 3900.0, "struct_top_z_mm": 3800.0, "drop_mm": 100.0, "status": "双值齐全"},
        "F3": {"arch_finish_z_mm": 7800.0, "struct_top_z_mm": 7700.0, "drop_mm": 100.0, "status": "双值齐全"},
    }
    _, smap = _resolve_storey_elevations(views, elevs, dual_levels=dual)
    assert smap["F1"]["struct_level_fallback"] is True
    assert smap["F1"]["struct_top_z_mm"] == 0.0
    assert smap["F2"]["struct_level_fallback"] is False
    assert smap["F2"]["arch_finish_z_mm"] == 3900.0
    assert smap["F2"]["struct_top_z_mm"] == 3800.0
    assert smap["F2"]["level_drop_mm"] == 100.0
    assert smap["F2"]["struct_next_top_z_mm"] == 7700.0


def test_evidence_policy_strict_holds_t3_and_balanced_warns():
    """验证 strict 策略拦截全部 T3_HEURISTIC 进 held；balanced 保留 T3 但强制附带显式告警。"""
    elems = [
        {
            "element_id": "W-1",
            "category": "wall",
            "ifc_class": "IfcWall",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": [[0, 0], [2000, 0], [2000, 200], [0, 200]],
            "z_bottom_mm": 0.0,
            "z_top_mm": 3900.0,
            "provenance": {"file": "architecture.dxf", "view_id": "F1", "handles": ["H1"], "source_type": "computed_double_line"},
            "confidence": 0.7,
        },
        {
            "element_id": "S-1",
            "category": "slab",
            "ifc_class": "IfcSlab",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": [[0, 0], [4000, 0], [4000, 4000], [0, 4000]],
            "z_bottom_mm": -120.0,
            "z_top_mm": 0.0,
            "provenance": {"file": "architecture.dxf", "view_id": "F1", "source_type": "wall_col_beam_envelope_slab"},
            "confidence": 0.4,
        },
        {
            "element_id": "RL-WG-1",
            "category": "railing",
            "ifc_class": "IfcRailing",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": [[0, 0], [1500, 0], [1500, 50], [0, 50]],
            "z_bottom_mm": 0.0,
            "z_top_mm": 900.0,
            "provenance": {"file": "architecture.dxf", "view_id": "F1", "handles": ["H2"], "source_type": "text_anchored_window_guardrail"},
            "confidence": 0.66,
        },
    ]
    normalize_provenance_for_p08(elems)
    assert [e["evidence_tier"] for e in elems] == [EVIDENCE_TIER_T1, EVIDENCE_TIER_T2, EVIDENCE_TIER_T3]

    bal_exp, bal_held = apply_evidence_policy(elems, policy="balanced")
    assert len(bal_exp) == 3 and len(bal_held) == 0
    assert any(w.startswith("fallback:") for w in bal_exp[2]["warnings"])

    st_exp, st_held = apply_evidence_policy(elems, policy="strict")
    assert [e["element_id"] for e in st_exp] == ["W-1", "S-1"]
    assert len(st_held) == 1
    assert st_held[0]["element_id"] == "RL-WG-1"
    assert st_held[0]["reason_code"] == "policy_strict_t3_heuristic"


def test_exclusion_keywords_skip_excluded_views():
    """验证建筑与结构分幅器应用题面排除词跳过独立构筑物图框并显式记录 held。"""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (30000, 0), (30000, 20000), (0, 20000)], close=True, dxfattribs={"layer": "TK"})
    msp.add_text("生化池一层平面图", height=500, dxfattribs={"layer": "DIM_SYMB", "insert": (10000, 3000)})
    for x in (5000, 15000, 25000):
        msp.add_line((x, 4000), (x, 16000), dxfattribs={"layer": "AXIS"})
    for y in (5000, 15000):
        msp.add_line((3000, y), (27000, y), dxfattribs={"layer": "AXIS"})

    arch_excl: list[dict] = []
    views = detect_floor_plan_views(doc, exclusion_keywords=["生化池"], excluded_out=arch_excl)
    assert views == []
    assert len(arch_excl) == 1
    assert arch_excl[0]["reason_code"] == "excluded_by_spec"

    s_doc = ezdxf.new("R2010")
    smsp = s_doc.modelspace()
    smsp.add_lwpolyline([(0, 0), (30000, 0), (30000, 20000), (0, 20000)], close=True, dxfattribs={"layer": "TK"})
    smsp.add_text("生化池基础平面图", height=500, dxfattribs={"layer": "DIM_SYMB", "insert": (10000, 3000)})
    for x in (5000, 15000, 25000):
        smsp.add_line((x, 4000), (x, 16000), dxfattribs={"layer": "AXIS"})
    for y in (5000, 15000):
        smsp.add_line((3000, y), (27000, y), dxfattribs={"layer": "AXIS"})
    for i in range(5):
        smsp.add_lwpolyline(
            [(6000 + i * 2000, 6000), (7500 + i * 2000, 6000), (7500 + i * 2000, 7500), (6000 + i * 2000, 7500)],
            close=True,
            dxfattribs={"layer": "S_FOUN"},
        )
    sinfo = detect_and_align_struct_views(
        s_doc,
        None,
        [{"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0}],
        {"origin_axes": ["1", "A"], "pos_x_axes": ["1", "2"], "pos_y_axes": ["A", "B"], "axis_spacings_mm": []},
        exclusion_keywords=["生化池"],
    )
    assert sinfo["foundation_plans"] == []
    assert any(h["reason_code"] == "excluded_by_spec" for h in sinfo["held_views"])


def test_p07_alignment_gate_expansion_joint_single_outlier_vs_multi_drift():
    """验证 P07 对齐门禁：5x4 轴网单根变形缝偏移轴放行并告警，多轴偏移或小轴网漂移硬拒收。"""
    ref_5x4 = {
        "global_x_axes_mm": {"1": 0.0, "2": 6000.0, "3": 12000.0, "4": 18000.0, "5": 24000.0},
        "global_y_axes_mm": {"A": 0.0, "B": 5000.0, "C": 10000.0, "D": 15000.0},
    }
    single_outlier_frame = {
        "transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "shared_axis_max_err_mm": 0.0,
        "v_axes_dxf_mm": {"1": 0.0, "2": 6000.0, "3": 12000.0, "4": 18000.0, "5": 24000.0},
        "h_axes_dxf_mm": {"A": 0.0, "B": 5000.0, "C": 10000.0, "D": 15400.0},  # 仅 D 轴偏 400 mm
        "spacing_checks": [],
    }
    qc_ok = verify_frame_alignment_p07(single_outlier_frame, reference_frame=ref_5x4, max_residual_mm=10.0)
    assert qc_ok["passed"] is True
    assert qc_ok["outlier_axes"] == {"x": [], "y": ["D"]}
    assert qc_ok["holdout_max_residual_mm"] == 0.0

    # 2 根 Y 轴偏移 -> 硬拒收
    multi_drift_frame = {
        "transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "shared_axis_max_err_mm": 0.0,
        "v_axes_dxf_mm": {"1": 0.0, "2": 6000.0, "3": 12000.0, "4": 18000.0, "5": 24000.0},
        "h_axes_dxf_mm": {"A": 0.0, "B": 5000.0, "C": 10200.0, "D": 15400.0},
        "spacing_checks": [],
    }
    qc_multi_bad = verify_frame_alignment_p07(multi_drift_frame, reference_frame=ref_5x4, max_residual_mm=10.0)
    assert qc_multi_bad["passed"] is False
    assert any("holdout_residual_exceeded" in r for r in qc_multi_bad["reasons"])


def test_struct_fill_to_arch_note_preserves_raw_struct_z():
    """验证结构总说明含‘结构标高与建筑不符’时，有效结构标高抬平至完成面且保留 raw_struct_top_z_mm 供审计。"""
    views = [
        {"view_id": "F1", "storey_ids": ["F1"], "is_roof": False},
        {"view_id": "F2", "storey_ids": ["F2"], "is_roof": False},
    ]
    elevs = [
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0, "kind": "arch_finish"},
        {"storey_id": "F2", "storey_name": "二层", "elevation_mm": 3900.0, "kind": "arch_finish"},
    ]
    dual = {
        "F1": {"arch_finish_z_mm": 0.0, "struct_top_z_mm": None, "drop_mm": None, "status": "待查"},
        "F2": {"arch_finish_z_mm": 3900.0, "struct_top_z_mm": 3800.0, "drop_mm": 100.0, "status": "双值齐全"},
    }
    _, smap = _resolve_storey_elevations(views, elevs, dual_levels=dual, struct_fill_to_arch=True)
    assert smap["F2"]["raw_struct_top_z_mm"] == 3800.0
    assert smap["F2"]["struct_top_z_mm"] == 3900.0
    assert smap["F2"]["struct_fill_to_arch_applied"] is True
    assert smap["F2"]["struct_level_fallback"] is False



# ---------------------------------------------------------------------------
# Stage P1：主体结构构件去幻觉（基础 / 坡屋面 / 柱 / 梁 / 板）纯合成测试
# ---------------------------------------------------------------------------

_IDENT = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _p1_walls_cols_elev():
    walls = {
        "F1": [
            {"profile_mm": [[0, 0], [10000, 0], [10000, 200], [0, 200]]},
            {"profile_mm": [[0, 6000], [10000, 6000], [10000, 6200], [0, 6200]]},
        ],
        "F2": [
            {"profile_mm": [[0, 0], [10000, 0], [10000, 200], [0, 200]]},
            {"profile_mm": [[0, 6000], [10000, 6000], [10000, 6200], [0, 6200]]},
        ],
    }
    cols = {"F1": [{"profile_mm": [[0, 0], [500, 0], [500, 500], [0, 500]]}]}
    elev_map = {
        "F1": {"storey_id": "F1", "storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 3600.0},
        "F2": {"storey_id": "F2", "storey_name": "二层", "z_bottom_mm": 3600.0, "z_top_mm": 7200.0, "add_top_cap_slab": True},
    }
    return walls, cols, elev_map


def test_p1_auto_pad_footing_disabled_goes_held_not_fabricated():
    """无真实基础图元时，禁用的“按柱外扩独基”不得凭空造件，必须转入 held（missing_foundation_geometry）。"""
    from cad2bim.elements.slab_detector import build_approx_slabs_from_walls

    walls, cols, elev_map = _p1_walls_cols_elev()
    sinfo = {"is_raft_foundation": False, "foundation_top_z_mm": -1200.0}

    held: list[dict] = []
    slabs = build_approx_slabs_from_walls(
        walls, elev_map, columns_by_storey=cols, struct_info=sinfo,
        allow_auto_pad_footing=False, held_out=held,
    )
    assert [s for s in slabs if s.get("ifc_class") == "IfcFooting"] == []
    codes = [h["reason_code"] for h in held]
    assert "missing_foundation_geometry" in codes
    h0 = next(h for h in held if h["reason_code"] == "missing_foundation_geometry")
    assert h0["category"] == "slab" and h0["evidence_summary"]["auto_pad_footing"] == "disabled"

    # 显式开启仍可生成，但必须被标记为 T3 + column_pad_footing_auto_heuristic
    slabs_on = build_approx_slabs_from_walls(
        walls, elev_map, columns_by_storey=cols, struct_info=sinfo, allow_auto_pad_footing=True,
    )
    pads = [s for s in slabs_on if s.get("ifc_class") == "IfcFooting"]
    assert len(pads) == 1
    normalize_provenance_for_p08(pads)
    assert pads[0]["evidence_tier"] == EVIDENCE_TIER_T3
    assert "column_pad_footing_auto_heuristic" in pads[0]["fallback_reasons"]


def _foundation_doc(inner_pts):
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (3000, 0), (3000, 3000), (0, 3000)], close=True, dxfattribs={"layer": "S_FOUNDATION"})
    msp.add_lwpolyline(inner_pts, close=True, dxfattribs={"layer": "S_FOUNDATION"})
    sinfo = {
        "foundation_plans": [
            {"view_id": "ST-F", "titles": ["基础平面布置图"], "bbox_mm": [-500, -500, 4000, 4000], "frame": {"transform_2d": _IDENT}},
        ],
    }
    return doc, sinfo


def test_p1_stepped_foundation_bottom_up_and_containment():
    """分阶基础：上阶包含于下阶则自下而上累计且无体积重叠；上阶越出下阶则 held。"""
    from cad2bim.elements.slab_detector import _extract_footings_from_struct

    doc, sinfo = _foundation_doc([(750, 750), (2250, 750), (2250, 2250), (750, 2250)])
    held: list[dict] = []
    fts = _extract_footings_from_struct(doc, sinfo, "F1", "首层", 0.0, 120.0, held_out=held)
    assert len(fts) == 2 and not held
    lo, up = sorted(fts, key=lambda f: f["z_bottom_mm"])
    assert up["z_bottom_mm"] == pytest.approx(lo["z_top_mm"])  # 自下而上累计、无重叠
    assert lo["provenance"]["step_level"] == 0 and up["provenance"]["step_level"] == 1
    assert all(f["provenance"]["source_type"] == "struct_stepped_foundation" for f in fts)
    assert all("foundation_step_height_equal_split" in f["fallback_reasons"] for f in fts)
    normalize_provenance_for_p08(fts)
    assert all(f["evidence_tier"] == EVIDENCE_TIER_T2 for f in fts)  # 需要真实句柄 + 嵌套轮廓约束

    # 上阶越出下阶：偏移 1500 mm，重叠 > 50% 但不包含
    doc2, sinfo2 = _foundation_doc([(1500, 750), (3300, 750), (3300, 2250), (1500, 2250)])
    held2: list[dict] = []
    fts2 = _extract_footings_from_struct(doc2, sinfo2, "F1", "首层", 0.0, 120.0, held_out=held2)
    assert len(fts2) == 1
    assert [h["reason_code"] for h in held2] == ["foundation_step_not_contained"]


def _hip_roof():
    lines = [
        ((0.0, 0.0), (12000.0, 0.0)), ((12000.0, 0.0), (12000.0, 8000.0)),
        ((12000.0, 8000.0), (0.0, 8000.0)), ((0.0, 8000.0), (0.0, 0.0)),
        ((4000.0, 4000.0), (8000.0, 4000.0)),
        ((0.0, 0.0), (4000.0, 4000.0)), ((0.0, 8000.0), (4000.0, 4000.0)),
        ((12000.0, 0.0), (8000.0, 4000.0)), ((12000.0, 8000.0), (8000.0, 4000.0)),
    ]
    return lines


def test_p1_pitched_roof_strict_accepts_valid_and_holds_invalid():
    """坡屋面强约束：合法四坡通过；控制点残差超差 / 悬挂棱线 / 无控制点坡度 => held，而非 Delaunay 假面。"""
    from cad2bim.elements.slab_detector import build_approx_slabs_from_walls, build_pitched_roof_from_facets

    spots_ok = [(6000.0, 4000.0, 12100.0), (0.0, 0.0, 10500.0), (12000.0, 8000.0, 10500.0)]
    held: list[dict] = []
    ok = build_pitched_roof_from_facets(_hip_roof(), spots_ok, "ATTIC", "屋顶", 10500.0, strict=True, held_out=held)
    assert len(ok) == 4 and not held
    assert ok[0]["provenance"]["roof_control_residual_mm"] <= 1.0

    bad_spot = spots_ok + [(1000.0, 4000.0, 11500.0)]  # 西坡面应为 10900，残差 600 mm
    held2: list[dict] = []
    assert build_pitched_roof_from_facets(_hip_roof(), bad_spot, "ATTIC", "屋顶", 10500.0, strict=True, held_out=held2) == []
    assert held2[0]["reason_code"] == "pitched_roof_geometry_invalid"
    assert any("control_point_slope_residual" in s for s in held2[0]["evidence_summary"]["issues"])

    held3: list[dict] = []
    dangling = _hip_roof() + [((2000.0, 7000.0), (2000.0, 7900.0))]  # 悬挂端点
    out3 = build_pitched_roof_from_facets(dangling, spots_ok, "ATTIC", "屋顶", 10500.0, strict=True, held_out=held3)
    assert out3 == [] and any("ridge_network_not_closed" in s for s in held3[0]["evidence_summary"]["issues"])

    held4: list[dict] = []
    assert build_pitched_roof_from_facets(_hip_roof(), [], "ATTIC", "屋顶", 10500.0, strict=True, held_out=held4) == []
    assert "slope_default_no_control_points" in held4[0]["evidence_summary"]["issues"]

    # 无矢量骨架且禁用 Delaunay：不得退化为假面，必须 held
    walls, cols, elev_map = _p1_walls_cols_elev()
    held5: list[dict] = []
    slabs = build_approx_slabs_from_walls(
        walls, elev_map, columns_by_storey=cols, is_pitched_roof=True, roof_lines_mm=[],
        roof_spot_pts_mm=[(1000, 1000, 12000), (2000, 2000, 12200), (3000, 1000, 12100), (4000, 3000, 12300)],
        top_eave_z_mm=7200.0, allow_delaunay_fallback=False, strict_pitched_roof=True, held_out=held5,
    )
    assert not any(s.get("provenance", {}).get("source_type") == "delaunay_pitched_roof" for s in slabs)
    assert any(h["reason_code"] == "pitched_roof_skeleton_missing" for h in held5)


def test_p1_column_plan_without_storey_mapping_is_held_not_broadcast():
    """柱图楼层归属缺失时，不再广播到所有地上层，转入 held。"""
    from cad2bim.elements.column_detector import detect_columns_from_struct

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    for cx in (2000.0, 6000.0, 2000.0, 6000.0):
        pass
    for cx, cy in ((2000.0, 2000.0), (6000.0, 2000.0), (2000.0, 6000.0), (6000.0, 6000.0)):
        msp.add_lwpolyline(
            [(cx - 300, cy - 300), (cx + 300, cy - 300), (cx + 300, cy + 300), (cx - 300, cy + 300)],
            close=True, dxfattribs={"layer": "S_CL"},
        )
    struct_info = {"column_plans": [{
        "view_id": "ST-COL", "bbox_mm": [0, 0, 10000, 10000], "frame": {"transform_2d": _IDENT},
        "titles": ["柱平面布置图"], "target_storey_ids": [], "is_dedicated_col_plan": True,
    }]}
    elev_map = {
        "F1": {"storey_id": "F1", "storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 4000.0},
        "F2": {"storey_id": "F2", "storey_name": "二层", "z_bottom_mm": 4000.0, "z_top_mm": 8000.0},
    }
    held: list[dict] = []
    res = detect_columns_from_struct(doc, struct_info, elev_map, {}, held_out=held)
    assert res == {}
    assert held and held[0]["reason_code"] == "column_plan_storey_unresolved"
    assert held[0]["evidence_summary"]["candidate_column_count"] == 4


def test_p1_vertical_column_fill_negative_evidence_blocks_stairwell_and_transfer_beam():
    """竖向补柱：命中楼梯井 / 转换梁负证据时禁止补柱并 held；无负证据时补柱为 T3 vertical_continuity_fill。"""
    from shapely.geometry import Polygon

    from cad2bim.elements.column_detector import fill_vertical_column_gaps

    elev_map = {
        "F1": {"storey_id": "F1", "storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 4000.0},
        "F2": {"storey_id": "F2", "storey_name": "二层", "z_bottom_mm": 4000.0, "z_top_mm": 8000.0},
        "F3": {"storey_id": "F3", "storey_name": "三层", "z_bottom_mm": 8000.0, "z_top_mm": 12000.0},
    }
    prof = [[1000.0, 2000.0], [1500.0, 2000.0], [1500.0, 2500.0], [1000.0, 2500.0]]

    def _mk():
        return {
            "F1": [{"element_id": "C1", "storey_id": "F1", "profile_mm": prof, "z_bottom_mm": 0.0, "z_top_mm": 4000.0, "category": "column", "confidence": 0.7, "provenance": {"file": "structure.dxf", "handles": ["A1"], "source_type": "column_contour"}}],
            "F2": [],
            "F3": [{"element_id": "C3", "storey_id": "F3", "profile_mm": prof, "z_bottom_mm": 8000.0, "z_top_mm": 12000.0, "category": "column", "confidence": 0.7, "provenance": {"file": "structure.dxf", "handles": ["A3"], "source_type": "column_contour"}}],
        }

    for code in ("stairwell", "transfer_beam"):
        cols = _mk()
        held: list[dict] = []
        zone = Polygon([(500, 1500), (2500, 1500), (2500, 3000), (500, 3000)])
        n = fill_vertical_column_gaps(cols, elev_map, negative_zones_by_storey={"F2": [(zone, code)]}, held_out=held)
        assert n == 0 and cols["F2"] == []
        assert held[0]["reason_code"] == f"vertical_fill_blocked_{code}" and held[0]["storey_id"] == "F2"

    cols = _mk()
    assert fill_vertical_column_gaps(cols, elev_map) == 1
    normalize_provenance_for_p08(cols["F2"])
    filled = cols["F2"][0]
    assert filled["evidence_tier"] == EVIDENCE_TIER_T3 and "vertical_continuity_fill" in filled["fallback_reasons"]
    kept, held_p = apply_evidence_policy(cols["F2"], policy="strict")
    assert kept == [] and held_p[0]["reason_code"] == "policy_strict_t3_heuristic"


def test_p1_beam_label_strict_matching_and_same_mark_lookup():
    """梁标注收紧：宽差 > 30 mm / 垂距 > 600 mm 不再乱配；仅有编号文字时按同编号集中标注回查（T2）。"""
    from cad2bim.elements.beam_detector import build_mark_section_table, match_beam_section

    cl = [[0.0, 0.0], [6000.0, 0.0]]

    def _ann(central=(), marks=(), bare=()):
        return {"central": list(central), "marks": list(marks), "bare": list(bare)}

    def _central(x, y, b, h, key="KL1(3)"):
        return {"x": x, "y": y, "b_mm": b, "h_mm": h, "mark_key": key, "mark_base": key.split("(")[0], "raw_text": f"{key} {int(b)}x{int(h)}"}

    # 旧版 ±80 mm 宽差会错配 300 宽标注到 250 宽梁；现在拒绝
    assert match_beam_section(cl, 250.0, _ann(central=[_central(3000, 200, 300.0, 700.0)])) is None
    # 旧版允许 1800 mm 垂距；现在拒绝
    assert match_beam_section(cl, 250.0, _ann(central=[_central(3000, 1500, 250.0, 600.0)])) is None
    hit = match_beam_section(cl, 250.0, _ann(central=[_central(3000, 300, 250.0, 600.0)]))
    assert hit["source"] == "direct_label" and hit["h_mm"] == 600.0

    # 原位变截面（无编号 BxH）优先于集中标注
    bare = {"x": 3000.0, "y": 100.0, "b_mm": 250.0, "h_mm": 500.0, "raw_text": "250x500"}
    hit2 = match_beam_section(cl, 250.0, _ann(central=[_central(3000, 300, 250.0, 600.0)], bare=[bare]))
    assert hit2["source"] == "local_span_section" and hit2["h_mm"] == 500.0

    # 同编号回查：本跨仅有编号文字，另一处有集中标注
    far_central = _central(50000.0, 50000.0, 250.0, 650.0, key="KL2(3)")
    mark = {"x": 2500.0, "y": 250.0, "mark_key": "KL2(3)", "mark_base": "KL2", "raw_text": "KL2(3)"}
    ann = _ann(central=[far_central], marks=[mark])
    hit3 = match_beam_section(cl, 250.0, ann, build_mark_section_table(ann["central"]))
    assert hit3["source"] == "same_mark_lookup" and hit3["h_mm"] == 650.0
    # 同编号存在互相冲突的截面 => 不猜测
    ann_conf = _ann(central=[far_central, _central(60000.0, 60000.0, 250.0, 700.0, key="KL2(3)")], marks=[mark])
    assert match_beam_section(cl, 250.0, ann_conf, build_mark_section_table(ann_conf["central"])) is None

    beam = {
        "element_id": "B1", "category": "beam", "storey_id": "F1", "geometry_type": "vertical_extrusion",
        "profile_mm": [[0, -125], [6000, -125], [6000, 125], [0, 125]], "z_bottom_mm": 3000.0, "z_top_mm": 3650.0,
        "confidence": 0.66,
        "provenance": {
            "file": "structure.dxf", "handles": ["AB12"], "source_type": "struct_double_line_beam",
            "label": hit3["label"], "label_source": "same_mark_lookup",
        },
    }
    normalize_provenance_for_p08([beam])
    assert beam["evidence_tier"] == EVIDENCE_TIER_T2
    assert "beam_height_same_mark_lookup" in beam["fallback_reasons"]
    assert "beam_height_fallback" not in beam["fallback_reasons"]


def test_p1_slab_polygonize_beam_column_vs_envelope_fallback():
    """板：有 ≥8 根梁网闭合时走 polygonize（T2）；无梁时降级外包络并标 T3 slab_envelope_fallback。"""
    from cad2bim.elements.slab_detector import build_approx_slabs_from_walls

    def _rect(x0, y0, x1, y1):
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

    beams = []
    for y in (0.0, 5000.0, 10000.0):
        for (xa, xb) in ((0.0, 5000.0), (5000.0, 10000.0)):
            beams.append({"profile_mm": _rect(xa, y - 125, xb, y + 125)})
    for x in (0.0, 5000.0, 10000.0):
        for (ya, yb) in ((0.0, 5000.0), (5000.0, 10000.0)):
            beams.append({"profile_mm": _rect(x - 125, ya, x + 125, yb)})
    elev_map = {"F1": {"storey_id": "F1", "storey_name": "首层", "z_bottom_mm": 0.0, "z_top_mm": 3600.0}}

    slabs = build_approx_slabs_from_walls({"F1": []}, elev_map, beams_by_storey={"F1": beams})
    fl = [s for s in slabs if s["element_id"].startswith("S-F1-FLOOR")]
    assert len(fl) == 1 and fl[0]["provenance"]["source_type"] == "beam_col_polygonize_slab"
    assert fl[0]["provenance"]["polygonize"]["closure_ratio"] >= 0.5
    normalize_provenance_for_p08(fl)
    assert fl[0]["evidence_tier"] == EVIDENCE_TIER_T2 and "slab_envelope_fallback" not in fl[0]["fallback_reasons"]

    walls_only = {"F1": [{"profile_mm": _rect(0, 0, 10000, 200)}, {"profile_mm": _rect(0, 9800, 10000, 10000)},
                         {"profile_mm": _rect(0, 0, 200, 10000)}, {"profile_mm": _rect(9800, 0, 10000, 10000)}]}
    slabs2 = build_approx_slabs_from_walls(walls_only, elev_map)
    fl2 = [s for s in slabs2 if s["element_id"].startswith("S-F1-FLOOR")]
    assert len(fl2) == 1 and "slab_envelope_fallback" in fl2[0]["fallback_reasons"]
    normalize_provenance_for_p08(fl2)
    assert fl2[0]["evidence_tier"] == EVIDENCE_TIER_T3
    kept, held = apply_evidence_policy(fl2, policy="strict")
    assert kept == [] and held[0]["reason_code"] == "policy_strict_t3_heuristic"
