# -*- coding: utf-8 -*-
"""
Wave 1 regression tests for Antigravity AI-assisted self-correction foundation:
1. Field-level opening evidence (`field_evidence`) separating table dims (T1) from default 900 mm sill (T3);
2. Validator fixes: `SLAB_LEVEL_MISMATCH` respecting `struct_fill_to_arch_applied` and
   `BEAM_SPAN_COUNT_MISMATCH` using real column/wall support projection + cantilever support (`KL3(2A)`);
3. Symmetric coverage checklist (`build_coverage_checklist`) detecting `MISSING_STOREY`,
   `MISSING_CATEGORY`, and `HIGH_DEFAULT_SILL_CLUSTER`;
4. Strict `(storey_id, mark, orientation, enclosure_side)` opening group boundaries, ledger
   `OPENING_SILL_DEFAULT` queueing, and `002` weak `door_head_align` auto-apply guard;
5. Structured local requery bundle (`build_opening_requery_bundle`) with zero PNG overhead by default.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import ezdxf

from cad2bim.agent.ledger import (
    RelationLedger,
    build_opening_group_key,
    is_opening_default_sill,
)
from cad2bim.agent.validators import (
    build_coverage_checklist,
    validate_c_3d,
    validate_c_anno,
)
from cad2bim.agent.vector_cropper import (
    build_opening_requery_bundle,
    collect_opening_sill_candidates,
)
from cad2bim.elements.opening_detector import (
    detect_openings_in_view,
    infer_opening_dims,
)


def _rect_profile(cx: float, cy: float, w: float, d: float) -> list[list[float]]:
    hw, hd = 0.5 * w, 0.5 * d
    return [
        [cx - hw, cy - hd],
        [cx + hw, cy - hd],
        [cx + hw, cy + hd],
        [cx - hw, cy + hd],
        [cx - hw, cy - hd],
    ]


# ---------------------------------------------------------------------------
# Test 1: Field-level evidence separates table dims (T1) from default sill (T3)
# ---------------------------------------------------------------------------

def test_opening_field_evidence_separates_table_dims_from_default_sill():
    """
    A window whose width & height come from the opening schedule (without a sill column)
    MUST mark width_mm/height_mm as T1/verified, while sill_height_mm MUST be T3/unknown_default
    (NEVER conflated into whole-window T1).
    """
    schedule = {
        "C1518": {"code": "C1518", "kind": "window", "width_mm": 1500.0, "height_mm": 1800.0},
        "C1215": {
            "code": "C1215",
            "kind": "window",
            "width_mm": 1200.0,
            "height_mm": 1500.0,
            "sill_mm": 1050.0,
        },
        "M0921": {"code": "M0921", "kind": "door", "width_mm": 900.0, "height_mm": 2100.0},
    }

    # Direct check on infer_opening_dims
    dims_default_sill = infer_opening_dims("C1518", schedule, "window", 1500.0, 3600.0)
    assert dims_default_sill["dim_source"] == "schedule"
    assert dims_default_sill["sill_mm"] == 900.0
    assert "opening_sill_default_900" in dims_default_sill["fallback_reasons"]
    assert dims_default_sill["sill_source"] == "default_900"
    assert dims_default_sill["sill_tier"] == "T3"
    assert dims_default_sill["sill_status"] == "unknown_default"

    # End-to-end check through detect_openings_in_view on an in-memory DXF
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    blk_w1 = doc.blocks.new("WIN_C1518")
    blk_w1.add_lwpolyline(
        [(-750.0, -30.0), (750.0, -30.0), (750.0, 30.0), (-750.0, 30.0)],
        close=True,
        dxfattribs={"layer": "WINDOW"},
    )
    blk_w2 = doc.blocks.new("WIN_C1215")
    blk_w2.add_lwpolyline(
        [(-600.0, -30.0), (600.0, -30.0), (600.0, 30.0), (-600.0, 30.0)],
        close=True,
        dxfattribs={"layer": "WINDOW"},
    )
    blk_d = doc.blocks.new("DOOR_M0921")
    blk_d.add_lwpolyline(
        [(-450.0, -30.0), (450.0, -30.0), (450.0, 30.0), (-450.0, 30.0)],
        close=True,
        dxfattribs={"layer": "DOOR"},
    )

    msp.add_blockref("WIN_C1518", (2500.0, 0.0), dxfattribs={"layer": "WINDOW"})
    msp.add_text("C1518", height=200.0, dxfattribs={"layer": "WINDOW_TEXT", "insert": (2500.0, -300.0)})

    msp.add_blockref("WIN_C1215", (5500.0, 0.0), dxfattribs={"layer": "WINDOW"})
    msp.add_text("C1215", height=200.0, dxfattribs={"layer": "WINDOW_TEXT", "insert": (5500.0, -300.0)})

    msp.add_blockref("DOOR_M0921", (8500.0, 0.0), dxfattribs={"layer": "DOOR"})
    msp.add_text("M0921", height=200.0, dxfattribs={"layer": "WINDOW_TEXT", "insert": (8500.0, -300.0)})

    walls = [
        {
            "element_id": "W-F1-001",
            "category": "wall",
            "storey_id": "F1",
            "centerline_mm": [[0.0, 0.0], [10000.0, 0.0]],
            "thickness_mm": 200.0,
            "profile_mm": _rect_profile(5000.0, 0.0, 10000.0, 200.0),
            "provenance": {"handles": ["HW01"]},
        }
    ]
    view = {"view_id": "F1", "storey_name": "首层", "bbox_mm": [-1000.0, -2000.0, 12000.0, 2000.0]}
    frame = {"view_id": "F1", "transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}

    openings, _curtains = detect_openings_in_view(
        doc, view, frame, walls, z_bottom_mm=0.0, z_top_mm=3600.0, schedule=schedule
    )
    by_code = {o["provenance"]["code"]: o for o in openings}
    assert {"C1518", "C1215", "M0921"} <= set(by_code.keys())

    # 1a. C1518: width/height from schedule (T1/verified), sill default 900 (T3/unknown_default)
    w_def = by_code["C1518"]
    prov_def = w_def["provenance"]
    assert prov_def["source_type"] == "insert_block"
    assert prov_def["dim_source"] == "schedule"
    assert "opening_sill_default_900" in prov_def["fallback_reasons"]

    fe_def = prov_def["field_evidence"]
    assert fe_def["position"]["tier"] == "T1"
    assert fe_def["width_mm"]["tier"] == "T1"
    assert fe_def["width_mm"]["status"] == "verified"
    assert fe_def["width_mm"]["source"] == "opening_schedule"
    assert fe_def["height_mm"]["tier"] == "T1"
    assert fe_def["height_mm"]["status"] == "verified"
    assert fe_def["height_mm"]["source"] == "opening_schedule"

    assert fe_def["sill_height_mm"]["value"] == 900.0
    assert fe_def["sill_height_mm"]["source"] == "default_900"
    assert fe_def["sill_height_mm"]["tier"] == "T3"
    assert fe_def["sill_height_mm"]["status"] == "unknown_default"
    assert fe_def["sill_height_mm"]["handles"] == []
    assert fe_def["host_wall"]["value"] == "W-F1-001"
    assert fe_def["host_wall"]["tier"] == "T1"
    assert is_opening_default_sill(w_def) is True

    # 1b. C1215: explicit schedule sill -> T1/verified
    w_ver = by_code["C1215"]
    fe_ver = w_ver["provenance"]["field_evidence"]
    assert fe_ver["sill_height_mm"]["value"] == 1050.0
    assert fe_ver["sill_height_mm"]["source"] == "opening_schedule"
    assert fe_ver["sill_height_mm"]["tier"] == "T1"
    assert fe_ver["sill_height_mm"]["status"] == "verified"
    assert is_opening_default_sill(w_ver) is False

    # 1c. M0921: ground door -> sill 0, door_ground_zero, T1/verified
    d_el = by_code["M0921"]
    fe_d = d_el["provenance"]["field_evidence"]
    assert fe_d["sill_height_mm"]["value"] == 0.0
    assert fe_d["sill_height_mm"]["source"] == "door_ground_zero"
    assert fe_d["sill_height_mm"]["tier"] == "T1"
    assert fe_d["sill_height_mm"]["status"] == "verified"
    assert is_opening_default_sill(d_el) is False


# ---------------------------------------------------------------------------
# Test 2: SLAB_LEVEL_MISMATCH respects struct_fill_to_arch_applied &
#         BEAM_SPAN_COUNT_MISMATCH projects real column/wall supports + cantilevers
# ---------------------------------------------------------------------------

def test_validator_respects_struct_fill_to_arch_and_projects_beam_supports():
    """
    1. `struct_fill_to_arch_applied=True` (arch=3900, raw_struct=3800, slab_top=3900) -> 0 SLAB_LEVEL_MISMATCH;
    2. Continuous 1-record beam KL1(2) over 3 columns (2 spans) -> 0 BEAM_SPAN_COUNT_MISMATCH;
    3. Continuous 1-record beam KL2(3) over 2 columns (1 span) -> detects BEAM_SPAN_COUNT_MISMATCH
       with `inferred_spans=1, declared_spans=3, support_count=2, cantilever_ends=0, chain_record_count=1`;
    4. Cantilever beam KL3(2A) over 3 columns + 1200 mm overhang -> 0 false BEAM_SPAN_COUNT_MISMATCH.
    """
    # Part A: SLAB_LEVEL_MISMATCH with struct_fill_to_arch_applied=True
    storeys = [
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0},
        {"storey_id": "F2", "storey_name": "二层", "elevation_mm": 3900.0},
    ]
    slab_f2 = {
        "element_id": "S-F2-001",
        "category": "slab",
        "ifc_class": "IfcSlab",
        "storey_id": "F2",
        "profile_mm": _rect_profile(5000.0, 3000.0, 10000.0, 6000.0),
        "z_bottom_mm": 3780.0,
        "z_top_mm": 3900.0,
        "provenance": {"handles": ["HS01"]},
    }
    ctx_filled = {
        "dual_levels": {
            "F2": {
                "arch_finish_z_mm": 3900.0,
                "raw_struct_top_z_mm": 3800.0,
                "struct_top_z_mm": 3800.0,  # even if unadjusted, struct_fill_to_arch_applied=True wins!
                "struct_fill_to_arch_applied": True,
            }
        }
    }
    c3d_conflicts = validate_c_3d(ctx_filled, [slab_f2], storeys)
    assert not any(c.code == "SLAB_LEVEL_MISMATCH" for c in c3d_conflicts)

    # Sanity check: without struct_fill_to_arch_applied, 100 mm offset IS caught
    ctx_unfilled = {
        "dual_levels": {
            "F2": {
                "arch_finish_z_mm": 3900.0,
                "struct_top_z_mm": 3800.0,
                "struct_fill_to_arch_applied": False,
            }
        }
    }
    c3d_unfilled = validate_c_3d(ctx_unfilled, [slab_f2], storeys)
    assert any(c.code == "SLAB_LEVEL_MISMATCH" for c in c3d_unfilled)

    # Part B: BEAM_SPAN_COUNT_MISMATCH via real support projection
    elements = [
        # Row Y=0: 3 columns at X=0, 5000, 10000 supporting 1 continuous beam record KL1(2)
        {
            "element_id": "C-F1-01",
            "category": "column",
            "storey_id": "F1",
            "profile_mm": _rect_profile(0.0, 0.0, 500.0, 500.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 3900.0,
        },
        {
            "element_id": "C-F1-02",
            "category": "column",
            "storey_id": "F1",
            "profile_mm": _rect_profile(5000.0, 0.0, 500.0, 500.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 3900.0,
        },
        {
            "element_id": "C-F1-03",
            "category": "column",
            "storey_id": "F1",
            "profile_mm": _rect_profile(10000.0, 0.0, 500.0, 500.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 3900.0,
        },
        {
            "element_id": "B-F2-KL1",
            "category": "beam",
            "storey_id": "F2",
            "centerline_mm": [[0.0, 0.0], [10000.0, 0.0]],
            "width_mm": 300.0,
            "height_mm": 600.0,
            "profile_mm": _rect_profile(5000.0, 0.0, 10000.0, 300.0),
            "z_bottom_mm": 3300.0,
            "z_top_mm": 3900.0,
            "provenance": {"label": "KL1(2) 300x600", "chain_id": "F2-CH-KL1"},
        },
        # Row Y=6000: 2 columns at X=0, 5000 supporting 1 beam record KL2(3) -> TRUE MISMATCH (1 vs 3)!
        {
            "element_id": "C-F1-04",
            "category": "column",
            "storey_id": "F1",
            "profile_mm": _rect_profile(0.0, 6000.0, 500.0, 500.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 3900.0,
        },
        {
            "element_id": "C-F1-05",
            "category": "column",
            "storey_id": "F1",
            "profile_mm": _rect_profile(5000.0, 6000.0, 500.0, 500.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 3900.0,
        },
        {
            "element_id": "B-F2-KL2",
            "category": "beam",
            "storey_id": "F2",
            "centerline_mm": [[0.0, 6000.0], [5000.0, 6000.0]],
            "width_mm": 300.0,
            "height_mm": 600.0,
            "profile_mm": _rect_profile(2500.0, 6000.0, 5000.0, 300.0),
            "z_bottom_mm": 3300.0,
            "z_top_mm": 3900.0,
            "provenance": {"label": "KL2(3) 300x600", "chain_id": "F2-CH-KL2"},
        },
        # Row Y=12000: 3 columns at X=0, 5000, 10000 + 1200 mm right cantilever for KL3(2A) -> 0 mismatch!
        {
            "element_id": "C-F1-06",
            "category": "column",
            "storey_id": "F1",
            "profile_mm": _rect_profile(0.0, 12000.0, 500.0, 500.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 3900.0,
        },
        {
            "element_id": "C-F1-07",
            "category": "column",
            "storey_id": "F1",
            "profile_mm": _rect_profile(5000.0, 12000.0, 500.0, 500.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 3900.0,
        },
        {
            "element_id": "C-F1-08",
            "category": "column",
            "storey_id": "F1",
            "profile_mm": _rect_profile(10000.0, 12000.0, 500.0, 500.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 3900.0,
        },
        {
            "element_id": "B-F2-KL3",
            "category": "beam",
            "storey_id": "F2",
            "centerline_mm": [[0.0, 12000.0], [11200.0, 12000.0]],
            "width_mm": 300.0,
            "height_mm": 600.0,
            "profile_mm": _rect_profile(5600.0, 12000.0, 11200.0, 300.0),
            "z_bottom_mm": 3300.0,
            "z_top_mm": 3900.0,
            "provenance": {"label": "KL3(2A) 300x600", "chain_id": "F2-CH-KL3"},
        },
    ]

    anno_conflicts = validate_c_anno({}, elements)
    span_conflicts = [c for c in anno_conflicts if c.code == "BEAM_SPAN_COUNT_MISMATCH"]

    # Only KL2(3) should be flagged; KL1(2) and KL3(2A) MUST have zero false positives!
    assert len(span_conflicts) == 1
    sc = span_conflicts[0]
    assert sc.element_ids == ["B-F2-KL2"]
    assert sc.details["inferred_spans"] == 1
    assert sc.details["declared_spans"] == 3
    assert sc.details["support_count"] == 2
    assert sc.details["cantilever_ends"] == 0
    assert sc.details["chain_record_count"] == 1
    sc_dict = sc.to_dict()
    assert sc_dict["inferred_spans"] == 1
    assert sc_dict["support_count"] == 2
    assert sc_dict["cantilever_ends"] == 0
    assert sc_dict["chain_record_count"] == 1


# ---------------------------------------------------------------------------
# Test 3: Coverage checklist detects MISSING_STOREY, MISSING_CATEGORY, HIGH_DEFAULT_SILL_CLUSTER
# ---------------------------------------------------------------------------

def test_coverage_checklist_detects_missing_storeys_categories_and_default_sills():
    """Verify symmetric drawing_expected vs model_actual checklist and ranked gap detection."""
    case_ctx = {
        "case_id": "SYNTH-COV",
        "views": [
            {"view_id": "F1", "storey_ids": ["F1"], "is_roof": False},
            {"view_id": "F2", "storey_ids": ["F2"], "is_roof": False},
        ],
        "frames": {
            "F1": {"view_id": "F1"},
            "F2": {"view_id": "F2"},
        },
        "struct_info": {
            "beam_plans": [{"view_id": "SB1", "target_storey_ids": ["F2"]}],
            "column_plans": [{"view_id": "SC1", "target_storey_ids": ["F1", "F2"]}],
            "foundation_plans": [],
        },
        "opening_schedule": {"C1518": {"width_mm": 1500.0, "height_mm": 1800.0}},
        "beam_schedule": {"KL1": {"b_mm": 300.0, "h_mm": 600.0}},
        "column_schedule": {"KZ1": {"b_mm": 500.0, "h_mm": 500.0}},
    }
    storeys = [
        {"storey_id": "F1", "elevation_mm": 0.0},
        {"storey_id": "F2", "elevation_mm": 3600.0},
    ]

    # Fixture A: only walls & columns on F1 (missing doors/windows/beams/slabs/stairs/railings + missing F2)
    elements_only_cw = [
        {"element_id": "W-F1-1", "category": "wall", "storey_id": "F1"},
        {"element_id": "W-F1-2", "category": "wall", "storey_id": "F1"},
        {"element_id": "C-F1-1", "category": "column", "storey_id": "F1"},
    ]
    cov_a = build_coverage_checklist(case_ctx, elements_only_cw, storeys, held_items=[{"reason_code": "demo"}])
    gap_types_a = {g["gap_type"] for g in cov_a["gaps"]}
    assert "MISSING_STOREY" in gap_types_a
    assert "MISSING_CATEGORY" in gap_types_a
    assert "F2" in cov_a["missing_storey_ids"]
    assert {"door", "window", "beam", "slab"} <= set(cov_a["missing_category_names"])
    assert cov_a["summary"]["expected_storeys"] == 2
    assert cov_a["summary"]["actual_storeys"] == 1
    assert cov_a["summary"]["missing_storeys"] == 1
    assert cov_a["model_actual"]["held_count"] == 1

    # Fixture B: add 6 default-900-mm windows on F1 to verify HIGH_DEFAULT_SILL_CLUSTER & descending sort
    default_wins = [
        {
            "element_id": f"WN-F1-{i:03d}",
            "category": "window",
            "ifc_class": "IfcWindow",
            "storey_id": "F1",
            "sill_mm": 900.0,
            "provenance": {
                "code": "C1518",
                "field_evidence": {
                    "sill_height_mm": {
                        "value": 900.0,
                        "source": "default_900",
                        "tier": "T3",
                        "status": "unknown_default",
                        "handles": [],
                    }
                },
            },
        }
        for i in range(1, 7)
    ]
    cov_b = build_coverage_checklist(case_ctx, elements_only_cw + default_wins, storeys, held_items=[])
    gap_types_b = {g["gap_type"] for g in cov_b["gaps"]}
    assert {"MISSING_STOREY", "MISSING_CATEGORY", "HIGH_DEFAULT_SILL_CLUSTER"} <= gap_types_b
    assert cov_b["summary"]["default_sill_count"] == 6
    assert cov_b["summary"]["gap_count"] == len(cov_b["gaps"])
    # Verify gaps are sorted descending by affected_count
    affected_seq = [g["affected_count"] for g in cov_b["gaps"]]
    assert affected_seq == sorted(affected_seq, reverse=True)
    # JSON-serializable
    assert json.dumps(cov_b, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Test 4: Opening group boundary isolation & 002 weak door-head guard
# ---------------------------------------------------------------------------

def test_opening_group_boundary_and_weak_door_head_guard():
    """
    1. Same mark window on F1 exterior vs F1 interior vs F2 exterior MUST get distinct group_keys;
    2. Reproduce 002 counterexample (dominant door height 2200 mm + window height 2150 mm -> 50 mm):
       `cand_door_head_align` MUST be marked `weak_inference` & `auto_applicable=False` and
       MUST NOT override baseline 900 mm;
    3. Verified same-group peer or section/elevation note yields `corroborated`/`direct` candidates.
    """
    # Rectangular building perimeter walls on F1 & F2: X in [0, 10000], Y in [0, 6000] + interior partition at Y=3000
    def _make_storey_walls(sid: str) -> list[dict]:
        return [
            {
                "element_id": f"W-{sid}-S",
                "category": "wall",
                "storey_id": sid,
                "centerline_mm": [[0.0, 0.0], [10000.0, 0.0]],
                "thickness_mm": 200.0,
                "profile_mm": _rect_profile(5000.0, 0.0, 10000.0, 200.0),
            },
            {
                "element_id": f"W-{sid}-N",
                "category": "wall",
                "storey_id": sid,
                "centerline_mm": [[0.0, 6000.0], [10000.0, 6000.0]],
                "thickness_mm": 200.0,
                "profile_mm": _rect_profile(5000.0, 6000.0, 10000.0, 200.0),
            },
            {
                "element_id": f"W-{sid}-W",
                "category": "wall",
                "storey_id": sid,
                "centerline_mm": [[0.0, 0.0], [0.0, 6000.0]],
                "thickness_mm": 200.0,
                "profile_mm": _rect_profile(0.0, 3000.0, 200.0, 6000.0),
            },
            {
                "element_id": f"W-{sid}-E",
                "category": "wall",
                "storey_id": sid,
                "centerline_mm": [[10000.0, 0.0], [10000.0, 6000.0]],
                "thickness_mm": 200.0,
                "profile_mm": _rect_profile(10000.0, 3000.0, 200.0, 6000.0),
            },
            {
                "element_id": f"W-{sid}-INT",
                "category": "wall",
                "storey_id": sid,
                "centerline_mm": [[0.0, 3000.0], [10000.0, 3000.0]],
                "thickness_mm": 200.0,
                "profile_mm": _rect_profile(5000.0, 3000.0, 10000.0, 200.0),
            },
        ]

    walls_by_storey = {"F1": _make_storey_walls("F1"), "F2": _make_storey_walls("F2")}

    def _make_win(eid: str, sid: str, cx: float, cy: float, host_id: str, h_mm: float = 2150.0) -> dict:
        return {
            "element_id": eid,
            "category": "window",
            "ifc_class": "IfcWindow",
            "storey_id": sid,
            "center_mm": [cx, cy],
            "angle_rad": 0.0,
            "width_mm": 1500.0,
            "height_mm": h_mm,
            "sill_mm": 900.0,
            "host_thickness_mm": 200.0,
            "host_id": host_id,
            "z_bottom_mm": 900.0 if sid == "F1" else 4500.0,
            "z_top_mm": (900.0 + h_mm) if sid == "F1" else (4500.0 + h_mm),
            "profile_mm": _rect_profile(cx, cy, 1500.0, 60.0),
            "provenance": {
                "code": "C1521",
                "field_evidence": {
                    "sill_height_mm": {
                        "value": 900.0,
                        "source": "default_900",
                        "tier": "T3",
                        "status": "unknown_default",
                        "handles": [],
                    }
                },
            },
        }

    w_f1_ext_s = _make_win("WN-F1-EXT-S", "F1", 5000.0, 0.0, "W-F1-S")
    w_f1_ext_n = _make_win("WN-F1-EXT-N", "F1", 5000.0, 6000.0, "W-F1-N")
    w_f1_int = _make_win("WN-F1-INT", "F1", 5000.0, 3000.0, "W-F1-INT")
    w_f2_ext_s = _make_win("WN-F2-EXT-S", "F2", 5000.0, 0.0, "W-F2-S")

    gk_f1_s = build_opening_group_key(w_f1_ext_s, walls_by_storey)
    gk_f1_n = build_opening_group_key(w_f1_ext_n, walls_by_storey)
    gk_f1_int = build_opening_group_key(w_f1_int, walls_by_storey)
    gk_f2_s = build_opening_group_key(w_f2_ext_s, walls_by_storey)

    assert gk_f1_s == ("F1", "C1521", "S", "exterior")
    assert gk_f1_n == ("F1", "C1521", "N", "exterior")
    assert gk_f1_int[0] == "F1" and gk_f1_int[1] == "C1521" and gk_f1_int[3] == "interior"
    assert gk_f2_s == ("F2", "C1521", "S", "exterior")
    assert len({gk_f1_s, gk_f1_n, gk_f1_int, gk_f2_s}) == 4

    # Ledger enqueue separates all 4 groups cleanly
    ledger = RelationLedger()
    issues = ledger.enqueue_field_evidence_issues(
        [w_f1_ext_s, w_f1_ext_n, w_f1_int, w_f2_ext_s],
        walls_by_storey=walls_by_storey,
    )
    assert len(issues) == 4
    assert all(it["code"] == "OPENING_SILL_DEFAULT" for it in issues)
    assert all(it["field"] == "sill_height_mm" and it["evidence_status"] == "unknown_default" for it in issues)
    assert len({tuple(it["group_key"]) for it in issues}) == 4
    assert ledger.to_dict()["summary"]["field_evidence_issue_count"] == 4

    # 002 counterexample: 4 ground-resting doors of height 2200 mm + 1 door of height 2100 mm,
    # window height = 2150 mm -> inferred sill = 50 mm MUST be weak_inference & auto_applicable=False!
    same_storey_doors = [
        {"element_id": f"D-F1-{i}", "category": "door", "storey_id": "F1", "z_bottom_mm": 0.0, "height_mm": 2200.0}
        for i in range(1, 5)
    ] + [
        {"element_id": "D-F1-5", "category": "door", "storey_id": "F1", "z_bottom_mm": 0.0, "height_mm": 2100.0}
    ]

    cands_002 = collect_opening_sill_candidates(
        w_f1_ext_s,
        same_storey_doors=same_storey_doors,
        storey_z_mm=0.0,
        storey_height_mm=3600.0,
    )
    by_cid = {c["candidate_id"]: c for c in cands_002["candidates"]}
    assert "cand_keep_baseline" in by_cid
    assert by_cid["cand_keep_baseline"]["evidence_strength"] == "baseline"
    assert by_cid["cand_keep_baseline"]["auto_applicable"] is True

    assert "cand_door_head_align" in by_cid
    assert by_cid["cand_door_head_align"]["sill_height_mm"] == 50.0
    assert by_cid["cand_door_head_align"]["evidence_strength"] == "weak_inference"
    assert by_cid["cand_door_head_align"]["auto_applicable"] is False
    # Baseline MUST NOT be overridden by weak_inference alone!
    assert cands_002["recommended_candidate_id"] == "cand_keep_baseline"

    # When same-group verified peer exists -> corroborated candidate generated & recommended
    verified_peer = {
        "element_id": "WN-F1-EXT-S-VER",
        "category": "window",
        "storey_id": "F1",
        "sill_mm": 1050.0,
        "provenance": {
            "code": "C1521",
            "field_evidence": {
                "sill_height_mm": {
                    "value": 1050.0,
                    "source": "plan_annotation",
                    "tier": "T1",
                    "status": "verified",
                    "handles": ["HT09"],
                }
            },
        },
    }
    cands_corr = collect_opening_sill_candidates(
        w_f1_ext_s,
        group_openings=[w_f1_ext_s, verified_peer],
        same_storey_doors=same_storey_doors,
        storey_z_mm=0.0,
        storey_height_mm=3600.0,
    )
    corr_by_id = {c["candidate_id"]: c for c in cands_corr["candidates"]}
    assert "cand_same_group_verified" in corr_by_id
    assert corr_by_id["cand_same_group_verified"]["sill_height_mm"] == 1050.0
    assert corr_by_id["cand_same_group_verified"]["evidence_strength"] == "corroborated"
    assert corr_by_id["cand_same_group_verified"]["auto_applicable"] is True
    assert cands_corr["recommended_candidate_id"] == "cand_same_group_verified"

    # When section/elevation direct note also exists -> direct candidate takes highest priority
    cands_dir = collect_opening_sill_candidates(
        w_f1_ext_s,
        group_openings=[w_f1_ext_s, verified_peer],
        same_storey_doors=same_storey_doors,
        section_or_elev_notes=[
            {
                "storey_id": "F1",
                "mark": "C1521",
                "text": "窗台高=1100mm",
                "handle": "HSEC01",
            }
        ],
        storey_z_mm=0.0,
        storey_height_mm=3600.0,
    )
    dir_by_id = {c["candidate_id"]: c for c in cands_dir["candidates"]}
    assert "cand_section_or_elev" in dir_by_id
    assert dir_by_id["cand_section_or_elev"]["sill_height_mm"] == 1100.0
    assert dir_by_id["cand_section_or_elev"]["evidence_strength"] == "direct"
    assert dir_by_id["cand_section_or_elev"]["auto_applicable"] is True
    assert cands_dir["recommended_candidate_id"] == "cand_section_or_elev"


# ---------------------------------------------------------------------------
# Test 5: Local requery bundle is pure structured JSON by default (zero PNG overhead)
# ---------------------------------------------------------------------------

def test_opening_requery_bundle_structured_json_and_optional_png(tmp_path: Path):
    """Verify build_opening_requery_bundle captures axis span & nearby texts without PNG by default."""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_line((0.0, 0.0), (6000.0, 0.0), dxfattribs={"layer": "WALL"})
    msp.add_text("C1518", height=200.0, dxfattribs={"layer": "WINDOW_TEXT", "insert": (3000.0, -250.0)})
    msp.add_text("窗台高1050", height=200.0, dxfattribs={"layer": "DIM_TEXT", "insert": (3100.0, 250.0)})

    frame = {
        "view_id": "F1",
        "transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "v_axes_dxf_mm": {"1": 0.0, "2": 6000.0},
        "h_axes_dxf_mm": {"A": 0.0, "B": 4800.0},
    }
    opening = {
        "element_id": "WN-F1-001",
        "category": "window",
        "storey_id": "F1",
        "center_mm": [3000.0, 0.0],
        "width_mm": 1500.0,
        "height_mm": 1800.0,
        "sill_mm": 900.0,
        "profile_mm": _rect_profile(3000.0, 0.0, 1500.0, 60.0),
        "provenance": {"code": "C1518", "field_evidence": {"sill_height_mm": {"status": "unknown_default"}}},
    }
    cands_doc = collect_opening_sill_candidates(opening, storey_z_mm=0.0, storey_height_mm=3600.0)

    # Default: render_png=False -> zero image rendering, png_path is None
    bundle = build_opening_requery_bundle(
        doc,
        opening,
        {"F1": frame},
        [{"view_id": "F1", "storey_ids": ["F1"]}],
        candidates_doc=cands_doc,
        group_key=("F1", "C1518", "S", "exterior"),
    )
    assert bundle["png_path"] is None
    assert bundle["axis_span"]["x_axes"] == ["1", "2"]
    assert "A" in bundle["axis_span"]["y_axes"]
    assert any(t["text"] == "C1518" for t in bundle["nearby_texts"])
    assert len(bundle["nearby_text_handles"]) >= 1
    assert bundle["recommended_candidate_id"] == "cand_keep_baseline"
    assert json.dumps(bundle, ensure_ascii=False)

    # Optional: render_png=True renders PNG cleanly
    out_png = tmp_path / "win_crop.png"
    bundle_png = build_opening_requery_bundle(
        doc,
        opening,
        {"F1": frame},
        [{"view_id": "F1", "storey_ids": ["F1"]}],
        candidates_doc=cands_doc,
        render_png=True,
        out_png=out_png,
    )
    assert bundle_png["png_path"] == str(out_png)
    assert out_png.exists() and out_png.stat().st_size > 1024


# ---------------------------------------------------------------------------
# Test 6: End-to-end pipeline_v01 writes coverage.json, coverage_summary, and field_evidence
# ---------------------------------------------------------------------------

def test_pipeline_v01_emits_coverage_json_and_uses_filled_dual_levels(tmp_path: Path):
    """Verify run_pipeline_v01 writes coverage.json + coverage_summary and preserves field_evidence."""
    from tests.test_wave5_pipeline_integration import _build_synthetic_two_storey_case
    from cad2bim.pipeline_v01 import run_pipeline_v01

    case_dir = _build_synthetic_two_storey_case(tmp_path / "wave1_e2e")
    out_dir = tmp_path / "out_wave1_e2e"
    summary = run_pipeline_v01(case_dir, out_dir)

    cov_path = out_dir / "coverage.json"
    assert cov_path.exists(), "pipeline_v01 must write coverage.json"
    cov_data = json.loads(cov_path.read_text(encoding="utf-8"))
    for key in ("drawing_expected", "model_actual", "gaps", "summary", "run_id", "generated_at"):
        assert key in cov_data

    summary_disk = json.loads((out_dir / "pipeline_summary.json").read_text(encoding="utf-8"))
    assert summary_disk["coverage_summary"] == cov_data["summary"]
    assert summary["coverage_summary"] == cov_data["summary"]
    for skey in (
        "expected_storeys",
        "actual_storeys",
        "missing_storeys",
        "missing_categories",
        "default_sill_count",
        "gap_count",
    ):
        assert skey in summary_disk["coverage_summary"]

    # Check exported openings carry standardized field_evidence in parts_v01.json
    parts = json.loads((out_dir / "parts_v01.json").read_text(encoding="utf-8"))["elements"]
    openings = [e for e in parts if e["category"] in {"door", "window"}]
    assert len(openings) >= 1
    for op in openings:
        fe = (op.get("provenance") or {}).get("field_evidence")
        assert isinstance(fe, dict)
        for fk in ("position", "width_mm", "height_mm", "sill_height_mm", "host_wall"):
            assert fk in fe

