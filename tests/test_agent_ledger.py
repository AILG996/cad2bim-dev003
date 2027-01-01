# -*- coding: utf-8 -*-
"""
Unit tests for `cad2bim.agent` (`king` Relation-Ledger, 4-Family Validators,
Axis-Aware Vector Cropper, and Dual-Mode Constrained Disambiguator).

Follows BlueprintAgent v1 (arXiv:2609.07362) & v2 (arXiv:2612.26617) counterfactual
invariants:
1. Unauthorized geometry scope guard (Omega_i) + atomic transactional rollback;
2. Truth-maintenance dependency revalidation (D_i) + cycle safety;
3. C_3D column vertical gap detection & offline deterministic closure (`prelim 010` pattern);
4. Axis-aware local vector cropper with repasted outer-margin axis bubbles;
5. Offline Random-Layer classifier + constrained mock LLM candidate/scope guard.
"""

from __future__ import annotations

import copy
import json
import math
import urllib.request
from pathlib import Path

import ezdxf
import numpy as np
import pytest

from cad2bim.agent import run_relation_ledger_loop
from cad2bim.agent.disambiguator import (
    Disambiguator,
    adjudicate_view_axes,
    bind_schedule_or_callout,
    map_unknown_layers,
    resolve_storey_dual_levels,
)
from cad2bim.agent.ledger import (
    FORBIDDEN_GEOMETRY_FIELDS,
    ConflictItem,
    RelationLedger,
    RelationRequirement,
    ScopeViolationError,
)
from cad2bim.agent.validators import (
    run_four_family_validators,
    validate_c_3d,
    validate_c_anno,
    validate_c_axis,
    validate_c_geo,
)
from cad2bim.agent.vector_cropper import crop_conflict_region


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
# Test 1: Unauthorized Geometry Scope Guard (Omega_i) & Atomic Rollback
# ---------------------------------------------------------------------------

def test_1_scope_guard_blocks_geometry_mutation_and_rolls_back():
    """Patching forbidden geometry fields (`profile_mm`, `vertices_mm`, etc.) MUST fail atomically."""
    ledger = RelationLedger()

    # Registering a requirement that tries to claim geometry scope MUST itself fail.
    with pytest.raises(ScopeViolationError):
        RelationRequirement(
            req_id="REQ-BAD-GEO",
            kind="schedule_bind",
            authorized_scope={"z_top_mm", "profile_mm"},
            target_element_ids=["C-B1-024"],
        )

    req = RelationRequirement(
        req_id="REQ-COL-Z-001",
        kind="column_continuity",
        status="pending",
        authorized_scope={"z_top_mm"},
        target_element_ids=["C-B1-024"],
    )
    ledger.register_requirement(req)

    orig_profile = _rect_profile(3000.0, 4000.0, 500.0, 500.0)
    el = {
        "element_id": "C-B1-024",
        "category": "column",
        "storey_id": "B1",
        "profile_mm": copy.deepcopy(orig_profile),
        "vertices_mm": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        "z_bottom_mm": -5500.0,
        "z_top_mm": -590.0,
    }
    elements_by_id = {"C-B1-024": el}

    # 1a. Attempt to mutate `profile_mm` -> raises ScopeViolationError, profile 100% unchanged.
    with pytest.raises(ScopeViolationError):
        ledger.apply_scoped_patch(
            "REQ-COL-Z-001",
            elements_by_id,
            [{"element_id": "C-B1-024", "updates": {"profile_mm": [[0, 0], [1, 0], [1, 1]]}}],
        )
    assert el["profile_mm"] == orig_profile
    assert el["z_top_mm"] == -590.0

    # 1b. Attempt to mutate `vertices_mm` with raise_on_violation=False -> safe rejection dict.
    res = ledger.apply_scoped_patch(
        "REQ-COL-Z-001",
        elements_by_id,
        [{"element_id": "C-B1-024", "updates": {"vertices_mm": [[9.0, 9.0, 9.0]]}}],
        raise_on_violation=False,
    )
    assert res["applied"] is False
    assert "vertices_mm" in (res["rejected_reason"] or "")
    assert el["profile_mm"] == orig_profile
    assert el["vertices_mm"][0] == [0.0, 0.0, 0.0]

    # 1c. Transactional atomicity: valid patch + forbidden patch in same batch -> NEITHER applies!
    res_atomic = ledger.apply_scoped_patch(
        "REQ-COL-Z-001",
        elements_by_id,
        [
            {"element_id": "C-B1-024", "updates": {"z_top_mm": 0.0}},
            {"element_id": "C-B1-024", "updates": {"centerline_mm": [[0.0, 0.0], [100.0, 0.0]]}},
        ],
        raise_on_violation=False,
    )
    assert res_atomic["applied"] is False
    assert el["z_top_mm"] == -590.0  # first patch was NOT applied!
    assert el["profile_mm"] == orig_profile
    assert ledger.requirements["REQ-COL-Z-001"].status == "pending"

    # 1d. Out-of-scope non-geometry field, unauthorized target element, NaN, and inverted Z rejected.
    with pytest.raises(ScopeViolationError):
        ledger.apply_scoped_patch(
            "REQ-COL-Z-001",
            elements_by_id,
            [{"element_id": "C-B1-024", "updates": {"z_bottom_mm": -6000.0}}],
        )
    with pytest.raises(ScopeViolationError):
        ledger.apply_scoped_patch(
            "REQ-COL-Z-001",
            {**elements_by_id, "C-OTHER": copy.deepcopy(el)},
            [{"element_id": "C-OTHER", "updates": {"z_top_mm": 0.0}}],
        )
    with pytest.raises(ScopeViolationError):
        ledger.apply_scoped_patch(
            "REQ-COL-Z-001",
            elements_by_id,
            [{"element_id": "C-B1-024", "updates": {"z_top_mm": float("nan")}}],
        )
    with pytest.raises(ScopeViolationError):
        ledger.apply_scoped_patch(
            "REQ-COL-Z-001",
            elements_by_id,
            [{"element_id": "C-B1-024", "updates": {"z_top_mm": -5600.0}}],  # <= z_bottom_mm
        )
    assert el["z_top_mm"] == -590.0
    assert len(ledger.audit_log) >= 7
    assert all(entry["action"] == "patch_rejected" for entry in ledger.audit_log)
    assert json.dumps(ledger.to_dict(), ensure_ascii=False)
    assert {"profile_mm", "holes_mm", "vertices_mm", "faces", "centerline_mm", "void_profile_mm"} <= set(
        FORBIDDEN_GEOMETRY_FIELDS
    )


# ---------------------------------------------------------------------------
# Test 2: Truth-Maintenance Dependency Revalidation (D_i)
# ---------------------------------------------------------------------------

def test_2_truth_maintenance_dependency_invalidation():
    """Updating KL1 section_h 600 -> 750 updates B1 z_bottom by -150mm & invalidates ONLY dependents."""
    ledger = RelationLedger()

    req_kl1 = RelationRequirement(
        req_id="REQ-FAMILY-BIND-KL1",
        kind="schedule_bind",
        status="pending",
        authorized_scope={"section_h_mm", "height_mm", "z_bottom_mm"},
        target_element_ids=["B1"],
    )
    req_b1_check = RelationRequirement(
        req_id="REQ-BEAM-CHECK-B1",
        kind="beam_span_check",
        status="satisfied",
        authorized_scope={"z_bottom_mm"},
        depends_on=["REQ-FAMILY-BIND-KL1"],
        target_element_ids=["B1"],
    )
    req_b1_downstream = RelationRequirement(
        req_id="REQ-BEAM-3D-B1",
        kind="beam_span_check",
        status="satisfied",
        authorized_scope={"z_bottom_mm"},
        depends_on=["REQ-BEAM-CHECK-B1"],
        target_element_ids=["B1"],
    )
    req_col_unrelated = RelationRequirement(
        req_id="REQ-COL-C1",
        kind="column_continuity",
        status="satisfied",
        authorized_scope={"z_top_mm"},
        target_element_ids=["C1"],
    )

    for req in (req_kl1, req_b1_check, req_b1_downstream, req_col_unrelated):
        ledger.register_requirement(req)

    # Also introduce a dependency cycle on downstream nodes to verify cycle-safety.
    ledger.add_dependency("REQ-BEAM-3D-B1", "REQ-BEAM-CHECK-B1")

    orig_beam_profile = _rect_profile(3000.0, 0.0, 6000.0, 300.0)
    b1 = {
        "element_id": "B1",
        "category": "beam",
        "storey_id": "F1",
        "profile_mm": copy.deepcopy(orig_beam_profile),
        "section_b_mm": 300.0,
        "section_h_mm": 600.0,
        "height_mm": 600.0,
        "z_top_mm": 3000.0,
        "z_bottom_mm": 2400.0,
    }
    c1 = {
        "element_id": "C1",
        "category": "column",
        "storey_id": "F1",
        "profile_mm": _rect_profile(0.0, 0.0, 500.0, 500.0),
        "z_bottom_mm": 0.0,
        "z_top_mm": 3000.0,
    }
    elements_by_id = {"B1": b1, "C1": c1}

    result = ledger.apply_scoped_patch(
        "REQ-FAMILY-BIND-KL1",
        elements_by_id,
        [{"element_id": "B1", "updates": {"section_h_mm": 750.0}}],
    )

    assert result["applied"] is True
    assert b1["section_h_mm"] == 750.0
    assert b1["height_mm"] == 750.0
    assert b1["z_top_mm"] == 3000.0
    assert b1["z_bottom_mm"] == 2250.0  # shifted by -150 mm while preserving z_top_mm
    assert b1["profile_mm"] == orig_beam_profile  # geometry untouched

    assert ledger.requirements["REQ-FAMILY-BIND-KL1"].status == "satisfied"
    assert ledger.requirements["REQ-BEAM-CHECK-B1"].status == "pending"
    assert ledger.requirements["REQ-BEAM-3D-B1"].status == "pending"
    assert ledger.requirements["REQ-COL-C1"].status == "satisfied"  # unrelated untouched!
    assert "REQ-BEAM-CHECK-B1" in result["invalidated_req_ids"]
    assert "REQ-BEAM-3D-B1" in result["invalidated_req_ids"]
    assert "REQ-COL-C1" not in result["invalidated_req_ids"]


# ---------------------------------------------------------------------------
# Test 3: C_3D Column Vertical Gap Detection & Offline Deterministic Closure
# ---------------------------------------------------------------------------

def test_3_c3d_column_vertical_gap_closed_offline_deterministically(monkeypatch):
    """Synthesize prelim 010's exact B1->F1 590mm column vertical gap and close it offline."""
    # Guarantee ZERO network calls are ever attempted.
    def _forbid_network(*args, **kwargs):
        raise AssertionError("Network call is strictly forbidden in offline_deterministic mode!")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    col_profile = _rect_profile(6000.0, 4800.0, 600.0, 600.0)
    c_b1 = {
        "element_id": "C-B1-024",
        "category": "column",
        "ifc_class": "IfcColumn",
        "storey_id": "B1",
        "storey_name": "地下一层",
        "geometry_type": "vertical_extrusion",
        "profile_mm": copy.deepcopy(col_profile),
        "z_bottom_mm": -5500.0,
        "z_top_mm": -590.0,
        "provenance": {"file": "structure.dxf", "handles": ["H101"]},
    }
    c_f1 = {
        "element_id": "C-F1-009",
        "category": "column",
        "ifc_class": "IfcColumn",
        "storey_id": "F1",
        "storey_name": "首层",
        "geometry_type": "vertical_extrusion",
        "profile_mm": copy.deepcopy(col_profile),
        "z_bottom_mm": 0.0,
        "z_top_mm": 4500.0,
        "provenance": {"file": "structure.dxf", "handles": ["H202"]},
    }
    storeys = [
        {"storey_id": "B1", "storey_name": "地下一层", "elevation_mm": -5500.0},
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0},
    ]
    case_ctx = {
        "dual_levels": {
            "B1": {"arch_finish_z_mm": -5500.0, "struct_top_z_mm": -5500.0},
            "F1": {"arch_finish_z_mm": 0.0, "struct_top_z_mm": -50.0},
        }
    }

    # Confirm initial C_3D validator detects the 590 mm gap.
    initial_c3d = validate_c_3d(case_ctx, [c_b1, c_f1], storeys)
    gap_items = [c for c in initial_c3d if c.code == "COLUMN_VERTICAL_GAP"]
    assert len(gap_items) == 1
    assert gap_items[0].validator_family == "C_3D"
    assert abs((gap_items[0].metric_mm or 0.0) - 590.0) <= 0.1
    assert gap_items[0].element_ids == ["C-B1-024", "C-F1-009"]

    # Run full offline deterministic relation-ledger loop.
    revalidated, ledger_dict, final_conflicts = run_relation_ledger_loop(
        case_ctx,
        [c_b1, c_f1],
        storeys,
        mode="offline_deterministic",
    )

    # Original input elements were not mutated (deep copy safety).
    assert c_b1["z_top_mm"] == -590.0

    by_id = {e["element_id"]: e for e in revalidated}
    assert by_id["C-B1-024"]["z_top_mm"] == 0.0
    assert by_id["C-B1-024"]["z_bottom_mm"] == -5500.0
    assert by_id["C-B1-024"]["profile_mm"] == col_profile  # zero coordinate mutation
    assert by_id["C-F1-009"]["profile_mm"] == col_profile
    assert "agent_c3d_column_gap_closed" in (
        by_id["C-B1-024"].get("provenance", {}).get("agent_notes", [])
    )

    # Final revalidation reports 0 open COLUMN_VERTICAL_GAP conflicts.
    open_gaps = [c for c in final_conflicts if c["code"] == "COLUMN_VERTICAL_GAP"]
    assert len(open_gaps) == 0
    assert ledger_dict["summary"]["resolved_conflict_count"] >= 1
    assert any(
        c["code"] == "COLUMN_VERTICAL_GAP" and c["resolved"] is True
        for c in ledger_dict["resolved_conflicts"]
    )


# ---------------------------------------------------------------------------
# Test 4: Axis-Aware Vector Cropper with Repasted Outer-Margin Axis Bubbles
# ---------------------------------------------------------------------------

def test_4_axis_aware_vector_cropper_generates_summary_and_png(tmp_path: Path):
    """Build in-memory ezdxf doc + rigid frame, crop conflict bbox, check JSON + PNG."""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # Local DXF coordinates shifted by (+10000, +20000) relative to global mm.
    ox, oy = 10000.0, 20000.0
    # Grid lines at global X=0, 6000 and global Y=0, 4800.
    msp.add_line((ox + 0.0, oy - 1000.0), (ox + 0.0, oy + 6000.0), dxfattribs={"layer": "GRID"})
    msp.add_line((ox + 6000.0, oy - 1000.0), (ox + 6000.0, oy + 6000.0), dxfattribs={"layer": "GRID"})
    msp.add_line((ox - 1000.0, oy + 0.0), (ox + 8000.0, oy + 0.0), dxfattribs={"layer": "GRID"})
    msp.add_line((ox - 1000.0, oy + 4800.0), (ox + 8000.0, oy + 4800.0), dxfattribs={"layer": "GRID"})

    # Column square + beam lines + local Pingfa text near global (6000, 4800).
    msp.add_lwpolyline(
        [
            (ox + 5700.0, oy + 4500.0),
            (ox + 6300.0, oy + 4500.0),
            (ox + 6300.0, oy + 5100.0),
            (ox + 5700.0, oy + 5100.0),
        ],
        close=True,
        dxfattribs={"layer": "S-COL"},
    )
    msp.add_circle((ox + 6000.0, oy + 4800.0), radius=120.0, dxfattribs={"layer": "S-SYM"})
    msp.add_arc(
        (ox + 5500.0, oy + 4800.0),
        radius=300.0,
        start_angle=0.0,
        end_angle=90.0,
        dxfattribs={"layer": "A-DOOR"},
    )
    msp.add_text("KL1(3) 300x600", dxfattribs={"layer": "BEAM_TEXT", "height": 250.0}).set_placement(
        (ox + 5900.0, oy + 5200.0)
    )
    msp.add_mtext(r"\U+6881 300x600", dxfattribs={"layer": "BEAM_TEXT", "char_height": 250.0}).set_location(
        (ox + 6050.0, oy + 4900.0)
    )
    # Far-away text outside crop window should NOT appear in summary.
    msp.add_text("FAR_AWAY_NOISE", dxfattribs={"layer": "TEXT", "height": 250.0}).set_placement(
        (ox + 50000.0, oy + 50000.0)
    )

    # T maps DXF local -> Global mm: Global = Local - (ox, oy)
    transform_2d = np.array(
        [
            [1.0, 0.0, -ox],
            [0.0, 1.0, -oy],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    ).tolist()
    frame = {
        "view_id": "F1",
        "transform_2d": transform_2d,
        "v_axes_dxf_mm": {"1": ox + 0.0, "2": ox + 6000.0, "3": ox + 12000.0},
        "h_axes_dxf_mm": {"A": oy + 0.0, "B": oy + 4800.0, "C": oy + 9600.0},
    }

    out_png = tmp_path / "crop.png"
    summary = crop_conflict_region(
        doc,
        frame,
        bbox_mm=[5500.0, 4300.0, 6500.0, 5300.0],
        pad_mm=1500.0,
        out_png=out_png,
        max_entities=400,
    )

    assert out_png.exists()
    assert out_png.stat().st_size > 1024  # non-empty valid PNG
    assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    text_vals = [t["text"] for t in summary["texts"]]
    assert "KL1(3) 300x600" in text_vals
    assert any("梁" in t for t in text_vals)  # \U+6881 decoded cleanly
    assert "FAR_AWAY_NOISE" not in text_vals

    v_labels = {ax["label"] for ax in summary["v_axes"]}
    h_labels = {ax["label"] for ax in summary["h_axes"]}
    assert "2" in v_labels
    assert "B" in h_labels
    assert summary["segment_count"] >= 4
    assert summary["png_path"] == str(out_png)
    assert json.dumps(summary, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Test 5: Offline Random-Layer Classifier & Constrained Mock LLM Guard
# ---------------------------------------------------------------------------

def test_5_offline_random_layer_classifier_and_malicious_llm_guard(monkeypatch):
    """Verify 100% offline obfuscated-layer classification AND rejection of malicious LLM output."""
    def _forbid_network(*args, **kwargs):
        raise AssertionError("Network call must never happen during offline or mock LLM test!")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    layer_profiles = {
        "OBF_L01": {
            "line_count": 140,
            "polyline_count": 12,
            "parallel_pair_ratio": 0.82,
            "closed_poly_ratio": 0.04,
            "small_square_ratio": 0.0,
            "has_circle_text_bubbles": False,
            "text_regex_hits": {},
            "mean_seg_len_mm": 2400.0,
            "median_pair_gap_mm": 200.0,
            "discipline": "arch",
        },
        "OBF_L02": {
            "line_count": 8,
            "polyline_count": 36,
            "parallel_pair_ratio": 0.08,
            "closed_poly_ratio": 0.94,
            "small_square_ratio": 0.88,
            "has_circle_text_bubbles": False,
            "text_regex_hits": {},
            "mean_seg_len_mm": 550.0,
        },
        "OBF_L03": {
            "line_count": 28,
            "polyline_count": 0,
            "parallel_pair_ratio": 0.0,
            "closed_poly_ratio": 0.0,
            "small_square_ratio": 0.0,
            "has_circle_text_bubbles": False,
            "text_regex_hits": {},
            "mean_seg_len_mm": 22000.0,
            "linetype_dashed_ratio": 0.9,
        },
        "OBF_L04": {
            "line_count": 6,
            "text_count": 52,
            "parallel_pair_ratio": 0.0,
            "closed_poly_ratio": 0.0,
            "small_square_ratio": 0.0,
            "has_circle_text_bubbles": False,
            "text_regex_hits": {"beam_pingfa": 44},
            "mean_seg_len_mm": 400.0,
        },
        "OBF_L05": {
            "circle_count": 24,
            "text_count": 24,
            "parallel_pair_ratio": 0.0,
            "closed_poly_ratio": 0.0,
            "small_square_ratio": 0.0,
            "has_circle_text_bubbles": True,
            "text_regex_hits": {"axis_label": 24},
            "mean_seg_len_mm": 300.0,
        },
        "OBF_L06": {
            "line_count": 90,
            "parallel_pair_ratio": 0.76,
            "closed_poly_ratio": 0.02,
            "small_square_ratio": 0.0,
            "median_pair_gap_mm": 300.0,
            "mean_seg_len_mm": 4200.0,
            "discipline": "struct",
        },
        "OBF_L07": {
            "text_count": 18,
            "text_regex_hits": {"slab_thick": 14},
        },
        "OBF_L08": {
            "arc_count": 16,
            "has_door_arcs": True,
            "mean_seg_len_mm": 900.0,
        },
        "OBF_L09": {
            "line_count": 48,
            "parallel_pair_ratio": 0.70,
            "parallel_tread_cluster_ratio": 0.72,
            "median_pair_gap_mm": 280.0,
            "mean_seg_len_mm": 1200.0,
        },
        "OBF_L10": {
            "line_count": 30,
            "parallel_pair_ratio": 0.60,
            "median_pair_gap_mm": 50.0,
            "mean_seg_len_mm": 1800.0,
        },
        "OBF_L11": {},
    }

    expected = {
        "OBF_L01": "wall",
        "OBF_L02": "column",
        "OBF_L03": "grid_line",
        "OBF_L04": "beam_text",
        "OBF_L05": "grid_bubble",
        "OBF_L06": "beam",
        "OBF_L07": "slab_text",
        "OBF_L08": "opening",
        "OBF_L09": "stair",
        "OBF_L10": "railing",
        "OBF_L11": "unknown",
    }

    mapped_offline = map_unknown_layers(layer_profiles, mode="offline_deterministic")
    assert mapped_offline == expected

    # 5b. Malicious mock LLM returning hallucinated role + raw geometry coordinates MUST be rejected!
    class _MaliciousLLM:
        def complete_json(self, task: str, payload: dict, allowed_choices):
            if task == "map_unknown_layers":
                return {
                    "OBF_L01": "super_hallucinated_role",
                    "OBF_L02": "column",
                    "profile_mm": [[0.0, 0.0], [1000.0, 0.0], [1000.0, 1000.0]],
                }
            if task == "bind_schedule_or_callout":
                # Tries to invent dimensions outside candidate set + inject vertices_mm
                return {
                    "candidate_index": 99,
                    "b_mm": 999.0,
                    "h_mm": 1234.0,
                    "vertices_mm": [[0, 0, 0]],
                }
            if task == "resolve_storey_dual_levels":
                return {"candidate_id": "INVENTED_CAND", "struct_top_z_mm": -9999.0}
            if task == "adjudicate_view_axes":
                return {"cluster_id": "NON_EXISTENT_CLUSTER", "centerline_mm": [[0, 0], [1, 1]]}
            return {}

    disamb = Disambiguator(mode="openai_compatible", llm_client=_MaliciousLLM())

    mapped_guarded = disamb.map_unknown_layers(layer_profiles)
    assert mapped_guarded == expected
    assert len(disamb.rejection_log) >= 1

    # Schedule binding: LLM hallucination rejected -> falls back to deterministic best candidate.
    cands = [
        {"candidate_id": "C0", "mark": "KL1", "b_mm": 300.0, "h_mm": 750.0, "source": "schedule_table", "confidence": 0.95},
        {"candidate_id": "C1", "mark": "KL2", "b_mm": 250.0, "h_mm": 500.0, "source": "plan_note_default", "confidence": 0.55},
    ]
    chosen = disamb.bind_schedule_or_callout("KL1(3)", cands)
    assert chosen is not None
    assert chosen["candidate_id"] == "C0"
    assert (chosen["b_mm"], chosen["h_mm"]) == (300.0, 750.0)
    assert chosen["selected_by"] == "offline_deterministic"

    # Storey dual level resolution: LLM hallucination rejected -> deterministic candidate selected.
    lvl_res = disamb.resolve_storey_dual_levels(
        storey_id="F2",
        arch_z_mm=4500.0,
        struct_z_mm=None,
        finish_diff_mm=50.0,
        neighbor_storeys=[
            {"storey_id": "F1", "arch_finish_z_mm": 0.0, "struct_top_z_mm": -50.0},
            {"storey_id": "F3", "arch_finish_z_mm": 9000.0, "struct_top_z_mm": 8950.0},
        ],
    )
    assert lvl_res["struct_top_z_mm"] == 4450.0
    assert lvl_res["selected_by"] == "offline_deterministic"

    # View axis adjudication: LLM hallucination rejected -> deterministic winning cluster selected.
    clusters = [
        {"cluster_id": "CL-A", "x_spacings_mm": [3600.0, 3600.0, 4200.0]},
        {"cluster_id": "CL-B", "x_spacings_mm": [3600.0, 4100.0, 4200.0]},
    ]
    ax_res = disamb.adjudicate_view_axes("F1", clusters, spec_spacings_mm={"x": [3600.0, 3600.0, 4200.0]})
    assert ax_res["selected_cluster_id"] == "CL-A"
    assert ax_res["max_spacing_err_mm"] == 0.0
    assert ax_res["selected_by"] == "offline_deterministic"
    assert len(disamb.rejection_log) >= 4

    # 5c. Well-behaved constrained mock LLM selecting a valid candidate succeeds cleanly.
    def _valid_llm(task: str, payload: dict, allowed_choices):
        if task == "bind_schedule_or_callout":
            return {"candidate_id": "C1"}
        if task == "adjudicate_view_axes":
            return {"cluster_id": "CL-A"}
        return {}

    valid_disamb = Disambiguator(mode="openai_compatible", llm_client=_valid_llm)
    picked_valid = valid_disamb.bind_schedule_or_callout("KL1", cands)
    assert picked_valid is not None
    assert picked_valid["candidate_id"] == "C1"
    assert picked_valid["selected_by"] == "llm_constrained"
    ax_valid = valid_disamb.adjudicate_view_axes("F1", clusters, spec_spacings_mm={"x": [3600.0, 3600.0, 4200.0]})
    assert ax_valid["selected_cluster_id"] == "CL-A"
    assert ax_valid["selected_by"] == "llm_constrained"
    assert len(valid_disamb.rejection_log) == 0


# ---------------------------------------------------------------------------
# Test 6: All Four Validator Families (C_axis, C_geo, C_anno, C_3D) Coverage
# ---------------------------------------------------------------------------

def test_6_four_family_validators_detect_canonical_defects():
    """Verify C_axis, C_geo, C_anno, and C_3D each detect their target structural anomalies."""
    case_ctx = {
        "alignment_summary": {
            "F1": {
                "spacing_max_abs_err_mm": 28.5,
                "spacing_all_ok_10mm": False,
                "det_r": -1.0,
                "p07_passed": False,
            }
        },
        "frames": {
            "F1": {
                "global_x_axes_mm": {"1": 0.0, "2": 6000.0, "3": 4000.0},  # non-monotonic!
                "global_y_axes_mm": {"A": 0.0, "B": 4800.0},
            }
        },
        "held_views": [{"view_id": "F2", "reason_code": "alignment_failed"}],
        "column_schedule": {"KZ1": {"b_mm": 600.0, "h_mm": 600.0}},
        "beam_schedule": {"KL1": {"b_mm": 300.0, "h_mm": 750.0}},
    }

    elements = [
        # Floating beam (length 3000mm, no nearby support) + KL1(3) span mismatch + width mismatch (200 vs 300)
        {
            "element_id": "B-F1-0001",
            "category": "beam",
            "storey_id": "F1",
            "profile_mm": _rect_profile(20000.0, 20000.0, 3000.0, 200.0),
            "width_mm": 200.0,
            "height_mm": 600.0,
            "z_bottom_mm": 2400.0,
            "z_top_mm": 3000.0,
            "provenance": {"label": "KL1(3) 300x600", "chain_id": "F1-CH001"},
        },
        # Orphan door with invalid host_id and no wall on F1
        {
            "element_id": "DW-F1-0001",
            "category": "door",
            "ifc_class": "IfcDoor",
            "storey_id": "F1",
            "host_id": "W-MISSING-999",
            "profile_mm": _rect_profile(5000.0, 5000.0, 900.0, 200.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 2100.0,
        },
        # Degenerate inverted-Z element
        {
            "element_id": "W-F1-BADZ",
            "category": "wall",
            "storey_id": "F1",
            "profile_mm": _rect_profile(0.0, 0.0, 2000.0, 200.0),
            "z_bottom_mm": 3000.0,
            "z_top_mm": 2000.0,
        },
        # Column KZ1 footprint 400x400 vs schedule 600x600
        {
            "element_id": "C-F1-0001",
            "category": "column",
            "storey_id": "F1",
            "mark": "KZ1",
            "profile_mm": _rect_profile(1000.0, 1000.0, 400.0, 400.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 3000.0,
        },
    ]
    storeys = [
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0},
        {"storey_id": "F2", "storey_name": "二层", "elevation_mm": -100.0},  # non-monotonic!
    ]

    all_conflicts = run_four_family_validators(case_ctx, elements, storeys)
    codes_by_family: dict[str, set[str]] = {}
    for c in all_conflicts:
        codes_by_family.setdefault(c.validator_family, set()).add(c.code)

    assert "AXIS_REFLECTION_TRANSFORM" in codes_by_family.get("C_axis", set())
    assert "AXIS_SPACING_ERROR" in codes_by_family.get("C_axis", set())
    assert "AXIS_NON_MONOTONIC" in codes_by_family.get("C_axis", set())
    assert "HELD_UNALIGNED_VIEW" in codes_by_family.get("C_axis", set())

    assert "BEAM_FLOATING_END" in codes_by_family.get("C_geo", set())
    assert "ORPHAN_OPENING" in codes_by_family.get("C_geo", set())
    assert "DEGENERATE_INVERTED_Z" in codes_by_family.get("C_geo", set())

    assert "BEAM_SPAN_COUNT_MISMATCH" in codes_by_family.get("C_anno", set())
    assert "BEAM_WIDTH_ANNOTATION_MISMATCH" in codes_by_family.get("C_anno", set())
    assert "BEAM_HEIGHT_SCHEDULE_MISMATCH" in codes_by_family.get("C_anno", set())
    assert "COLUMN_SCHEDULE_FOOTPRINT_MISMATCH" in codes_by_family.get("C_anno", set())

    assert "STOREY_ELEVATION_NON_MONOTONIC" in codes_by_family.get("C_3D", set())


# ---------------------------------------------------------------------------
# Test 7: Online Mode Graceful Fallback When Env Vars Unset + Schedule Loop
# ---------------------------------------------------------------------------

def test_7_openai_compatible_unconfigured_falls_back_cleanly_and_loop_binds_schedule(monkeypatch):
    """When LLM env vars are unset, openai_compatible mode makes zero network calls & falls back."""
    for var in ("CAD2BIM_LLM_BASE_URL", "CAD2BIM_LLM_API_KEY", "CAD2BIM_LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)

    def _forbid_network(*args, **kwargs):
        raise AssertionError("Unconfigured openai_compatible mode must make zero network calls!")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    beam = {
        "element_id": "B-F1-0010",
        "category": "beam",
        "storey_id": "F1",
        "profile_mm": _rect_profile(3000.0, 0.0, 6000.0, 300.0),
        "width_mm": 300.0,
        "height_mm": 600.0,
        "z_top_mm": 3000.0,
        "z_bottom_mm": 2400.0,
        "provenance": {"label": "KL1(1) 300x600", "chain_id": "F1-CH010"},
    }
    col_l = {
        "element_id": "C-F1-0001",
        "category": "column",
        "storey_id": "F1",
        "profile_mm": _rect_profile(0.0, 0.0, 500.0, 500.0),
        "z_bottom_mm": 0.0,
        "z_top_mm": 3000.0,
    }
    col_r = {
        "element_id": "C-F1-0002",
        "category": "column",
        "storey_id": "F1",
        "profile_mm": _rect_profile(6000.0, 0.0, 500.0, 500.0),
        "z_bottom_mm": 0.0,
        "z_top_mm": 3000.0,
    }
    storeys = [{"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0}]
    case_ctx = {"beam_schedule": {"KL1": {"b_mm": 300.0, "h_mm": 750.0}}}

    revalidated, ledger_dict, final_conflicts = run_relation_ledger_loop(
        case_ctx,
        [beam, col_l, col_r],
        storeys,
        mode="openai_compatible",
    )

    by_id = {e["element_id"]: e for e in revalidated}
    assert by_id["B-F1-0010"]["height_mm"] == 750.0
    assert by_id["B-F1-0010"]["z_bottom_mm"] == 2250.0
    assert by_id["B-F1-0010"]["z_top_mm"] == 3000.0
    assert by_id["B-F1-0010"]["profile_mm"] == beam["profile_mm"]
    assert not any(c["code"] == "BEAM_HEIGHT_SCHEDULE_MISMATCH" for c in final_conflicts)
    assert "REQ-FAMILY-BIND-KL1" in ledger_dict["requirements"]
    assert ledger_dict["requirements"]["REQ-FAMILY-BIND-KL1"]["status"] == "satisfied"
    assert ledger_dict["requirements"]["REQ-LEVEL-F1"]["authorized_scope"] == ["storey_struct_top_z_mm"]


# ---------------------------------------------------------------------------
# Test 8: Fix Round 1 — Malformed Z & Invalid Storeys Never Crash Validators
# ---------------------------------------------------------------------------

def test_8_malformed_z_and_invalid_storeys_do_not_crash_validators():
    """Malformed Z strings/NaN/None in C_geo and invalid storeys in C_3D emit conflicts cleanly."""
    elements = [
        # Adjacent-storey column with malformed Z string (triggers adj_zs path in validate_c_geo)
        {
            "element_id": "C-B1-BADZ",
            "category": "column",
            "storey_id": "B1",
            "profile_mm": _rect_profile(0.0, 0.0, 500.0, 500.0),
            "z_bottom_mm": "bad_z",
            "z_top_mm": float("nan"),
        },
        # Beam on F1 with malformed Z string (triggers bm_zb/bm_zt path in validate_c_geo)
        {
            "element_id": "B-F1-BADZ",
            "category": "beam",
            "storey_id": "F1",
            "profile_mm": _rect_profile(15000.0, 15000.0, 3000.0, 300.0),
            "z_bottom_mm": "not_a_number",
            "z_top_mm": None,
        },
        # Malformed triangulated_mesh element
        {
            "element_id": "S-F1-BADMESH",
            "category": "slab",
            "storey_id": "F1",
            "geometry_type": "triangulated_mesh",
            "vertices_mm": [["oops", 0.0], [float("nan"), 100.0], [100.0, None]],
            "z_bottom_mm": 0.0,
            "z_top_mm": 120.0,
        },
        # Valid B1->F1 column pair with 200mm gap that C_3D should still catch despite bad siblings
        {
            "element_id": "C-B1-OK",
            "category": "column",
            "storey_id": "B1",
            "profile_mm": _rect_profile(6000.0, 4800.0, 600.0, 600.0),
            "z_bottom_mm": -4000.0,
            "z_top_mm": -200.0,
        },
        {
            "element_id": "C-F1-OK",
            "category": "column",
            "storey_id": "F1",
            "profile_mm": _rect_profile(6000.0, 4800.0, 600.0, 600.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 4000.0,
        },
    ]

    geo_conflicts = validate_c_geo(elements)
    geo_codes = {c.code for c in geo_conflicts}
    assert "DEGENERATE_INVERTED_Z" in geo_codes
    assert "DEGENERATE_ZERO_AREA" in geo_codes
    assert "BEAM_FLOATING_END" in geo_codes

    bad_storeys = [
        {"storey_id": "B1", "elevation_mm": -4000.0},
        {"storey_id": "BAD_NONE", "elevation_mm": None},
        {"storey_id": "BAD_STR", "elevation_mm": "bad"},
        {"storey_id": "BAD_INF", "elevation_mm": float("inf")},
        {"storey_id": "F1", "elevation_mm": 0.0},
    ]
    c3d_conflicts = validate_c_3d({"dual_levels": {"F1": {"struct_top_z_mm": "bad"}}}, elements, bad_storeys)
    c3d_codes = {c.code for c in c3d_conflicts}
    assert "STOREY_ELEVATION_INVALID" in c3d_codes
    assert "COLUMN_VERTICAL_GAP" in c3d_codes

    # End-to-end ledger loop must also survive malformed Z & invalid storeys cleanly
    reval, _ledger, _final_c = run_relation_ledger_loop(
        {"beam_schedule": {"f1:KL9": {"b_mm": 300.0, "h_mm": 700.0}}},
        elements,
        bad_storeys,
        mode="offline_deterministic",
    )
    by_id = {e["element_id"]: e for e in reval}
    assert by_id["C-B1-OK"]["z_top_mm"] == 0.0  # valid 200mm column gap still closed!


# ---------------------------------------------------------------------------
# Test 9: Fix Round 1 — Empty target_element_ids Wildcard Guard & Stale Edges
# ---------------------------------------------------------------------------

def test_9_empty_target_element_ids_cannot_wildcard_patch_and_stale_edges_pruned():
    """Empty `target_element_ids` MUST NOT act as a wildcard in `apply_scoped_patch`."""
    ledger = RelationLedger()
    ledger.register_requirement(
        RelationRequirement(
            req_id="REQ-LEVEL-F1",
            kind="dual_level",
            status="pending",
            authorized_scope={"z_top_mm", "storey_struct_top_z_mm"},
            target_element_ids=[],
        )
    )
    el = {
        "element_id": "C-B1-001",
        "category": "column",
        "storey_id": "B1",
        "profile_mm": _rect_profile(0.0, 0.0, 500.0, 500.0),
        "z_bottom_mm": -4000.0,
        "z_top_mm": -200.0,
    }
    elements_by_id = {"C-B1-001": el}

    with pytest.raises(ScopeViolationError) as exc_info:
        ledger.apply_scoped_patch(
            "REQ-LEVEL-F1",
            elements_by_id,
            [{"element_id": "C-B1-001", "updates": {"z_top_mm": 0.0}}],
        )
    assert "empty_target_element_scope" in str(exc_info.value)
    assert el["z_top_mm"] == -200.0

    # Non-numeric storey_struct_top_z_mm also rejected cleanly
    ledger.register_requirement(
        RelationRequirement(
            req_id="REQ-META-1",
            kind="dual_level",
            authorized_scope={"storey_struct_top_z_mm"},
            target_element_ids=["C-B1-001"],
        )
    )
    with pytest.raises(ScopeViolationError):
        ledger.apply_scoped_patch(
            "REQ-META-1",
            elements_by_id,
            [{"element_id": "C-B1-001", "updates": {"storey_struct_top_z_mm": "not_float"}}],
        )

    # Re-registering a requirement with updated depends_on prunes stale upstream edges
    ledger.register_requirement(
        RelationRequirement(req_id="REQ-UP-OLD", kind="schedule_bind", authorized_scope={"height_mm"})
    )
    ledger.register_requirement(
        RelationRequirement(req_id="REQ-UP-NEW", kind="schedule_bind", authorized_scope={"height_mm"})
    )
    ledger.register_requirement(
        RelationRequirement(
            req_id="REQ-DN",
            kind="beam_span_check",
            authorized_scope={"z_bottom_mm"},
            depends_on=["REQ-UP-OLD"],
        )
    )
    assert "REQ-DN" in ledger.dependency_graph["REQ-UP-OLD"]
    ledger.register_requirement(
        RelationRequirement(
            req_id="REQ-DN",
            kind="beam_span_check",
            authorized_scope={"z_bottom_mm"},
            depends_on=["REQ-UP-NEW"],
        )
    )
    assert "REQ-DN" not in ledger.dependency_graph["REQ-UP-OLD"]
    assert "REQ-DN" in ledger.dependency_graph["REQ-UP-NEW"]


# ---------------------------------------------------------------------------
# Test 10: Fix Round 1 — Sheet-Wrapper INSERT Anchored 50,000 mm Away
# ---------------------------------------------------------------------------

def test_10_crop_conflict_region_handles_distant_anchor_sheet_wrapper_insert():
    """Entities inside a large sheet-wrapper INSERT anchored 50,000 mm away MUST be cropped."""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # Large sheet-wrapper block anchored 50,000 mm away from the crop window at (-50000, -50000),
    # with local geometry shifted by (+50000, +50000) so world coords land around (6000, 4800),
    # plus a nested sub-block inside the wrapper to verify recursive block bbox calculation.
    sub_blk = doc.blocks.new("NESTED_COL_TAG")
    sub_blk.add_text("KZ-NESTED", dxfattribs={"layer": "0", "height": 200.0}).set_placement((0.0, 0.0))

    sheet_blk = doc.blocks.new("SHEET_WRAPPER_F1")
    sheet_blk.add_lwpolyline(
        [
            (55700.0, 54500.0),
            (56300.0, 54500.0),
            (56300.0, 55100.0),
            (55700.0, 55100.0),
        ],
        close=True,
        dxfattribs={"layer": "S-COL"},
    )
    sheet_blk.add_text("KL9(2) 300x700", dxfattribs={"layer": "BEAM_TEXT", "height": 250.0}).set_placement(
        (56000.0, 55000.0)
    )
    sheet_blk.add_blockref("NESTED_COL_TAG", (56100.0, 54800.0), dxfattribs={"layer": "S-COL-TEXT"})
    msp.add_blockref("SHEET_WRAPPER_F1", (-50000.0, -50000.0), dxfattribs={"layer": "0"})

    # Distant unrelated block also anchored at (-50000, -50000) with local coords near (0, 0) -> pruned!
    far_blk = doc.blocks.new("DISTANT_TITLE_BLOCK")
    far_blk.add_text("DISTANT_BLOCK_NOISE", dxfattribs={"layer": "TEXT", "height": 250.0}).set_placement(
        (0.0, 0.0)
    )
    msp.add_blockref("DISTANT_TITLE_BLOCK", (-50000.0, -50000.0), dxfattribs={"layer": "0"})

    frame = {
        "view_id": "F1",
        "transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "v_axes_dxf_mm": {"1": 0.0, "2": 6000.0},
        "h_axes_dxf_mm": {"A": 0.0, "B": 4800.0},
    }

    summary = crop_conflict_region(
        doc,
        frame,
        bbox_mm=[5500.0, 4300.0, 6500.0, 5300.0],
        pad_mm=1500.0,
        out_png=None,
    )
    text_vals = [t["text"] for t in summary["texts"]]
    assert "KL9(2) 300x700" in text_vals
    assert "KZ-NESTED" in text_vals
    nested_rec = next(t for t in summary["texts"] if t["text"] == "KZ-NESTED")
    assert nested_rec["layer"] == "S-COL-TEXT"  # layer "0" inherited from parent INSERT
    assert "DISTANT_BLOCK_NOISE" not in text_vals
    assert summary["segment_count"] >= 4
    # Virtual entity handle resolved via dxf_utils (non-None)
    assert all(t["handle"] is not None for t in summary["texts"])

    # Non-finite bbox_mm or pad_mm rejected cleanly
    with pytest.raises(ValueError):
        crop_conflict_region(doc, frame, bbox_mm=[0.0, 0.0, float("nan"), 1000.0])
    with pytest.raises(ValueError):
        crop_conflict_region(doc, frame, bbox_mm=[0.0, 0.0, 1000.0, 1000.0], pad_mm=float("inf"))


# ---------------------------------------------------------------------------
# Test 11: Fix Round 1 — validate_c_3d Passes Unbounded max_review_items Cap
# ---------------------------------------------------------------------------

def test_11_validate_c3d_does_not_silently_truncate_large_buildings(monkeypatch):
    """Verify validate_c_3d passes max_review_items >= max(5000, len(elements))."""
    import cad2bim.agent.validators as validators_mod

    captured_caps: list[int] = []

    def _spy_audit(elements, storeys, dual_levels=None, **kwargs):
        captured_caps.append(int(kwargs.get("max_review_items", 0)))
        return {"status": "OK", "summary": {}, "review_queue": []}

    monkeypatch.setattr(validators_mod, "audit_arch_struct_alignment", _spy_audit)

    storeys = [{"storey_id": "F1", "elevation_mm": 0.0}]
    validate_c_3d({}, [], storeys)
    assert captured_caps[-1] >= 5000

    large_elements = [{"element_id": f"E-{i}", "category": "wall", "storey_id": "F1"} for i in range(6000)]
    validate_c_3d({}, large_elements, storeys)
    assert captured_caps[-1] >= max(5000, len(large_elements))
