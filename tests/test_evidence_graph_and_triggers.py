# -*- coding: utf-8 -*-
"""Tests for Task 2: EvidenceGraph, host_relink read-only audit, and ledger trigger expansion."""

from __future__ import annotations

import copy
import json
import math

import ezdxf
import pytest

from cad2bim.agent import evidence_graph as eg_mod
from cad2bim.agent.evidence_graph import (
    EvidenceGraph,
    apply_verified_host_relinks,
    build_raw_dxf_face_confirmer,
)
from cad2bim.agent.ledger import (
    VALID_REQUIREMENT_KINDS,
    RelationLedger,
    is_opening_default_sill,
    is_opening_inferred_or_default_sill,
)


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]


def test_lineage_survives_multi_split_and_cycle_safe():
    g = EvidenceGraph(project="syn")
    v_id = g.record_view({"view_id": "V-F2", "source_file": "architecture.dxf", "sheet_kind": "plan"})
    o_id = g.record_observation({
        "view_id": v_id,
        "handle": "H1",
        "insert_path": [],
        "raw_text": "C1519B",
        "value": 1500.0,
        "unit": "mm",
        "dim_endpoints": [[0.0, 0.0], [1500.0, 0.0]],
        "crop_bbox_mm": [0.0, 0.0, 2000.0, 2000.0],
        "dedup_group_id": "DG-1",
    })
    c_id = g.record_clause({
        "clause_kind": "replace",
        "subject": "C1519B",
        "attribute": "sill_height_mm",
        "operator": "=",
        "condition": "F2-F3 axis 3-4",
        "exception": "F5 retain",
        "scope": ["F2", "F3"],
        "quote": "仅替代二至三层",
        "source": "R1",
    })
    i_id = g.record_instance({
        "element_id": "W-F2-RAW",
        "storey_id": "F2",
        "axis_span": "A/3-4",
        "code": "W200",
        "host_id": None,
        "bbox_xyz_mm": [0.0, 0.0, 0.0, 4000.0, 200.0, 3600.0],
        "category": "wall",
        "field_states": {"thickness_mm": "verified"},
    })
    r_id = g.record_relation({
        "src_id": c_id,
        "dst_id": i_id,
        "kind": "applies_to",
        "scope": "F2",
        "support_ids": [o_id],
        "counter_ids": [],
        "status": "pending",
    })
    assert v_id == "V-F2"
    assert all(isinstance(x, str) and x for x in (o_id, c_id, i_id, r_id))

    # Multi-split DAG
    g.record_lineage("W-F2-RAW", ["W-F2-A", "W-F2-B"], reason="opening_split", handles=["H1"])
    g.record_lineage("W-F2-A", ["W-F2-A1", "W-F2-A2"], reason="col_split", handles=("H1", "H2"))
    assert g.resolve_lineage("W-F2-RAW") == ["W-F2-A1", "W-F2-A2", "W-F2-B"]
    assert g.resolve_lineage("W-F2-A") == ["W-F2-A1", "W-F2-A2"]
    assert g.resolve_lineage("W-F2-B") == ["W-F2-B"]

    # Pure cycle must terminate safely without hanging
    g.record_lineage("CYC-A", ["CYC-B"], reason="merge_split")
    g.record_lineage("CYC-B", ["CYC-A"], reason="re_split")
    cyc_res = g.resolve_lineage("CYC-A")
    assert isinstance(cyc_res, list) and len(cyc_res) >= 1 and "CYC-B" in cyc_res

    # Self-loop must terminate safely
    g.record_lineage("SELF-1", ["SELF-1"], reason="noop")
    assert g.resolve_lineage("SELF-1") == ["SELF-1"]

    snap = g.to_dict()
    assert set(snap.keys()) >= {
        "views",
        "observations",
        "clauses",
        "instances",
        "relations",
        "lineage_edges",
    }
    assert json.loads(json.dumps(snap, ensure_ascii=False))["project"] == "syn"


def test_query_objects_in_bbox_filters_project_and_category():
    g = EvidenceGraph(project="proj_a")
    g.record_instance({
        "element_id": "WIN-1",
        "storey_id": "F2",
        "category": "window",
        "bbox_xyz_mm": [1000.0, 0.0, 900.0, 2500.0, 200.0, 2800.0],
    })
    g.record_instance({
        "element_id": "WALL-1",
        "storey_id": "F2",
        "category": "wall",
        "bbox_xyz_mm": [0.0, 0.0, 0.0, 4000.0, 200.0, 3600.0],
    })
    g.record_instance({
        "element_id": "WIN-FAR",
        "storey_id": "F2",
        "category": "window",
        "bbox_xyz_mm": [20000.0, 20000.0, 900.0, 21500.0, 20200.0, 2800.0],
    })
    g.record_instance({
        "element_id": "WIN-OTHER-PROJ",
        "project": "proj_b",
        "storey_id": "F2",
        "category": "window",
        "bbox_xyz_mm": [1000.0, 0.0, 900.0, 2500.0, 200.0, 2800.0],
    })

    hits_all = g.query_objects_in_bbox("proj_a", (500.0, -100.0, 0.0, 3000.0, 300.0, 4000.0))
    assert [h["element_id"] for h in hits_all] == ["WALL-1", "WIN-1"]

    hits_win = g.query_objects_in_bbox(
        "proj_a",
        (500.0, -100.0, 0.0, 3000.0, 300.0, 4000.0),
        categories={"window"},
    )
    assert [h["element_id"] for h in hits_win] == ["WIN-1"]

    hits_other = g.query_objects_in_bbox("proj_b", (500.0, -100.0, 0.0, 3000.0, 300.0, 4000.0))
    assert [h["element_id"] for h in hits_other] == ["WIN-OTHER-PROJ"]

    hits_empty = g.query_objects_in_bbox("proj_missing", (0.0, 0.0, 0.0, 5000.0, 5000.0, 5000.0))
    assert hits_empty == []


def test_audit_hosts_readonly_reuses_host_relink_without_mutation():
    base_prov = {"file": "arch.dxf", "view_id": "F1", "insert_path": []}
    # Reconstructable split wall: left jamb [0..1000], opening [1000..2500], right jamb [2500..4000],
    # head band [1000..2500] z=[2400..3600], sill band [1000..2500] z=[0..900].
    # Old host_id points to a distant wall W-DISTANT (>1m away), so restore_hosts should classify "relink".
    elements = [
        {
            "element_id": "W-LEFT",
            "category": "wall",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": _rect(0.0, 0.0, 1000.0, 200.0),
            "thickness_mm": 200.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "unit": "mm",
            "provenance": {**base_prov, "handles": ["H_WALL_SRC"], "source_detail": "wall_seg"},
        },
        {
            "element_id": "W-RIGHT",
            "category": "wall",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": _rect(2500.0, 0.0, 4000.0, 200.0),
            "thickness_mm": 200.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "unit": "mm",
            "provenance": {**base_prov, "handles": ["H_WALL_SRC"], "source_detail": "wall_seg"},
        },
        {
            "element_id": "W-SILL",
            "category": "wall",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": _rect(1000.0, 0.0, 2500.0, 200.0),
            "thickness_mm": 200.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 900.0,
            "unit": "mm",
            "provenance": {**base_prov, "handles": ["H_WALL_SRC", "H_WIN_1"], "source_detail": "opening_infill_wall"},
        },
        {
            "element_id": "W-HEAD",
            "category": "wall",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": _rect(1000.0, 0.0, 2500.0, 200.0),
            "thickness_mm": 200.0,
            "z_bottom_mm": 2400.0,
            "z_top_mm": 3600.0,
            "unit": "mm",
            "provenance": {**base_prov, "handles": ["H_WALL_SRC", "H_WIN_1"], "source_detail": "opening_infill_wall"},
        },
        {
            "element_id": "W-DISTANT",
            "category": "wall",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": _rect(5000.0, 0.0, 6000.0, 200.0),
            "thickness_mm": 200.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "unit": "mm",
            "provenance": {**base_prov, "handles": ["H_OTHER"], "source_detail": "wall_seg"},
        },
        {
            "element_id": "COL-1",
            "category": "column",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": _rect(0.0, 0.0, 500.0, 500.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "unit": "mm",
            "provenance": {**base_prov, "handles": ["H_COL"]},
        },
        # Separated (>1m) and relinkable opening
        {
            "element_id": "WIN-RELINK",
            "category": "window",
            "ifc_class": "IfcWindow",
            "storey_id": "F1",
            "host_id": "W-DISTANT",
            "void_profile_mm": _rect(1000.0, 0.0, 2500.0, 200.0),
            "width_mm": 1500.0,
            "host_thickness_mm": 200.0,
            "z_bottom_mm": 900.0,
            "z_top_mm": 2400.0,
            "unit": "mm",
            "provenance": {**base_prov, "handles": ["H_WIN_1"]},
        },
        # Non-wall host and missing void_profile_mm
        {
            "element_id": "DOOR-NONWALL",
            "category": "door",
            "ifc_class": "IfcDoor",
            "storey_id": "F1",
            "host_id": "COL-1",
            "width_mm": 900.0,
            "host_thickness_mm": 200.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 2100.0,
            "unit": "mm",
            "provenance": {**base_prov, "handles": ["H_DOOR_1"]},
        },
        # Missing host & different-level host
        {
            "element_id": "WIN-MISSING",
            "category": "window",
            "ifc_class": "IfcWindow",
            "storey_id": "F1",
            "host_id": "W-DOES-NOT-EXIST",
            "void_profile_mm": _rect(8000.0, 0.0, 9500.0, 200.0),
            "width_mm": 1500.0,
            "host_thickness_mm": 200.0,
            "z_bottom_mm": 900.0,
            "z_top_mm": 2400.0,
            "unit": "mm",
            "provenance": {**base_prov, "handles": ["H_WIN_2"]},
        },
        {
            "element_id": "WIN-DIFFLVL",
            "category": "window",
            "ifc_class": "IfcWindow",
            "storey_id": "F2",
            "host_id": "W-DISTANT",
            "void_profile_mm": _rect(5000.0, 0.0, 6000.0, 200.0),
            "width_mm": 1000.0,
            "host_thickness_mm": 200.0,
            "z_bottom_mm": 4500.0,
            "z_top_mm": 6000.0,
            "unit": "mm",
            "provenance": {**base_prov, "handles": ["H_WIN_3"]},
        },
    ]
    before = copy.deepcopy(elements)
    g = EvidenceGraph(project="syn")
    audit = g.audit_hosts_readonly(elements)

    # Caller elements MUST be 100% unmutated (default confirm=None keeps host_relink safe gate).
    assert elements == before

    assert audit["checked"] == 4
    assert audit["relinkable_count"] == 0
    assert audit["pending_dxf_confirm_count"] == 1
    assert audit["clash_held_count"] == 0
    assert audit["separated_gt_50mm"] == 1
    assert audit["separated_gt_1m"] == 1
    assert audit["absent_or_non_wall"] == 2  # COL-1 + W-DOES-NOT-EXIST
    assert audit["different_level"] == 1  # WIN-DIFFLVL -> W-DISTANT on F1
    assert audit["held_count"] == 4
    assert audit["verified_count"] == 0
    assert audit["preserve_touching_count"] == 0
    assert isinstance(audit["traces_sample"], list) and len(audit["traces_sample"]) >= 1
    assert any(
        t["element_id"] == "WIN-RELINK"
        and t["status"] == "held"
        and t["anchor"] == "W-LEFT"
        and t["raw_dxf"] == "unchecked"
        for t in audit["traces_sample"]
    )
    assert json.dumps(audit, ensure_ascii=False)

    # With raw-DXF dual-face confirmation callback, the separated candidate becomes relinkable
    # while caller `elements` remain untouched.
    audit_confirmed = g.audit_hosts_readonly(elements, confirm=lambda _op, _tr: "both_faces")
    assert elements == before
    assert audit_confirmed["checked"] == 4
    assert audit_confirmed["relinkable_count"] == 1
    assert audit_confirmed["pending_dxf_confirm_count"] == 0
    assert audit_confirmed["held_count"] == 3
    assert any(
        t["element_id"] == "WIN-RELINK"
        and t["status"] == "relink"
        and t["anchor"] == "W-LEFT"
        and t["raw_dxf"] == "both_faces"
        for t in audit_confirmed["traces_sample"]
    )


def test_ledger_queues_inferred_full_height_and_isolates_revision_scope():
    assert "revision_scope_verify" in VALID_REQUIREMENT_KINDS
    els = [
        {
            "element_id": "DW-F4-001",
            "category": "window",
            "storey_id": "F4",
            "sill_mm": 0.0,
            "center_mm": [13600.0, 0.0],
            "provenance": {
                "code": "C1528B",
                "field_evidence": {
                    "sill_height_mm": {
                        "value": 0.0,
                        "tier": "T2",
                        "status": "inferred",
                        "source": "code_full_height_rule",
                    }
                },
            },
        },
        {
            "element_id": "DW-F4-002",
            "category": "window",
            "storey_id": "F4",
            "sill_mm": 1800.0,
            "center_mm": [20000.0, 0.0],
            "provenance": {
                "code": "C1206H",
                "field_evidence": {
                    "sill_height_mm": {
                        "value": 1800.0,
                        "tier": "T2",
                        "status": "inferred",
                        "source": "code_high_window_rule",
                    }
                },
            },
        },
        {
            "element_id": "DW-F5-001",
            "category": "window",
            "storey_id": "F5",
            "sill_mm": 900.0,
            "center_mm": [13600.0, 0.0],
            "provenance": {
                "code": "C1519B",
                "field_evidence": {
                    "sill_height_mm": {
                        "value": 900.0,
                        "tier": "T3",
                        "status": "unknown_default",
                        "source": "default_900",
                    }
                },
            },
        },
        {
            "element_id": "DW-F2-001",
            "category": "window",
            "storey_id": "F2",
            "sill_mm": 900.0,
            "center_mm": [13600.0, 0.0],
            "provenance": {
                "code": "C1519B",
                "field_evidence": {
                    "sill_height_mm": {
                        "value": 900.0,
                        "tier": "T3",
                        "status": "unknown_default",
                        "source": "default_900",
                    }
                },
            },
        },
    ]

    assert is_opening_default_sill(els[0]) is False
    assert is_opening_inferred_or_default_sill(els[0]) is True
    assert is_opening_inferred_or_default_sill(els[1]) is True
    assert is_opening_default_sill(els[2]) is True
    assert is_opening_inferred_or_default_sill(els[2]) is True

    rev_scopes = [{
        "revision_id": "R1",
        "scope_floors": ["F2", "F3", "F4", "F5"],  # F5 explicitly retained below -> MUST be excluded!
        "retains_floors": ["F5"],
        "axis_bbox_xy_mm": [12200.0, -500.0, 15000.0, 500.0],
        "target_codes": ["C1519B", "C1528B"],
    }]
    ledger = RelationLedger()
    issues = ledger.enqueue_field_evidence_issues(
        els,
        include_inferred_sills=True,
        revision_scopes=rev_scopes,
    )

    inferred_issues = [it for it in issues if it.get("code") == "OPENING_SILL_INFERRED"]
    default_issues = [it for it in issues if it.get("code") == "OPENING_SILL_DEFAULT"]
    rev_hits = [it for it in issues if it.get("code") == "REVISION_SCOPE_REVIEW"]

    assert any("DW-F4-001" in it["affected_element_ids"] for it in inferred_issues)
    assert any("DW-F4-002" in it["affected_element_ids"] for it in inferred_issues)
    assert all("DW-F5-001" not in it["affected_element_ids"] for it in inferred_issues)
    assert any("DW-F5-001" in it["affected_element_ids"] for it in default_issues)
    assert any("DW-F2-001" in it["affected_element_ids"] for it in default_issues)

    # Exact revision isolation: DW-F4-001 and DW-F2-001 hit; DW-F4-002 (outside bbox) & DW-F5-001 (retained) excluded!
    assert len(rev_hits) == 2
    rev_eids = {eid for it in rev_hits for eid in it["affected_element_ids"]}
    assert rev_eids == {"DW-F4-001", "DW-F2-001"}
    assert "DW-F5-001" not in rev_eids

    # Check registered requirements & C_anno conflicts
    for it in rev_hits:
        req = ledger.requirements[it["req_id"]]
        assert req.kind == "revision_scope_verify"
        assert req.authorized_scope == {"sill_mm", "sill_height_mm", "z_bottom_mm", "z_top_mm"}
        assert any(
            c.validator_family == "C_anno"
            and c.code == "REVISION_SCOPE_REVIEW"
            and c.req_id == it["req_id"]
            for c in ledger.conflicts
        )


def test_ledger_backward_compat_default_only():
    els = [
        {
            "element_id": "DW-F4-INF",
            "category": "window",
            "storey_id": "F4",
            "sill_mm": 0.0,
            "center_mm": [1000.0, 0.0],
            "provenance": {
                "code": "C1528B",
                "field_evidence": {
                    "sill_height_mm": {
                        "value": 0.0,
                        "tier": "T2",
                        "status": "inferred",
                        "source": "code_full_height_rule",
                    }
                },
            },
        },
        {
            "element_id": "DW-F1-DEF",
            "category": "window",
            "storey_id": "F1",
            "sill_mm": 900.0,
            "center_mm": [1000.0, 0.0],
            "provenance": {
                "code": "C1519B",
                "field_evidence": {
                    "sill_height_mm": {
                        "value": 900.0,
                        "tier": "T3",
                        "status": "unknown_default",
                        "source": "default_900",
                    }
                },
            },
        },
    ]
    ledger = RelationLedger()
    issues = ledger.enqueue_field_evidence_issues(els, include_inferred_sills=False)
    assert len(issues) == 1
    assert issues[0]["code"] == "OPENING_SILL_DEFAULT"
    assert issues[0]["affected_element_ids"] == ["DW-F1-DEF"]
    assert "bbox_mm" in issues[0]


def test_ledger_revision_scope_empty_codes_and_unscoped_guard():
    els = [
        {
            "element_id": "WIN-F2-1",
            "category": "window",
            "storey_id": "F2",
            "sill_mm": 900.0,
            "center_mm": [1000.0, 0.0],
            "void_profile_mm": _rect(500.0, 0.0, 1500.0, 200.0),
            "provenance": {"code": "C1519B"},
        },
        {
            "element_id": "WIN-F2-2",
            "category": "window",
            "storey_id": "F2",
            "sill_mm": 900.0,
            "center_mm": [8000.0, 0.0],
            "void_profile_mm": _rect(7500.0, 0.0, 8500.0, 200.0),
            "provenance": {"code": "C1212"},
        },
    ]

    # 1. Explicit empty target_codes=[] MUST match 0 windows even with bbox or allow_full_storey=True
    ledger_empty = RelationLedger()
    issues_empty = ledger_empty.enqueue_field_evidence_issues(
        els,
        revision_scopes=[{
            "revision_id": "R1",
            "scope_floors": ["F2"],
            "target_codes": [],
            "axis_bbox_xy_mm": [0.0, -500.0, 10000.0, 500.0],
            "allow_full_storey": True,
        }],
    )
    assert [it for it in issues_empty if it["code"] == "REVISION_SCOPE_REVIEW"] == []

    # 2. Un-scoped revision (no axis_bbox_xy_mm, no target_codes) skipped by default
    ledger_unscoped = RelationLedger()
    issues_unscoped = ledger_unscoped.enqueue_field_evidence_issues(
        els,
        revision_scopes=[{
            "revision_id": "R2",
            "scope_floors": ["F2"],
        }],
    )
    assert [it for it in issues_unscoped if it["code"] == "REVISION_SCOPE_REVIEW"] == []

    # 3. Explicit allow_full_storey=True enables full-floor revision matching
    ledger_full = RelationLedger()
    issues_full = ledger_full.enqueue_field_evidence_issues(
        els,
        revision_scopes=[{
            "revision_id": "R2",
            "scope_floors": ["F2"],
            "allow_full_storey": True,
        }],
    )
    full_hits = [it for it in issues_full if it["code"] == "REVISION_SCOPE_REVIEW"]
    assert {eid for it in full_hits for eid in it["affected_element_ids"]} == {"WIN-F2-1", "WIN-F2-2"}
    assert all(it["bbox_mm"] is not None for it in full_hits)


def test_audit_hosts_readonly_handles_duplicate_id_and_different_level_xy():
    g = EvidenceGraph(project="syn")
    dup_elements = [
        {"element_id": "W-DUP", "category": "wall", "storey_id": "F1", "profile_mm": _rect(0, 0, 1000, 200)},
        {"element_id": "W-DUP", "category": "wall", "storey_id": "F1", "profile_mm": _rect(2000, 0, 3000, 200)},
        {"element_id": "WIN-1", "category": "window", "storey_id": "F1", "host_id": "W-DUP"},
    ]
    res_dup = g.audit_hosts_readonly(dup_elements)
    assert "error" in res_dup and "ValueError" in res_dup["error"]
    assert res_dup["checked"] == 1

    # Different-level opening separated in XY must NOT pollute separated_gt_50mm / separated_gt_1m
    diff_lvl_els = [
        {
            "element_id": "W-F1",
            "category": "wall",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": _rect(0.0, 0.0, 1000.0, 200.0),
            "thickness_mm": 200.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "unit": "mm",
        },
        {
            "element_id": "WIN-F2-FAR",
            "category": "window",
            "ifc_class": "IfcWindow",
            "storey_id": "F2",
            "host_id": "W-F1",
            "void_profile_mm": _rect(5000.0, 0.0, 6500.0, 200.0),
            "width_mm": 1500.0,
            "host_thickness_mm": 200.0,
            "z_bottom_mm": 4500.0,
            "z_top_mm": 6000.0,
            "unit": "mm",
        },
    ]
    res_diff = g.audit_hosts_readonly(diff_lvl_els)
    assert res_diff["different_level"] == 1
    assert res_diff["xy_separated_different_level"] == 1
    assert res_diff["separated_gt_50mm"] == 0
    assert res_diff["separated_gt_1m"] == 0


def test_evidence_graph_to_dict_scrubs_string_secrets(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-super-secret-env-key-987654")
    g = EvidenceGraph(project="syn")
    g.record_observation({
        "obs_id": "OBS-SEC",
        "raw_text": "auth Bearer eyJhbGciOiJIUzI1NiJ9.abcdef and key sk-testsecret1234567890",
        "value": "env ds-super-secret-env-key-987654",
    })
    snap = g.to_dict()
    dumped = json.dumps(snap, ensure_ascii=False)
    assert "eyJhbGciOiJIUzI1NiJ9.abcdef" not in dumped
    assert "sk-testsecret1234567890" not in dumped
    assert "ds-super-secret-env-key-987654" not in dumped
    assert "[REDACTED]" in dumped


def _make_split_wall_case(
    *,
    wall_handles: list[str],
    op_handles: list[str],
    file_name: str = "architecture.dxf",
    insert_path: list[str] | None = None,
    with_clash: bool = False,
) -> list[dict]:
    base_prov = {
        "file": file_name,
        "view_id": "F1",
        "insert_path": list(insert_path or []),
    }
    elements = [
        {
            "element_id": "W-LEFT",
            "category": "wall",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": _rect(0.0, 0.0, 1000.0, 200.0),
            "thickness_mm": 200.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "unit": "mm",
            "provenance": {**base_prov, "handles": list(wall_handles), "source_detail": "wall_seg"},
        },
        {
            "element_id": "W-RIGHT",
            "category": "wall",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": _rect(2500.0, 0.0, 4000.0, 200.0),
            "thickness_mm": 200.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "unit": "mm",
            "provenance": {**base_prov, "handles": list(wall_handles), "source_detail": "wall_seg"},
        },
        {
            "element_id": "W-SILL",
            "category": "wall",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": _rect(1000.0, 0.0, 2500.0, 200.0),
            "thickness_mm": 200.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 900.0,
            "unit": "mm",
            "provenance": {
                **base_prov,
                "handles": list(wall_handles) + list(op_handles),
                "source_detail": "opening_infill_wall",
            },
        },
        {
            "element_id": "W-HEAD",
            "category": "wall",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": _rect(1000.0, 0.0, 2500.0, 200.0),
            "thickness_mm": 200.0,
            "z_bottom_mm": 2400.0,
            "z_top_mm": 3600.0,
            "unit": "mm",
            "provenance": {
                **base_prov,
                "handles": list(wall_handles) + list(op_handles),
                "source_detail": "opening_infill_wall",
            },
        },
        {
            "element_id": "W-DISTANT",
            "category": "wall",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": _rect(8000.0, 0.0, 9000.0, 200.0),
            "thickness_mm": 200.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "unit": "mm",
            "provenance": {**base_prov, "handles": ["H_DIST"], "source_detail": "wall_seg"},
        },
        {
            "element_id": "WIN-1",
            "category": "window",
            "ifc_class": "IfcWindow",
            "storey_id": "F1",
            "host_id": "W-DISTANT",
            "center_mm": [1750.0, 100.0],
            "angle_rad": 0.0,
            "width_mm": 1500.0,
            "host_thickness_mm": 200.0,
            "void_profile_mm": _rect(1000.0, 0.0, 2500.0, 200.0),
            "profile_mm": _rect(1000.0, 70.0, 2500.0, 130.0),
            "z_bottom_mm": 900.0,
            "z_top_mm": 2400.0,
            "unit": "mm",
            "provenance": {**base_prov, "handles": list(op_handles)},
        },
    ]
    if with_clash:
        elements.append({
            "element_id": "W-CLASH",
            "category": "wall",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": _rect(1600.0, -500.0, 1800.0, 700.0),
            "thickness_mm": 200.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "unit": "mm",
            "provenance": {**base_prov, "handles": ["H_CLASH"], "source_detail": "wall_seg"},
        })
    return elements


def test_raw_dxf_face_confirmer_and_apply_verified_host_relinks_matrix(monkeypatch):
    # 1. both_faces with translated + 90-deg rotated orthogonal transform_2d
    # Local -> World: wx = -ly + 10000, wy = lx - 5000  =>  lx = wy + 5000, ly = 10000 - wx
    m_rot = [[0.0, -1.0, 10000.0], [1.0, 0.0, -5000.0], [0.0, 0.0, 1.0]]

    def _w2l(wx: float, wy: float) -> tuple[float, float]:
        return (wy + 5000.0, 10000.0 - wx)

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    l_bot = msp.add_line(_w2l(0.0, 0.0), _w2l(4000.0, 0.0))
    l_top = msp.add_line(_w2l(0.0, 200.0), _w2l(4000.0, 200.0))
    h_bot, h_top = l_bot.dxf.handle, l_top.dxf.handle

    els = _make_split_wall_case(wall_handles=[h_bot, h_top], op_handles=["H_OP_1"])
    frames = {"F1": {"transform_2d": m_rot}}

    # Missing doc_arch or frames -> safe no-op without mutating elements
    noop_els, noop_meta = apply_verified_host_relinks(els, doc_arch=None, frames_by_view=frames)
    assert noop_meta["applied"] is False
    assert noop_meta["relinked_count"] == 0
    assert noop_meta["geometry_unchanged"] is True
    assert next(e for e in noop_els if e["element_id"] == "WIN-1")["host_id"] == "W-DISTANT"

    # Strict verified relink succeeds with both_faces
    updated, meta = apply_verified_host_relinks(els, doc_arch=doc, frames_by_view=frames)
    assert meta["applied"] is True
    assert meta["relinked_count"] == 1
    assert meta["geometry_unchanged"] is True
    assert meta["raw_dxf_counts"] == {"both_faces": 1}
    assert meta["strict_roles"] == {"paired_jamb": 1}
    assert meta["strict_types"] == {"window": 1}
    win_after = next(e for e in updated if e["element_id"] == "WIN-1")
    assert win_after["host_id"] == "W-LEFT"
    assert win_after["provenance"]["host_before_relink"]["host_id"] == "W-DISTANT"
    # Original input list never mutated
    assert next(e for e in els if e["element_id"] == "WIN-1")["host_id"] == "W-DISTANT"

    # Idempotent on repeat run
    updated2, meta2 = apply_verified_host_relinks(updated, doc_arch=doc, frames_by_view=frames)
    assert meta2["applied"] is True
    assert meta2["relinked_count"] == 0
    assert next(e for e in updated2 if e["element_id"] == "WIN-1")["host_id"] == "W-LEFT"

    # 2. one_face only -> held, host_id untouched
    els_one = _make_split_wall_case(wall_handles=[h_bot], op_handles=["H_OP_1"])
    upd_one, meta_one = apply_verified_host_relinks(els_one, doc_arch=doc, frames_by_view=frames)
    assert meta_one["applied"] is True
    assert meta_one["relinked_count"] == 0
    assert meta_one["raw_dxf_counts"] == {"one_face": 1}
    assert next(e for e in upd_one if e["element_id"] == "WIN-1")["host_id"] == "W-DISTANT"

    # 3. clash_ids present -> held even when raw DXF confirms both_faces
    els_clash = _make_split_wall_case(wall_handles=[h_bot, h_top], op_handles=["H_OP_1"], with_clash=True)
    upd_clash, meta_clash = apply_verified_host_relinks(els_clash, doc_arch=doc, frames_by_view=frames)
    assert meta_clash["relinked_count"] == 0
    assert meta_clash["raw_dxf_counts"] == {"both_faces": 1}
    assert meta_clash["strict_reasons"].get("洞内穿墙") == 1
    assert next(e for e in upd_clash if e["element_id"] == "WIN-1")["host_id"] == "W-DISTANT"

    # 4. insert_path non-empty -> missing_transform
    els_ins = _make_split_wall_case(wall_handles=[h_bot, h_top], op_handles=["H_OP_1"], insert_path=["BLK_A"])
    upd_ins, meta_ins = apply_verified_host_relinks(els_ins, doc_arch=doc, frames_by_view=frames)
    assert meta_ins["relinked_count"] == 0
    assert meta_ins["raw_dxf_counts"] == {"missing_transform": 1}
    assert next(e for e in upd_ins if e["element_id"] == "WIN-1")["host_id"] == "W-DISTANT"

    # 5. unhandled file -> unhandled_file
    els_file = _make_split_wall_case(wall_handles=[h_bot, h_top], op_handles=["H_OP_1"], file_name="structure.dxf")
    _, meta_file = apply_verified_host_relinks(els_file, doc_arch=doc, frames_by_view=frames)
    assert meta_file["relinked_count"] == 0
    assert meta_file["raw_dxf_counts"] == {"unhandled_file": 1}

    # 6. non-orthogonal transform (scaled 2x) -> invalid_transform
    bad_frames = {"F1": {"transform_2d": [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]]}}
    _, meta_bad = apply_verified_host_relinks(els, doc_arch=doc, frames_by_view=bad_frames)
    assert meta_bad["relinked_count"] == 0
    assert meta_bad["raw_dxf_counts"] == {"invalid_transform": 1}

    # 7. Geometry-unchanged invariant fail-closed check
    def _corrupt_restore(items, *, confirm=None, preview=False):
        mut = copy.deepcopy(items)
        mut[0]["z_top_mm"] = 9999.0
        return mut, [{"element_id": "WIN-1", "status": "relink", "anchor_role": "paired_jamb", "raw_dxf": "both_faces"}]

    monkeypatch.setattr(eg_mod, "_restore_hosts", _corrupt_restore)
    safe_out, safe_meta = apply_verified_host_relinks(els, doc_arch=doc, frames_by_view=frames)
    assert safe_meta["applied"] is False
    assert safe_meta["geometry_unchanged"] is False
    assert safe_meta["relinked_count"] == 0
    assert safe_out[0]["z_top_mm"] == 3600.0


def test_raw_dxf_face_confirmer_double_leaf_faces():
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # Opening centered at (1000, 0), width=1500 (x in [250, 1750]), thickness=200 (y in [-100, 100]).
    # Wall face lines terminate at outer leaf edges x=230 and x=1770 (20 mm outside nominal width),
    # so base check_faces returns "not_confirmed" and double_leaf_span expands width to 1540.
    lf_l = msp.add_lwpolyline([(230.0, 0.0), (270.0, 0.0), (270.0, 750.0), (230.0, 750.0)], close=True)
    lf_r = msp.add_lwpolyline([(1730.0, 0.0), (1770.0, 0.0), (1770.0, 750.0), (1730.0, 750.0)], close=True)
    wf_top = msp.add_line((-1000.0, 100.0), (230.0, 100.0))
    wf_bot = msp.add_line((-1000.0, -100.0), (230.0, -100.0))

    h_leaves = [lf_l.dxf.handle, lf_r.dxf.handle]
    h_wall = [wf_top.dxf.handle, wf_bot.dxf.handle]
    base_prov = {"file": "architecture.dxf", "view_id": "F1", "insert_path": []}
    els = [
        {
            "element_id": "W-HEAD-DOOR",
            "category": "wall",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": _rect(250.0, -100.0, 1750.0, 100.0),
            "thickness_mm": 200.0,
            "z_bottom_mm": 2100.0,
            "z_top_mm": 3600.0,
            "unit": "mm",
            "provenance": {
                **base_prov,
                "handles": h_wall + h_leaves,
                "source_detail": "opening_infill_wall",
            },
        },
        {
            "element_id": "W-DISTANT",
            "category": "wall",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": _rect(8000.0, -100.0, 9000.0, 100.0),
            "thickness_mm": 200.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "unit": "mm",
            "provenance": {**base_prov, "handles": ["H_OTHER"], "source_detail": "wall_seg"},
        },
        {
            "element_id": "DOOR-DBL",
            "category": "door",
            "ifc_class": "IfcDoor",
            "storey_id": "F1",
            "host_id": "W-DISTANT",
            "center_mm": [1000.0, 0.0],
            "angle_rad": 0.0,
            "width_mm": 1500.0,
            "host_thickness_mm": 200.0,
            "void_profile_mm": _rect(250.0, -100.0, 1750.0, 100.0),
            "profile_mm": _rect(250.0, -30.0, 1750.0, 30.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 2100.0,
            "unit": "mm",
            "provenance": {**base_prov, "handles": h_leaves},
        },
    ]
    frames = {"F1": {"transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}}
    confirmer = build_raw_dxf_face_confirmer(doc, frames, els)
    assert callable(confirmer)

    updated, meta = apply_verified_host_relinks(els, doc_arch=doc, frames_by_view=frames)
    assert meta["applied"] is True
    assert meta["relinked_count"] == 1
    assert meta["raw_dxf_counts"] == {"double_leaf_faces": 1}
    assert meta["strict_roles"] == {"head_member": 1}
    assert meta["strict_types"] == {"door": 1}
    assert meta["geometry_unchanged"] is True
    door_after = next(e for e in updated if e["element_id"] == "DOOR-DBL")
    assert door_after["host_id"] == "W-HEAD-DOOR"


def test_merged_continuous_infill_band_preserves_paired_jamb_relink():
    from cad2bim.adapters.codex_bridge import merge_collinear_wall_runs_via_codex

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    l_bot = msp.add_line((0.0, 0.0), (5000.0, 0.0))
    l_top = msp.add_line((0.0, 200.0), (5000.0, 200.0))
    h_wall = [l_bot.dxf.handle, l_top.dxf.handle]
    base_prov = {"file": "architecture.dxf", "view_id": "F1", "insert_path": []}

    # Two adjacent single-opening sill bands that P15 merges into one continuous band
    walls = [
        {
            "element_id": "W-L",
            "category": "wall",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": _rect(0.0, 0.0, 1000.0, 200.0),
            "centerline_mm": [[0.0, 100.0], [1000.0, 100.0]],
            "thickness_mm": 200.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "unit": "mm",
            "provenance": {**base_prov, "handles": h_wall, "source_detail": "computed_double_line"},
        },
        {
            "element_id": "W-R",
            "category": "wall",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": _rect(2500.0, 0.0, 3500.0, 200.0),
            "centerline_mm": [[2500.0, 100.0], [3500.0, 100.0]],
            "thickness_mm": 200.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "unit": "mm",
            "provenance": {**base_prov, "handles": h_wall, "source_detail": "computed_double_line"},
        },
        {
            "element_id": "W-SILL-1",
            "category": "wall",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": _rect(1000.0, 0.0, 2500.0, 200.0),
            "centerline_mm": [[1000.0, 100.0], [2500.0, 100.0]],
            "thickness_mm": 200.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 900.0,
            "unit": "mm",
            "provenance": {
                **base_prov,
                "handles": h_wall + ["H_W1"],
                "source_detail": "opening_infill_wall",
                "opening_id": "WIN-A",
            },
        },
        {
            "element_id": "W-SILL-2",
            "category": "wall",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": _rect(2500.0, 0.0, 4000.0, 200.0),
            "centerline_mm": [[2500.0, 100.0], [4000.0, 100.0]],
            "thickness_mm": 200.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 900.0,
            "unit": "mm",
            "provenance": {
                **base_prov,
                "handles": h_wall + ["H_W2"],
                "source_detail": "opening_infill_wall",
                "opening_id": "WIN-B",
            },
        },
        {
            "element_id": "W-DIST",
            "category": "wall",
            "storey_id": "F1",
            "geometry_type": "vertical_extrusion",
            "profile_mm": _rect(9000.0, 0.0, 10000.0, 200.0),
            "centerline_mm": [[9000.0, 100.0], [10000.0, 100.0]],
            "thickness_mm": 200.0,
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "unit": "mm",
            "provenance": {**base_prov, "handles": ["H_D"], "source_detail": "computed_double_line"},
        },
    ]
    win = {
        "element_id": "WIN-A",
        "category": "window",
        "ifc_class": "IfcWindow",
        "storey_id": "F1",
        "host_id": "W-DIST",
        "center_mm": [1750.0, 100.0],
        "angle_rad": 0.0,
        "width_mm": 1500.0,
        "host_thickness_mm": 200.0,
        "void_profile_mm": _rect(1000.0, 0.0, 2500.0, 200.0),
        "profile_mm": _rect(1000.0, 70.0, 2500.0, 130.0),
        "z_bottom_mm": 900.0,
        "z_top_mm": 2400.0,
        "unit": "mm",
        "provenance": {**base_prov, "handles": ["H_W1"]},
    }
    merged_walls = merge_collinear_wall_runs_via_codex(walls, [win])
    band = next(w for w in merged_walls if w["provenance"].get("p15_merged_count", 0) >= 2)
    assert band["provenance"]["source_detail"] == "opening_infill_band"
    assert "opening_id" not in band["provenance"]
    assert band["provenance"]["opening_ids"] == ["WIN-A", "WIN-B"]

    frames = {"F1": {"transform_2d": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}}
    updated, meta = apply_verified_host_relinks(merged_walls + [win], doc_arch=doc, frames_by_view=frames)
    assert meta["relinked_count"] == 1
    assert meta["strict_roles"] == {"paired_jamb": 1}
    assert next(e for e in updated if e["element_id"] == "WIN-A")["host_id"] == "W-L"
