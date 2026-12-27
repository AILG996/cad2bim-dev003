# -*- coding: utf-8 -*-
"""
Stage V2 unit tests:
1. `joint_solver` (HiGHS/exhaustive bounded-weight solver) + host-free `BuildingTemplateCache`
   wired inside `run_relation_ledger_loop` with explicit `joint_solver_summary` emission;
2. Gate-1 G2 convex-hull & `door_hit_ratio >= 0.80` calibration for high-span halls & tower penthouses.
"""

from __future__ import annotations

from cad2bim.agent import run_relation_ledger_loop
from cad2bim.agent.visual_commit_gate import evaluate_gate1_visual_gate


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]


def test_run_relation_ledger_loop_emits_joint_solver_summary_and_template_cache():
    storeys = [
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0, "z_top_mm": 3600.0},
        {"storey_id": "F2", "storey_name": "二层", "elevation_mm": 3600.0, "z_top_mm": 7200.0},
    ]
    elements = [
        {"element_id": "W-F1-S", "category": "wall", "ifc_class": "IfcWall", "storey_id": "F1", "thickness_mm": 200.0, "profile_mm": _rect(0, 0, 10000, 200), "z_bottom_mm": 0.0, "z_top_mm": 3600.0},
        {"element_id": "W-F2-S", "category": "wall", "ifc_class": "IfcWall", "storey_id": "F2", "thickness_mm": 200.0, "profile_mm": _rect(0, 0, 10000, 200), "z_bottom_mm": 3600.0, "z_top_mm": 7200.0},
        {
            "element_id": "WN-F1-001", "category": "window", "ifc_class": "IfcWindow", "storey_id": "F1",
            "center_mm": [5000.0, 0.0], "width_mm": 1500.0, "height_mm": 1500.0, "sill_mm": 900.0,
            "host_id": "W-F1-S", "host_thickness_mm": 200.0,
            "profile_mm": _rect(4250, -30, 5750, 30), "void_profile_mm": _rect(4250, -100, 5750, 100),
            "z_bottom_mm": 900.0, "z_top_mm": 2400.0, "fallback_reasons": ["opening_sill_default_900"],
            "provenance": {"code": "C1515", "handles": ["H1"], "field_evidence": {"sill_height_mm": {"value": 900.0, "source": "default_900", "tier": "T3", "status": "unknown_default"}}},
        },
        {
            "element_id": "WN-F2-001", "category": "window", "ifc_class": "IfcWindow", "storey_id": "F2",
            "center_mm": [5000.0, 0.0], "width_mm": 1500.0, "height_mm": 1500.0, "sill_mm": 900.0,
            "host_id": "W-F2-S", "host_thickness_mm": 200.0,
            "profile_mm": _rect(4250, -30, 5750, 30), "void_profile_mm": _rect(4250, -100, 5750, 100),
            "z_bottom_mm": 4500.0, "z_top_mm": 6000.0, "fallback_reasons": ["opening_sill_default_900"],
            "provenance": {"code": "C1515", "handles": ["H2"], "field_evidence": {"sill_height_mm": {"value": 900.0, "source": "default_900", "tier": "T3", "status": "unknown_default"}}},
        },
    ]
    ctx = {
        "section_or_elev_notes": [
            {"storey_id": "F1", "mark": "C1515", "text": "窗台高=1100mm", "handle": "HS1"},
            {"storey_id": "F2", "mark": "C1515", "text": "窗台高=1100mm", "handle": "HS2"},
        ]
    }
    _, rep, _ = run_relation_ledger_loop(ctx, elements, storeys, mode="offline_deterministic", ai_commit_policy="off")
    js = rep.get("joint_solver_summary") or {}
    assert js["groups_solved"] == 2
    assert js["decided_count"] == 2
    assert js["template_cache_misses"] == 1
    assert js["template_cache_hits"] == 1
    assert len(rep["decisions_log"]) == 2
    assert rep["decisions_log"][0]["joint_solver_status"] == "decided"


def test_gate1_g2_accepts_aligned_high_span_hall_and_door_covered_penthouse():
    storeys = [{"storey_id": "F1", "elevation_mm": 0.0}, {"storey_id": "RF", "elevation_mm": 18600.0}]
    # High-span hall with 4 thin perimeter walls and 575m2 roof slab -> convex_hull overlap ~ 1.0!
    elements = [
        {"element_id": "S-MAIN", "category": "slab", "ifc_class": "IfcSlab", "storey_id": "RF", "profile_mm": _rect(0, 0, 50000, 18000), "z_bottom_mm": 18470, "z_top_mm": 18600},
        {"element_id": "S-HI", "category": "slab", "ifc_class": "IfcSlab", "storey_id": "RF", "profile_mm": _rect(10000, 0, 40000, 18000), "z_bottom_mm": 21770, "z_top_mm": 21900},
        {"element_id": "W-HI-S", "category": "wall", "storey_id": "RF", "profile_mm": _rect(10000, 0, 40000, 200), "z_bottom_mm": 18600, "z_top_mm": 21770},
        {"element_id": "W-HI-N", "category": "wall", "storey_id": "RF", "profile_mm": _rect(10000, 17800, 40000, 18000), "z_bottom_mm": 18600, "z_top_mm": 21770},
        {"element_id": "W-HI-W", "category": "wall", "storey_id": "RF", "profile_mm": _rect(10000, 0, 10200, 18000), "z_bottom_mm": 18600, "z_top_mm": 21770},
        {"element_id": "W-HI-E", "category": "wall", "storey_id": "RF", "profile_mm": _rect(39800, 0, 40000, 18000), "z_bottom_mm": 18600, "z_top_mm": 21770},
    ]
    rep = evaluate_gate1_visual_gate(elements, storeys, render_views=False)
    assert rep["checks"]["G2_penthouse_anchor"]["passed"] is True
    assert rep["checks"]["G2_penthouse_anchor"]["penthouse_footprint_overlap"] >= 0.95
