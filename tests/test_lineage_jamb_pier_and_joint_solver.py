# -*- coding: utf-8 -*-
"""
Regression and design tests for:
1. Wall-split & storey-clone lineage preservation (eliminating index-shift host collisions & dangling infill opening_ids);
2. Pre-cut pier-aware clustering guard & jamb-anchored opening center/width refinement;
3. Strict commit gate (`trial_executed` vs `evidence_sufficient`) in `apply_revision_packet_trial`;
4. Roof spatial partition coverage (`E \\ R`, `R \\ E`) & 3D door-column clearance audit;
5. Local conflict-group joint solver (`exhaustive` + SciPy `HiGHS` MILP), multi-view linear assignment, and host-free template cache.
"""

from __future__ import annotations

import copy
import math

import pytest
from shapely.geometry import LineString, Polygon
from shapely.strtree import STRtree

from cad2bim.agent import apply_revision_packet_trial
from cad2bim.agent.contract_compiler import (
    audit_door_column_3d_clearance,
    audit_roof_partition_coverage,
    check_model_against_contract,
)
from cad2bim.agent.evidence_graph import EvidenceGraph
from cad2bim.agent.joint_solver import (
    BuildingTemplateCache,
    match_multiview_openings,
    solve_conflict_group,
)
from cad2bim.elements.opening_detector import (
    _has_solid_wall_pier_between,
    _refine_opening_by_jamb_walls,
    apply_openings_to_walls,
)
from cad2bim.pipeline.geometry_utils import (
    clone_to_storey,
    rebind_opening_hosts,
    remap_storey_clone_relations,
)


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _make_wall(wid: str, x0: float, x1: float, y_mid: float, thick: float, z0: float = 0.0, z1: float = 3600.0, handles=None):
    ht = thick * 0.5
    return {
        "element_id": wid,
        "category": "wall",
        "ifc_class": "IfcWall",
        "storey_id": "F1",
        "storey_name": "1F",
        "unit": "mm",
        "geometry_type": "vertical_extrusion",
        "profile_mm": _rect(x0, y_mid - ht, x1, y_mid + ht),
        "centerline_mm": [[x0, y_mid], [x1, y_mid]],
        "thickness_mm": thick,
        "length_mm": abs(x1 - x0),
        "z_bottom_mm": z0,
        "z_top_mm": z1,
        "provenance": {"file": "architecture.dxf", "view_id": "F1", "handles": list(handles or ["WH1"])},
    }


def test_wall_split_clone_preserves_lineage_and_prevents_index_shift_collision():
    # Two walls 30 meters apart: wall 1 gets split into 4 pieces; wall 2 shifts index.
    w1 = _make_wall("W-F1-001", 0.0, 5000.0, 0.0, 200.0, handles=["H_W1"])
    w2 = _make_wall("W-F1-002", 30000.0, 35000.0, 0.0, 200.0, handles=["H_W2"])
    op1 = {
        "element_id": "DW-F1-001",
        "category": "window",
        "ifc_class": "IfcWindow",
        "storey_id": "F1",
        "storey_name": "1F",
        "unit": "mm",
        "width_mm": 1500.0,
        "height_mm": 1800.0,
        "sill_mm": 900.0,
        "thickness_mm": 60.0,
        "host_thickness_mm": 200.0,
        "center_mm": [2500.0, 0.0],
        "angle_rad": 0.0,
        "profile_mm": _rect(1750.0, -30.0, 3250.0, 30.0),
        "void_profile_mm": _rect(1750.0, -100.0, 3250.0, 100.0),
        "z_bottom_mm": 900.0,
        "z_top_mm": 2700.0,
        "host_id": "W-F1-001",
        "provenance": {"file": "architecture.dxf", "view_id": "F1", "handles": ["H_OP1"]},
    }
    op2 = copy.deepcopy(op1)
    op2["element_id"] = "DW-F1-002"
    op2["center_mm"] = [32500.0, 0.0]
    op2["profile_mm"] = _rect(31750.0, -30.0, 33250.0, 30.0)
    op2["void_profile_mm"] = _rect(31750.0, -100.0, 33250.0, 100.0)
    op2["host_id"] = "W-F1-002"
    op2["provenance"]["handles"] = ["H_OP2"]

    split_lin: list[dict] = []
    voided = apply_openings_to_walls([w1, w2], [op1, op2], 0.0, 3600.0, lineage_out=split_lin)
    assert len(split_lin) == 2

    elev = {"storey_name": "2F", "z_bottom_mm": 3600.0, "z_top_mm": 7200.0}
    w_map: dict[str, str] = {}
    o_map: dict[str, str] = {}
    cw = clone_to_storey(voided, "W", "F2", elev, 0.0, "F1", True, id_map_out=w_map)
    cdw = clone_to_storey([op1, op2], "DW", "F2", elev, 0.0, "F1", True, id_map_out=o_map)

    edges: list[dict] = []
    remap_storey_clone_relations(cw, cdw, w_map, o_map, split_lineage=split_lin, storey_id="F2", lineage_edges_out=edges)
    rebind_opening_hosts(cdw, cw)

    w_by_id = {w["element_id"]: w for w in cw}
    op_by_id = {o["element_id"]: o for o in cdw}
    # Every opening must be bound to an adjacent wall piece (0 mm distance, NEVER 30 m away!)
    for op in cdw:
        hid = op["host_id"]
        assert hid in w_by_id
        d = Polygon(op["void_profile_mm"]).distance(Polygon(w_by_id[hid]["profile_mm"]))
        assert d <= 1.0

    # Every infill wall must point to a valid cloned opening ID
    infills = [w for w in cw if (w.get("provenance") or {}).get("source_detail") == "opening_infill_wall"]
    assert len(infills) == 4
    for iw in infills:
        assert iw["provenance"]["opening_id"] in op_by_id

    # EvidenceGraph lineage resolution works end-to-end
    g = EvidenceGraph(project="syn")
    for e in edges:
        g.record_lineage(e["old_id"], e["new_ids"], reason=e["reason"], handles=e["handles"])
    assert len(g.resolve_lineage("LOGICAL:F2:W-F1-001")) == 4
    assert len(g.resolve_lineage("LOGICAL:F2:W-F1-002")) == 4


def test_rebind_rejects_stale_distant_host_and_prefers_own_infill_over_distant_solid():
    # Opening spans between columns with no touching side jamb, only its own lintel band + unrelated wall 120mm away
    own_lintel = _make_wall("W-F1-090", 1000.0, 2000.0, 0.0, 200.0, z0=2200.0, z1=3600.0)
    own_lintel["provenance"]["source_detail"] = "opening_infill_wall"
    own_lintel["provenance"]["opening_id"] = "DW-F1-001"
    far_unrelated = _make_wall("W-F1-005", 50000.0, 52000.0, 0.0, 200.0)
    nearby_solid = _make_wall("W-F1-020", 2120.0, 3000.0, 0.0, 200.0)  # 120mm away
    op = {
        "element_id": "DW-F1-001",
        "storey_id": "F1",
        "host_id": "W-F1-005",  # stale colliding host 48m away!
        "void_profile_mm": _rect(1000.0, -100.0, 2000.0, 100.0),
        "provenance": {},
    }
    rebound = rebind_opening_hosts([op], [own_lintel, far_unrelated, nearby_solid])
    assert rebound == 1
    assert op["host_id"] == "W-F1-090"


def test_pier_guard_blocks_merge_across_solid_pier_but_allows_continuous_wall():
    # Case 1: Twin windows separated by a 150x200 mm solid masonry pier
    pier = Polygon(_rect(1500.0, -100.0, 1650.0, 100.0))
    tree = STRtree([pier])
    win_left = LineString([(500.0, 0.0), (1500.0, 0.0)])
    win_right = LineString([(1650.0, 0.0), (2650.0, 0.0)])
    assert _has_solid_wall_pier_between(win_left, win_right, [pier], tree) is True

    # Case 2: Two parallel lines of ONE window sitting on a continuous 6000x200 mm uncut wall
    cont_wall = Polygon(_rect(0.0, -100.0, 6000.0, 100.0))
    tree_c = STRtree([cont_wall])
    frame_top = LineString([(1000.0, 40.0), (2500.0, 40.0)])
    frame_bot = LineString([(1000.0, -40.0), (2500.0, -40.0)])
    assert _has_solid_wall_pier_between(frame_top, frame_bot, [cont_wall], tree_c) is False

    # Case 3: Two parallel window lines whose endpoints touch a jamb wall face at x=2000 (must NOT false-split!)
    jamb_l = Polygon(_rect(0.0, 0.0, 2000.0, 200.0))
    jamb_r = Polygon(_rect(3500.0, 0.0, 6000.0, 200.0))
    tree_j = STRtree([jamb_l, jamb_r])
    w_line1 = LineString([(2000.0, 50.0), (3500.0, 50.0)])
    w_line2 = LineString([(2000.0, 150.0), (3500.0, 150.0)])
    assert _has_solid_wall_pier_between(w_line1, w_line2, [jamb_l, jamb_r], tree_j) is False


def test_jamb_refinement_fixes_arc_shift_and_protruding_sill_lines():
    # Case 1 (Codex §3.1): M1022 door shifted +12.5mm by arc center + r/2 between jambs at 24900 & 25900
    w_left = _make_wall("W-L", 22000.0, 24900.0, 0.0, 200.0)
    w_right = _make_wall("W-R", 25900.0, 28000.0, 0.0, 200.0)
    w_polys = [Polygon(w_left["profile_mm"]), Polygon(w_right["profile_mm"])]
    w_tree = STRtree(w_polys)
    nx, ny, nw, meta = _refine_opening_by_jamb_walls(
        25412.5, 0.0, 0.0, 200.0, 1000.0, [w_left, w_right], w_tree,
        dim_source="code_gb4", is_door=True,
    )
    assert meta["jamb_snap_applied"] is True
    assert abs(nx - 25400.0) < 0.01
    assert abs(nw - 1000.0) < 0.01

    # Case 2: Uncoded fallback window protruding 36.67mm on both sides (1173.34mm vs 1100mm jamb gap)
    w_l2 = _make_wall("W-L2", 0.0, 1000.0, 0.0, 200.0)
    w_r2 = _make_wall("W-R2", 2100.0, 3100.0, 0.0, 200.0)
    w_tree2 = STRtree([Polygon(w_l2["profile_mm"]), Polygon(w_r2["profile_mm"])])
    nx2, ny2, nw2, meta2 = _refine_opening_by_jamb_walls(
        1550.0, 0.0, 0.0, 200.0, 1173.34, [w_l2, w_r2], w_tree2,
        dim_source="fallback", is_door=False,
    )
    assert meta2["jamb_snap_applied"] is True
    assert abs(nx2 - 1550.0) < 0.01
    assert abs(nw2 - 1100.0) < 0.01


def test_revision_trial_blocks_auto_commit_when_host_not_checked():
    # Minimal window missing void_profile_mm/host_thickness_mm so restore_hosts skips it -> not_checked
    elems = [
        {
            "element_id": "DW-F4-01",
            "category": "window",
            "storey_id": "F4",
            "unit": "mm",
            "width_mm": 1500.0,
            "height_mm": 2800.0,
            "sill_mm": 0.0,
            "z_bottom_mm": 11700.0,
            "z_top_mm": 14500.0,
            "provenance": {"handles": ["H1"]},
        }
    ]
    binding = {
        "target_element_id": "DW-F4-01",
        "sill_mm": 1000.0,
        "z_bottom_mm": 12700.0,
        "z_top_mm": 15500.0,
        "require_host_verified": True,
    }
    ok, reason, out, info = apply_revision_packet_trial(elems, binding, [], case_ctx={})
    assert ok is False
    assert reason == "host_relink_not_checked"
    assert info["trial_executed"] is True
    assert info["evidence_sufficient"] is False
    assert out[0]["z_bottom_mm"] == 11700.0


def test_roof_partition_coverage_catches_sliver_overcover_and_bad_elev():
    storeys = [
        {"storey_id": "F1", "elevation_mm": 0.0},
        {"storey_id": "F2", "elevation_mm": 3600.0},
        {"storey_id": "RF", "elevation_mm": 7200.0},
    ]
    # Top occupied storey F2 slab: 10m x 10m with 4m x 4m courtyard hole (expected area = 84 m²)
    f2_slab = {
        "element_id": "S-F2-001",
        "category": "slab",
        "ifc_class": "IfcSlab",
        "storey_id": "F2",
        "profile_mm": _rect(0.0, 0.0, 10000.0, 10000.0),
        "holes_mm": [_rect(3000.0, 3000.0, 7000.0, 7000.0)],
        "z_bottom_mm": 3480.0,
        "z_top_mm": 3600.0,
    }
    # 1. Sliver roof (only 2m x 2m = 4 m² -> ratio ~4.8%)
    sliver = {
        "element_id": "R-RF-001",
        "category": "slab",
        "ifc_class": "IfcRoof",
        "predefined_type": "ROOF",
        "storey_id": "RF",
        "profile_mm": _rect(0.0, 0.0, 2000.0, 2000.0),
        "z_bottom_mm": 7080.0,
        "z_top_mm": 7200.0,
    }
    res_sliver = audit_roof_partition_coverage([f2_slab, sliver], storeys)
    assert res_sliver["status"] == "under_covered"
    assert res_sliver["coverage_ratio"] < 0.1
    assert abs(res_sliver["missing_area_m2"] - 80.0) < 0.1

    # Contract check warns loudly on sliver roof even though `any(roof)` is True!
    contract = {"invariants": [{"id": "INV-ROOF", "kind": "top_storey_roof_cap", "severity": "ERROR", "params": {"roof_storey_ids": ["RF"]}}]}
    cc = check_model_against_contract(contract, [f2_slab, sliver], storeys)
    assert any("under-covered" in w["message"] for w in cc["warnings"])

    # 2. Over-covered courtyard (solid 10m x 10m roof + huge 6m overhang -> excess > 35%)
    over_roof = copy.deepcopy(sliver)
    over_roof["profile_mm"] = _rect(-3000.0, 0.0, 13000.0, 10000.0)
    res_over = audit_roof_partition_coverage([f2_slab, over_roof], storeys)
    assert res_over["status"] == "over_covered"
    assert res_over["excess_area_m2"] > 70.0

    # 3. Wrong elevation (roof sitting at F2 floor z=3600 instead of 7200)
    bad_z_roof = copy.deepcopy(sliver)
    bad_z_roof["profile_mm"] = _rect(0.0, 0.0, 10000.0, 10000.0)
    bad_z_roof["holes_mm"] = [_rect(3000.0, 3000.0, 7000.0, 7000.0)]
    bad_z_roof["z_bottom_mm"] = 3480.0
    bad_z_roof["z_top_mm"] = 3600.0
    res_badz = audit_roof_partition_coverage([f2_slab, bad_z_roof], storeys)
    assert res_badz["status"] == "elevation_error"
    assert res_badz["elevation_ok"] is False


def test_door_column_3d_clearance_distinguishes_2d_projection_from_3d_clash():
    door_rf = {
        "element_id": "DW-RF-001",
        "category": "door",
        "storey_id": "RF",
        "void_profile_mm": _rect(1000.0, -100.0, 2000.0, 100.0),
        "z_bottom_mm": 7200.0,
        "z_top_mm": 9300.0,
    }
    col_below = {
        "element_id": "C-F2-001",
        "category": "column",
        "storey_id": "F2",
        "profile_mm": _rect(1200.0, -200.0, 1600.0, 200.0),
        "z_bottom_mm": 3600.0,
        "z_top_mm": 7200.0,  # touches z=7200 only -> 0 mm Z overlap!
    }
    col_clashing = {
        "element_id": "C-RF-001",
        "category": "column",
        "storey_id": "RF",
        "profile_mm": _rect(1200.0, -200.0, 1600.0, 200.0),
        "z_bottom_mm": 7200.0,
        "z_top_mm": 10000.0,
    }
    # Projection-only overlap must NOT be flagged as 3D solid clash
    r1 = audit_door_column_3d_clearance([door_rf, col_below])
    assert r1["true_3d_clash_count"] == 0
    assert r1["projection_only_count"] == 1

    # True 3D intrusion MUST be caught with exact volume
    r2 = audit_door_column_3d_clearance([door_rf, col_clashing])
    assert r2["true_3d_clash_count"] == 1
    assert r2["true_3d_clashes"][0]["overlap_volume_m3"] > 0.1


def test_joint_solver_split_vs_merge_explicit_priority_ties_and_highs_milp():
    # 1. Split vs merge twin windows with solid pier violation on merged candidate
    res = solve_conflict_group(
        "GRP-PIER",
        [
            {
                "candidate_id": "MERGED",
                "object_ids": ["O1", "O2"],
                "exclusive_resources": ["mark:M1"],
                "hard_violations": ["crosses_solid_wall_pier"],
                "score_terms": {"explicit_dim_or_leader": 1.0},
            },
            {
                "candidate_id": "SPLIT_1",
                "object_ids": ["O1"],
                "exclusive_resources": ["mark:M1"],
                "score_terms": {"explicit_dim_or_leader": 1.0, "jamb_support": 1.0},
            },
            {
                "candidate_id": "SPLIT_2",
                "object_ids": ["O2"],
                "exclusive_resources": ["mark:M2"],
                "score_terms": {"jamb_support": 1.0},
            },
        ],
    )
    assert res["status"] == "decided"
    assert set(res["selected_ids"]) == {"SPLIT_1", "SPLIT_2"}
    assert any(e["candidate_id"] == "MERGED" and e["reason"] == "hard_violation" for e in res["eliminated"])

    # 2. Explicit dim/leader strictly overrides template_prior + ai_ranking_bonus
    res_prio = solve_conflict_group(
        "GRP-PRIO",
        [
            {
                "candidate_id": "EXPLICIT",
                "object_ids": ["O1"],
                "exclusive_resources": [],
                "score_terms": {"explicit_dim_or_leader": 1.0},
            },
            {
                "candidate_id": "PRIOR_ONLY",
                "object_ids": ["O1"],
                "exclusive_resources": [],
                "score_terms": {"template_prior": 100.0, "ai_ranking_bonus": 100.0},
            },
        ],
    )
    assert res_prio["status"] == "decided"
    assert res_prio["selected_ids"] == ["EXPLICIT"]

    # 3. Exact tie returns undecided
    res_tie = solve_conflict_group(
        "GRP-TIE",
        [
            {"candidate_id": "A", "object_ids": ["O1"], "score_terms": {"jamb_support": 1.0}},
            {"candidate_id": "B", "object_ids": ["O1"], "score_terms": {"jamb_support": 1.0}},
        ],
    )
    assert res_tie["status"] == "undecided"
    assert res_tie["reason"] == "tied_top_candidates"

    # 4. Large group (24 candidates > 18) triggers SciPy HiGHS MILP solver
    big_cands = []
    for k in range(12):
        big_cands.append({
            "candidate_id": f"WIN_{k}_A",
            "object_ids": [f"OBJ_{k}"],
            "exclusive_resources": [f"MARK_{k}"],
            "score_terms": {"explicit_dim_or_leader": 1.0, "jamb_support": 0.5},
        })
        big_cands.append({
            "candidate_id": f"WIN_{k}_B",
            "object_ids": [f"OBJ_{k}"],
            "exclusive_resources": [f"MARK_{k}"],
            "score_terms": {"jamb_support": 0.5},
        })
    res_milp = solve_conflict_group("GRP-BIG", big_cands, exhaustive_limit=18)
    assert res_milp["solver_used"] == "highs_milp"
    assert res_milp["status"] == "decided"
    assert len(res_milp["selected_ids"]) == 12
    assert all(cid.endswith("_A") for cid in res_milp["selected_ids"])
    assert res_milp["score_margin"] > 900.0


def test_multiview_linear_assignment_and_host_free_template_cache():
    # Mirrored elevation layout
    plan = [
        {"id": "P1", "u_mm": 1000.0, "width_mm": 1200.0, "code": "C1218"},
        {"id": "P2", "u_mm": 4000.0, "width_mm": 1800.0, "code": "C1818"},
        {"id": "P3", "u_mm": 9000.0, "width_mm": 1500.0, "code": "C1518"},
    ]
    elev_mirrored = [
        {"id": "E1", "u_mm": 1000.0, "width_mm": 1500.0, "code": "C1518"},
        {"id": "E2", "u_mm": 6000.0, "width_mm": 1800.0, "code": "C1818"},
        {"id": "E3", "u_mm": 9000.0, "width_mm": 1200.0, "code": "C1218"},
    ]
    m = match_multiview_openings(plan, elev_mirrored)
    assert m["orientation"] == "mirrored"
    pair_map = {p["plan_id"]: p["elev_id"] for p in m["pairs"]}
    assert pair_map == {"P1": "E3", "P2": "E2", "P3": "E1"}

    # Template cache strips host_id and coordinates
    cache = BuildingTemplateCache()
    key = cache.make_key("C1519B", 200.0, "south", "R1")
    cache.put(key, {
        "preferred_kind": "window",
        "role_hints": {"sill": "OBS-1"},
        "host_id": "W-F2-001",
        "center_mm": [1000.0, 2000.0],
        "profile_mm": [[0, 0], [1, 0], [1, 1]],
    })
    hit = cache.get(key)
    assert hit is not None
    assert hit["preferred_kind"] == "window"
    assert "host_id" not in hit
    assert "center_mm" not in hit
    assert "profile_mm" not in hit
