# -*- coding: utf-8 -*-
"""
Wave 2 Track A regression tests for Antigravity AI-assisted self-correction:
1. Constrained `resolve_relation` protocol rejecting forbidden geometry coordinates, code snippets,
   cross-issue IDs, out-of-candidate choices, weak-inference auto-selection (`cand_door_head_align`),
   and client timeouts with zero mutations and clean degradation to `keep`;
2. Bounded 1-requery + 2-judgment loop (`requery` -> `section_through_opening` -> `choose`),
   deterministic cache hits (zero extra requests), budget guard, and offline zero-network guarantee;
3. A/B/C/D ablation policies (`off` vs `shadow` vs `commit`) with deep-copy trial rebuild of
   windows + sill/lintel sub-walls and atomic group rollback on column 3D clash or storey-top overflow;
4. End-to-end `pipeline_v01` emission of `evidence.jsonl`, `decisions.jsonl`, and `ai_stats`
   without leaking any API keys or secrets.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import urllib.request

import ezdxf

from cad2bim.agent import (
    resolve_relation,
    run_relation_ledger_loop,
    validate_relation_response,
)
from cad2bim.pipeline_v01 import run_pipeline_v01


def _rect_profile(cx: float, cy: float, w: float, d: float) -> list[list[float]]:
    hw, hd = 0.5 * w, 0.5 * d
    return [
        [cx - hw, cy - hd],
        [cx + hw, cy - hd],
        [cx + hw, cy + hd],
        [cx - hw, cy + hd],
        [cx - hw, cy - hd],
    ]


def _make_base_issue_and_candidates() -> tuple[dict, list[dict], list[dict]]:
    issue = {
        "issue_id": "OPENING_SILL_DEFAULT-F1-C1518-S-exterior",
        "code": "OPENING_SILL_DEFAULT",
        "storey_id": "F1",
        "group_key": ["F1", "C1518", "S", "exterior"],
        "affected_element_ids": ["WN-F1-001"],
        "field": "sill_height_mm",
        "current_value_mm": 900.0,
        "evidence_status": "unknown_default",
    }
    candidates = [
        {
            "candidate_id": "cand_keep_baseline",
            "sill_height_mm": 900.0,
            "source_kind": "default_baseline",
            "evidence_strength": "baseline",
            "evidence_ids": ["WN-F1-001"],
            "auto_applicable": True,
            "rationale": "Keep default 900 mm baseline.",
        },
        {
            "candidate_id": "cand_door_head_align",
            "sill_height_mm": 50.0,
            "source_kind": "same_storey_door_head_align",
            "evidence_strength": "weak_inference",
            "evidence_ids": ["D-F1-001", "D-F1-002", "D-F1-003"],
            "auto_applicable": False,
            "rationale": "Weak inference from ground doors; requires independent corroboration.",
        },
    ]
    evidence = [
        {"evidence_id": "WN-F1-001", "kind": "opening_field_evidence", "sill_mm": 900.0},
        {"evidence_id": "D-F1-001", "kind": "door_height", "height_mm": 2200.0},
    ]
    return issue, candidates, evidence


def _make_window_wall_storey_fixture(
    *,
    include_clash_column: bool = False,
) -> tuple[list[dict], list[dict]]:
    """
    Build a clean F1 perimeter with 1 window (`WN-F1-001`, sill=900, h=1500, z=[900, 2400]),
    its left/right full-height pier walls, its sill sub-wall (`W-F1-S-SL1`, z=[0, 900]),
    its lintel sub-wall (`W-F1-S-LN1`, z=[2400, 3600]), and structural columns.
    When `include_clash_column=True`, add a structural column stub at window XY spanning
    z=[2500, 3600] (zero clash at baseline [900, 2400], 200 mm Z clash at rebuilt [1200, 2700]).
    """
    storeys = [
        {"storey_id": "F1", "storey_name": "首层", "elevation_mm": 0.0, "z_top_mm": 3600.0},
    ]
    elements: list[dict] = [
        # Perimeter walls forming exterior enclosure: X in [0, 10000], Y in [0, 6000]
        {
            "element_id": "W-F1-S-P1",
            "category": "wall",
            "ifc_class": "IfcWall",
            "storey_id": "F1",
            "centerline_mm": [[0.0, 0.0], [4250.0, 0.0]],
            "thickness_mm": 200.0,
            "profile_mm": _rect_profile(2125.0, 0.0, 4250.0, 200.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "provenance": {"handles": ["HW01"]},
        },
        {
            "element_id": "W-F1-S-P2",
            "category": "wall",
            "ifc_class": "IfcWall",
            "storey_id": "F1",
            "centerline_mm": [[5750.0, 0.0], [10000.0, 0.0]],
            "thickness_mm": 200.0,
            "profile_mm": _rect_profile(7875.0, 0.0, 4250.0, 200.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "provenance": {"handles": ["HW01"]},
        },
        # Sill sub-wall directly beneath WN-F1-001 (X in [4250, 5750], z=[0, 900])
        {
            "element_id": "W-F1-S-SL1",
            "category": "wall",
            "ifc_class": "IfcWall",
            "storey_id": "F1",
            "parent_wall_id": "W-F1-S-P1",
            "thickness_mm": 200.0,
            "profile_mm": _rect_profile(5000.0, 0.0, 1500.0, 200.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 900.0,
            "provenance": {"handles": ["HW01", "HWN01"], "source_type": "opening_infill_wall"},
        },
        # Lintel sub-wall directly above WN-F1-001 (X in [4250, 5750], z=[2400, 3600])
        {
            "element_id": "W-F1-S-LN1",
            "category": "wall",
            "ifc_class": "IfcWall",
            "storey_id": "F1",
            "parent_wall_id": "W-F1-S-P1",
            "thickness_mm": 200.0,
            "profile_mm": _rect_profile(5000.0, 0.0, 1500.0, 200.0),
            "z_bottom_mm": 2400.0,
            "z_top_mm": 3600.0,
            "provenance": {"handles": ["HW01", "HWN01"], "source_type": "opening_infill_wall"},
        },
        # North, West, East full-height perimeter walls
        {
            "element_id": "W-F1-N",
            "category": "wall",
            "ifc_class": "IfcWall",
            "storey_id": "F1",
            "centerline_mm": [[0.0, 6000.0], [10000.0, 6000.0]],
            "thickness_mm": 200.0,
            "profile_mm": _rect_profile(5000.0, 6000.0, 10000.0, 200.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "provenance": {"handles": ["HW02"]},
        },
        {
            "element_id": "W-F1-W",
            "category": "wall",
            "ifc_class": "IfcWall",
            "storey_id": "F1",
            "centerline_mm": [[0.0, 0.0], [0.0, 6000.0]],
            "thickness_mm": 200.0,
            "profile_mm": _rect_profile(0.0, 3000.0, 200.0, 6000.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "provenance": {"handles": ["HW03"]},
        },
        {
            "element_id": "W-F1-E",
            "category": "wall",
            "ifc_class": "IfcWall",
            "storey_id": "F1",
            "centerline_mm": [[10000.0, 0.0], [10000.0, 6000.0]],
            "thickness_mm": 200.0,
            "profile_mm": _rect_profile(10000.0, 3000.0, 200.0, 6000.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "provenance": {"handles": ["HW04"]},
        },
        # Corner columns away from window
        {
            "element_id": "C-F1-001",
            "category": "column",
            "ifc_class": "IfcColumn",
            "storey_id": "F1",
            "profile_mm": _rect_profile(0.0, 0.0, 400.0, 400.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "provenance": {"handles": ["HC01"]},
        },
        {
            "element_id": "C-F1-002",
            "category": "column",
            "ifc_class": "IfcColumn",
            "storey_id": "F1",
            "profile_mm": _rect_profile(10000.0, 0.0, 400.0, 400.0),
            "z_bottom_mm": 0.0,
            "z_top_mm": 3600.0,
            "provenance": {"handles": ["HC02"]},
        },
        # Target window with default 900 mm sill (T3 / unknown_default)
        {
            "element_id": "WN-F1-001",
            "category": "window",
            "ifc_class": "IfcWindow",
            "storey_id": "F1",
            "center_mm": [5000.0, 0.0],
            "angle_rad": 0.0,
            "width_mm": 1500.0,
            "height_mm": 1500.0,
            "sill_mm": 900.0,
            "thickness_mm": 60.0,
            "host_thickness_mm": 200.0,
            "host_id": "W-F1-S-P1",
            "profile_mm": _rect_profile(5000.0, 0.0, 1500.0, 60.0),
            "void_profile_mm": _rect_profile(5000.0, 0.0, 1500.0, 200.0),
            "z_bottom_mm": 900.0,
            "z_top_mm": 2400.0,
            "fallback_reasons": ["opening_sill_default_900"],
            "provenance": {
                "code": "C1515",
                "handles": ["HWN01"],
                "fallback_reasons": ["opening_sill_default_900"],
                "field_evidence": {
                    "position": {"value": [5000.0, 0.0], "source": "insert_block", "tier": "T1", "status": "verified", "handles": ["HWN01"]},
                    "width_mm": {"value": 1500.0, "source": "opening_schedule", "tier": "T1", "status": "verified", "handles": ["HWN01"]},
                    "height_mm": {"value": 1500.0, "source": "opening_schedule", "tier": "T1", "status": "verified", "handles": ["HWN01"]},
                    "sill_height_mm": {
                        "value": 900.0,
                        "source": "default_900",
                        "tier": "T3",
                        "status": "unknown_default",
                        "handles": [],
                    },
                    "host_wall": {"value": "W-F1-S-P1", "source": "host_wall_snap", "tier": "T1", "status": "verified", "handles": ["HWN01"]},
                },
            },
        },
    ]

    if include_clash_column:
        elements.append({
            "element_id": "C-F1-CLASH",
            "category": "column",
            "ifc_class": "IfcColumn",
            "storey_id": "F1",
            "profile_mm": _rect_profile(5000.0, 0.0, 400.0, 400.0),
            "z_bottom_mm": 2500.0,  # clear of baseline [900, 2400], clashes rebuilt [1200, 2700] by 200 mm!
            "z_top_mm": 3600.0,
            "provenance": {"handles": ["HC99"]},
        })

    return elements, storeys


# ---------------------------------------------------------------------------
# Test 1: Reject invalid JSON, forbidden coords, code snippets, cross-issue ID,
#         out-of-candidate choice, weak inference auto-selection, and timeout
# ---------------------------------------------------------------------------

def test_resolve_relation_rejects_invalid_json_forbidden_coords_cross_id_and_weak_inference():
    """All 6 adversarial/failure online LLM replies MUST be rejected with 0 mutations & degraded keep."""
    issue, candidates, evidence = _make_base_issue_and_candidates()
    issue_id = issue["issue_id"]
    cands_by_id = {c["candidate_id"]: c for c in candidates}
    allowed_cids = set(cands_by_id.keys())
    allowed_ev = {"WN-F1-001", "D-F1-001", "D-F1-002", "D-F1-003"}

    # Direct schema check on weak_inference returns exact guard reason
    ok_weak, weak_reason, norm_weak = validate_relation_response(
        {
            "issue_id": issue_id,
            "decision": "choose",
            "choice_id": "cand_door_head_align",
            "evidence_ids": ["D-F1-001"],
            "rationale": "align with ground door head",
        },
        issue_id=issue_id,
        allowed_candidate_ids=allowed_cids,
        allowed_evidence_ids=allowed_ev,
        candidates_by_id=cands_by_id,
    )
    assert ok_weak is False
    assert weak_reason == "weak_inference_without_corroboration"
    assert norm_weak is None

    # Six adversarial / failure client behaviors
    def _case_forbidden_coords(_task, _payload, _choices):
        return {
            "issue_id": issue_id,
            "decision": "keep",
            "choice_id": "cand_keep_baseline",
            "profile_mm": [[0.0, 0.0], [1500.0, 0.0], [1500.0, 60.0]],
        }

    def _case_code_snippet(_task, _payload, _choices):
        return {
            "issue_id": issue_id,
            "decision": "keep",
            "code": "import ifcopenshell; model.create_entity('IfcWindow')",
            "rationale": "def patch(): pass",
        }

    def _case_cross_issue_id(_task, _payload, _choices):
        return {
            "issue_id": "OPENING_SILL_DEFAULT-F2-C9999-N-interior",
            "decision": "keep",
            "choice_id": "cand_keep_baseline",
            "evidence_ids": ["WN-F1-001"],
        }

    def _case_out_of_candidate_choice(_task, _payload, _choices):
        return {
            "issue_id": issue_id,
            "decision": "choose",
            "choice_id": "cand_hallucinated_1350",
            "evidence_ids": ["WN-F1-001"],
            "rationale": "invented candidate",
        }

    def _case_weak_inference_select(_task, _payload, _choices):
        return {
            "issue_id": issue_id,
            "decision": "choose",
            "choice_id": "cand_door_head_align",
            "evidence_ids": ["D-F1-001"],
            "rationale": "align window top with door head",
        }

    def _case_timeout(_task, _payload, _choices):
        raise TimeoutError("simulated LLM request timeout")

    def _case_invalid_json_str(_task, _payload, _choices):
        return "{not-valid-json"

    failure_clients = [
        ("forbidden_coords", _case_forbidden_coords, "forbidden_geometry_field"),
        ("code_snippet", _case_code_snippet, "forbidden_code_snippet"),
        ("cross_issue_id", _case_cross_issue_id, "issue_id_mismatch"),
        ("out_of_candidate", _case_out_of_candidate_choice, "invalid_choice_id"),
        ("weak_inference", _case_weak_inference_select, "weak_inference_without_corroboration"),
        ("timeout", _case_timeout, "llm_client_error:TimeoutError"),
        ("invalid_json", _case_invalid_json_str, "invalid_json_response"),
    ]

    invalid_count = 0
    degraded_count = 0
    for label, mock_client, expected_reason_substr in failure_clients:
        res = resolve_relation(
            issue,
            candidates,
            evidence,
            mode="openai_compatible",
            client=mock_client,
        )
        assert res["decision"] == "keep", f"{label}: must degrade to keep"
        assert res["choice_id"] == "cand_keep_baseline", f"{label}: must keep baseline candidate"
        assert res["degraded"] is True, f"{label}: degraded flag must be True"
        assert res["invalid_reply"] is True, f"{label}: invalid_reply flag must be True"
        assert res["valid_reply"] is False, f"{label}: valid_reply must be False"
        assert res["real_requests"] == 1, f"{label}: expected 1 attempted request"
        assert expected_reason_substr in res["reason"], f"{label}: got reason={res['reason']!r}"
        invalid_count += int(res["invalid_reply"])
        degraded_count += int(res["degraded"])

    assert invalid_count == len(failure_clients)
    assert degraded_count == len(failure_clients)

    # End-to-end check inside run_relation_ledger_loop(commit): 0 mutations & accurate counters
    elements, storeys = _make_window_wall_storey_fixture(include_clash_column=False)
    orig_snapshot = copy.deepcopy(elements)
    reval, ledger_dict, _conflicts = run_relation_ledger_loop(
        {},
        elements,
        storeys,
        mode="openai_compatible",
        llm_client=_case_forbidden_coords,
        ai_commit_policy="commit",
    )
    assert reval == orig_snapshot
    stats = ledger_dict["ai_stats"]
    assert stats["triggered"] == 1
    assert stats["real_requests"] == 1
    assert stats["invalid_replies"] == 1
    assert stats["degraded_fallbacks"] == 1
    assert stats["accepted_commits"] == 0
    assert stats["rollbacks"] == 0
    assert stats["unresolved"] == 1


# ---------------------------------------------------------------------------
# Test 2: Requery -> direct evidence injection -> choose + cache hit + offline 0 requests
# ---------------------------------------------------------------------------

def test_resolve_relation_requery_then_choose_with_cache_and_offline_zero_requests(monkeypatch):
    """
    1. Online call 1 -> `requery(section_through_opening)`, callback injects 1200 mm direct note,
       call 2 -> `choose(cand_section_or_elev)` -> legally accepted;
    2. Second call with identical initial inputs hits `cache_hit=True` with 0 new requests;
    3. `offline_deterministic` makes ZERO network calls (`real_requests == 0`) even if urlopen raises.
    """
    issue, candidates, evidence = _make_base_issue_and_candidates()
    issue_id = issue["issue_id"]

    call_log: list[dict] = []

    def _mock_two_step_client(task, payload, allowed_choices):
        call_log.append({"task": task, "cids": list(allowed_choices["candidate_ids"])})
        if len(call_log) == 1:
            assert payload["allow_requery"] is True
            return {
                "issue_id": issue_id,
                "decision": "requery",
                "request": "section_through_opening",
                "evidence_ids": ["WN-F1-001"],
                "rationale": "Need section elevation through opening to verify sill height.",
            }
        assert "cand_section_or_elev" in allowed_choices["candidate_ids"]
        assert payload["allow_requery"] is False  # max_requeries=1 already consumed!
        return {
            "issue_id": issue_id,
            "decision": "choose",
            "choice_id": "cand_section_or_elev",
            "evidence_ids": ["HSEC-1200"],
            "rationale": "Direct section note states sill height = 1200 mm.",
        }

    def _requery_section(_issue, req_kind):
        assert req_kind == "section_through_opening"
        return {
            "candidates": [
                {
                    "candidate_id": "cand_section_or_elev",
                    "sill_height_mm": 1200.0,
                    "source_kind": "section_or_elevation_note",
                    "evidence_strength": "direct",
                    "evidence_ids": ["HSEC-1200"],
                    "auto_applicable": True,
                    "rationale": "Section A-A explicitly marks sill = 1200 mm.",
                }
            ],
            "evidence": [
                {
                    "evidence_id": "HSEC-1200",
                    "kind": "section_note",
                    "text": "窗台高=1200mm",
                }
            ],
        }

    shared_cache: dict = {}
    res_first = resolve_relation(
        issue,
        candidates,
        evidence,
        mode="openai_compatible",
        client=_mock_two_step_client,
        requery_fn=_requery_section,
        max_requeries=1,
        max_judgments=2,
        cache=shared_cache,
    )
    assert res_first["decision"] == "choose"
    assert res_first["choice_id"] == "cand_section_or_elev"
    assert res_first["selected_candidate"]["sill_height_mm"] == 1200.0
    assert res_first["evidence_ids"] == ["HSEC-1200"]
    assert res_first["real_requests"] == 2
    assert res_first["cache_hit"] is False
    assert res_first["valid_reply"] is True
    assert res_first["invalid_reply"] is False
    assert res_first["degraded"] is False
    assert len(res_first["requery_history"]) == 1
    assert res_first["requery_history"][0]["request"] == "section_through_opening"
    assert len(call_log) == 2

    # Repeat exact same initial inputs -> cache hit, ZERO new client requests!
    res_cached = resolve_relation(
        issue,
        candidates,
        evidence,
        mode="openai_compatible",
        client=_mock_two_step_client,
        requery_fn=_requery_section,
        max_requeries=1,
        max_judgments=2,
        cache=shared_cache,
    )
    assert res_cached["cache_hit"] is True
    assert res_cached["real_requests"] == 0
    assert res_cached["decision"] == "choose"
    assert res_cached["choice_id"] == "cand_section_or_elev"
    assert len(call_log) == 2  # no additional call!

    # Offline deterministic mode MUST make zero network calls
    def _forbid_network(*_args, **_kwargs):
        raise AssertionError("offline_deterministic mode must NEVER hit network!")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)
    res_offline = resolve_relation(
        issue,
        candidates,
        evidence,
        mode="offline_deterministic",
        requery_fn=_requery_section,
    )
    assert res_offline["real_requests"] == 0
    assert res_offline["decision"] == "choose"
    assert res_offline["choice_id"] == "cand_section_or_elev"
    assert res_offline["selected_candidate"]["sill_height_mm"] == 1200.0

    # Budget exhaustion degrades gracefully with zero requests
    res_budget = resolve_relation(
        issue,
        candidates,
        evidence,
        mode="openai_compatible",
        client=_mock_two_step_client,
        budget_state={"remaining_s": 0.0},
    )
    assert res_budget["decision"] == "keep"
    assert res_budget["degraded"] is True
    assert res_budget["reason"] == "budget_exhausted"
    assert res_budget["real_requests"] == 0


# ---------------------------------------------------------------------------
# Test 3: Copy-trial rebuild commits valid sill & rolls back on column clash / height overflow
# ---------------------------------------------------------------------------

def test_copy_trial_rebuild_commits_valid_sill_and_rolls_back_on_column_clash():
    """
    Scenario A (compliant section note sill=1200 mm):
      - `shadow`: geometry 100% identical to `off` baseline, decision logged as `shadow_only`;
      - `commit`: window + sill wall + lintel wall synchronously rebuilt to 1200 mm,
                  `accepted_commits == 1`, `rollbacks == 0`.
    Scenario B1 (rebuilt window clashes with structural column):
      - `commit`: atomic group rollback, window & walls untouched,
                  `accepted_commits == 0`, `rollbacks == 1`, non-empty `rollback_reason`.
    Scenario B2 (requery candidate pushes window top above storey top):
      - `commit`: atomic group rollback, window & walls untouched,
                  `accepted_commits == 0`, `rollbacks == 1`, `window_top_exceeds_storey_top`.
    """
    # --- Scenario A: Compliant section note sill=1200 mm ---
    elems_a, storeys_a = _make_window_wall_storey_fixture(include_clash_column=False)
    ctx_a = {
        "section_or_elev_notes": [
            {
                "storey_id": "F1",
                "mark": "C1515",
                "text": "窗台高=1200mm",
                "handle": "HSEC-A1",
            }
        ]
    }

    # Control B (`off`)
    off_elems, off_ledger, _ = run_relation_ledger_loop(
        ctx_a, elems_a, storeys_a, mode="offline_deterministic", ai_commit_policy="off"
    )
    assert off_ledger["ai_stats"]["real_requests"] == 0
    assert off_ledger["ai_stats"]["accepted_commits"] == 0
    assert off_ledger["ai_stats"]["rollbacks"] == 0

    # Control C (`shadow`): logs decision, ZERO geometry/element changes compared to `off`!
    shadow_elems, shadow_ledger, _ = run_relation_ledger_loop(
        ctx_a, elems_a, storeys_a, mode="offline_deterministic", ai_commit_policy="shadow"
    )
    assert shadow_elems == off_elems
    assert shadow_ledger["ai_stats"]["accepted_commits"] == 0
    assert shadow_ledger["ai_stats"]["rollbacks"] == 0
    assert len(shadow_ledger["decisions_log"]) == 1
    assert shadow_ledger["decisions_log"][0]["decision"] == "choose"
    assert shadow_ledger["decisions_log"][0]["proposed_value_mm"] == 1200.0
    assert shadow_ledger["decisions_log"][0]["after_value_mm"] == 900.0
    assert shadow_ledger["decisions_log"][0]["commit_status"] == "shadow_only"

    # Control D (`commit`): synchronously rebuilds window + sill wall + lintel wall!
    commit_elems, commit_ledger, commit_conflicts = run_relation_ledger_loop(
        ctx_a, elems_a, storeys_a, mode="offline_deterministic", ai_commit_policy="commit"
    )
    by_id = {e["element_id"]: e for e in commit_elems}
    assert by_id["WN-F1-001"]["sill_mm"] == 1200.0
    assert by_id["WN-F1-001"]["z_bottom_mm"] == 1200.0
    assert by_id["WN-F1-001"]["z_top_mm"] == 2700.0
    sill_fe = by_id["WN-F1-001"]["provenance"]["field_evidence"]["sill_height_mm"]
    assert sill_fe["value"] == 1200.0
    assert sill_fe["previous_value_mm"] == 900.0
    assert sill_fe["status"] == "verified"
    assert "HSEC-A1" in sill_fe["evidence_ids"]
    # Sill & lintel sub-walls synchronized!
    assert by_id["W-F1-S-SL1"]["z_top_mm"] == 1200.0
    assert by_id["W-F1-S-LN1"]["z_bottom_mm"] == 2700.0
    assert commit_ledger["ai_stats"]["accepted_commits"] == 1
    assert commit_ledger["ai_stats"]["rollbacks"] == 0
    assert commit_ledger["ai_stats"]["unresolved"] == 0
    assert commit_ledger["decisions_log"][0]["commit_status"] == "committed"
    assert commit_ledger["decisions_log"][0]["validation_passed"] is True
    # OPENING_SILL_DEFAULT conflict is marked resolved!
    sill_cf = [c for c in commit_conflicts if c["code"] == "OPENING_SILL_DEFAULT"]
    assert len(sill_cf) == 1 and sill_cf[0]["resolved"] is True

    # --- Scenario B1: Column 3D clash triggers atomic group rollback ---
    elems_b1, storeys_b1 = _make_window_wall_storey_fixture(include_clash_column=True)
    orig_b1 = copy.deepcopy(elems_b1)
    rb_elems_b1, rb_ledger_b1, _ = run_relation_ledger_loop(
        ctx_a, elems_b1, storeys_b1, mode="offline_deterministic", ai_commit_policy="commit"
    )
    assert rb_elems_b1 == orig_b1
    assert rb_ledger_b1["ai_stats"]["accepted_commits"] == 0
    assert rb_ledger_b1["ai_stats"]["rollbacks"] == 1
    assert rb_ledger_b1["ai_stats"]["unresolved"] == 1
    dec_b1 = rb_ledger_b1["decisions_log"][0]
    assert dec_b1["commit_status"] == "rolled_back"
    assert dec_b1["validation_passed"] is False
    assert dec_b1["rollback_reason"] and "opening_column_3d_clash" in dec_b1["rollback_reason"]

    # --- Scenario B2: Candidate pushing window top above storey top triggers atomic rollback ---
    elems_b2, storeys_b2 = _make_window_wall_storey_fixture(include_clash_column=False)
    orig_b2 = copy.deepcopy(elems_b2)

    def _requery_overflow(_issue, _req):
        return {
            "candidates": [
                {
                    "candidate_id": "cand_section_overflow",
                    "sill_height_mm": 2300.0,  # 2300 + 1500 = 3800 > 3610 storey top!
                    "source_kind": "section_or_elevation_note",
                    "evidence_strength": "direct",
                    "evidence_ids": ["HSEC-OVER"],
                    "auto_applicable": True,
                }
            ],
            "evidence": [{"evidence_id": "HSEC-OVER", "text": "窗台高=2300mm"}],
        }

    rb_elems_b2, rb_ledger_b2, _ = run_relation_ledger_loop(
        {},
        elems_b2,
        storeys_b2,
        mode="offline_deterministic",
        ai_commit_policy="commit",
        requery_fn=_requery_overflow,
    )
    assert rb_elems_b2 == orig_b2
    assert rb_ledger_b2["ai_stats"]["accepted_commits"] == 0
    assert rb_ledger_b2["ai_stats"]["rollbacks"] == 1
    dec_b2 = rb_ledger_b2["decisions_log"][0]
    assert dec_b2["commit_status"] == "rolled_back"
    assert dec_b2["rollback_reason"] and "window_top_exceeds_storey_top" in dec_b2["rollback_reason"]


# ---------------------------------------------------------------------------
# Test 4: End-to-end pipeline_v01 emits evidence.jsonl & decisions.jsonl with zero secrets
# ---------------------------------------------------------------------------

def test_pipeline_v01_writes_evidence_and_decisions_jsonl_without_secrets(tmp_path: Path, monkeypatch):
    """
    Run `run_pipeline_v01(..., ai_commit_policy="shadow")` on a minimal synthetic case containing
    a default-900-mm window, verify `evidence.jsonl` & `decisions.jsonl` are valid JSONL on disk,
    `ai_stats` is merged into `relation_ledger.json` & `pipeline_summary.json`, and simulated API
    keys NEVER appear in any output file.
    """
    from tests.test_wave5_pipeline_integration import _build_synthetic_two_storey_case

    fake_secret = "sk-test-secret-do-not-leak-88421"
    monkeypatch.setenv("CAD2BIM_LLM_API_KEY", fake_secret)

    case_dir = _build_synthetic_two_storey_case(tmp_path / "wave2_e2e")
    # Inject a window block C1518 on F1 south wall (default 900 mm sill -> triggers OPENING_SILL_DEFAULT)
    arch_path = case_dir / "input" / "architecture.dxf"
    doc_a = ezdxf.readfile(str(arch_path))
    blk_win = doc_a.blocks.new("WIN_C1518")
    blk_win.add_lwpolyline(
        [(-750.0, -30.0), (750.0, -30.0), (750.0, 30.0), (-750.0, 30.0)],
        close=True,
        dxfattribs={"layer": "WINDOW"},
    )
    msp_a = doc_a.modelspace()
    msp_a.add_blockref("WIN_C1518", (2500.0, 0.0), dxfattribs={"layer": "WINDOW"})
    msp_a.add_text("C1518", height=200.0, dxfattribs={"layer": "WINDOW_TEXT", "insert": (2500.0, -350.0)})
    doc_a.saveas(str(arch_path))

    out_dir = tmp_path / "out_wave2_shadow"
    summary = run_pipeline_v01(
        case_dir,
        out_dir,
        ai_mode="offline_deterministic",
        ai_commit_policy="shadow",
    )

    ev_path = out_dir / "evidence.jsonl"
    dec_path = out_dir / "decisions.jsonl"
    ledger_path = out_dir / "relation_ledger.json"
    summary_path = out_dir / "pipeline_summary.json"

    assert ev_path.exists(), "pipeline_v01 must write evidence.jsonl"
    assert dec_path.exists(), "pipeline_v01 must write decisions.jsonl"

    ev_raw = ev_path.read_text(encoding="utf-8")
    dec_raw = dec_path.read_text(encoding="utf-8")
    ledger_raw = ledger_path.read_text(encoding="utf-8")
    summary_raw = summary_path.read_text(encoding="utf-8")

    # Zero secret leakage across all audit & report outputs!
    for fname, content in (
        ("evidence.jsonl", ev_raw),
        ("decisions.jsonl", dec_raw),
        ("relation_ledger.json", ledger_raw),
        ("pipeline_summary.json", summary_raw),
    ):
        assert fake_secret not in content, f"API key leaked into {fname}!"

    ev_lines = [json.loads(line) for line in ev_raw.splitlines() if line.strip()]
    dec_lines = [json.loads(line) for line in dec_raw.splitlines() if line.strip()]
    assert len(ev_lines) >= 1, "evidence.jsonl should contain field_evidence snapshots"
    assert len(dec_lines) >= 1, "decisions.jsonl should contain OPENING_SILL_DEFAULT shadow decisions"

    for row in ev_lines:
        for k in ("run_id", "generated_at", "element_id", "category", "storey_id", "field_evidence"):
            assert k in row

    for row in dec_lines:
        for k in (
            "run_id",
            "generated_at",
            "issue_id",
            "decision",
            "before_value_mm",
            "after_value_mm",
            "evidence_ids",
            "commit_status",
            "elapsed_ms",
        ):
            assert k in row
        assert row["commit_status"] == "shadow_only"
        assert row["real_requests"] == 0

    ledger_data = json.loads(ledger_raw)
    ai_stats = ledger_data["ai_stats"]
    for sk in (
        "triggered",
        "real_requests",
        "cache_hits",
        "valid_replies",
        "invalid_replies",
        "accepted_commits",
        "rollbacks",
        "degraded_fallbacks",
        "unresolved",
        "ai_commit_policy",
    ):
        assert sk in ai_stats
    assert ai_stats["ai_commit_policy"] == "shadow"
    assert ai_stats["real_requests"] == 0
    assert ai_stats["triggered"] >= 1
    assert ai_stats["accepted_commits"] == 0

    summary_disk = json.loads(summary_raw)
    assert summary_disk["relation_ledger_summary"]["ai_stats"] == ai_stats
    assert summary["relation_ledger_summary"]["ai_stats"] == ai_stats
    assert summary_disk["relation_ledger_summary"]["triggered"] == ai_stats["triggered"]
