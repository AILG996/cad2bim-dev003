# -*- coding: utf-8 -*-
"""
Local Conflict-Group Joint Solver (`scipy.optimize.milp` HiGHS + small-group exhaustive),
Multi-View Linear Assignment Matcher (`scipy.optimize.linear_sum_assignment`),
and Host-Free Building Template Cache (`cad2bim.agent.joint_solver`).

Design principles:
1. Zero new third-party dependencies: uses SciPy's built-in HiGHS MILP solver & Hungarian
   linear_sum_assignment (100% offline, deterministic, BSD-licensed).
2. Strict evidence hierarchy: explicit dimension/leader & jamb evidence strictly dominates
   template priors and AI preference bonuses so weak priors can never override explicit labels.
3. Exact runner-up margin & tie abstention: returns top-1 and top-2 feasible solutions; if
   evidence is tied within `min_margin`, returns `status="undecided"` instead of guessing.
4. Template cache never stores coordinates or `host_id`s — only semantic roles & candidate
   ordering hints, requiring local geometric re-measurement per instance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp

# Strict lexicographic-style bounded weights:
# max(template_prior + ai_ranking_bonus) = 10 + 15 = 25 << 1000 (explicit_dim_or_leader)
DEFAULT_EVIDENCE_WEIGHTS: dict[str, float] = {
    "explicit_dim_or_leader": 1000.0,
    "jamb_support": 200.0,
    "cross_view_match": 80.0,
    "spatial_continuity": 30.0,
    "ai_ranking_bonus": 15.0,
    "template_prior": 10.0,
}

_BOUNDED_PRIOR_KEYS: frozenset[str] = frozenset({"ai_ranking_bonus", "template_prior"})


def score_candidate_evidence(
    score_terms: dict[str, float] | None,
    *,
    weights: dict[str, float] | None = None,
) -> float:
    """Compute a bounded, deterministic evidence score where priors cannot override explicit dims."""
    if not isinstance(score_terms, dict):
        return 0.0
    wmap = weights or DEFAULT_EVIDENCE_WEIGHTS
    total = 0.0
    for key, raw_val in score_terms.items():
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(val):
            continue
        if key in _BOUNDED_PRIOR_KEYS:
            val = max(-1.0, min(1.0, val))
        else:
            val = max(-10.0, min(10.0, val))
        weight = float(wmap.get(key, 0.0))
        total += weight * val
    return round(total, 6)


def _solve_exhaustive(
    feasible: list[dict[str, Any]],
    scores: list[float],
) -> list[tuple[float, tuple[int, ...]]]:
    """Exact branch-and-bound / DFS returning top-2 feasible non-conflicting subsets."""
    n = len(feasible)
    obj_masks: list[set[str]] = [set(c["object_ids"]) for c in feasible]
    res_masks: list[set[str]] = [set(c["exclusive_resources"]) for c in feasible]

    # Sort indices by descending positive score for fast pruning
    order = sorted(range(n), key=lambda i: (-scores[i], feasible[i]["candidate_id"]))
    suffix_pos = [0.0] * (n + 1)
    for k in range(n - 1, -1, -1):
        s = scores[order[k]]
        suffix_pos[k] = suffix_pos[k + 1] + (s if s > 0.0 else 0.0)

    top_two: list[tuple[float, tuple[int, ...]]] = []

    def _record(cur_score: float, chosen: list[int]) -> None:
        key = (round(cur_score, 6), tuple(sorted(chosen)))
        for prev in top_two:
            if prev[1] == key[1]:
                return
        top_two.append(key)
        top_two.sort(key=lambda item: (-item[0], item[1]))
        if len(top_two) > 2:
            top_two.pop()

    def _dfs(pos: int, cur_score: float, used_objs: set[str], used_res: set[str], chosen: list[int]) -> None:
        if len(top_two) >= 2 and cur_score + suffix_pos[pos] < top_two[1][0] - 1e-6:
            return
        if pos == n:
            if chosen:
                _record(cur_score, chosen)
            return
        idx = order[pos]
        # Branch 1: take idx if feasible and non-conflicting
        if scores[idx] > 0.0 and not (obj_masks[idx] & used_objs) and not (res_masks[idx] & used_res):
            chosen.append(idx)
            _dfs(
                pos + 1,
                cur_score + scores[idx],
                used_objs | obj_masks[idx],
                used_res | res_masks[idx],
                chosen,
            )
            chosen.pop()
        # Branch 2: skip idx
        _dfs(pos + 1, cur_score, used_objs, used_res, chosen)

    _dfs(0, 0.0, set(), set(), [])
    return top_two


def _solve_highs_milp(
    feasible: list[dict[str, Any]],
    scores: list[float],
    *,
    time_limit_s: float = 1.0,
) -> tuple[list[tuple[float, tuple[int, ...]]], bool]:
    """Exact 0-1 MILP via SciPy HiGHS returning top-1 and runner-up (via no-good cut)."""
    n = len(feasible)
    if n == 0:
        return [], False

    # Build constraint rows: each object covered <= 1, each exclusive resource used <= 1
    obj_to_cands: dict[str, list[int]] = {}
    res_to_cands: dict[str, list[int]] = {}
    for i, c in enumerate(feasible):
        for oid in c["object_ids"]:
            obj_to_cands.setdefault(oid, []).append(i)
        for rid in c["exclusive_resources"]:
            res_to_cands.setdefault(rid, []).append(i)

    rows: list[list[float]] = []
    ub_list: list[float] = []
    for group_map in (obj_to_cands, res_to_cands):
        for idxs in group_map.values():
            if len(idxs) > 1:
                row = [0.0] * n
                for i in idxs:
                    row[i] = 1.0
                rows.append(row)
                ub_list.append(1.0)

    c_vec = np.array([-float(s) for s in scores], dtype=float)
    integrality = np.ones(n, dtype=int)
    bounds = Bounds(lb=np.zeros(n, dtype=float), ub=np.ones(n, dtype=float))

    def _run_once(extra_rows: list[list[float]], extra_ubs: list[float]):
        all_rows = rows + extra_rows
        all_ubs = ub_list + extra_ubs
        constraints = None
        if all_rows:
            a_mat = np.array(all_rows, dtype=float)
            constraints = LinearConstraint(a_mat, lb=-np.inf, ub=np.array(all_ubs, dtype=float))
        return milp(
            c=c_vec,
            integrality=integrality,
            bounds=bounds,
            constraints=constraints,
            options={"time_limit": float(max(0.05, time_limit_s))},
        )

    res1 = _run_once([], [])
    if not res1.success or res1.x is None:
        return [], bool(getattr(res1, "status", 0) == 1)

    chosen1 = tuple(i for i, v in enumerate(res1.x) if v > 0.5)
    score1 = round(sum(scores[i] for i in chosen1), 6)
    if not chosen1 or score1 <= 0.0:
        return [], False

    solutions: list[tuple[float, tuple[int, ...]]] = [(score1, chosen1)]

    # Runner-up via no-good cut: forbid exact subset chosen1
    # sum_{i in chosen1} x_i - sum_{i not in chosen1} x_i <= |chosen1| - 1
    cut_row = [1.0 if i in chosen1 else -1.0 for i in range(n)]
    res2 = _run_once([cut_row], [float(len(chosen1) - 1)])
    if res2.success and res2.x is not None:
        chosen2 = tuple(i for i, v in enumerate(res2.x) if v > 0.5)
        score2 = round(sum(scores[i] for i in chosen2), 6)
        if chosen2 and chosen2 != chosen1 and score2 > 0.0:
            solutions.append((score2, chosen2))

    return solutions, False


def solve_conflict_group(
    group_id: str,
    candidates: list[dict[str, Any]],
    *,
    min_margin: float = 5.0,
    exhaustive_limit: int = 18,
    time_limit_s: float = 1.0,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    Solve a local conflict group of competing interpretations (e.g. split vs merge windows,
    competing marks, competing host walls).

    Each candidate dict supports:
      - `candidate_id`: unique string ID
      - `object_ids`: list[str] of disputed object slots this candidate occupies
      - `exclusive_resources`: list[str] of exclusive marks/leafs/wall intervals
      - `hard_violations`: list[str] (non-empty -> hard-rejected)
      - `score_terms`: dict[str, float] structured evidence terms
    """
    t0 = time.perf_counter()
    feasible: list[dict[str, Any]] = []
    eliminated: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for raw in candidates or []:
        if not isinstance(raw, dict):
            continue
        cid = str(raw.get("candidate_id") or "").strip()
        if not cid or cid in seen_ids:
            continue
        seen_ids.add(cid)
        viols = [str(v) for v in (raw.get("hard_violations") or []) if str(v).strip()]
        if viols:
            eliminated.append({
                "candidate_id": cid,
                "reason": "hard_violation",
                "violations": viols,
            })
            continue
        objs = [str(o).strip() for o in (raw.get("object_ids") or []) if str(o).strip()]
        if not objs:
            eliminated.append({
                "candidate_id": cid,
                "reason": "empty_object_ids",
                "violations": ["empty_object_ids"],
            })
            continue
        res_list = [str(r).strip() for r in (raw.get("exclusive_resources") or []) if str(r).strip()]
        sc = score_candidate_evidence(raw.get("score_terms"), weights=weights)
        if sc <= 0.0:
            eliminated.append({
                "candidate_id": cid,
                "reason": "non_positive_evidence_score",
                "score": sc,
            })
            continue
        feasible.append({
            "candidate_id": cid,
            "object_ids": objs,
            "exclusive_resources": res_list,
            "score": sc,
            "kind": raw.get("kind"),
        })

    if not feasible:
        return {
            "group_id": str(group_id),
            "status": "undecided",
            "reason": "no_feasible_candidates",
            "selected_ids": [],
            "runner_up_ids": [],
            "score_top1": 0.0,
            "score_top2": 0.0,
            "score_margin": 0.0,
            "solver_used": "none",
            "timed_out": False,
            "group_size": len(candidates or []),
            "feasible_size": 0,
            "eliminated": eliminated,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    scores = [float(c["score"]) for c in feasible]
    timed_out = False
    if len(feasible) <= exhaustive_limit:
        solver_used = "exhaustive"
        top_sols = _solve_exhaustive(feasible, scores)
    else:
        solver_used = "highs_milp"
        top_sols, timed_out = _solve_highs_milp(feasible, scores, time_limit_s=time_limit_s)

    if timed_out or not top_sols:
        return {
            "group_id": str(group_id),
            "status": "undecided",
            "reason": "solver_timeout" if timed_out else "no_solution",
            "selected_ids": [],
            "runner_up_ids": [],
            "score_top1": 0.0,
            "score_top2": 0.0,
            "score_margin": 0.0,
            "solver_used": solver_used,
            "timed_out": timed_out,
            "group_size": len(candidates or []),
            "feasible_size": len(feasible),
            "eliminated": eliminated,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    score1, idxs1 = top_sols[0]
    sel1 = [feasible[i]["candidate_id"] for i in idxs1]
    if len(top_sols) >= 2:
        score2, idxs2 = top_sols[1]
        sel2 = [feasible[i]["candidate_id"] for i in idxs2]
    else:
        score2, sel2 = 0.0, []
    margin = round(score1 - score2, 6)

    if sel2 and margin < float(min_margin):
        return {
            "group_id": str(group_id),
            "status": "undecided",
            "reason": "tied_top_candidates",
            "selected_ids": [],
            "top1_ids": sel1,
            "runner_up_ids": sel2,
            "score_top1": score1,
            "score_top2": score2,
            "score_margin": margin,
            "solver_used": solver_used,
            "timed_out": False,
            "group_size": len(candidates or []),
            "feasible_size": len(feasible),
            "eliminated": eliminated,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    chosen_set = set(sel1)
    for c in feasible:
        if c["candidate_id"] not in chosen_set:
            eliminated.append({
                "candidate_id": c["candidate_id"],
                "reason": "outscored_or_conflicted",
                "score": c["score"],
            })

    return {
        "group_id": str(group_id),
        "status": "decided",
        "reason": "unique_optimal",
        "selected_ids": sel1,
        "runner_up_ids": sel2,
        "score_top1": score1,
        "score_top2": score2,
        "score_margin": margin,
        "solver_used": solver_used,
        "timed_out": False,
        "group_size": len(candidates or []),
        "feasible_size": len(feasible),
        "eliminated": eliminated,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def match_multiview_openings(
    plan_openings: list[dict[str, Any]],
    elev_openings: list[dict[str, Any]],
    *,
    span_length_mm: float | None = None,
    max_pos_diff_mm: float = 400.0,
    max_width_diff_mm: float = 150.0,
    unmatched_penalty: float = 2.0,
) -> dict[str, Any]:
    """
    Match same-storey, same-orientation plan and elevation openings via linear sum assignment
    with explicit null-match slots and forward vs mirrored orientation verification.

    Each item requires: `id`, `u_mm` (along-facade position in mm), `width_mm`, optional `code`.
    """
    n_p = len(plan_openings or [])
    n_e = len(elev_openings or [])
    if n_p == 0 or n_e == 0:
        return {
            "orientation": "empty",
            "pairs": [],
            "unmatched_plan_ids": [str(p.get("id") or "") for p in (plan_openings or [])],
            "unmatched_elev_ids": [str(e.get("id") or "") for e in (elev_openings or [])],
            "total_cost": 0.0,
            "margin_vs_other_orientation": 0.0,
        }

    p_us = [float(p["u_mm"]) for p in plan_openings]
    e_us = [float(e["u_mm"]) for e in elev_openings]
    ref_span = float(span_length_mm) if (span_length_mm and span_length_mm > 0) else (
        max(max(p_us) - min(p_us), max(e_us) - min(e_us), 1000.0)
    )
    e_min, e_max = min(e_us), max(e_us)

    def _eval_orientation(mirrored: bool) -> dict[str, Any]:
        # Augmented (n_p + n_e) x (n_e + n_p) matrix with null-match blocks
        size = n_p + n_e
        cost = np.full((size, size), float(unmatched_penalty), dtype=float)
        cost[n_p:, n_e:] = 0.0

        for i, po in enumerate(plan_openings):
            pu = float(po["u_mm"])
            pw = float(po["width_mm"])
            pcode = str(po.get("code") or "").strip().upper()
            for j, eo in enumerate(elev_openings):
                eu_raw = float(eo["u_mm"])
                eu = (e_min + e_max - eu_raw) if mirrored else eu_raw
                ew = float(eo["width_mm"])
                ecode = str(eo.get("code") or "").strip().upper()
                du = abs(pu - eu)
                dw = abs(pw - ew)
                if du > max_pos_diff_mm or dw > max_width_diff_mm:
                    cost[i, j] = float(unmatched_penalty) * 10.0
                    continue
                c_pos = du / max(max_pos_diff_mm, 1.0)
                c_w = dw / max(max_width_diff_mm, 1.0)
                c_code = 0.0 if (not pcode or not ecode or pcode == ecode) else 1.5
                cost[i, j] = 0.6 * c_pos + 0.4 * c_w + c_code

        row_ind, col_ind = linear_sum_assignment(cost)
        pairs: list[dict[str, Any]] = []
        matched_p: set[int] = set()
        matched_e: set[int] = set()
        total_cost = 0.0
        for r, c in zip(row_ind, col_ind):
            r_i, c_i = int(r), int(c)
            val = float(cost[r_i, c_i])
            if r_i < n_p and c_i < n_e and val < float(unmatched_penalty) - 1e-6:
                pairs.append({
                    "plan_id": str(plan_openings[r_i]["id"]),
                    "elev_id": str(elev_openings[c_i]["id"]),
                    "cost": round(val, 4),
                })
                matched_p.add(r_i)
                matched_e.add(c_i)
                total_cost += val
            elif r_i < n_p:
                total_cost += float(unmatched_penalty)
            elif c_i < n_e:
                total_cost += float(unmatched_penalty)
        return {
            "orientation": "mirrored" if mirrored else "forward",
            "pairs": pairs,
            "unmatched_plan_ids": [str(plan_openings[i]["id"]) for i in range(n_p) if i not in matched_p],
            "unmatched_elev_ids": [str(elev_openings[j]["id"]) for j in range(n_e) if j not in matched_e],
            "total_cost": round(total_cost, 4),
        }

    fwd = _eval_orientation(False)
    mir = _eval_orientation(True)
    # If symmetric layout (nearly identical cost), mark orientation ambiguous unless trivial 1-item
    diff = abs(fwd["total_cost"] - mir["total_cost"])
    if len(fwd["pairs"]) == len(mir["pairs"]) and diff < 0.05 and n_p >= 2:
        if [(p["plan_id"], p["elev_id"]) for p in fwd["pairs"]] != [
            (p["plan_id"], p["elev_id"]) for p in mir["pairs"]
        ]:
            return {
                "orientation": "ambiguous",
                "pairs": [],
                "unmatched_plan_ids": [str(p["id"]) for p in plan_openings],
                "unmatched_elev_ids": [str(e["id"]) for e in elev_openings],
                "total_cost": fwd["total_cost"],
                "margin_vs_other_orientation": round(diff, 4),
            }

    best = fwd if fwd["total_cost"] <= mir["total_cost"] else mir
    best["margin_vs_other_orientation"] = round(diff, 4)
    return best


@dataclass
class BuildingTemplateCache:
    """
    Host-free, coordinate-free intra-building template cache to reduce redundant AI queries.
    NEVER stores coordinates, bboxes, or `host_id`s; callers MUST re-measure locally per instance.
    """

    entries: dict[tuple[str, int, str, str], dict[str, Any]] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0

    _FORBIDDEN_FIELDS: frozenset[str] = frozenset({
        "host_id",
        "center_mm",
        "profile_mm",
        "void_profile_mm",
        "z_bottom_mm",
        "z_top_mm",
        "bbox_mm",
        "bbox_xyz_mm",
    })

    @staticmethod
    def make_key(
        code: str,
        wall_thickness_mm: float,
        orientation_bucket: str,
        detail_version: str = "base",
    ) -> tuple[str, int, str, str]:
        return (
            str(code or "").strip().upper(),
            int(round(float(wall_thickness_mm or 0.0) / 10.0) * 10),
            str(orientation_bucket or "any").strip().lower(),
            str(detail_version or "base").strip().lower(),
        )

    def put(
        self,
        key: tuple[str, int, str, str],
        template: dict[str, Any],
    ) -> None:
        clean = {
            k: v
            for k, v in (template or {}).items()
            if str(k) not in self._FORBIDDEN_FIELDS
        }
        self.entries[key] = clean

    def get(self, key: tuple[str, int, str, str]) -> dict[str, Any] | None:
        val = self.entries.get(key)
        if val is not None:
            self.hits += 1
            return dict(val)
        self.misses += 1
        return None
