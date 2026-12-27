# -*- coding: utf-8 -*-
"""
`cad2bim.agent` (`king` orchestration subpackage):
- Prospective Relation Ledger (`RelationLedger`, `RelationRequirement`, `ConflictItem`, `ScopeViolationError`)
- Four-Family Structural Validators (`C_axis`, `C_geo`, `C_anno`, `C_3D`)
- Axis-Aware Local Vector & Image Cropper (`crop_conflict_region`)
- Constrained Dual-Mode Disambiguator (`Disambiguator`, 4 bounded tools)
- Convergent Revalidation Loop (`run_relation_ledger_loop`)
"""

from __future__ import annotations

import copy
import math
import os
from typing import Any

from shapely.geometry import Polygon

from cad2bim.agent.disambiguator import (
    KNOWN_SECRET_ENV_VARS,
    VALID_LAYER_ROLES,
    VALID_MODES,
    VALID_RELATION_DECISIONS,
    VALID_REQUERY_REQUESTS,
    Disambiguator,
    OpenAICompatibleClient,
    adjudicate_view_axes,
    bind_schedule_or_callout,
    map_unknown_layers,
    resolve_relation,
    resolve_storey_dual_levels,
    scrub_secrets,
    validate_relation_response,
)
from cad2bim.agent.ledger import (
    FORBIDDEN_GEOMETRY_FIELDS,
    ConflictItem,
    RelationLedger,
    RelationRequirement,
    ScopeViolationError,
    build_opening_group_key,
    is_opening_default_sill,
)
from cad2bim.agent.validators import (
    _extract_poly,
    _lookup_schedule_section,
    _normalize_schedule_index,
    _parse_beam_annotation,
    _safe_finite_float,
    run_four_family_validators,
    validate_c_3d,
    validate_c_anno,
    validate_c_axis,
    validate_c_geo,
)
from cad2bim.agent.vector_cropper import (
    build_opening_requery_bundle,
    collect_opening_sill_candidates,
    crop_conflict_region,
)
from cad2bim.agent.joint_solver import (
    BuildingTemplateCache,
    solve_conflict_group,
)

VALID_AI_COMMIT_POLICIES: frozenset[str] = frozenset({"off", "shadow", "commit"})

__all__ = [
    "ConflictItem",
    "Disambiguator",
    "FORBIDDEN_GEOMETRY_FIELDS",
    "OpenAICompatibleClient",
    "RelationLedger",
    "RelationRequirement",
    "ScopeViolationError",
    "VALID_AI_COMMIT_POLICIES",
    "VALID_LAYER_ROLES",
    "VALID_MODES",
    "VALID_RELATION_DECISIONS",
    "VALID_REQUERY_REQUESTS",
    "adjudicate_view_axes",
    "apply_revision_packet_trial",
    "bind_schedule_or_callout",
    "build_opening_requery_bundle",
    "collect_opening_sill_candidates",
    "crop_conflict_region",
    "make_transaction_id",
    "map_unknown_layers",
    "resolve_relation",
    "resolve_storey_dual_levels",
    "run_four_family_validators",
    "run_relation_ledger_loop",
    "summarize_unified_ai_telemetry",
    "validate_c_3d",
    "validate_c_anno",
    "validate_c_axis",
    "validate_c_geo",
    "validate_relation_response",
]


def _unwrap_dual_levels_map(case_ctx: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw = case_ctx.get("dual_levels")
    if not isinstance(raw, dict):
        return {}
    if isinstance(raw.get("dual_levels"), dict):
        return raw["dual_levels"]
    return raw


def _build_storey_reference_datums(
    storeys: list[dict[str, Any]],
    dual_levels_map: dict[str, dict[str, Any]],
) -> tuple[list[str], dict[str, list[float]]]:
    """Return ordered storey IDs and known valid reference Z datums per storey."""
    datums: dict[str, list[float]] = {}
    ordered_pairs: list[tuple[float, str]] = []
    seen: set[str] = set()

    for st in storeys or []:
        if not isinstance(st, dict):
            continue
        sid = str(st.get("storey_id") or "").strip()
        if not sid:
            continue
        vals: list[float] = []
        elev = st.get("elevation_mm")
        if elev is not None:
            try:
                ef = float(elev)
                if math.isfinite(ef):
                    vals.append(ef)
                    if sid not in seen:
                        seen.add(sid)
                        ordered_pairs.append((ef, sid))
            except (TypeError, ValueError):
                pass
        datums.setdefault(sid, []).extend(vals)

    for sid, row in (dual_levels_map or {}).items():
        if not isinstance(row, dict):
            continue
        sid_s = str(sid).strip()
        for key in ("arch_finish_z_mm", "struct_top_z_mm", "z_bottom_mm"):
            v = row.get(key)
            if v is not None:
                try:
                    vf = float(v)
                    if math.isfinite(vf):
                        datums.setdefault(sid_s, []).append(vf)
                        if sid_s not in seen:
                            seen.add(sid_s)
                            ordered_pairs.append((vf, sid_s))
                except (TypeError, ValueError):
                    pass

    ordered_pairs.sort(key=lambda item: item[0])
    ordered_sids = [sid for _, sid in ordered_pairs]
    return ordered_sids, datums


def _seed_prospective_requirements(
    ledger: RelationLedger,
    case_ctx: dict[str, Any],
    elements: list[dict[str, Any]],
    ordered_sids: list[str],
    dual_levels_map: dict[str, dict[str, Any]],
    disambiguator: Disambiguator,
) -> None:
    """Populate initial prospective agenda Q from case context, storeys, and schedules."""
    # 1. Storey dual-level requirements (strictly scoped to storey-level metadata)
    for sid in ordered_sids:
        dl = dual_levels_map.get(sid) if isinstance(dual_levels_map.get(sid), dict) else {}
        ledger.register_requirement(
            RelationRequirement(
                req_id=f"REQ-LEVEL-{sid}",
                kind="dual_level",
                status="pending",
                authorized_scope={"storey_struct_top_z_mm"},
                depends_on=[],
                target_element_ids=[],
                evidence={
                    "arch_finish_z_mm": dl.get("arch_finish_z_mm"),
                    "struct_top_z_mm": dl.get("struct_top_z_mm"),
                },
            )
        )

    # 2. Adjacent-storey column vertical continuity requirements
    cols_by_storey: dict[str, list[str]] = {}
    for el in elements:
        if str(el.get("category") or "") == "column" and el.get("element_id"):
            cols_by_storey.setdefault(str(el.get("storey_id") or ""), []).append(str(el["element_id"]))

    for i in range(len(ordered_sids) - 1):
        s_lo, s_hi = ordered_sids[i], ordered_sids[i + 1]
        lo_cols = cols_by_storey.get(s_lo) or []
        hi_cols = cols_by_storey.get(s_hi) or []
        if lo_cols and hi_cols:
            deps = [rid for rid in (f"REQ-LEVEL-{s_lo}", f"REQ-LEVEL-{s_hi}") if rid in ledger.requirements]
            ledger.register_requirement(
                RelationRequirement(
                    req_id=f"REQ-COL-CONTINUITY-{s_lo}-{s_hi}",
                    kind="column_continuity",
                    status="pending",
                    authorized_scope={"z_top_mm"},
                    depends_on=deps,
                    target_element_ids=list(lo_cols),
                    evidence={"lower_storey": s_lo, "upper_storey": s_hi},
                )
            )

    # 3. Beam schedule / family binding requirements + downstream span check dependents
    beam_schedule = case_ctx.get("beam_schedule") or case_ctx.get("beam_family_sections")
    beam_schedule_idx = _normalize_schedule_index(beam_schedule) if beam_schedule else {}
    beam_cands = case_ctx.get("beam_schedule_candidates")
    if beam_schedule_idx or beam_cands:
        beams_by_mark: dict[str, list[tuple[str, str]]] = {}
        for el in elements:
            if str(el.get("category") or "") != "beam" or not el.get("element_id"):
                continue
            mark, _, _, _ = _parse_beam_annotation(el)
            if mark:
                beams_by_mark.setdefault(mark, []).append(
                    (str(el["element_id"]), str(el.get("storey_id") or ""))
                )
        for mark, eid_sids in sorted(beams_by_mark.items()):
            eids = [eid for eid, _ in eid_sids]
            sched_sec = None
            if beam_schedule_idx:
                for _, b_sid in eid_sids:
                    sched_sec = _lookup_schedule_section(
                        beam_schedule, mark, b_sid or None, _index=beam_schedule_idx
                    )
                    if sched_sec is not None:
                        break
                if sched_sec is None:
                    sched_sec = _lookup_schedule_section(
                        beam_schedule, mark, None, _index=beam_schedule_idx
                    )
            has_cands = isinstance(beam_cands, dict) and bool(beam_cands.get(mark))
            if sched_sec is None and not has_cands:
                continue
            bind_req_id = f"REQ-FAMILY-BIND-{mark}"
            ledger.register_requirement(
                RelationRequirement(
                    req_id=bind_req_id,
                    kind="schedule_bind",
                    status="pending",
                    authorized_scope={"section_h_mm", "height_mm", "z_bottom_mm"},
                    depends_on=[],
                    target_element_ids=list(eids),
                    evidence={
                        "mark": mark,
                        "schedule_section_mm": list(sched_sec) if sched_sec else None,
                    },
                )
            )
            for eid in eids:
                ledger.register_requirement(
                    RelationRequirement(
                        req_id=f"REQ-BEAM-CHECK-{eid}",
                        kind="beam_span_check",
                        status="pending",
                        authorized_scope={"z_bottom_mm"},
                        depends_on=[bind_req_id],
                        target_element_ids=[eid],
                        evidence={"mark": mark},
                    )
                )

    # 4. Optional unknown/obfuscated layer profile mapping
    unknown_profiles = case_ctx.get("unknown_layer_profiles")
    if isinstance(unknown_profiles, dict) and unknown_profiles:
        mapped = disambiguator.map_unknown_layers(unknown_profiles)
        ledger.register_requirement(
            RelationRequirement(
                req_id="REQ-LAYER-MAP",
                kind="layer_map",
                status="satisfied",
                authorized_scope={"layer_role"},
                depends_on=[],
                target_element_ids=[],
                evidence={"layer_map": mapped},
            )
        )


_SECRET_KEY_SUBSTRINGS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "authorization",
    "secret",
    "password",
    "bearer",
    "access_token",
)


def _active_secret_tokens() -> list[str]:
    tokens: list[str] = []
    for env_k in KNOWN_SECRET_ENV_VARS:
        val = str(os.environ.get(env_k, "") or "").strip()
        if len(val) >= 4 and val not in tokens:
            tokens.append(val)
    return tokens


def _scrub_secrets(obj: Any, secret_tokens: list[str] | None = None) -> Any:
    """Ensure API keys or secret tokens can never be persisted to audit logs or JSONL files."""
    tokens = _active_secret_tokens() if secret_tokens is None else secret_tokens
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if any(sub in kl for sub in _SECRET_KEY_SUBSTRINGS):
                continue
            cleaned[k] = _scrub_secrets(v, tokens)
        return cleaned
    if isinstance(obj, list):
        return [_scrub_secrets(item, tokens) for item in obj]
    if isinstance(obj, str):
        return scrub_secrets(obj, extra_secrets=tokens)
    return obj


def _build_storey_z_bounds(
    storeys: list[dict[str, Any]],
    dual_levels_map: dict[str, dict[str, Any]],
    elements: list[dict[str, Any]],
) -> dict[str, tuple[float, float]]:
    """Derive `(storey_z_bottom_mm, storey_z_top_mm)` per storey from storeys, dual_levels, and walls."""
    z_bot_by_sid: dict[str, float] = {}
    explicit_top_by_sid: dict[str, float] = {}

    for st in storeys or []:
        if not isinstance(st, dict):
            continue
        sid = str(st.get("storey_id") or "").strip()
        if not sid:
            continue
        zb = _safe_finite_float(st.get("elevation_mm"))
        if zb is None:
            zb = _safe_finite_float(st.get("z_bottom_mm"))
        if zb is not None:
            z_bot_by_sid[sid] = zb
        zt = _safe_finite_float(st.get("z_top_mm"))
        if zt is None and zb is not None:
            sh = _safe_finite_float(st.get("height_mm"))
            if sh is not None and sh > 0.0:
                zt = zb + sh
        if zt is not None and (zb is None or zt > zb):
            explicit_top_by_sid[sid] = zt

    for sid, row in (dual_levels_map or {}).items():
        if not isinstance(row, dict):
            continue
        sid_s = str(sid).strip()
        if sid_s not in z_bot_by_sid:
            for k in ("arch_finish_z_mm", "z_bottom_mm", "struct_top_z_mm"):
                v = _safe_finite_float(row.get(k))
                if v is not None:
                    z_bot_by_sid[sid_s] = v
                    break
        if sid_s not in explicit_top_by_sid:
            zt = _safe_finite_float(row.get("z_top_mm"))
            if zt is not None and (sid_s not in z_bot_by_sid or zt > z_bot_by_sid[sid_s]):
                explicit_top_by_sid[sid_s] = zt

    wall_max_top: dict[str, float] = {}
    for el in elements or []:
        if not isinstance(el, dict) or str(el.get("category") or "") != "wall":
            continue
        sid = str(el.get("storey_id") or "").strip()
        if not sid:
            continue
        zt = _safe_finite_float(el.get("z_top_mm"))
        if zt is not None:
            if sid not in wall_max_top or zt > wall_max_top[sid]:
                wall_max_top[sid] = zt

    ordered = sorted(z_bot_by_sid.items(), key=lambda kv: kv[1])
    next_elev: dict[str, float] = {}
    for idx in range(len(ordered) - 1):
        sid_lo, z_lo = ordered[idx]
        _sid_hi, z_hi = ordered[idx + 1]
        if z_hi > z_lo + 500.0:
            next_elev[sid_lo] = z_hi

    bounds: dict[str, tuple[float, float]] = {}
    for sid, zb in z_bot_by_sid.items():
        if sid in explicit_top_by_sid and explicit_top_by_sid[sid] > zb:
            zt = explicit_top_by_sid[sid]
        elif sid in next_elev:
            zt = next_elev[sid]
        elif sid in wall_max_top and wall_max_top[sid] > zb + 500.0:
            zt = wall_max_top[sid]
        else:
            zt = zb + 3600.0
        bounds[sid] = (round(zb, 2), round(zt, 2))
    return bounds


def _opening_xy_poly(el: dict[str, Any]) -> Polygon | None:
    """Extract 2D XY polygon for an opening preferring `void_profile_mm` over `profile_mm`."""
    for key in ("void_profile_mm", "profile_mm"):
        prof = el.get(key)
        if isinstance(prof, (list, tuple)) and len(prof) >= 3:
            try:
                pg = Polygon(prof)
                if not pg.is_valid:
                    pg = pg.buffer(0)
                if pg.geom_type == "MultiPolygon":
                    pg = max(pg.geoms, key=lambda g: g.area, default=None)
                if pg is not None and not pg.is_empty and pg.geom_type == "Polygon" and pg.area > 0.0:
                    return pg
            except Exception:
                pass
    center = el.get("center_mm")
    width = _safe_finite_float(el.get("width_mm"))
    thick = _safe_finite_float(el.get("host_thickness_mm") or el.get("thickness_mm")) or 200.0
    ang = _safe_finite_float(el.get("angle_rad")) or 0.0
    if isinstance(center, (list, tuple)) and len(center) >= 2 and width is not None and width > 0.0:
        cx = _safe_finite_float(center[0])
        cy = _safe_finite_float(center[1])
        if cx is not None and cy is not None:
            ux, uy = math.cos(ang), math.sin(ang)
            nx, ny = -uy, ux
            hw, ht = 0.5 * width, 0.5 * max(60.0, thick)
            pts = [
                (cx - ux * hw - nx * ht, cy - uy * hw - ny * ht),
                (cx + ux * hw - nx * ht, cy + uy * hw - ny * ht),
                (cx + ux * hw + nx * ht, cy + uy * hw + ny * ht),
                (cx - ux * hw + nx * ht, cy - uy * hw + ny * ht),
            ]
            pg = Polygon(pts)
            if pg.is_valid and not pg.is_empty and pg.area > 0.0:
                return pg
    return None


def _trial_apply_opening_sill_group(
    working_elements: list[dict[str, Any]],
    issue: dict[str, Any],
    *,
    new_sill_mm: float,
    selected_candidate: dict[str, Any],
    evidence_ids: list[str],
    storey_z_mm: float,
    storey_top_z_mm: float,
    case_ctx: dict[str, Any],
    storeys: list[dict[str, Any]],
    baseline_conflicts: list[ConflictItem],
) -> tuple[bool, str | None, list[dict[str, Any]], dict[str, Any]]:
    """
    Deep-copy trial rebuild + hard-constraint rollback gate for an `OPENING_SILL_DEFAULT` group.

    Atomically updates all affected windows AND their associated sill/lintel sub-walls on a
    deep copy, verifies:
    1. `0 <= new_sill` and `z_top_mm <= storey_top_z + 10.0`;
    2. Zero 3D clashes with same-storey structural columns (XY overlap > 20% and Z overlap > 50 mm);
    3. Zero 3D overlaps with other same-storey openings (XY overlap > 20% and Z overlap > 50 mm);
    4. Re-running `run_four_family_validators` introduces ZERO new HIGH conflicts and does NOT
       worsen total strong validator conflict count.

    Commits the deep copy ONLY if all checks pass; otherwise rolls back completely untouched.
    """
    if not (isinstance(new_sill_mm, (int, float)) and not isinstance(new_sill_mm, bool) and math.isfinite(float(new_sill_mm))):
        return (False, "non_finite_sill_mm", working_elements, {})
    new_sill = round(float(new_sill_mm), 2)
    if new_sill < 0.0:
        return (False, f"negative_sill_mm:{new_sill}", working_elements, {})

    issue_id = str(issue.get("issue_id") or "")
    sid = str(issue.get("storey_id") or "")
    affected_ids = [str(eid) for eid in (issue.get("affected_element_ids") or []) if eid]
    if not affected_ids:
        return (False, "empty_affected_element_ids", working_elements, {})

    trial_elements = copy.deepcopy(working_elements)
    trial_by_id: dict[str, dict[str, Any]] = {
        str(el["element_id"]): el
        for el in trial_elements
        if isinstance(el, dict) and el.get("element_id")
    }

    updated_window_ids: list[str] = []
    updated_sill_wall_ids: list[str] = []
    updated_lintel_wall_ids: list[str] = []
    removed_wall_ids: set[str] = set()
    updated_win_records: list[tuple[str, str, Polygon | None, float, float]] = []

    storey_walls = [
        el for el in trial_elements
        if isinstance(el, dict)
        and str(el.get("category") or "") == "wall"
        and str(el.get("storey_id") or "").strip().upper() == sid.strip().upper()
    ]

    for win_id in affected_ids:
        win = trial_by_id.get(win_id)
        if win is None:
            return (False, f"missing_affected_window:{win_id}", working_elements, {})

        old_zb = _safe_finite_float(win.get("z_bottom_mm"))
        old_zt = _safe_finite_float(win.get("z_top_mm"))
        win_h = _safe_finite_float(win.get("height_mm"))
        if (win_h is None or win_h <= 0.0) and old_zb is not None and old_zt is not None and old_zt > old_zb:
            win_h = old_zt - old_zb
        if win_h is None or win_h <= 0.0:
            return (False, f"invalid_window_height:{win_id}", working_elements, {})

        old_sill = _safe_finite_float(win.get("sill_mm"))
        if old_sill is None and old_zb is not None:
            old_sill = old_zb - storey_z_mm
        if old_sill is None:
            old_sill = 900.0

        new_zb = round(storey_z_mm + new_sill, 2)
        new_zt = round(new_zb + win_h, 2)

        # Hard constraint 1: 0 <= new_sill and z_top_mm <= storey_top_z + 10.0
        if new_zt > storey_top_z_mm + 10.0:
            return (
                False,
                f"window_top_exceeds_storey_top:{win_id}:{new_zt:.1f}>{storey_top_z_mm + 10.0:.1f}",
                working_elements,
                {},
            )

        win_poly = _opening_xy_poly(win)
        host_id = str(win.get("host_id") or "")

        # Update window Z & provenance field_evidence
        win["sill_mm"] = new_sill
        win["z_bottom_mm"] = new_zb
        win["z_top_mm"] = new_zt

        prov = win.setdefault("provenance", {})
        if not isinstance(prov, dict):
            prov = {}
            win["provenance"] = prov
        fe = prov.setdefault("field_evidence", {})
        if not isinstance(fe, dict):
            fe = {}
            prov["field_evidence"] = fe
        strength = str(selected_candidate.get("evidence_strength") or "direct")
        fe["sill_height_mm"] = {
            "value": new_sill,
            "previous_value_mm": round(float(old_sill), 2),
            "source": str(selected_candidate.get("source_kind") or "ai_resolved"),
            "tier": "T1" if strength == "direct" else "T2",
            "status": "verified",
            "candidate_id": str(selected_candidate.get("candidate_id") or ""),
            "evidence_ids": list(evidence_ids),
            "handles": [ev for ev in evidence_ids if ev],
        }
        for fb_holder in (win, prov):
            fb_list = fb_holder.get("fallback_reasons")
            if isinstance(fb_list, list):
                fb_holder["fallback_reasons"] = [r for r in fb_list if r != "opening_sill_default_900"]
        if prov.get("fallback_reason") == "opening_sill_default_900":
            prov["fallback_reason"] = None

        updated_window_ids.append(win_id)
        updated_win_records.append((win_id, sid, win_poly, new_zb, new_zt))

        # Synchronously rebuild associated sill & lintel sub-walls
        eff_old_zb = old_zb if old_zb is not None else round(storey_z_mm + old_sill, 2)
        eff_old_zt = old_zt if old_zt is not None else round(eff_old_zb + win_h, 2)
        for w in storey_walls:
            w_id = str(w.get("element_id") or "")
            if not w_id or w_id in removed_wall_ids:
                continue
            w_zb = _safe_finite_float(w.get("z_bottom_mm"))
            w_zt = _safe_finite_float(w.get("z_top_mm"))
            if w_zb is None or w_zt is None:
                continue

            # Never mutate a full-height wall pier
            if w_zb <= storey_z_mm + 50.0 and w_zt >= storey_top_z_mm - 50.0:
                continue

            w_prov = w.get("provenance") if isinstance(w.get("provenance"), dict) else {}
            explicit_open_link = (
                str(w.get("parent_opening_id") or w.get("opening_id") or w_prov.get("opening_id") or "") == win_id
            )
            parent_wall_match = bool(host_id) and (
                str(w.get("parent_wall_id") or w_prov.get("parent_wall_id") or "") == host_id
                or w_id.startswith(f"{host_id}-SL")
                or w_id.startswith(f"{host_id}-LN")
            )
            xy_overlap = False
            w_poly = _extract_poly(w)
            if win_poly is not None and w_poly is not None and win_poly.intersects(w_poly):
                inter_a = win_poly.intersection(w_poly).area
                min_a = min(win_poly.area, w_poly.area)
                if min_a > 0.0 and (inter_a / min_a) >= 0.45:
                    xy_overlap = True

            if not (explicit_open_link or xy_overlap or (parent_wall_match and xy_overlap)):
                continue

            sub_role = str(w.get("sub_role") or w.get("wall_role") or w_prov.get("sub_role") or "").strip().lower()
            is_sill_sub = (
                sub_role in {"sill", "sill_wall"}
                or "-SL" in w_id.upper()
                or (abs(w_zt - eff_old_zb) <= 50.0 and w_zb < eff_old_zb - 50.0)
            )
            is_lintel_sub = (
                sub_role in {"lintel", "lintel_wall"}
                or "-LN" in w_id.upper()
                or (abs(w_zb - eff_old_zt) <= 50.0 and w_zt > eff_old_zt + 50.0)
            )

            if is_sill_sub:
                if new_zb <= w_zb + 10.0:
                    removed_wall_ids.add(w_id)
                else:
                    w["z_top_mm"] = new_zb
                    w.setdefault("provenance", {})["sill_rebuilt_issue_id"] = issue_id
                    if w_id not in updated_sill_wall_ids:
                        updated_sill_wall_ids.append(w_id)
            elif is_lintel_sub:
                if w_zt <= new_zt + 10.0:
                    if new_zt <= storey_top_z_mm + 10.0:
                        removed_wall_ids.add(w_id)
                    else:
                        return (
                            False,
                            f"lintel_top_exceeded:{w_id}:{new_zt:.1f}>{w_zt:.1f}",
                            working_elements,
                            {},
                        )
                else:
                    w["z_bottom_mm"] = new_zt
                    w.setdefault("provenance", {})["lintel_rebuilt_issue_id"] = issue_id
                    if w_id not in updated_lintel_wall_ids:
                        updated_lintel_wall_ids.append(w_id)

    if removed_wall_ids:
        trial_elements = [
            el for el in trial_elements
            if not (isinstance(el, dict) and str(el.get("element_id") or "") in removed_wall_ids)
        ]

    # Hard constraint 2: Same-storey structural column 3D clash (XY > 20% and Z > 50 mm)
    storey_cols = [
        el for el in trial_elements
        if isinstance(el, dict)
        and str(el.get("category") or "") == "column"
        and str(el.get("storey_id") or "").strip().upper() == sid.strip().upper()
    ]
    for win_id, _w_sid, win_poly, new_zb, new_zt in updated_win_records:
        if win_poly is None or win_poly.area <= 0.0:
            continue
        for col in storey_cols:
            col_id = str(col.get("element_id") or "")
            col_zb = _safe_finite_float(col.get("z_bottom_mm"))
            col_zt = _safe_finite_float(col.get("z_top_mm"))
            if col_zb is None or col_zt is None:
                continue
            z_ov = min(new_zt, col_zt) - max(new_zb, col_zb)
            if z_ov <= 50.0:
                continue
            col_poly = _extract_poly(col)
            if col_poly is None or col_poly.area <= 0.0 or not win_poly.intersects(col_poly):
                continue
            inter_a = win_poly.intersection(col_poly).area
            min_a = min(win_poly.area, col_poly.area)
            if min_a > 0.0 and (inter_a / min_a) > 0.20:
                return (
                    False,
                    f"opening_column_3d_clash:{win_id}:{col_id}:xy={inter_a / min_a:.2f}:z={z_ov:.1f}mm",
                    working_elements,
                    {},
                )

    # Hard constraint 3: Same-storey other opening 3D overlap (XY > 20% and Z > 50 mm)
    storey_openings = [
        el for el in trial_elements
        if isinstance(el, dict)
        and str(el.get("category") or "").lower() in {"window", "door"}
        and str(el.get("storey_id") or "").strip().upper() == sid.strip().upper()
    ]
    for win_id, _w_sid, win_poly, new_zb, new_zt in updated_win_records:
        if win_poly is None or win_poly.area <= 0.0:
            continue
        for other in storey_openings:
            other_id = str(other.get("element_id") or "")
            if other_id == win_id:
                continue
            o_zb = _safe_finite_float(other.get("z_bottom_mm"))
            o_zt = _safe_finite_float(other.get("z_top_mm"))
            if o_zb is None or o_zt is None:
                continue
            z_ov = min(new_zt, o_zt) - max(new_zb, o_zb)
            if z_ov <= 50.0:
                continue
            o_poly = _opening_xy_poly(other)
            if o_poly is None or o_poly.area <= 0.0 or not win_poly.intersects(o_poly):
                continue
            inter_a = win_poly.intersection(o_poly).area
            min_a = min(win_poly.area, o_poly.area)
            if min_a > 0.0 and (inter_a / min_a) > 0.20:
                return (
                    False,
                    f"opening_opening_3d_overlap:{win_id}:{other_id}:xy={inter_a / min_a:.2f}:z={z_ov:.1f}mm",
                    working_elements,
                    {},
                )

    # Hard constraint 4: Re-run 4-family validators and assert no new HIGH conflicts / no worsening
    trial_conflicts = run_four_family_validators(case_ctx, trial_elements, storeys or [])
    base_non_sill = [c for c in baseline_conflicts if c.code != "OPENING_SILL_DEFAULT"]
    trial_non_sill = [c for c in trial_conflicts if c.code != "OPENING_SILL_DEFAULT"]

    base_high = sum(1 for c in base_non_sill if c.severity == "HIGH")
    trial_high = sum(1 for c in trial_non_sill if c.severity == "HIGH")
    if trial_high > base_high:
        base_codes = {(c.code, tuple(c.element_ids)) for c in base_non_sill if c.severity == "HIGH"}
        added_codes = [c.code for c in trial_non_sill if c.severity == "HIGH" and (c.code, tuple(c.element_ids)) not in base_codes]
        return (
            False,
            f"new_high_validator_conflict:{','.join(sorted(set(added_codes))) or 'HIGH'}",
            working_elements,
            {},
        )

    if len(trial_non_sill) > len(base_non_sill):
        base_codes = {(c.code, tuple(c.element_ids)) for c in base_non_sill}
        added_codes = [c.code for c in trial_non_sill if (c.code, tuple(c.element_ids)) not in base_codes]
        return (
            False,
            f"validator_conflicts_worsened:{len(base_non_sill)}->{len(trial_non_sill)}:{','.join(sorted(set(added_codes)))}",
            working_elements,
            {},
        )

    return (
        True,
        None,
        trial_elements,
        {
            "updated_window_ids": updated_window_ids,
            "updated_sill_wall_ids": updated_sill_wall_ids,
            "updated_lintel_wall_ids": updated_lintel_wall_ids,
            "removed_wall_ids": sorted(removed_wall_ids),
            "new_sill_mm": new_sill,
            "trial_conflicts": trial_conflicts,
        },
    )


def _build_evidence_log(elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collect field-level evidence snapshots for all elements carrying `provenance.field_evidence`."""
    out: list[dict[str, Any]] = []
    for el in elements or []:
        if not isinstance(el, dict):
            continue
        prov = el.get("provenance") if isinstance(el.get("provenance"), dict) else {}
        fe = prov.get("field_evidence")
        if not isinstance(fe, dict) or not fe:
            continue
        out.append({
            "element_id": str(el.get("element_id") or ""),
            "category": str(el.get("category") or ""),
            "storey_id": str(el.get("storey_id") or ""),
            "field_evidence": _scrub_secrets(copy.deepcopy(fe)),
        })
    return out


def _resolve_issue_images(
    case_ctx: dict[str, Any],
    issue_id: str,
    *,
    ai_commit_policy: str,
    mode: str,
) -> list[Any] | None:
    """Resolve optional vision images for `issue_id`; strictly None when offline or policy=='off'."""
    if ai_commit_policy == "off" or mode == "offline_deterministic":
        return None
    by_issue = case_ctx.get("images_by_issue")
    if isinstance(by_issue, dict) and by_issue.get(issue_id):
        vals = by_issue[issue_id]
        if isinstance(vals, list) and vals:
            return vals
    raw = case_ctx.get("images")
    if isinstance(raw, dict) and raw.get(issue_id):
        vals = raw[issue_id]
        if isinstance(vals, list) and vals:
            return vals
    if isinstance(raw, list) and raw:
        return raw
    return None


def apply_revision_packet_trial(
    elements: list[dict],
    revision_binding: dict,
    storeys: list[dict],
    *,
    case_ctx: dict | None = None,
) -> tuple[bool, str | None, list[dict], dict]:
    """
    Deep-copy trial rebuild + atomic rollback for a single scoped revision packet binding.

    Strictly updates ONLY:
    - `revision_binding["target_element_id"]` opening (`z_bottom_mm`, `z_top_mm`, `sill_mm`,
      `height_mm`, and `provenance["field_evidence"]["sill_height_mm"]` as `T1/verified`);
    - coupled `opening_infill_wall` sill/lintel walls matching `host_id` or `handles` AND
      XY footprint within 5 mm (never produces inverted Z);
    - the single scoped `beam_id` (if supplied) via `apply_scoped_beam_soffit_override`,
      NEVER propagating to sibling spans.

    Verifies beam-window clash (`new_open_z_top <= eff_beam_soffit + tol`) and optional
    `gap_mm` agreement, then invokes read-only `cad2bim.geo.host_relink.restore_hosts(..., confirm=None, preview=False)`.
    NEVER mutates caller `elements`.
    """
    _ = case_ctx
    baseline_copy = copy.deepcopy(elements or [])
    if not isinstance(revision_binding, dict):
        return (False, "invalid_revision_binding", baseline_copy, {})

    target_id = str(revision_binding.get("target_element_id") or "").strip()
    info: dict[str, Any] = {
        "target_element_id": target_id,
        "updated_sill_wall_ids": [],
        "updated_lintel_wall_ids": [],
        "synthesized_wall_ids": [],
        "beam_id": revision_binding.get("beam_id"),
        "beam_updated": False,
        "beam_soffit_mm": None,
        "gap_mm": None,
        "host_relink_status": "skipped",
        "host_relink_trace": None,
    }
    if not target_id:
        return (False, "missing_target_element_id", baseline_copy, info)

    tol_raw = revision_binding.get("tolerance_mm", 1.0)
    tol = _safe_finite_float(tol_raw)
    if tol is None or tol < 0.0:
        return (False, "invalid_tolerance_mm", baseline_copy, info)

    new_zb = _safe_finite_float(revision_binding.get("z_bottom_mm"))
    new_zt = _safe_finite_float(revision_binding.get("z_top_mm"))
    if new_zb is None or new_zt is None or new_zb >= new_zt:
        return (False, "invalid_window_z_extent", baseline_copy, info)

    has_sill_key = "sill_mm" in revision_binding and revision_binding.get("sill_mm") is not None
    new_sill = _safe_finite_float(revision_binding.get("sill_mm")) if has_sill_key else None
    if has_sill_key and (new_sill is None or new_sill < 0.0):
        return (False, "invalid_sill_mm", baseline_copy, info)

    trial = copy.deepcopy(elements or [])
    target_matches = [
        el for el in trial
        if isinstance(el, dict) and str(el.get("element_id") or "").strip() == target_id
    ]
    if not target_matches:
        return (False, f"target_opening_not_found:{target_id}", baseline_copy, info)
    if len(target_matches) > 1:
        return (False, f"duplicate_target_opening_id:{target_id}", baseline_copy, info)

    win = target_matches[0]
    old_zb = _safe_finite_float(win.get("z_bottom_mm"))
    old_zt = _safe_finite_float(win.get("z_top_mm"))
    old_sill = _safe_finite_float(win.get("sill_mm"))
    win_sid = str(win.get("storey_id") or "").strip().upper()
    win_host_id = str(win.get("host_id") or "").strip()
    win_prov = win.get("provenance") if isinstance(win.get("provenance"), dict) else {}
    win_handles = {
        str(h).strip()
        for h in (win_prov.get("handles") or ())
        if h is not None and str(h).strip()
    }
    win_poly = _opening_xy_poly(win)

    storey_z: float | None = None
    storey_top: float | None = None
    for st in storeys or []:
        if not isinstance(st, dict):
            continue
        if str(st.get("storey_id") or "").strip().upper() == win_sid:
            sz = _safe_finite_float(st.get("elevation_mm"))
            if sz is None:
                sz = _safe_finite_float(st.get("z_bottom_mm"))
            stop = _safe_finite_float(st.get("z_top_mm"))
            sh = _safe_finite_float(st.get("height_mm"))
            if sz is not None and stop is None and sh is not None and sh > 0.0:
                stop = sz + sh
            storey_z = sz
            storey_top = stop
            break

    if storey_z is not None:
        if new_sill is not None:
            if abs(new_zb - (storey_z + new_sill)) > tol:
                return (False, "inconsistent_sill_and_z_bottom", baseline_copy, info)
        else:
            derived_sill = new_zb - storey_z
            if derived_sill < -tol:
                return (False, "negative_derived_sill_mm", baseline_copy, info)
            if derived_sill < 0.0:
                derived_sill = 0.0
            new_sill = derived_sill

    # 1. Update target opening
    win["z_bottom_mm"] = round(new_zb, 2)
    win["z_top_mm"] = round(new_zt, 2)
    win["height_mm"] = round(new_zt - new_zb, 2)
    if new_sill is not None:
        win["sill_mm"] = round(new_sill, 2)
    elif old_sill is not None and old_zb is not None:
        derived_sill = old_sill + (new_zb - old_zb)
        if derived_sill >= 0.0:
            win["sill_mm"] = round(derived_sill, 2)

    prov = win.setdefault("provenance", {})
    if not isinstance(prov, dict):
        prov = {}
        win["provenance"] = prov
    fe = prov.setdefault("field_evidence", {})
    if not isinstance(fe, dict):
        fe = {}
        prov["field_evidence"] = fe
    rev_id = revision_binding.get("revision_id")
    ev_ids = [str(x) for x in (revision_binding.get("evidence_ids") or ()) if str(x).strip()]
    sill_val = win.get("sill_mm")
    sill_fe: dict[str, Any] = {
        "value": round(float(sill_val), 2) if _safe_finite_float(sill_val) is not None else None,
        "previous_value_mm": round(float(old_sill), 2) if old_sill is not None else None,
        "source": "revision_detail",
        "tier": "T1",
        "status": "verified",
        "evidence_ids": ev_ids,
        "handles": list(ev_ids),
    }
    if rev_id is not None:
        sill_fe["revision_id"] = str(rev_id)
    fe["sill_height_mm"] = sill_fe
    for fb_holder in (win, prov):
        fb_list = fb_holder.get("fallback_reasons")
        if isinstance(fb_list, list):
            fb_holder["fallback_reasons"] = [r for r in fb_list if r != "opening_sill_default_900"]
    if prov.get("fallback_reason") == "opening_sill_default_900":
        prov["fallback_reason"] = None

    # 2. Update coupled opening_infill_wall sill/lintel walls on the same storey
    for el in trial:
        if not isinstance(el, dict) or str(el.get("category") or "").lower() != "wall":
            continue
        if str(el.get("storey_id") or "").strip().upper() != win_sid:
            continue
        w_prov = el.get("provenance") if isinstance(el.get("provenance"), dict) else {}
        is_infill = (
            str(w_prov.get("source_detail") or "") == "opening_infill_wall"
            or str(w_prov.get("source_type") or "") == "opening_infill_wall"
        )
        if not is_infill:
            continue

        w_handles = {
            str(h).strip()
            for h in (w_prov.get("handles") or ())
            if h is not None and str(h).strip()
        }
        w_host = str(el.get("host_id") or w_prov.get("parent_wall_id") or "").strip()
        w_op_id = str(el.get("opening_id") or w_prov.get("opening_id") or "").strip()
        direct_opening_match = bool(w_op_id and w_op_id == target_id)
        host_match = bool(
            win_host_id and (w_host == win_host_id or str(el.get("element_id") or "") == win_host_id)
        )
        handle_match = bool(win_handles and (w_handles & win_handles))
        if not direct_opening_match:
            if not (host_match or handle_match):
                continue
            w_poly = _extract_poly(el)
            if win_poly is None or w_poly is None:
                continue
            if win_poly.hausdorff_distance(w_poly) > 5.0:
                continue

        w_id = str(el.get("element_id") or "")
        w_zb = _safe_finite_float(el.get("z_bottom_mm"))
        w_zt = _safe_finite_float(el.get("z_top_mm"))
        if w_zb is None or w_zt is None:
            continue

        sub_role = str(w_prov.get("sub_role") or "").strip().lower()
        if sub_role == "sill" or (
            not sub_role and old_zb is not None and abs(w_zt - old_zb) <= 5.0 and w_zb < old_zb
        ):
            if new_zb <= w_zb:
                return (False, "sill_wall_collapsed", baseline_copy, info)
            el["z_top_mm"] = round(new_zb, 2)
            info["updated_sill_wall_ids"].append(w_id)
        elif sub_role == "lintel" or (
            not sub_role and old_zt is not None and abs(w_zb - old_zt) <= 5.0 and w_zt > old_zt
        ):
            if w_zt <= new_zt:
                return (False, "lintel_collapsed", baseline_copy, info)
            el["z_bottom_mm"] = round(new_zt, 2)
            info["updated_lintel_wall_ids"].append(w_id)

    # 2b. Synthesize missing sill/lintel infill walls when void_profile_mm is available,
    # otherwise roll back cleanly so a raised/lowered window never leaves an open void.
    need_sill = storey_z is not None and (new_zb - storey_z) >= 100.0 and not info["updated_sill_wall_ids"]
    need_lintel = storey_top is not None and (storey_top - new_zt) >= 100.0 and not info["updated_lintel_wall_ids"]
    if need_sill or need_lintel:
        raw_void_prof = win.get("void_profile_mm")
        has_valid_void = isinstance(raw_void_prof, (list, tuple)) and len(raw_void_prof) >= 3
        if need_sill and not has_valid_void:
            return (False, "missing_sill_wall", baseline_copy, info)
        if need_lintel and not has_valid_void:
            return (False, "missing_lintel_wall", baseline_copy, info)

        existing_ids = {str(el.get("element_id") or "") for el in trial if isinstance(el, dict)}
        host_el = (
            next(
                (el for el in trial if isinstance(el, dict) and str(el.get("element_id") or "") == win_host_id),
                None,
            )
            if win_host_id
            else None
        )
        host_prov = (host_el.get("provenance") or {}) if isinstance(host_el, dict) else {}
        synth_handles: list[str] = []
        for h in list(host_prov.get("handles") or ()) + list(win_prov.get("handles") or ()):
            hs = str(h).strip()
            if hs and hs not in synth_handles:
                synth_handles.append(hs)
        synth_insert_path = list(host_prov.get("insert_path") or win_prov.get("insert_path") or [])

        def _unique_infill_id(prefix: str) -> str:
            cand = prefix
            n = 2
            while cand in existing_ids:
                cand = f"{prefix}-{n}"
                n += 1
            existing_ids.add(cand)
            return cand

        if need_sill and storey_z is not None:
            sill_id = _unique_infill_id(f"W-{win_sid}-SL-{target_id}")
            trial.append({
                "element_id": sill_id,
                "category": "wall",
                "ifc_class": "IfcWall",
                "predefined_type": None,
                "storey_id": win.get("storey_id"),
                "storey_name": win.get("storey_name"),
                "geometry_type": "vertical_extrusion",
                "profile_mm": copy.deepcopy(raw_void_prof),
                "thickness_mm": win.get("host_thickness_mm", win.get("thickness_mm", 200.0)),
                "length_mm": win.get("width_mm"),
                "z_bottom_mm": round(storey_z, 2),
                "z_top_mm": round(new_zb, 2),
                "host_id": None,
                "parent_id": None,
                "provenance": {
                    "file": str(host_prov.get("file") or win_prov.get("file") or "architecture.dxf"),
                    "view_id": host_prov.get("view_id") or win_prov.get("view_id") or win.get("storey_id"),
                    "handles": list(synth_handles),
                    "insert_path": list(synth_insert_path),
                    "source_type": "opening_infill_wall",
                    "source_detail": "opening_infill_wall",
                    "sub_role": "sill",
                    "opening_id": target_id,
                    "parent_wall_id": win.get("host_id"),
                    "synthesized_by": "apply_revision_packet_trial",
                },
                "confidence": 0.6,
                "warnings": [],
            })
            info["updated_sill_wall_ids"].append(sill_id)
            info["synthesized_wall_ids"].append(sill_id)

        if need_lintel and storey_top is not None:
            lintel_id = _unique_infill_id(f"W-{win_sid}-LN-{target_id}")
            trial.append({
                "element_id": lintel_id,
                "category": "wall",
                "ifc_class": "IfcWall",
                "predefined_type": None,
                "storey_id": win.get("storey_id"),
                "storey_name": win.get("storey_name"),
                "geometry_type": "vertical_extrusion",
                "profile_mm": copy.deepcopy(raw_void_prof),
                "thickness_mm": win.get("host_thickness_mm", win.get("thickness_mm", 200.0)),
                "length_mm": win.get("width_mm"),
                "z_bottom_mm": round(new_zt, 2),
                "z_top_mm": round(storey_top, 2),
                "host_id": None,
                "parent_id": None,
                "provenance": {
                    "file": str(host_prov.get("file") or win_prov.get("file") or "architecture.dxf"),
                    "view_id": host_prov.get("view_id") or win_prov.get("view_id") or win.get("storey_id"),
                    "handles": list(synth_handles),
                    "insert_path": list(synth_insert_path),
                    "source_type": "opening_infill_wall",
                    "source_detail": "opening_infill_wall",
                    "sub_role": "lintel",
                    "opening_id": target_id,
                    "parent_wall_id": win.get("host_id"),
                    "synthesized_by": "apply_revision_packet_trial",
                },
                "confidence": 0.6,
                "warnings": [],
            })
            info["updated_lintel_wall_ids"].append(lintel_id)
            info["synthesized_wall_ids"].append(lintel_id)

    # 3. Scoped single-beam coupling & clash/gap enforcement
    raw_beam_id = revision_binding.get("beam_id")
    if raw_beam_id is not None and str(raw_beam_id).strip():
        beam_id_str = str(raw_beam_id).strip()
        info["beam_id"] = beam_id_str
        beam_matches = [
            el for el in trial
            if isinstance(el, dict) and str(el.get("element_id") or "").strip() == beam_id_str
        ]
        if not beam_matches:
            return (False, f"target_beam_not_found:{beam_id_str}", baseline_copy, info)
        if len(beam_matches) > 1:
            return (False, f"duplicate_target_beam_id:{beam_id_str}", baseline_copy, info)
        beam_el = beam_matches[0]

        if "beam_soffit_mm" in revision_binding and revision_binding.get("beam_soffit_mm") is not None:
            soffit_val = _safe_finite_float(revision_binding.get("beam_soffit_mm"))
            if soffit_val is None:
                return (False, "invalid_beam_soffit_mm", baseline_copy, info)
            from cad2bim.elements.beam_detector import apply_scoped_beam_soffit_override

            ok_beam, beam_err = apply_scoped_beam_soffit_override(
                trial,
                beam_id=beam_id_str,
                beam_soffit_mm=soffit_val,
                source_ref=str(rev_id or "revision_override"),
            )
            if not ok_beam:
                return (False, str(beam_err or "beam_override_failed"), baseline_copy, info)
            info["beam_updated"] = True
            eff_beam_soffit = float(beam_el["z_bottom_mm"])
        else:
            eff_beam_soffit = _safe_finite_float(beam_el.get("z_bottom_mm"))
            if eff_beam_soffit is None:
                return (False, "missing_beam_soffit_mm", baseline_copy, info)

        info["beam_soffit_mm"] = round(eff_beam_soffit, 2)
        actual_gap = eff_beam_soffit - new_zt
        info["gap_mm"] = round(actual_gap, 2)

        if new_zt > eff_beam_soffit + tol:
            return (False, "beam_window_clash", baseline_copy, info)

        if "gap_mm" in revision_binding and revision_binding.get("gap_mm") is not None:
            expected_gap = _safe_finite_float(revision_binding.get("gap_mm"))
            if expected_gap is None:
                return (False, "invalid_gap_mm", baseline_copy, info)
            if abs(actual_gap - expected_gap) > tol:
                return (False, "beam_window_gap_mismatch", baseline_copy, info)

    # 4. Read-only host relink verification (NEVER bypass host_relink safety gate)
    require_host_verified = bool(revision_binding.get("require_host_verified", False))
    info["trial_executed"] = True
    info["evidence_sufficient"] = False
    try:
        from cad2bim.geo.host_relink import restore_hosts

        _, relink_log = restore_hosts(trial, confirm=None, preview=False)
        trace = next(
            (row for row in relink_log if isinstance(row, dict) and row.get("element_id") == target_id),
            None,
        )
        if trace is not None:
            h_status = str(trace.get("status") or "unknown")
            info["host_relink_status"] = h_status
            info["host_relink_trace"] = trace
            clash_ids = trace.get("clash_ids")
            if isinstance(clash_ids, (list, tuple, set)) and len(clash_ids) > 0:
                return (False, "host_relink_clash", baseline_copy, info)
            info["evidence_sufficient"] = h_status in ("verified", "relink", "preserve_touching")
            if require_host_verified and not info["evidence_sufficient"]:
                return (False, f"host_evidence_insufficient:{h_status}", baseline_copy, info)
        else:
            info["host_relink_status"] = "not_checked"
            info["evidence_sufficient"] = False
            if require_host_verified:
                return (False, "host_relink_not_checked", baseline_copy, info)
    except (ValueError, KeyError, TypeError) as exc:
        info["host_relink_status"] = f"error:{type(exc).__name__}"
        info["evidence_sufficient"] = False
        return (False, f"host_relink_error:{type(exc).__name__}", baseline_copy, info)

    return (True, None, trial, info)


def make_transaction_id(issue_or_packet_id: str | None, *, prefix: str = "TX") -> str:
    """Build a deterministic transaction ID (`TX-<id>`) for cross-artifact telemetry reconciliation."""
    clean = str(issue_or_packet_id or "").strip()
    pfx = str(prefix or "TX").strip() or "TX"
    if not clean:
        return f"{pfx}-UNKNOWN"
    if clean.startswith(f"{pfx}-"):
        return clean
    return f"{pfx}-{clean}"


def _safe_nonneg_int(val: Any) -> int:
    if isinstance(val, bool) or val is None:
        return 0
    try:
        iv = int(val)
    except (TypeError, ValueError):
        return 0
    return max(0, iv)


def summarize_unified_ai_telemetry(
    relation_ledger_report: dict[str, Any] | None,
    vision_reviews: list[dict[str, Any]] | None = None,
    telemetry_counters: dict[str, Any] | None = None,
    *,
    ifc_verified: int | bool | None = None,
) -> dict[str, int]:
    """
    Reconcile ledger relation telemetry, dual-view / slab-scope vision reviews, and
    `MultiProviderClient.telemetry_counters()` into a single non-double-counted summary.

    Deduplicates commits, rollbacks, trials, and shadow suggestions across `decisions_log`
    and `vision_reviews` by canonical `transaction_id` (falling back to `packet_id`/`issue_id`).
    """
    ledger_rep = relation_ledger_report if isinstance(relation_ledger_report, dict) else {}
    ai_stats = ledger_rep.get("ai_stats") if isinstance(ledger_rep.get("ai_stats"), dict) else {}
    decisions = [
        d for d in (ledger_rep.get("decisions_log") or [])
        if isinstance(d, dict)
    ]
    v_reviews = [
        c for c in (vision_reviews or [])
        if isinstance(c, dict)
    ]
    tc = telemetry_counters if isinstance(telemetry_counters, dict) else {}
    if not tc and isinstance(ledger_rep.get("telemetry_counters"), dict):
        tc = ledger_rep["telemetry_counters"]

    def _dec_tx_id(dec: dict[str, Any], idx: int) -> str:
        raw_id = dec.get("transaction_id") or dec.get("packet_id") or dec.get("issue_id") or f"DEC-{idx}"
        return make_transaction_id(str(raw_id))

    def _vis_tx_id(cap: dict[str, Any], idx: int) -> str:
        raw_id = cap.get("transaction_id") or cap.get("packet_id") or cap.get("issue_id") or f"VIS-{idx}"
        return make_transaction_id(str(raw_id))

    # 1-4. Call & transport attempt counters (separated by role)
    if "relation_calls" in tc:
        text_relation_calls = _safe_nonneg_int(tc.get("relation_calls"))
    elif decisions:
        text_relation_calls = sum(_safe_nonneg_int(d.get("real_requests")) for d in decisions)
    else:
        text_relation_calls = _safe_nonneg_int(ai_stats.get("real_requests"))

    table_calls = _safe_nonneg_int(tc.get("table_calls"))

    if "vision_calls" in tc:
        real_vision_calls = _safe_nonneg_int(tc.get("vision_calls"))
    else:
        _non_call_statuses = {"", "offline_skipped", "invalid_png", "render_failed"}
        real_vision_calls = sum(
            1
            for c in v_reviews
            if str(c.get("status") or "").strip() not in _non_call_statuses
        )

    if "http_attempts" in tc:
        http_attempts = _safe_nonneg_int(tc.get("http_attempts"))
    else:
        http_attempts = text_relation_calls + table_calls + real_vision_calls

    # 5. Cache hits
    if "cache_hits" in ai_stats:
        ledger_cache_hits = _safe_nonneg_int(ai_stats.get("cache_hits"))
    else:
        ledger_cache_hits = sum(1 for d in decisions if d.get("cache_hit") is True)
    vision_cache_hits = sum(1 for c in v_reviews if c.get("cache_hit") is True)
    cache_hits = ledger_cache_hits + vision_cache_hits

    # 6. Valid schema-compliant model replies
    if "valid_replies" in ai_stats:
        ledger_valid_replies = _safe_nonneg_int(ai_stats.get("valid_replies"))
    else:
        ledger_valid_replies = sum(1 for d in decisions if d.get("valid_reply") is True)
    _valid_vision_statuses = {"shadow_match", "verified_link", "requery", "abstain"}
    vision_valid_replies = sum(
        1
        for c in v_reviews
        if str(c.get("status") or "").strip() in _valid_vision_statuses
    )
    valid_replies = ledger_valid_replies + vision_valid_replies

    # 7-11. Deduplicated transaction funnel (suggestions -> trials -> commits / rollbacks -> IFC verified)
    sugg_tx: set[str] = set()
    trial_tx: set[str] = set()
    commit_tx: set[str] = set()
    rollback_tx: set[str] = set()
    ifc_verified_tx: set[str] = set()

    for idx, dec in enumerate(decisions):
        tx_id = _dec_tx_id(dec, idx)
        decision_kind = str(dec.get("decision") or "").strip()
        choice_id = str(dec.get("choice_id") or "").strip()
        commit_status = str(dec.get("commit_status") or "").strip()

        if (decision_kind == "choose" and choice_id != "cand_keep_baseline") or decision_kind == "commit_revision_trial":
            sugg_tx.add(tx_id)
        if commit_status in {"committed", "rolled_back"} or dec.get("validation_passed") is not None:
            trial_tx.add(tx_id)
        if commit_status == "committed":
            commit_tx.add(tx_id)
        if commit_status == "rolled_back":
            rollback_tx.add(tx_id)
        if dec.get("ifc_verified") is True:
            ifc_verified_tx.add(tx_id)

    for idx, cap in enumerate(v_reviews):
        tx_id = _vis_tx_id(cap, idx)
        v_status = str(cap.get("status") or "").strip()
        c_info = cap.get("commit_info") if isinstance(cap.get("commit_info"), dict) else {}
        committed = cap.get("committed") is True
        has_rb = (not committed) and bool(cap.get("commit_rollback_reason"))
        ran_trial = committed or has_rb or (c_info.get("trial_executed") is True)

        if v_status in {"shadow_match", "verified_link"}:
            sugg_tx.add(tx_id)
        if ran_trial:
            trial_tx.add(tx_id)
        if committed:
            commit_tx.add(tx_id)
        if has_rb:
            rollback_tx.add(tx_id)
        if cap.get("ifc_verified") is True or c_info.get("ifc_verified") is True:
            ifc_verified_tx.add(tx_id)

    shadow_suggestions = len(sugg_tx)

    if decisions:
        trial_runs = len(trial_tx)
        accepted_commits = len(commit_tx)
        rollbacks = len(rollback_tx)
    else:
        # Fallback when caller supplied only summary `ai_stats` without `decisions_log`
        base_commits = _safe_nonneg_int(ai_stats.get("accepted_commits"))
        base_rollbacks = _safe_nonneg_int(ai_stats.get("rollbacks"))
        accepted_commits = base_commits + len(commit_tx)
        rollbacks = base_rollbacks + len(rollback_tx)
        trial_runs = base_commits + base_rollbacks + len(trial_tx)

    eff_ifc_flag = ifc_verified if ifc_verified is not None else ledger_rep.get("ifc_verified")
    if isinstance(eff_ifc_flag, bool):
        ifc_verified_count = accepted_commits if eff_ifc_flag else 0
    elif eff_ifc_flag is not None:
        ifc_verified_count = max(len(ifc_verified_tx), _safe_nonneg_int(eff_ifc_flag))
    else:
        ifc_verified_count = len(ifc_verified_tx)

    return {
        "text_relation_calls": text_relation_calls,
        "table_calls": table_calls,
        "real_vision_calls": real_vision_calls,
        "http_attempts": http_attempts,
        "cache_hits": cache_hits,
        "valid_replies": valid_replies,
        "shadow_suggestions": shadow_suggestions,
        "trial_runs": trial_runs,
        "accepted_commits": accepted_commits,
        "ifc_verified": ifc_verified_count,
        "rollbacks": rollbacks,
    }


def run_relation_ledger_loop(
    case_ctx: dict[str, Any] | None,
    elements: list[dict[str, Any]],
    storeys: list[dict[str, Any]],
    *,
    mode: str = "offline_deterministic",
    llm_client: Any = None,
    max_rounds: int = 3,
    ai_commit_policy: str = "off",
    requery_fn: Any = None,
    ai_budget_s: float = 180.0,
    skip_blind_weak_only_llm: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """
    Execute the bounded, scope-guarded prospective relation-ledger & 4-family validation loop,
    followed by field-evidence `OPENING_SILL_DEFAULT` queueing and A/B/C/D ablation policy
    (`ai_commit_policy = "off" | "shadow" | "commit"`).

    Returns:
        `(revalidated_elements, ledger_dict, final_conflicts_list)`
    """
    if ai_commit_policy not in VALID_AI_COMMIT_POLICIES:
        raise ValueError(
            f"Unsupported ai_commit_policy {ai_commit_policy!r}; expected one of {sorted(VALID_AI_COMMIT_POLICIES)}"
        )

    ctx = dict(case_ctx) if isinstance(case_ctx, dict) else {}
    working_elements: list[dict[str, Any]] = copy.deepcopy(elements or [])
    elements_by_id: dict[str, dict[str, Any]] = {
        str(el["element_id"]): el
        for el in working_elements
        if isinstance(el, dict) and el.get("element_id")
    }

    # 严格消融隔离：在 off (基线 B) 与 shadow (对照 C) 模式下，主循环 Disambiguator 强制离线且零客户端，
    # 确保 off 零网络请求、shadow 与 off 几何 100% 一致；在线 AI 仅在 shadow/commit 的受控 resolve_relation 路径运行。
    effective_disambig_mode = "offline_deterministic" if ai_commit_policy in ("off", "shadow") else mode
    effective_disambig_client = None if ai_commit_policy in ("off", "shadow") else llm_client
    disambiguator = Disambiguator(mode=effective_disambig_mode, llm_client=effective_disambig_client)
    ledger = RelationLedger()
    dual_levels_map = _unwrap_dual_levels_map(ctx)
    ordered_sids, storey_datums = _build_storey_reference_datums(storeys or [], dual_levels_map)
    _seed_prospective_requirements(
        ledger, ctx, working_elements, ordered_sids, dual_levels_map, disambiguator
    )

    beam_schedule = ctx.get("beam_schedule") or ctx.get("beam_family_sections")
    beam_cands_map = ctx.get("beam_schedule_candidates") if isinstance(ctx.get("beam_schedule_candidates"), dict) else {}

    rounds_executed = 0
    made_patch_last_round = False
    current_conflicts: list[ConflictItem] = []

    for round_idx in range(1, max(1, int(max_rounds)) + 1):
        rounds_executed = round_idx
        current_conflicts = run_four_family_validators(ctx, working_elements, storeys or [])
        ledger.set_conflicts(current_conflicts)
        patched_this_round = 0

        for conflict in current_conflicts:
            if conflict.resolved:
                continue

            # ------------------------------------------------------------------
            # Resolution A: C_3D COLUMN_VERTICAL_GAP (10 < gap <= 800 mm)
            # ------------------------------------------------------------------
            if (
                conflict.validator_family == "C_3D"
                and conflict.code == "COLUMN_VERTICAL_GAP"
                and len(conflict.element_ids) >= 2
            ):
                lower_id, upper_id = conflict.element_ids[0], conflict.element_ids[1]
                lower_el = elements_by_id.get(lower_id)
                upper_el = elements_by_id.get(upper_id)
                if not lower_el or not upper_el:
                    continue
                if lower_el.get("category") != "column" or upper_el.get("category") != "column":
                    continue
                lo_zb_f = _safe_finite_float(lower_el.get("z_bottom_mm"))
                lo_zt_f = _safe_finite_float(lower_el.get("z_top_mm"))
                hi_zb_f = _safe_finite_float(upper_el.get("z_bottom_mm"))
                if lo_zb_f is None or lo_zt_f is None or hi_zb_f is None:
                    continue
                gap_mm = hi_zb_f - lo_zt_f
                if not (10.0 < gap_mm <= 800.0) or hi_zb_f <= lo_zb_f:
                    continue

                hi_sid = str(upper_el.get("storey_id") or conflict.storey_id or "")
                lo_sid = str(lower_el.get("storey_id") or "")
                hi_datums = storey_datums.get(hi_sid) or []
                upper_aligned_to_datum = (
                    any(abs(hi_zb_f - ref_z) <= 100.0 for ref_z in hi_datums)
                    if hi_datums
                    else True
                )
                if not upper_aligned_to_datum:
                    continue

                req_id = conflict.req_id or f"REQ-COL-CONTINUITY-{lo_sid or 'LO'}-{hi_sid or 'HI'}"
                if req_id not in ledger.requirements:
                    ledger.register_requirement(
                        RelationRequirement(
                            req_id=req_id,
                            kind="column_continuity",
                            status="pending",
                            authorized_scope={"z_top_mm"},
                            depends_on=[
                                rid
                                for rid in (f"REQ-LEVEL-{lo_sid}", f"REQ-LEVEL-{hi_sid}")
                                if rid in ledger.requirements
                            ],
                            target_element_ids=[lower_id],
                            evidence={"lower_storey": lo_sid, "upper_storey": hi_sid},
                        )
                    )
                else:
                    req = ledger.requirements[req_id]
                    if lower_id not in req.target_element_ids:
                        req.target_element_ids.append(lower_id)

                target_z_top = round(hi_zb_f, 2)
                res = ledger.apply_scoped_patch(
                    req_id,
                    elements_by_id,
                    [
                        {
                            "element_id": lower_id,
                            "updates": {"z_top_mm": target_z_top},
                            "provenance_note": "agent_c3d_column_gap_closed",
                        }
                    ],
                    raise_on_violation=False,
                )
                if res["applied"]:
                    conflict.resolution = {
                        "req_id": req_id,
                        "action": "extend_lower_column_z_top",
                        "element_id": lower_id,
                        "old_z_top_mm": round(lo_zt_f, 2),
                        "new_z_top_mm": target_z_top,
                        "gap_closed_mm": round(gap_mm, 2),
                        "round": round_idx,
                    }
                    ledger.record_resolved_conflict(conflict)
                    patched_this_round += 1

            # ------------------------------------------------------------------
            # Resolution B: C_anno BEAM_HEIGHT_SCHEDULE_MISMATCH
            # ------------------------------------------------------------------
            elif (
                conflict.validator_family == "C_anno"
                and conflict.code == "BEAM_HEIGHT_SCHEDULE_MISMATCH"
                and conflict.element_ids
            ):
                beam_id = conflict.element_ids[0]
                beam_el = elements_by_id.get(beam_id)
                if not beam_el or beam_el.get("category") != "beam":
                    continue
                z_top_f = _safe_finite_float(beam_el.get("z_top_mm"))
                if z_top_f is None:
                    continue
                mark, _, _, _ = _parse_beam_annotation(beam_el)
                if not mark:
                    continue

                sched_h: float | None = None
                cands = beam_cands_map.get(mark)
                if isinstance(cands, list) and cands:
                    chosen = disambiguator.bind_schedule_or_callout(mark, cands)
                    if chosen is not None:
                        sched_h = _safe_finite_float(chosen.get("h_mm"))
                if sched_h is None and beam_schedule:
                    sec = _lookup_schedule_section(beam_schedule, mark, str(beam_el.get("storey_id") or "") or None)
                    if sec is not None:
                        sched_h = _safe_finite_float(sec[1])
                if sched_h is None or sched_h <= 0.0:
                    continue

                req_id = conflict.req_id or f"REQ-FAMILY-BIND-{mark}"
                if req_id not in ledger.requirements:
                    ledger.register_requirement(
                        RelationRequirement(
                            req_id=req_id,
                            kind="schedule_bind",
                            status="pending",
                            authorized_scope={"section_h_mm", "height_mm", "z_bottom_mm"},
                            target_element_ids=[beam_id],
                            evidence={"mark": mark},
                        )
                    )
                else:
                    req = ledger.requirements[req_id]
                    if beam_id not in req.target_element_ids:
                        req.target_element_ids.append(beam_id)

                old_zb = beam_el.get("z_bottom_mm")
                new_zb = round(z_top_f - sched_h, 2)
                updates: dict[str, Any] = {
                    "height_mm": round(sched_h, 2),
                    "z_bottom_mm": new_zb,
                }
                if "section_h_mm" in beam_el:
                    updates["section_h_mm"] = round(sched_h, 2)

                res = ledger.apply_scoped_patch(
                    req_id,
                    elements_by_id,
                    [
                        {
                            "element_id": beam_id,
                            "updates": updates,
                            "provenance_note": "agent_canno_beam_schedule_bound",
                        }
                    ],
                    raise_on_violation=False,
                )
                if res["applied"]:
                    conflict.resolution = {
                        "req_id": req_id,
                        "action": "bind_beam_schedule_section_height",
                        "element_id": beam_id,
                        "new_h_mm": round(sched_h, 2),
                        "old_z_bottom_mm": old_zb,
                        "new_z_bottom_mm": new_zb,
                        "round": round_idx,
                    }
                    ledger.record_resolved_conflict(conflict)
                    patched_this_round += 1

        made_patch_last_round = patched_this_round > 0
        if patched_this_round == 0:
            break

    # Final revalidation pass if last round mutated state
    if made_patch_last_round:
        current_conflicts = run_four_family_validators(ctx, working_elements, storeys or [])
        ledger.set_conflicts(current_conflicts)

    # Wave 2: Enqueue OPENING_SILL_DEFAULT / INFERRED / optional REVISION_SCOPE_REVIEW issues
    # AFTER deterministic convergence & set_conflicts so they are NEVER overwritten!
    baseline_validator_conflicts = list(current_conflicts)
    field_issues = ledger.enqueue_field_evidence_issues(
        working_elements,
        revision_scopes=ctx.get("revision_scopes"),
    )

    # Build lookup tables for bounded candidate construction
    storey_z_bounds = _build_storey_z_bounds(storeys or [], dual_levels_map, working_elements)
    walls_by_storey: dict[str, list[dict[str, Any]]] = {}
    openings_by_storey: dict[str, list[dict[str, Any]]] = {}
    doors_by_storey: dict[str, list[dict[str, Any]]] = {}
    for el in working_elements:
        if not isinstance(el, dict):
            continue
        esid = str(el.get("storey_id") or "")
        ecat = str(el.get("category") or "").lower()
        if ecat == "wall":
            walls_by_storey.setdefault(esid, []).append(el)
        elif ecat in {"window", "door"} and el.get("ifc_class") != "IfcCurtainWall":
            openings_by_storey.setdefault(esid, []).append(el)
            if ecat == "door":
                doors_by_storey.setdefault(esid, []).append(el)

    openings_by_group: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for esid, op_list in openings_by_storey.items():
        for op in op_list:
            gk = build_opening_group_key(op, walls_by_storey)
            openings_by_group.setdefault(gk, []).append(op)

    opening_schedule = ctx.get("opening_schedule") if isinstance(ctx.get("opening_schedule"), dict) else None
    section_or_elev_notes = ctx.get("section_or_elev_notes") if isinstance(ctx.get("section_or_elev_notes"), list) else None

    ai_stats: dict[str, Any] = {
        "ai_commit_policy": ai_commit_policy,
        "triggered": 0,
        "real_requests": 0,
        "cache_hits": 0,
        "valid_replies": 0,
        "invalid_replies": 0,
        "accepted_commits": 0,
        "rollbacks": 0,
        "degraded_fallbacks": 0,
        "unresolved": 0,
    }
    decisions_log: list[dict[str, Any]] = []
    resolve_cache: dict[str, dict[str, Any]] = {}
    template_cache = BuildingTemplateCache()
    joint_solver_stats: dict[str, int] = {
        "groups_solved": 0,
        "decided_count": 0,
        "undecided_count": 0,
        "highs_milp_used": 0,
        "exhaustive_used": 0,
    }
    budget_state: dict[str, Any] = {"remaining_s": max(0.0, float(ai_budget_s))}

    # Conflict lookup by conflict_id so committed groups mark their conflict resolved
    conflict_by_id: dict[str, ConflictItem] = {c.conflict_id: c for c in ledger.conflicts}

    for issue in field_issues:
        ai_stats["triggered"] += 1
        issue_id = str(issue.get("issue_id") or "")
        issue_code = str(issue.get("code") or "OPENING_SILL_DEFAULT").strip()
        req_id = str(issue.get("req_id") or "")
        sid = str(issue.get("storey_id") or "")
        affected_ids = [str(eid) for eid in (issue.get("affected_element_ids") or []) if eid]
        affected_wins = [elements_by_id[eid] for eid in affected_ids if eid in elements_by_id]
        if not affected_wins:
            ai_stats["unresolved"] += 1
            continue

        if issue_code == "REVISION_SCOPE_REVIEW":
            rev_id_issue = str(issue.get("revision_id") or "")
            rev_binding = issue.get("revision_binding")
            cur_sill_val = _safe_finite_float(issue.get("current_value_mm"))
            has_beam_coupled_binding = (
                isinstance(rev_binding, dict)
                and bool(str(rev_binding.get("target_element_id") or "").strip())
                and bool(str(rev_binding.get("beam_id") or "").strip())
            )
            after_sill_val = cur_sill_val
            proposed_sill_val = cur_sill_val
            if ai_commit_policy == "off":
                rev_commit_status = "policy_off"
            elif ai_commit_policy == "shadow":
                rev_commit_status = "shadow_only"
            else:
                rev_commit_status = "requires_beam_coupled_trial"
            validation_passed_rev: bool | None = None
            rb_reason_rev: str | None = None
            rebuild_summary_rev: dict[str, Any] = {}
            ev_ids_rev: list[str] = []

            if ai_commit_policy == "commit" and has_beam_coupled_binding:
                ok_rev, rb_reason_rev, new_elems_rev, rb_info_rev = apply_revision_packet_trial(
                    working_elements,
                    rev_binding,
                    storeys or [],
                    case_ctx=ctx,
                )
                validation_passed_rev = bool(ok_rev)
                ev_ids_rev = [str(x) for x in (rev_binding.get("evidence_ids") or ()) if str(x).strip()]
                proposed_sill_val = _safe_finite_float(rev_binding.get("sill_mm"))
                if ok_rev:
                    working_elements = new_elems_rev
                    elements_by_id = {
                        str(el["element_id"]): el
                        for el in working_elements
                        if isinstance(el, dict) and el.get("element_id")
                    }
                    updated_win = elements_by_id.get(str(rev_binding["target_element_id"]).strip())
                    if isinstance(updated_win, dict):
                        after_sill_val = _safe_finite_float(updated_win.get("sill_mm"))
                    rev_commit_status = "committed"
                    ai_stats["accepted_commits"] += 1
                    rebuild_summary_rev = {
                        "target_element_id": rb_info_rev.get("target_element_id"),
                        "updated_sill_wall_ids": list(rb_info_rev.get("updated_sill_wall_ids") or []),
                        "updated_lintel_wall_ids": list(rb_info_rev.get("updated_lintel_wall_ids") or []),
                        "synthesized_wall_ids": list(rb_info_rev.get("synthesized_wall_ids") or []),
                        "beam_id": rb_info_rev.get("beam_id"),
                        "beam_updated": bool(rb_info_rev.get("beam_updated", False)),
                        "gap_mm": rb_info_rev.get("gap_mm"),
                    }
                    if req_id in ledger.requirements:
                        ledger.requirements[req_id].status = "satisfied"
                    cf_item = conflict_by_id.get(f"C_anno-{issue_id}")
                    if cf_item is not None:
                        cf_item.resolution = {
                            "req_id": req_id,
                            "action": "revision_scope_beam_coupled_commit",
                            "revision_id": rev_id_issue,
                            "evidence_ids": ev_ids_rev,
                            **rebuild_summary_rev,
                        }
                        ledger.record_resolved_conflict(cf_item)
                else:
                    rev_commit_status = "rolled_back"
                    ai_stats["rollbacks"] += 1
                    ai_stats["unresolved"] += 1
            else:
                ai_stats["unresolved"] += 1

            decisions_log.append(_scrub_secrets({
                "transaction_id": make_transaction_id(issue_id),
                "issue_id": issue_id,
                "code": "REVISION_SCOPE_REVIEW",
                "revision_id": rev_id_issue,
                "req_id": req_id,
                "storey_id": sid,
                "group_key": list(issue.get("group_key") or []),
                "affected_element_ids": affected_ids,
                "field": str(issue.get("field") or "sill_height_mm"),
                "ai_commit_policy": ai_commit_policy,
                "mode": "offline_deterministic" if ai_commit_policy == "off" else mode,
                "decision": "commit_revision_trial" if rev_commit_status == "committed" else "defer",
                "choice_id": None,
                "before_value_mm": round(cur_sill_val, 2) if cur_sill_val is not None else None,
                "after_value_mm": round(after_sill_val, 2) if after_sill_val is not None else None,
                "proposed_value_mm": round(proposed_sill_val, 2) if proposed_sill_val is not None else None,
                "evidence_ids": ev_ids_rev,
                "requery_history": [],
                "validation_passed": validation_passed_rev,
                "commit_status": rev_commit_status,
                "rollback_reason": rb_reason_rev,
                "degraded": False,
                "reason": (
                    "applied_beam_coupled_revision_trial"
                    if rev_commit_status == "committed"
                    else (rb_reason_rev or "requires_beam_coupled_trial")
                ),
                "rationale": "",
                "real_requests": 0,
                "cache_hit": False,
                "valid_reply": False,
                "invalid_reply": False,
                "elapsed_ms": 0.0,
                "rebuild_summary": rebuild_summary_rev,
            }))
            continue

        rep_win = affected_wins[0]
        gkey_tuple = tuple(issue.get("group_key") or [])
        group_peers = openings_by_group.get(gkey_tuple, affected_wins) if len(gkey_tuple) == 4 else affected_wins
        st_z_bot, st_z_top = storey_z_bounds.get(sid, (0.0, 3600.0))
        st_h = max(1000.0, st_z_top - st_z_bot)

        cands_doc = collect_opening_sill_candidates(
            rep_win,
            group_openings=group_peers,
            same_storey_openings=openings_by_storey.get(sid, []),
            same_storey_doors=doors_by_storey.get(sid, []),
            section_or_elev_notes=section_or_elev_notes,
            opening_schedule=opening_schedule,
            storey_z_mm=st_z_bot,
            storey_height_mm=st_h,
        )
        candidates = list(cands_doc.get("candidates") or [])
        cur_sill = float(cands_doc.get("current_sill_mm", issue.get("current_value_mm", 900.0)))

        # Construct structured evidence list without raw geometry or secrets
        evidence_items: list[dict[str, Any]] = []
        for w_el in affected_wins:
            w_eid = str(w_el.get("element_id") or "")
            w_prov = w_el.get("provenance") if isinstance(w_el.get("provenance"), dict) else {}
            w_fe = w_prov.get("field_evidence") if isinstance(w_prov.get("field_evidence"), dict) else {}
            evidence_items.append({
                "evidence_id": w_eid,
                "kind": "opening_field_evidence",
                "storey_id": sid,
                "sill_height_mm": copy.deepcopy(w_fe.get("sill_height_mm") or {}),
            })
        for cand in candidates:
            for ev_id in cand.get("evidence_ids") or []:
                evidence_items.append({
                    "evidence_id": str(ev_id),
                    "kind": str(cand.get("source_kind") or "candidate_evidence"),
                    "candidate_id": str(cand.get("candidate_id") or ""),
                    "evidence_strength": str(cand.get("evidence_strength") or ""),
                    "sill_height_mm": cand.get("sill_height_mm"),
                })

        # Policy A/B ("off"): strictly offline deterministic, ZERO network calls, ZERO mutations
        if ai_commit_policy == "off":
            eff_resolve_mode = "offline_deterministic"
            eff_client = None
            eff_requery_fn = None
        else:
            eff_resolve_mode = mode
            eff_client = llm_client
            eff_requery_fn = requery_fn

        issue_images = _resolve_issue_images(
            ctx,
            issue_id,
            ai_commit_policy=ai_commit_policy,
            mode=eff_resolve_mode,
        )
        non_baseline_cands = [
            c for c in candidates
            if isinstance(c, dict) and str(c.get("candidate_id") or "") != "cand_keep_baseline"
        ]
        all_weak_or_non_auto = all(
            (c.get("auto_applicable") is not True)
            or (str(c.get("evidence_strength") or "") == "weak_inference")
            for c in non_baseline_cands
        )
        if (
            bool(skip_blind_weak_only_llm)
            and eff_resolve_mode != "offline_deterministic"
            and issue_images is None
            and eff_requery_fn is None
            and all_weak_or_non_auto
        ):
            baseline_cand = next(
                (c for c in candidates if isinstance(c, dict) and c.get("candidate_id") == "cand_keep_baseline"),
                None,
            )
            res = {
                "issue_id": issue_id,
                "decision": "keep",
                "choice_id": "cand_keep_baseline" if baseline_cand is not None else None,
                "selected_candidate": copy.deepcopy(baseline_cand) if baseline_cand is not None else None,
                "evidence_ids": list((baseline_cand or {}).get("evidence_ids") or []),
                "requery_history": [],
                "real_requests": 0,
                "cache_hit": False,
                "valid_reply": False,
                "invalid_reply": False,
                "degraded": False,
                "reason": "skipped_blind_weak_only",
                "rationale": (
                    "Skipped blind text-only LLM call: images is None, requery_fn is None, "
                    "and no auto-applicable non-baseline candidate exists."
                ),
                "elapsed_ms": 0.0,
            }
        else:
            res = resolve_relation(
                issue,
                candidates,
                evidence_items,
                mode=eff_resolve_mode,
                client=eff_client,
                requery_fn=eff_requery_fn,
                max_requeries=1,
                max_judgments=2,
                cache=resolve_cache,
                budget_state=budget_state,
                images=issue_images,
            )

        ai_stats["real_requests"] += int(res.get("real_requests", 0))
        if res.get("cache_hit"):
            ai_stats["cache_hits"] += 1
        if res.get("valid_reply"):
            ai_stats["valid_replies"] += 1
        if res.get("invalid_reply"):
            ai_stats["invalid_replies"] += 1
        if res.get("degraded"):
            ai_stats["degraded_fallbacks"] += 1

        # Stage V2: Evaluate candidate group via `joint_solver` (HiGHS MILP / exact bounded-weight solver)
        # and update host-free `BuildingTemplateCache` (never stores coordinates or host_ids).
        rep_code = str(rep_win.get("code") or (rep_win.get("provenance") or {}).get("code") or "")
        rep_wall_thk = float(rep_win.get("host_thickness_mm") or rep_win.get("thickness_mm") or 200.0)
        rep_orient = str(gkey_tuple[2]) if len(gkey_tuple) >= 3 else "any"
        tmpl_key = template_cache.make_key(rep_code, rep_wall_thk, rep_orient, detail_version="sill_v1")
        cached_tmpl = template_cache.get(tmpl_key)
        js_cands: list[dict[str, Any]] = []
        chosen_by_ai = str(res.get("choice_id") or "")
        for c in candidates:
            if not isinstance(c, dict) or not c.get("candidate_id"):
                continue
            cid_s = str(c["candidate_id"])
            strength = str(c.get("evidence_strength") or "")
            auto_ok = bool(c.get("auto_applicable", False))
            terms: dict[str, float] = {}
            if strength in {"direct", "schedule", "section", "corroborated", "T1"}:
                terms["explicit_dim_or_leader"] = 1.0
            elif cid_s == "cand_keep_baseline":
                terms["spatial_continuity"] = 1.0
            elif strength == "weak_inference":
                terms["spatial_continuity"] = 0.2
            else:
                terms["cross_view_match"] = 0.5
            if chosen_by_ai and cid_s == chosen_by_ai and res.get("decision") in {"choose", "keep"}:
                terms["ai_ranking_bonus"] = 1.0
            if cached_tmpl and cached_tmpl.get("preferred_source_kind") == c.get("source_kind"):
                terms["template_prior"] = 1.0
            hard_viols = [] if (auto_ok or cid_s == "cand_keep_baseline") else ["not_auto_applicable"]
            js_cands.append({
                "candidate_id": cid_s,
                "object_ids": [issue_id],
                "exclusive_resources": [],
                "hard_violations": hard_viols,
                "score_terms": terms,
            })
        js_res = solve_conflict_group(issue_id, js_cands, min_margin=5.0)
        joint_solver_stats["groups_solved"] += 1
        if js_res.get("status") == "decided":
            joint_solver_stats["decided_count"] += 1
        else:
            joint_solver_stats["undecided_count"] += 1
        if js_res.get("solver_used") == "highs_milp":
            joint_solver_stats["highs_milp_used"] += 1
        elif js_res.get("solver_used") == "exhaustive":
            joint_solver_stats["exhaustive_used"] += 1
        if js_res.get("status") == "decided" and js_res.get("selected_ids"):
            top_sel = next((c for c in candidates if isinstance(c, dict) and c.get("candidate_id") == js_res["selected_ids"][0]), None)
            if top_sel and str(top_sel.get("evidence_strength") or "") in {"direct", "schedule", "section", "corroborated", "T1"}:
                template_cache.put(tmpl_key, {"preferred_source_kind": top_sel.get("source_kind"), "evidence_strength": top_sel.get("evidence_strength")})

        sel_cand = res.get("selected_candidate") if isinstance(res.get("selected_candidate"), dict) else None
        proposed_sill = _safe_finite_float(sel_cand.get("sill_height_mm")) if sel_cand else cur_sill
        if proposed_sill is None:
            proposed_sill = cur_sill
        after_sill = cur_sill
        commit_status = "kept_baseline"
        validation_passed: bool | None = None
        rollback_reason: str | None = None
        rebuild_summary: dict[str, Any] = {}

        is_mutating_choice = (
            res.get("decision") == "choose"
            and sel_cand is not None
            and str(res.get("choice_id") or "") != "cand_keep_baseline"
            and abs(proposed_sill - cur_sill) > 1e-3
        )

        if ai_commit_policy == "off":
            commit_status = "policy_off"
            ai_stats["unresolved"] += 1
        elif ai_commit_policy == "shadow":
            # Control C: record AI decision in decisions.jsonl, STRICTLY ZERO geometry/element mutation!
            commit_status = "shadow_only"
            ai_stats["unresolved"] += 1
        elif ai_commit_policy == "commit":
            if is_mutating_choice:
                ok_trial, rb_reason, new_elements, rb_info = _trial_apply_opening_sill_group(
                    working_elements,
                    issue,
                    new_sill_mm=proposed_sill,
                    selected_candidate=sel_cand,
                    evidence_ids=list(res.get("evidence_ids") or []),
                    storey_z_mm=st_z_bot,
                    storey_top_z_mm=st_z_top,
                    case_ctx=ctx,
                    storeys=storeys or [],
                    baseline_conflicts=baseline_validator_conflicts,
                )
                validation_passed = bool(ok_trial)
                if ok_trial:
                    working_elements = new_elements
                    elements_by_id = {
                        str(el["element_id"]): el
                        for el in working_elements
                        if isinstance(el, dict) and el.get("element_id")
                    }
                    baseline_validator_conflicts = list(rb_info.get("trial_conflicts") or baseline_validator_conflicts)
                    after_sill = round(float(proposed_sill), 2)
                    commit_status = "committed"
                    ai_stats["accepted_commits"] += 1
                    rebuild_summary = {
                        "updated_window_ids": list(rb_info.get("updated_window_ids") or []),
                        "updated_sill_wall_ids": list(rb_info.get("updated_sill_wall_ids") or []),
                        "updated_lintel_wall_ids": list(rb_info.get("updated_lintel_wall_ids") or []),
                        "removed_wall_ids": list(rb_info.get("removed_wall_ids") or []),
                    }
                    if req_id in ledger.requirements:
                        ledger.requirements[req_id].status = "satisfied"
                    cf_item = conflict_by_id.get(f"C_anno-{issue_id}")
                    if cf_item is not None:
                        cf_item.resolution = {
                            "req_id": req_id,
                            "action": "ai_opening_sill_group_commit",
                            "choice_id": res.get("choice_id"),
                            "before_sill_mm": round(cur_sill, 2),
                            "after_sill_mm": after_sill,
                            "evidence_ids": list(res.get("evidence_ids") or []),
                            **rebuild_summary,
                        }
                        ledger.record_resolved_conflict(cf_item)
                else:
                    commit_status = "rolled_back"
                    rollback_reason = str(rb_reason or "trial_validation_failed")
                    ai_stats["rollbacks"] += 1
                    ai_stats["unresolved"] += 1
            else:
                if res.get("degraded"):
                    commit_status = "degraded_keep"
                elif res.get("decision") == "abstain":
                    commit_status = "abstained"
                else:
                    commit_status = "kept_baseline"
                ai_stats["unresolved"] += 1

        decision_entry = _scrub_secrets({
            "transaction_id": make_transaction_id(issue_id),
            "issue_id": issue_id,
            "code": issue_code,
            "req_id": req_id,
            "storey_id": sid,
            "group_key": list(issue.get("group_key") or []),
            "affected_element_ids": affected_ids,
            "field": "sill_height_mm",
            "ai_commit_policy": ai_commit_policy,
            "mode": eff_resolve_mode,
            "decision": res.get("decision"),
            "choice_id": res.get("choice_id"),
            "before_value_mm": round(cur_sill, 2),
            "after_value_mm": round(after_sill, 2),
            "proposed_value_mm": round(proposed_sill, 2),
            "evidence_ids": list(res.get("evidence_ids") or []),
            "requery_history": list(res.get("requery_history") or []),
            "validation_passed": validation_passed,
            "commit_status": commit_status,
            "rollback_reason": rollback_reason,
            "degraded": bool(res.get("degraded", False)),
            "reason": str(res.get("reason") or ""),
            "rationale": str(res.get("rationale") or ""),
            "real_requests": int(res.get("real_requests", 0)),
            "cache_hit": bool(res.get("cache_hit", False)),
            "valid_reply": bool(res.get("valid_reply", False)),
            "invalid_reply": bool(res.get("invalid_reply", False)),
            "elapsed_ms": float(res.get("elapsed_ms", 0.0)),
            "joint_solver_status": js_res.get("status"),
            "joint_solver_selected": list(js_res.get("selected_ids") or []),
            "joint_solver_margin": js_res.get("score_margin"),
            "rebuild_summary": rebuild_summary,
        })
        decisions_log.append(decision_entry)

    # Sync final conflicts list with ledger (includes both 4-family & field-evidence conflicts)
    current_conflicts = list(ledger.conflicts)

    # Reconcile requirement statuses against final open conflicts
    open_req_ids = {c.req_id for c in current_conflicts if not c.resolved and c.req_id}
    open_elem_ids = {eid for c in current_conflicts if not c.resolved for eid in c.element_ids}
    for rid, req in ledger.requirements.items():
        if rid in open_req_ids:
            req.status = "conflict"
        elif req.status == "pending":
            if req.target_element_ids and any(eid in open_elem_ids for eid in req.target_element_ids):
                req.status = "conflict"
            else:
                req.status = "satisfied"

    evidence_log = _build_evidence_log(working_elements)

    ledger_dict = _scrub_secrets(ledger.to_dict())
    ledger_dict["rounds_executed"] = rounds_executed
    ledger_dict["mode"] = mode
    ledger_dict["ai_commit_policy"] = ai_commit_policy
    ledger_dict["ai_stats"] = dict(ai_stats)
    ledger_dict["joint_solver_summary"] = {
        **joint_solver_stats,
        "template_cache_hits": int(template_cache.hits),
        "template_cache_misses": int(template_cache.misses),
        "template_cache_size": len(template_cache.entries),
    }
    ledger_dict["decisions_log"] = decisions_log
    ledger_dict["evidence_log"] = evidence_log
    ledger_dict["disambiguator"] = {
        "mode": disambiguator.mode,
        "call_count": len(disambiguator.call_log),
        "rejection_count": len(disambiguator.rejection_log),
        "rejections": _scrub_secrets(list(disambiguator.rejection_log)),
    }

    return working_elements, ledger_dict, [c.to_dict() for c in current_conflicts]
