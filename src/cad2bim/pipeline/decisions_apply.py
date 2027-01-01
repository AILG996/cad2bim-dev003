# -*- coding: utf-8 -*-
"""题面许可二选一方案决策落地到下游构件集合。"""

from __future__ import annotations

from shapely.geometry import Polygon

from cad2bim.pipeline.context import parse_storeys_from_decision_text
from cad2bim.pipeline.geometry_utils import rect_profile_from_center


def apply_case_decisions(
    decisions_res: dict,
    all_walls: list[dict],
    all_openings: list[dict],
    all_stairs: list[dict],
    all_railings: list[dict],
    all_slabs: list[dict],
    held_items: list[dict],
) -> list[dict]:
    """将 Codex `run_case_decisions()` 的选中分支落实到下游构件集合，禁止未选分支并存。"""
    applied_log: list[dict] = []
    choices = decisions_res.get("choices") or []
    if not choices:
        return applied_log
    spec_choices = (decisions_res.get("spec") or {}).get("choices") or []

    for idx, ch in enumerate(choices):
        cid = ch.get("id")
        obj = str(ch.get("object") or "")
        opt = ch.get("option") or {}
        method = str(opt.get("method") or "")
        target_sids = set(parse_storeys_from_decision_text(obj))
        entry = {
            "id": cid,
            "object": obj,
            "selected": ch.get("selected"),
            "method": method,
            "target_storeys": sorted(target_sids),
            "affected_count": 0,
            "held_count": 0,
        }

        if method in ("门表", "平面图") and opt.get("width_mm"):
            sel_w = float(opt["width_mm"])
            competing_w: list[float] = []
            if idx < len(spec_choices):
                for raw_opt in spec_choices[idx].get("options") or []:
                    if raw_opt.get("width_mm") and abs(float(raw_opt["width_mm"]) - sel_w) > 1.0:
                        competing_w.append(float(raw_opt["width_mm"]))
            for op in all_openings:
                if op.get("category") != "door":
                    continue
                if target_sids and op.get("storey_id") not in target_sids:
                    continue
                cur_w = float(op.get("width_mm") or 0.0)
                matches_sel = abs(cur_w - sel_w) <= 60.0
                matches_alt = any(abs(cur_w - aw) <= 60.0 for aw in competing_w)
                if matches_sel or matches_alt:
                    if matches_alt and not matches_sel and op.get("center_mm") and op.get("angle_rad") is not None:
                        cx, cy = float(op["center_mm"][0]), float(op["center_mm"][1])
                        ang = float(op["angle_rad"])
                        body_t = float(op.get("thickness_mm") or 60.0)
                        host_t = float(op.get("host_thickness_mm") or 200.0)
                        op["width_mm"] = round(sel_w, 2)
                        op["profile_mm"] = rect_profile_from_center(cx, cy, ang, sel_w, body_t)
                        op["void_profile_mm"] = rect_profile_from_center(cx, cy, ang, sel_w, host_t)
                        op.setdefault("provenance", {})["decision_adjusted_from_mm"] = round(cur_w, 2)
                    op.setdefault("provenance", {})["decision_id"] = cid
                    op["provenance"]["decision_method"] = method
                    entry["affected_count"] += 1

        elif method in ("建筑详图", "结构梯板表"):
            for st in all_stairs:
                if target_sids and st.get("storey_id") not in target_sids:
                    continue
                st.setdefault("provenance", {})["decision_id"] = cid
                st["provenance"]["decision_method"] = method
                if opt.get("width_mm"):
                    st["provenance"]["decision_selected_width_mm"] = opt["width_mm"]
                entry["affected_count"] += 1
            if "栏杆" in str(ch.get("condition") or ""):
                for rl in all_railings:
                    if target_sids and rl.get("storey_id") not in target_sids:
                        continue
                    src_d = str((rl.get("provenance") or {}).get("source_type") or "")
                    if "stair" in src_d:
                        rl.setdefault("provenance", {})["decision_id"] = cid
                        rl["provenance"]["decision_method"] = method
                        entry["affected_count"] += 1

        elif method in ("建筑图分层建板", "结构图降板"):
            for sl in all_slabs:
                if target_sids and sl.get("storey_id") not in target_sids:
                    continue
                if sl.get("predefined_type") == "FLOOR":
                    sl.setdefault("provenance", {})["decision_id"] = cid
                    sl["provenance"]["decision_method"] = method
                    if method == "结构图降板" and opt.get("struct_top_z_mm") is not None:
                        sl["provenance"]["decision_local_struct_top_z_mm"] = float(opt["struct_top_z_mm"])
                    entry["affected_count"] += 1

        elif method == "墙":
            walls_by_sid: dict[str, list[Polygon]] = {}
            for w in all_walls:
                wp = Polygon(w["profile_mm"]) if w.get("profile_mm") and len(w["profile_mm"]) >= 3 else None
                if wp is not None and wp.is_valid and wp.area > 0:
                    walls_by_sid.setdefault(str(w.get("storey_id") or ""), []).append(wp)
            kept_rails: list[dict] = []
            for rl in all_railings:
                src_d = str((rl.get("provenance") or {}).get("source_type") or "")
                sid = str(rl.get("storey_id") or "")
                if src_d == "railing_layer_line" and rl.get("profile_mm") and sid in walls_by_sid:
                    rp = Polygon(rl["profile_mm"])
                    if rp.is_valid and rp.area > 0 and any(
                        rp.intersects(wp) and (rp.intersection(wp).area / rp.area) > 0.50
                        for wp in walls_by_sid[sid]
                    ):
                        held_items.append({
                            "element_id": rl.get("element_id"),
                            "category": "railing",
                            "storey_id": sid,
                            "reason_code": "suppressed_by_decision_branch",
                            "evidence_summary": {
                                "decision_id": cid,
                                "selected_method": method,
                                "source_type": src_d,
                            },
                        })
                        entry["held_count"] += 1
                        continue
                kept_rails.append(rl)
            all_railings[:] = kept_rails
            entry["affected_count"] = entry["held_count"]

        elif method == "栏杆":
            for rl in all_railings:
                rl.setdefault("provenance", {})["decision_id"] = cid
                rl["provenance"]["decision_method"] = method
                entry["affected_count"] += 1

        applied_log.append(entry)
    return applied_log
