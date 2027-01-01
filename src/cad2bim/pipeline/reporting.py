# -*- coding: utf-8 -*-
"""主流程汇总报告生成：对齐摘要、双轨标高摘要、证据分级报告与 pipeline_summary。"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from cad2bim.adapters.codex_bridge import (
    EVIDENCE_TIER_T1,
    EVIDENCE_TIER_T2,
    EVIDENCE_TIER_T3,
)


def build_alignment_summary(frames: dict[str, dict]) -> dict[str, dict]:
    return {
        vid: {
            "alignment_mode": fr.get("alignment_mode", "spec_direct"),
            "shared_axis_max_err_mm": fr.get("shared_axis_max_err_mm", 0.0),
            "spacing_max_abs_err_mm": max(
                (abs(sc["error_mm"]) for sc in fr.get("spacing_checks", [])),
                default=0.0,
            ),
            "spacing_all_ok_10mm": all(sc["ok_10mm"] for sc in fr.get("spacing_checks", [])),
            "det_r": (fr.get("p07_qc") or {}).get("det_r"),
            "p07_passed": (fr.get("p07_qc") or {}).get("passed", True),
            "holdout_count": (fr.get("p07_qc") or {}).get("holdout_count", 0),
            "holdout_max_residual_mm": (fr.get("p07_qc") or {}).get("holdout_max_residual_mm"),
            "outlier_axes": (fr.get("p07_qc") or {}).get("outlier_axes", {"x": [], "y": []}),
        }
        for vid, fr in frames.items()
    }


def build_dual_levels_summary(storey_elev_map: dict[str, dict]) -> dict[str, dict]:
    return {
        sid: {
            "arch_finish_z_mm": em.get("arch_finish_z_mm"),
            "struct_top_z_mm": em.get("struct_top_z_mm"),
            "raw_struct_top_z_mm": em.get("raw_struct_top_z_mm"),
            "struct_fill_to_arch_applied": em.get("struct_fill_to_arch_applied", False),
            "level_drop_mm": em.get("level_drop_mm"),
            "arch_level_fallback": em.get("arch_level_fallback", False),
            "struct_level_fallback": em.get("struct_level_fallback", False),
            "status": em.get("dual_level_status"),
        }
        for sid, em in storey_elev_map.items()
    }


def build_anti_hallucination_report(
    *,
    case_id: str,
    evidence_policy: str,
    all_elements: list[dict],
    exported_elements: list[dict],
    candidate_audit: dict,
    p08_audit: dict,
    held_items: list[dict],
    codex_status: str,
    dual_levels_summary: dict,
    alignment_summary: dict,
    frame_structure_audit: dict,
    decisions_applied: list[dict],
    run_id: str | None = None,
    generated_at: str | None = None,
) -> dict:
    total_exp = len(exported_elements)
    t_counts = p08_audit["tier_counts"]
    held_by_reason = Counter(str(it.get("reason_code") or "unknown") for it in held_items)
    held_by_cat = Counter(str(it.get("category") or "unknown") for it in held_items)
    report: dict = {"case_id": case_id}
    if run_id is not None:
        report["run_id"] = run_id
    if generated_at is not None:
        report["generated_at"] = generated_at
    report.update({
        "evidence_policy": evidence_policy,
        "total": total_exp,
        "candidate_total": len(all_elements),
        "t1_count": t_counts[EVIDENCE_TIER_T1],
        "t2_count": t_counts[EVIDENCE_TIER_T2],
        "t3_count": t_counts[EVIDENCE_TIER_T3],
        "t1_ratio": round(t_counts[EVIDENCE_TIER_T1] / total_exp, 4) if total_exp else 0.0,
        "t2_ratio": round(t_counts[EVIDENCE_TIER_T2] / total_exp, 4) if total_exp else 0.0,
        "t3_ratio": round(t_counts[EVIDENCE_TIER_T3] / total_exp, 4) if total_exp else 0.0,
        "tier_counts": t_counts,
        "tier_counts_by_category": p08_audit["tier_counts_by_category"],
        "missing_handle_count": p08_audit["missing_handle_count"],
        "candidate_missing_handle_count": candidate_audit["missing_handle_count"],
        "missing_file_count": p08_audit["missing_file_count"],
        "missing_confidence_count": p08_audit["missing_confidence_count"],
        "fallback_counts": p08_audit["fallback_reason_counts"],
        "candidate_fallback_counts": candidate_audit["fallback_reason_counts"],
        "p08_rejected_count": p08_audit["rejected_count"],
        "p08_issue_counts": p08_audit["issue_counts"],
        "p08_rejected_by_category": p08_audit["rejected_by_category"],
        "held_count": len(held_items),
        "held_by_reason_code": dict(held_by_reason),
        "held_by_category": dict(held_by_cat),
        "dual_levels_status": codex_status,
        "dual_levels_summary": dual_levels_summary,
        "alignment_gate_summary": alignment_summary,
        "frame_structure_audit": frame_structure_audit,
        "decisions_applied": decisions_applied,
    })
    return report


def build_pipeline_summary(
    *,
    case_id: str,
    evidence_policy: str,
    elapsed_s: float,
    views: list[dict],
    storeys: list[dict],
    elevations: list[dict],
    codex_status: str,
    alignment_summary: dict,
    frame_structure_audit: dict,
    exported_elements: list[dict],
    frames: dict[str, dict],
    export_summary: dict,
    p08_audit: dict,
    anti_hallucination_report: dict,
    held_items: list[dict],
    decisions_res: dict,
    verify_report: dict,
    ifc_path: Path,
    run_id: str | None = None,
    generated_at: str | None = None,
) -> dict:
    category_counts = {
        cat: sum(1 for e in exported_elements if e["category"] == cat)
        for cat in ("wall", "column", "beam", "slab", "door", "window", "stair", "railing")
    }
    elevation_source = elevations[0].get("source_type", "unknown") if elevations else "none"
    summary: dict = {
        "case_id": case_id,
        "version": "v1.0-p0",
    }
    if run_id is not None:
        summary["run_id"] = run_id
    if generated_at is not None:
        summary["generated_at"] = generated_at
    summary.update({
        "evidence_policy": evidence_policy,
        "elapsed_seconds": elapsed_s,
        "views_detected": [v["view_id"] for v in views],
        "storeys": storeys,
        "elevation_source": elevation_source,
        "dual_levels_status": codex_status,
        "alignment_summary": alignment_summary,
        "frame_structure_audit": frame_structure_audit,
        "category_counts": category_counts,
        "f1_origin_dxf_mm": frames.get("F1", {}).get("origin_dxf_mm"),
        "f1_spacing_checks": frames.get("F1", {}).get("spacing_checks", []),
        "export_summary": export_summary,
        "p08_audit": p08_audit,
        "anti_hallucination": {
            "total": anti_hallucination_report["total"],
            "candidate_total": anti_hallucination_report["candidate_total"],
            "t1_count": anti_hallucination_report["t1_count"],
            "t2_count": anti_hallucination_report["t2_count"],
            "t3_count": anti_hallucination_report["t3_count"],
            "t1_ratio": anti_hallucination_report["t1_ratio"],
            "t2_ratio": anti_hallucination_report["t2_ratio"],
            "t3_ratio": anti_hallucination_report["t3_ratio"],
            "missing_handle_count": anti_hallucination_report["missing_handle_count"],
            "p08_rejected_count": anti_hallucination_report["p08_rejected_count"],
            "held_count": anti_hallucination_report["held_count"],
            "fallback_counts": anti_hallucination_report["fallback_counts"],
        },
        "held_count": len(held_items),
        "decisions_status": decisions_res["status"],
        "decisions_choices_count": len(decisions_res["choices"]),
        "verify_readback": {
            "valid_element_count": verify_report["valid_element_count"],
            "failed_element_count": verify_report["failed_element_count"],
            "count_matches_expected": verify_report["count_matches_expected"],
            "total_watertight_volume_m3": verify_report["total_watertight_volume_m3"],
            "global_bbox_min_mm": verify_report["global_bbox_min_mm"],
            "global_bbox_max_mm": verify_report["global_bbox_max_mm"],
        },
        "ifc_path": str(ifc_path),
    })
    return summary
