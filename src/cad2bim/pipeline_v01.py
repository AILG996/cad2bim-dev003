# -*- coding: utf-8 -*-
"""
CAD2BIM 八类全构件端到端主程序（分阶段编排入口）。

核心逻辑已按职责拆至 `cad2bim.pipeline.*`：
- `pipeline.context`：输入白名单校验、单位检查、排除词与双轨楼层标高解析
- `pipeline.geometry_utils`：主楼包络、屋面坡线/高程提取、洞口宿主重绑定、标准层复制与柱负证据区
- `pipeline.decisions_apply`：题面二选一许可条款落地
- `pipeline.reporting`：对齐摘要、双轨摘要、证据分级报告与总摘要生成

合规铁律：
- 仅读取 `<case_dir>/input/architecture.dxf`、`<case_dir>/input/structure.dxf` 与 `<case_dir>/instruction.md`；
- 代码内严禁出现对 `reference.ifc` 的任何读取逻辑。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import ezdxf
from shapely.geometry import Polygon

from cad2bim.adapters.codex_bridge import (
    EVIDENCE_POLICIES,
    apply_evidence_policy,
    audit_batch_with_p08,
    audit_frame_structure_consistency,
    extract_codex_levels_and_exclusions,
    merge_collinear_wall_runs_via_codex,
    normalize_provenance_for_p08,
    run_case_decisions,
)
from cad2bim.agent import (
    VALID_AI_COMMIT_POLICIES,
    VALID_MODES as VALID_AI_MODES,
    _scrub_secrets,
    run_relation_ledger_loop,
)
from cad2bim.agent.validators import build_coverage_checklist
from cad2bim.elements.beam_detector import (
    detect_beams_from_struct,
    parse_beam_schedule_table,
)
from cad2bim.elements.column_detector import (
    detect_columns_from_struct,
    detect_columns_in_arch_view,
    extend_columns_z_extents,
    fill_vertical_column_gaps,
    parse_column_schedule_table,
)
from cad2bim.elements.opening_detector import (
    apply_openings_to_walls,
    detect_openings_in_view,
    parse_opening_schedule,
)
from cad2bim.elements.slab_detector import build_approx_slabs_from_walls
from cad2bim.elements.stair_railing_detector import (
    _is_railing_block_name,
    _is_railing_layer,
    _iter_nested_line_records,
    build_stairs_and_railings_across_storeys,
    detect_free_slab_edge_railings,
)
from cad2bim.elements.wall_detector import (
    detect_shear_walls_from_struct,
    detect_walls_in_view,
    fuse_arch_and_struct_walls,
)
from cad2bim.geo.elevation_extractor import extract_storey_elevations
from cad2bim.geo.grid_aligner import (
    align_all_floor_views,
    apply_transform_2d,
    resolve_dual_drawing_spacing_overrides,
)
from cad2bim.ifc_engine.builder import export_elements_to_ifc
from cad2bim.ifc_engine.verifier import verify_ifc_independent
from cad2bim.io.spec_parser import parse_instruction
from cad2bim.pipeline.context import (
    backfill_struct_elevs_from_plans as _backfill_struct_elevs_from_plans,
    check_dxf_unit_compat as _check_dxf_unit_compat,
    check_required_inputs as _check_required_inputs,
    extract_sheet_exclusion_keywords as _extract_sheet_exclusion_keywords,
    parse_storeys_from_decision_text as _parse_storeys_from_decision_text,
    resolve_storey_elevations as _resolve_storey_elevations,
    write_json as _write_json,
)
from cad2bim.pipeline.cross_discipline_audit import audit_arch_struct_alignment
from cad2bim.pipeline.decisions_apply import apply_case_decisions as _apply_case_decisions
from cad2bim.pipeline.geometry_utils import (
    build_column_negative_zones as _build_column_negative_zones,
    build_main_building_envelope as _build_main_building_envelope,
    clone_to_storey as _clone_to_storey,
    extract_roof_skeleton_lines as _extract_roof_skeleton_lines,
    extract_roof_skeleton_lines_with_handles as _extract_roof_skeleton_lines_with_handles,
    extract_roof_spot_elevations as _extract_roof_spot_elevations,
    extract_void_texts_by_storey as _extract_void_texts_by_storey,
    filter_elements_by_envelope as _filter_elements_by_envelope,
    is_pitched_roof_building as _is_pitched_roof_building,
    partition_elements_by_envelope as _partition_elements_by_envelope,
    rebind_opening_hosts as _rebind_opening_hosts,
    rect_profile_from_center as _rect_profile_from_center,
)
from cad2bim.pipeline.reporting import (
    build_alignment_summary,
    build_anti_hallucination_report,
    build_dual_levels_summary,
    build_pipeline_summary,
)
from cad2bim.pipeline.run_registry import (
    RUN_META_FILENAME,
    format_epoch_local_iso,
    make_run_timestamp,
    prepare_timestamped_run_dir,
    write_json_atomic,
    write_latest_pointer,
)
from cad2bim.views.plan_splitter import detect_floor_plan_views
from cad2bim.views.struct_splitter import (
    detect_and_align_struct_views,
    has_struct_fill_to_arch_note,
)


def _collect_arch_elements(
    doc_arch,
    views: list[dict],
    frames: dict[str, dict],
    storey_elev_map: dict[str, dict],
    opening_schedule,
) -> dict:
    """阶段一：按建筑视图识别墙、门窗幕墙、留洞、建筑柱与跨层楼梯/栏杆。"""
    walls_by_storey: dict[str, list[dict]] = {}
    columns_by_storey: dict[str, list[dict]] = {}
    stair_floor_entries: list[dict] = []
    roof_parapet_walls: list[dict] = []
    raw_wall_segs_f1: list[dict] = []
    all_walls: list[dict] = []
    all_columns: list[dict] = []
    all_openings: list[dict] = []
    all_curtains: list[dict] = []

    for v in views:
        vid = v["view_id"]
        if vid not in frames:
            continue
        if v.get("is_roof") or vid == "RF":
            rf_elev = storey_elev_map.get("RF")
            if rf_elev is not None:
                rf_z = float(rf_elev["z_bottom_mm"])
                rw, _ = detect_walls_in_view(doc_arch, v, frames[vid], z_bottom_mm=rf_z, z_top_mm=rf_z + 1100.0)
                for idx_rw, w in enumerate(rw, start=1):
                    w["element_id"] = f"W-RF-PP-{idx_rw:03d}"
                    w["storey_id"] = "RF"
                    w["storey_name"] = rf_elev["storey_name"]
                    w.setdefault("provenance", {})["source_type"] = "roof_parapet_wall"
                roof_parapet_walls.extend(rw)
            continue
        target_sids = [sid for sid in v.get("storey_ids", [vid]) if sid in storey_elev_map]
        if not target_sids:
            continue

        base_elev = storey_elev_map[target_sids[0]]
        b_zb, b_zt = float(base_elev["z_bottom_mm"]), float(base_elev["z_top_mm"])
        raw_walls, raw_segs = detect_walls_in_view(doc_arch, v, frames[vid], z_bottom_mm=b_zb, z_top_mm=b_zt)
        base_dw, base_cw = detect_openings_in_view(
            doc_arch, v, frames[vid], raw_walls, b_zb, b_zt, schedule=opening_schedule
        )
        voided_walls = apply_openings_to_walls(raw_walls, base_dw, b_zb, b_zt)
        base_cols = detect_columns_in_arch_view(doc_arch, v, frames[vid], b_zb, b_zt, include_hatch=False)

        expanded = len(target_sids) > 1
        for sid in target_sids:
            elev = storey_elev_map[sid]
            cw = _clone_to_storey(voided_walls, "W", sid, elev, b_zb, vid, expanded)
            cc = _clone_to_storey(base_cols, "C", sid, elev, b_zb, vid, expanded)
            cdw = _clone_to_storey(base_dw, "DW", sid, elev, b_zb, vid, expanded)
            ccw = _clone_to_storey(base_cw, "CW", sid, elev, b_zb, vid, expanded)
            walls_by_storey.setdefault(sid, []).extend(cw)
            columns_by_storey.setdefault(sid, []).extend(cc)
            _rebind_opening_hosts(cdw, cw)
            stair_floor_entries.append({
                "view": v,
                "frame": frames[vid],
                "storey_id": sid,
                "storey_name": elev["storey_name"],
                "z_bottom_mm": float(elev["z_bottom_mm"]),
                "z_top_mm": float(elev["z_top_mm"]),
                "openings": cdw,
                "walls": cw,
            })
            all_walls.extend(cw)
            all_columns.extend(cc)
            all_openings.extend(cdw)
            all_curtains.extend(ccw)

        if "F1" in target_sids:
            raw_wall_segs_f1 = [
                {"handle": s["handle"], "layer": s["layer"], "seg_mm": [list(s["seg_mm"][0]), list(s["seg_mm"][1])]}
                for s in raw_segs
            ]

    stairs_by_storey, stairwells_by_storey, railings_by_storey = build_stairs_and_railings_across_storeys(
        doc_arch, stair_floor_entries
    )
    return {
        "walls_by_storey": walls_by_storey,
        "columns_by_storey": columns_by_storey,
        "stairwells_by_storey": stairwells_by_storey,
        "roof_parapet_walls": roof_parapet_walls,
        "raw_wall_segs_f1": raw_wall_segs_f1,
        "all_walls": all_walls,
        "all_columns": all_columns,
        "all_openings": all_openings,
        "all_curtains": all_curtains,
        "all_stairs": [e for lst in stairs_by_storey.values() for e in lst],
        "all_railings": [e for lst in railings_by_storey.values() for e in lst],
    }


def _collect_railing_lines_by_storey(
    doc_arch,
    views: list[dict],
    frames: dict[str, dict],
) -> dict[str, list[tuple[tuple[float, float], tuple[float, float], str]]]:
    """按楼层提取已变换至全局毫米坐标、带真实句柄的 CAD 栏杆线段（供临空板边栏杆拓扑核验复用）。"""
    records = _iter_nested_line_records(
        doc_arch,
        _is_railing_layer,
        _is_railing_block_name,
        cache_tag="railing_lines",
        max_depth=3,
        min_hits=1,
    )
    if not records:
        return {}
    by_storey: dict[str, list[tuple[tuple[float, float], tuple[float, float], str]]] = {}
    for v in views:
        vid = v["view_id"]
        if vid not in frames or v.get("is_roof") or vid == "RF":
            continue
        x0, y0, x1, y1 = v["bbox_mm"]
        mat = frames[vid]["transform_2d"]
        sids = list(v.get("storey_ids", [vid]))
        for pa, pb, _lay, eff_h, _ipath in records:
            if not eff_h:
                continue
            mx, my = (pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            ga = apply_transform_2d(pa, mat)
            gb = apply_transform_2d(pb, mat)
            if ((gb[0] - ga[0]) ** 2 + (gb[1] - ga[1]) ** 2) < 40_000.0:
                continue
            item = ((float(ga[0]), float(ga[1])), (float(gb[0]), float(gb[1])), str(eff_h))
            for sid in sids:
                by_storey.setdefault(sid, []).append(item)
    return by_storey


def _collect_struct_elements(
    doc_struct,
    f1_frame: dict | None,
    storeys: list[dict],
    spec: dict,
    exclusion_keywords: list[str],
    storey_elev_map: dict[str, dict],
    struct_fill_to_arch: bool,
    arch_data: dict,
    held_items: list[dict],
    odir: Path,
) -> tuple[
    dict,
    list[dict],
    dict[str, list[dict]],
    dict[str, list[dict]],
    dict[str, list[dict]],
]:
    """阶段二：结构图分幅对齐、补齐标高、识别结构柱/剪力墙、Phase 2 支座分跨平法梁及竖向柱补缺。"""
    struct_info = detect_and_align_struct_views(
        doc_struct, f1_frame, storeys, spec, exclusion_keywords=exclusion_keywords
    )
    held_items.extend(struct_info.get("held_views") or [])
    struct_plan_elevs_mm = struct_info.get("struct_plan_elevs_mm") or {}
    backfilled_struct_sids = _backfill_struct_elevs_from_plans(
        storey_elev_map, struct_plan_elevs_mm, struct_fill_to_arch=struct_fill_to_arch
    )
    _write_json(odir / "struct_views.json", {
        "beam_plans": [
            {"view_id": p["view_id"], "target_storey_ids": p["target_storey_ids"], "titles": p["titles"][:3]}
            for p in struct_info["beam_plans"]
        ],
        "column_plans": [
            {"view_id": p["view_id"], "target_storey_ids": p["target_storey_ids"], "titles": p["titles"][:3]}
            for p in struct_info["column_plans"]
        ],
        "foundation_plans": [
            {"view_id": p["view_id"], "titles": p["titles"][:3]}
            for p in struct_info["foundation_plans"]
        ],
        "struct_plan_elevs_mm": struct_plan_elevs_mm,
        "backfilled_struct_sids": backfilled_struct_sids,
        "default_slab_thickness_mm": struct_info["default_slab_thickness_mm"],
        "foundation_top_z_mm": struct_info.get("foundation_top_z_mm"),
        "is_raft_foundation": struct_info.get("is_raft_foundation", False),
        "raft_thickness_mm": struct_info.get("raft_thickness_mm", 600.0),
        "beam_struct_drop_mm": struct_info.get("beam_struct_drop_mm", 0.0),
        "held_views": struct_info.get("held_views", []),
        "warnings": struct_info["warnings"],
    })

    # 先识别结构柱（暂缓竖向补缺）与结构剪力墙，为平法梁 Phase 2 支座分跨提供真实柱/剪力墙支承多边形
    arch_cols_by_storey = arch_data["columns_by_storey"]
    struct_cols_by_storey = detect_columns_from_struct(
        doc_struct, struct_info, storey_elev_map, arch_cols_by_storey,
        fill_gaps=False, held_out=held_items,
    )
    struct_shear_walls_by_storey = detect_shear_walls_from_struct(
        doc_struct, struct_info, storey_elev_map
    )
    prelim_columns_by_storey: dict[str, list[dict]] = {}
    for sid in sorted(set(arch_cols_by_storey) | set(struct_cols_by_storey)):
        scols = struct_cols_by_storey.get(sid, [])
        acols = arch_cols_by_storey.get(sid, [])
        prelim_columns_by_storey[sid] = scols if len(scols) >= 4 else (acols if acols else scols)

    sorted_elev_sids = sorted(
        storey_elev_map.keys(),
        key=lambda s: float(storey_elev_map[s]["z_bottom_mm"]),
    )
    prev_sid_map = {sorted_elev_sids[i]: sorted_elev_sids[i - 1] for i in range(1, len(sorted_elev_sids))}
    support_polys_by_storey: dict[str, list[Polygon]] = {}
    for sid in sorted_elev_sids:
        polys: list[Polygon] = []
        src_sids = [sid] + ([prev_sid_map[sid]] if sid in prev_sid_map else [])
        for src_sid in src_sids:
            for elem in (prelim_columns_by_storey.get(src_sid) or []) + (struct_shear_walls_by_storey.get(src_sid) or []):
                prof = elem.get("profile_mm")
                if prof and len(prof) >= 3:
                    try:
                        pg = Polygon(prof)
                        if pg.is_valid and not pg.is_empty and pg.area > 1.0:
                            polys.append(pg)
                    except Exception:
                        continue
        if polys:
            support_polys_by_storey[sid] = polys

    all_beams = detect_beams_from_struct(
        doc_struct,
        struct_info,
        storey_elev_map,
        support_polys_by_storey=support_polys_by_storey,
        columns_by_storey=prelim_columns_by_storey,
    )
    beams_by_storey: dict[str, list[dict]] = {}
    for b in all_beams:
        beams_by_storey.setdefault(b["storey_id"], []).append(b)

    col_neg_zones = _build_column_negative_zones(
        arch_data["stairwells_by_storey"], beams_by_storey, storey_elev_map
    )
    fill_vertical_column_gaps(
        struct_cols_by_storey,
        storey_elev_map,
        negative_zones_by_storey=col_neg_zones,
        held_out=held_items,
    )
    final_columns_by_storey: dict[str, list[dict]] = {}
    for sid in sorted(set(arch_cols_by_storey) | set(struct_cols_by_storey)):
        scols = struct_cols_by_storey.get(sid, [])
        acols = arch_cols_by_storey.get(sid, [])
        final_columns_by_storey[sid] = scols if len(scols) >= 4 else (acols if acols else scols)
    return struct_info, all_beams, beams_by_storey, final_columns_by_storey, struct_shear_walls_by_storey


def _apply_envelope_and_rebind(
    f1_frame: dict | None,
    arch_data: dict,
    all_beams: list[dict],
    columns_by_storey: dict[str, list[dict]],
    has_main_building_only: bool,
    held_items: list[dict],
) -> tuple[dict, list[dict], dict[str, list[dict]], dict[str, list[dict]], int, int]:
    """阶段三：按主楼包络暂缓外围杂构件，并二次重绑定门窗与栏杆宿主。"""
    walls_by_storey = arch_data["walls_by_storey"]
    all_walls = arch_data["all_walls"]
    all_openings = arch_data["all_openings"]
    all_curtains = arch_data["all_curtains"]
    all_stairs = arch_data["all_stairs"]
    all_railings = arch_data["all_railings"]
    roof_parapet_walls = arch_data["roof_parapet_walls"]
    stairwells_by_storey = arch_data["stairwells_by_storey"]
    env_reason_code = "outside_main_building_restriction" if has_main_building_only else "outside_main_building_envelope"

    def _hold_dropped(dropped: list[dict]) -> None:
        for d in dropped:
            held_items.append({
                "element_id": d.get("element_id"),
                "category": str(d.get("category") or "unknown"),
                "storey_id": str(d.get("storey_id") or "UNK"),
                "reason_code": env_reason_code,
                "evidence_summary": {
                    "source_type": (d.get("provenance") or {}).get("source_type"),
                    "handles": (d.get("provenance") or {}).get("handles", []),
                },
            })

    main_env = _build_main_building_envelope(f1_frame, walls_by_storey)
    if main_env is not None:
        new_wbs: dict[str, list[dict]] = {}
        for sid, lst in walls_by_storey.items():
            kw, dw = _partition_elements_by_envelope(lst, main_env)
            new_wbs[sid] = kw
            _hold_dropped(dw)
        walls_by_storey = new_wbs
        all_walls = [w for lst in walls_by_storey.values() for w in lst]

        new_cbs: dict[str, list[dict]] = {}
        for sid, lst in columns_by_storey.items():
            kc, dc = _partition_elements_by_envelope(lst, main_env)
            new_cbs[sid] = kc
            _hold_dropped(dc)
        columns_by_storey = new_cbs

        all_beams, db = _partition_elements_by_envelope(all_beams, main_env)
        _hold_dropped(db)
        all_stairs, ds = _partition_elements_by_envelope(all_stairs, main_env)
        _hold_dropped(ds)
        all_railings, dr = _partition_elements_by_envelope(all_railings, main_env)
        _hold_dropped(dr)
        all_openings, do = _partition_elements_by_envelope(all_openings, main_env)
        _hold_dropped(do)
        all_curtains, dcw = _partition_elements_by_envelope(all_curtains, main_env)
        _hold_dropped(dcw)
        roof_parapet_walls, dp = _partition_elements_by_envelope(roof_parapet_walls, main_env)
        _hold_dropped(dp)
        stairwells_by_storey = {
            sid: [w for w in ws if w.is_valid and main_env.contains(w.centroid)]
            for sid, ws in stairwells_by_storey.items()
        }

    beams_by_storey: dict[str, list[dict]] = {}
    for b in all_beams:
        beams_by_storey.setdefault(b["storey_id"], []).append(b)

    rebound_hosts = _rebind_opening_hosts(all_openings, all_walls)
    valid_host_ids = {w["element_id"] for w in all_walls} | {o["element_id"] for o in all_openings}
    rebound_rail_hosts = 0
    for r in all_railings:
        if r.get("host_id") and r["host_id"] not in valid_host_ids:
            r["host_id"] = None
            rebound_rail_hosts += 1

    updated_arch = {
        **arch_data,
        "walls_by_storey": walls_by_storey,
        "stairwells_by_storey": stairwells_by_storey,
        "roof_parapet_walls": roof_parapet_walls,
        "all_walls": all_walls,
        "all_openings": all_openings,
        "all_curtains": all_curtains,
        "all_stairs": all_stairs,
        "all_railings": all_railings,
    }
    return updated_arch, all_beams, beams_by_storey, columns_by_storey, rebound_hosts, rebound_rail_hosts


def _write_jsonl(path: Path, records: list[dict]) -> None:
    """Write UTF-8 JSONL audit file atomically with secret scrubbing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(_scrub_secrets(rec), ensure_ascii=False)
        for rec in (records or [])
    ]
    text = ("\n".join(lines) + "\n") if lines else ""
    path.write_text(text, encoding="utf-8")


def run_pipeline_v01(
    case_dir: str | Path,
    out_dir: str | Path,
    *,
    evidence_policy: str = "balanced",
    allow_heuristic_footing: bool = False,
    run_id: str | None = None,
    generated_at: str | None = None,
    timestamped_subdir: bool = False,
    ai_mode: str = "offline_deterministic",
    ai_commit_policy: str = "off",
) -> dict:
    """执行八类全构件端到端转化闭环并输出中间 JSON、IFC4 与独立回读报告。"""
    if evidence_policy not in EVIDENCE_POLICIES:
        raise ValueError(f"不支持的证据策略: {evidence_policy!r}，仅允许 {EVIDENCE_POLICIES}")
    if ai_mode not in VALID_AI_MODES:
        raise ValueError(f"不支持的 AI 模式: {ai_mode!r}，仅允许 {sorted(VALID_AI_MODES)}")
    if ai_commit_policy not in VALID_AI_COMMIT_POLICIES:
        raise ValueError(
            f"不支持的 AI 提交策略: {ai_commit_policy!r}，仅允许 {sorted(VALID_AI_COMMIT_POLICIES)}"
        )
    t0 = time.perf_counter()
    cdir = Path(case_dir).resolve()
    inputs = _check_required_inputs(cdir)
    base_out_dir = Path(out_dir).resolve()
    run_ts = make_run_timestamp()
    effective_run_id = (
        str(run_id).strip() if (run_id is not None and str(run_id).strip()) else run_ts["run_id"]
    )
    effective_generated_at = (
        str(generated_at).strip()
        if (generated_at is not None and str(generated_at).strip())
        else run_ts["generated_at"]
    )
    if timestamped_subdir:
        odir, effective_run_id = prepare_timestamped_run_dir(
            base_out_dir, prefix="run", run_id=effective_run_id
        )
    else:
        odir = base_out_dir
        odir.mkdir(parents=True, exist_ok=True)
    case_id = cdir.name
    held_items: list[dict] = []

    # 1. 白名单输入、题规解析与无盘决策
    spec = parse_instruction(inputs["instruction_md"])
    _write_json(odir / "spec.json", spec)
    decisions_res = run_case_decisions(cdir)
    exclusion_keywords = _extract_sheet_exclusion_keywords(decisions_res.get("exclusions") or [])
    has_main_building_only = any(
        "主体建筑" in str(r.get("rule", "")) for r in (decisions_res.get("restrictions") or [])
    )

    # 2. 读图、单位核对与双轨标高/排除图框提取
    doc_arch = ezdxf.readfile(str(inputs["arch_dxf"]))
    doc_struct = ezdxf.readfile(str(inputs["struct_dxf"]))
    _write_json(odir / "unit_audit.json", [
        _check_dxf_unit_compat(doc_arch, spec["unit"], "architecture.dxf"),
        _check_dxf_unit_compat(doc_struct, spec["unit"], "structure.dxf"),
    ])
    codex_ctx = extract_codex_levels_and_exclusions(
        doc_arch, doc_struct, decisions_res.get("spec"), case_key=case_id
    )
    _write_json(odir / "dual_levels.json", {
        "status": codex_ctx["status"],
        "error": codex_ctx["error"],
        "dual_levels": codex_ctx["dual_levels"],
        "excluded_frames": codex_ctx["excluded_frames"],
    })
    for disc, ef_list in (codex_ctx.get("excluded_frames") or {}).items():
        for ef in ef_list:
            held_items.append({
                "element_id": None,
                "category": "view",
                "storey_id": "EXCLUDED",
                "reason_code": "excluded_by_spec",
                "evidence_summary": {
                    "source": "codex_catalog",
                    "discipline": disc,
                    "frame_id": ef.get("frame_id"),
                    "title": ef.get("title"),
                    "exclusion": ef.get("exclusion"),
                },
            })

    # 3. 建筑图分幅、轴网对齐与双轨标高映射
    arch_excluded: list[dict] = []
    views = detect_floor_plan_views(
        doc_arch, discipline="arch", exclusion_keywords=exclusion_keywords, excluded_out=arch_excluded
    )
    held_items.extend(arch_excluded)
    _write_json(odir / "views.json", views)

    arch_held_views: list[dict] = []
    frames = align_all_floor_views(doc_arch, views, spec, held_views=arch_held_views)
    spacing_overrides: list[dict] = []
    if arch_held_views and any(
        "spacing_check_failed" in str((h.get("evidence_summary") or {}).get("error", ""))
        for h in arch_held_views
    ):
        cand_spec, spacing_overrides = resolve_dual_drawing_spacing_overrides(
            doc_arch, views, doc_struct, spec
        )
        if spacing_overrides:
            spec = cand_spec
            arch_held_views = []
            frames = align_all_floor_views(doc_arch, views, spec, held_views=arch_held_views)
            _write_json(odir / "spacing_consensus_overrides.json", spacing_overrides)
            for ov in spacing_overrides:
                held_items.append({
                    "element_id": None,
                    "category": "grid",
                    "storey_id": "ALL",
                    "reason_code": "spec_spacing_conflict_dual_dxf_consensus",
                    "evidence_summary": ov,
                })
    held_items.extend(arch_held_views)
    _write_json(odir / "frames.json", frames)

    struct_fill_to_arch = has_struct_fill_to_arch_note(doc_struct)
    elevations = extract_storey_elevations(doc_arch, views, spec, doc_struct=doc_struct)
    _write_json(odir / "elevations.json", elevations)
    storeys, storey_elev_map = _resolve_storey_elevations(
        views, elevations, dual_levels=codex_ctx["dual_levels"], struct_fill_to_arch=struct_fill_to_arch
    )

    # 4. 建筑构件与结构构件识别（含结构剪力墙 BFR 融合、P15 墙角收口/共线归并与洞口宿主重绑定）
    opening_schedule = parse_opening_schedule(doc_arch)
    arch_data = _collect_arch_elements(doc_arch, views, frames, storey_elev_map, opening_schedule)
    f1_frame = frames.get("F1")
    struct_info, all_beams, beams_by_storey, columns_by_storey, struct_shear_walls_by_storey = (
        _collect_struct_elements(
            doc_struct, f1_frame, storeys, spec, exclusion_keywords,
            storey_elev_map, struct_fill_to_arch, arch_data, held_items, odir,
        )
    )
    flat_struct_walls = [w for lst in struct_shear_walls_by_storey.values() for w in lst]
    fused_walls = (
        fuse_arch_and_struct_walls(arch_data["all_walls"], flat_struct_walls)
        if flat_struct_walls
        else arch_data["all_walls"]
    )
    merged_walls = merge_collinear_wall_runs_via_codex(
        fused_walls,
        arch_data["all_openings"] + arch_data["all_curtains"],
    )
    merged_wbs: dict[str, list[dict]] = {}
    for w in merged_walls:
        merged_wbs.setdefault(str(w.get("storey_id", "")), []).append(w)
    arch_data["all_walls"] = merged_walls
    arch_data["walls_by_storey"] = merged_wbs
    pre_rebound_hosts = _rebind_opening_hosts(arch_data["all_openings"], merged_walls)

    # 5. 包络过滤、宿主重绑定与柱/墙 Z 轴延伸
    arch_data, all_beams, beams_by_storey, columns_by_storey, env_rebound_hosts, rebound_rail_hosts = (
        _apply_envelope_and_rebind(
            f1_frame, arch_data, all_beams, columns_by_storey, has_main_building_only, held_items
        )
    )
    rebound_hosts = pre_rebound_hosts + env_rebound_hosts
    walls_by_storey = arch_data["walls_by_storey"]
    col_non_roof_sids = sorted(
        [s for s in storey_elev_map if s != "RF" and columns_by_storey.get(s)],
        key=lambda s: float(storey_elev_map[s]["z_bottom_mm"]),
    )
    top_eave_z = float(storey_elev_map[col_non_roof_sids[-1]]["z_top_mm"]) if col_non_roof_sids else 0.0
    roof_spot_pts = _extract_roof_spot_elevations(doc_arch, views, frames, top_eave_z)
    roof_lines, roof_line_handles = _extract_roof_skeleton_lines_with_handles(doc_arch, views, frames)
    void_texts_by_storey = _extract_void_texts_by_storey(doc_arch, views, frames)
    is_pitched_roof = _is_pitched_roof_building(
        doc_arch, doc_struct, views, roof_spot_pts, top_eave_z, roof_lines_mm=roof_lines
    )
    f_top_z = struct_info.get("foundation_top_z_mm")
    extend_columns_z_extents(
        columns_by_storey, storey_elev_map,
        foundation_top_z_mm=f_top_z, roof_spot_pts_mm=(roof_spot_pts if is_pitched_roof else []),
    )
    all_columns = [c for lst in columns_by_storey.values() for c in lst]

    all_walls = arch_data["all_walls"]
    if struct_info.get("is_raft_foundation") and f_top_z is not None and walls_by_storey:
        wall_sids_sorted = sorted(
            [s for s in walls_by_storey if s in storey_elev_map],
            key=lambda s: float(storey_elev_map[s]["z_bottom_mm"]),
        )
        if wall_sids_sorted:
            low_sid = wall_sids_sorted[0]
            low_z = float(storey_elev_map[low_sid]["z_bottom_mm"])
            if float(f_top_z) < low_z - 50.0:
                for w in walls_by_storey[low_sid]:
                    if abs(float(w["z_bottom_mm"]) - low_z) <= 50.0:
                        w["z_bottom_mm"] = round(float(f_top_z), 2)
                        w.setdefault("provenance", {})["z_bottom_extended_to_raft"] = round(float(f_top_z), 1)
    if arch_data["roof_parapet_walls"] and not is_pitched_roof:
        all_walls = all_walls + arch_data["roof_parapet_walls"]

    # 6. 楼板、屋面、基础生成、临空板边栏杆补齐与方案决策落地
    openings_by_storey: dict[str, list[dict]] = {}
    for op in arch_data["all_openings"]:
        openings_by_storey.setdefault(str(op.get("storey_id", "")), []).append(op)
    arch_frames_by_storey = dict(frames)
    for v in views:
        vid = v.get("view_id")
        if vid in frames:
            for sid in v.get("storey_ids") or []:
                arch_frames_by_storey.setdefault(sid, frames[vid])

    all_slabs = build_approx_slabs_from_walls(
        walls_by_storey,
        storey_elev_map,
        slab_thickness_mm=float(struct_info.get("default_slab_thickness_mm", 120.0)),
        columns_by_storey=columns_by_storey,
        stairwells_by_storey=arch_data["stairwells_by_storey"],
        struct_info=struct_info,
        doc_struct=doc_struct,
        beams_by_storey=beams_by_storey,
        roof_spot_pts_mm=roof_spot_pts,
        is_pitched_roof=is_pitched_roof,
        top_eave_z_mm=top_eave_z,
        roof_lines_mm=(roof_lines if is_pitched_roof else []),
        roof_line_handles=(roof_line_handles if is_pitched_roof else []),
        void_texts_by_storey=void_texts_by_storey,
        decisions_res=decisions_res,
        doc_arch=doc_arch,
        arch_views=views,
        arch_frames=arch_frames_by_storey,
        openings_by_storey=openings_by_storey,
        allow_auto_pad_footing=allow_heuristic_footing,
        allow_delaunay_fallback=False,
        strict_pitched_roof=True,
        held_out=held_items,
    )

    # 基于真实 CAD 栏杆线核验楼板拓扑临空边，补建未覆盖的临空护栏（严禁无句柄捏造）
    railing_lines_by_storey = _collect_railing_lines_by_storey(doc_arch, views, frames)
    if railing_lines_by_storey and all_slabs:
        curtains_by_storey: dict[str, list[dict]] = {}
        for cw in arch_data["all_curtains"]:
            curtains_by_storey.setdefault(str(cw.get("storey_id", "")), []).append(cw)
        existing_railings_by_storey: dict[str, list[dict]] = {}
        for rl in arch_data["all_railings"]:
            existing_railings_by_storey.setdefault(str(rl.get("storey_id", "")), []).append(rl)
        floor_slabs_by_storey: dict[str, list[Polygon]] = {}
        for sl in all_slabs:
            if sl.get("ifc_class") in ("IfcRoof", "IfcFooting"):
                continue
            if sl.get("predefined_type") in ("ROOF", "BASESLAB", "PAD_FOOTING", "STRIP_FOOTING", "PILE_CAP"):
                continue
            sid = str(sl.get("storey_id", ""))
            if sid == "RF" or sid not in storey_elev_map:
                continue
            prof = sl.get("profile_mm")
            if not prof or len(prof) < 3:
                continue
            try:
                sp = Polygon(prof, sl.get("holes_mm") or [])
                if not sp.is_valid:
                    sp = sp.buffer(0)
                if sp.geom_type == "Polygon" and not sp.is_empty and sp.area > 0.0:
                    floor_slabs_by_storey.setdefault(sid, []).append(sp)
                elif sp.geom_type == "MultiPolygon":
                    for sub in sp.geoms:
                        if sub.is_valid and not sub.is_empty and sub.area > 0.0:
                            floor_slabs_by_storey.setdefault(sid, []).append(sub)
            except Exception:
                continue
        for sid, slab_polys in floor_slabs_by_storey.items():
            cad_lines = railing_lines_by_storey.get(sid)
            if not cad_lines:
                continue
            fe_rails = detect_free_slab_edge_railings(
                slab_polys,
                walls=walls_by_storey.get(sid, []),
                openings=openings_by_storey.get(sid, []),
                curtains=curtains_by_storey.get(sid, []),
                storey_info={"storey_id": sid, **storey_elev_map[sid]},
                rail_h_mm=1100.0,
                railing_lines_global=cad_lines,
                existing_railings=existing_railings_by_storey.get(sid, []),
                allow_slab_fallback=False,
            )
            if fe_rails:
                arch_data["all_railings"].extend(fe_rails)
                existing_railings_by_storey.setdefault(sid, []).extend(fe_rails)

    decisions_applied = _apply_case_decisions(
        decisions_res, all_walls, arch_data["all_openings"], arch_data["all_stairs"],
        arch_data["all_railings"], all_slabs, held_items,
    )
    _write_json(odir / "decisions_summary.json", {
        "run_id": effective_run_id,
        "generated_at": effective_generated_at,
        "status": decisions_res["status"],
        "choices": decisions_res["choices"],
        "exclusions": decisions_res["exclusions"],
        "restrictions": decisions_res["restrictions"],
        "decisions_applied": decisions_applied,
        "errors": decisions_res["errors"],
    })

    # 7. 离线关系台账、证据门禁、跨专业错位自检、IFC4 导出、独立回读与报告写出
    all_elements = (
        all_walls + all_columns + all_beams + all_slabs
        + arch_data["all_openings"] + arch_data["all_curtains"]
        + arch_data["all_stairs"] + arch_data["all_railings"]
    )
    normalize_provenance_for_p08(all_elements)

    alignment_summary = build_alignment_summary(frames)
    dual_levels_summary = build_dual_levels_summary(storey_elev_map)
    beam_schedule = parse_beam_schedule_table(doc_struct)
    column_schedule = parse_column_schedule_table(doc_struct)
    case_ctx = {
        "case_id": case_id,
        "alignment_summary": alignment_summary,
        "frames": frames,
        "views": views,
        "dual_levels": dual_levels_summary,
        "struct_info": struct_info,
        "opening_schedule": opening_schedule,
        "beam_schedule": beam_schedule,
        "column_schedule": column_schedule,
        "held_items": list(held_items),
        "doc_arch": doc_arch,  # in-memory only; never serialized into JSON
    }
    all_elements, relation_ledger_report, agent_conflicts = run_relation_ledger_loop(
        case_ctx,
        all_elements,
        storeys,
        mode=ai_mode,
        ai_commit_policy=ai_commit_policy,
    )
    evidence_records = [
        {
            "run_id": effective_run_id,
            "generated_at": effective_generated_at,
            "element_id": rec.get("element_id"),
            "category": rec.get("category"),
            "storey_id": rec.get("storey_id"),
            "field_evidence": rec.get("field_evidence") or {},
        }
        for rec in (relation_ledger_report.get("evidence_log") or [])
    ]
    decision_records = [
        {
            "run_id": effective_run_id,
            "generated_at": effective_generated_at,
            **rec,
        }
        for rec in (relation_ledger_report.get("decisions_log") or [])
    ]
    _write_jsonl(odir / "evidence.jsonl", evidence_records)
    _write_jsonl(odir / "decisions.jsonl", decision_records)
    _write_json(odir / "relation_ledger.json", _scrub_secrets({
        "case_id": case_id,
        **relation_ledger_report,
        "run_id": effective_run_id,
        "generated_at": effective_generated_at,
        "conflicts": agent_conflicts,
    }))
    normalize_provenance_for_p08(all_elements)

    candidate_audit = audit_batch_with_p08(all_elements, storeys)
    exported_elements, policy_held = apply_evidence_policy(all_elements, policy=evidence_policy)
    held_items.extend(policy_held)
    p08_audit = audit_batch_with_p08(exported_elements, storeys)
    p08_audit["rebound_opening_hosts"] = rebound_hosts
    p08_audit["rebound_railing_hosts"] = rebound_rail_hosts

    exported_cols_by_storey: dict[str, list[dict]] = {}
    exported_beams_by_storey: dict[str, list[dict]] = {}
    exported_slabs: list[dict] = []
    for el in exported_elements:
        cat = el.get("category")
        sid = str(el.get("storey_id") or "")
        if cat == "column":
            exported_cols_by_storey.setdefault(sid, []).append(el)
        elif cat == "beam":
            exported_beams_by_storey.setdefault(sid, []).append(el)
        elif cat == "slab":
            exported_slabs.append(el)
    frame_structure_audit = audit_frame_structure_consistency(
        exported_cols_by_storey, exported_beams_by_storey, exported_slabs, storeys
    )
    coverage_doc = build_coverage_checklist(
        case_ctx, exported_elements, storeys, held_items=held_items
    )
    write_json_atomic(odir / "coverage.json", {
        **coverage_doc,
        "run_id": effective_run_id,
        "generated_at": effective_generated_at,
    })
    cross_audit = audit_arch_struct_alignment(
        exported_elements, storeys, dual_levels=dual_levels_summary
    )
    _write_json(odir / "cross_discipline_audit.json", {
        **cross_audit,
        "run_id": effective_run_id,
        "generated_at": effective_generated_at,
    })

    _write_json(odir / "held.json", {
        "case_id": case_id,
        "run_id": effective_run_id,
        "generated_at": effective_generated_at,
        "evidence_policy": evidence_policy,
        "held_count": len(held_items),
        "items": held_items,
    })
    anti_hallucination_report = build_anti_hallucination_report(
        case_id=case_id,
        evidence_policy=evidence_policy,
        all_elements=all_elements,
        exported_elements=exported_elements,
        candidate_audit=candidate_audit,
        p08_audit=p08_audit,
        held_items=held_items,
        codex_status=codex_ctx["status"],
        dual_levels_summary=dual_levels_summary,
        alignment_summary=alignment_summary,
        frame_structure_audit=frame_structure_audit,
        decisions_applied=decisions_applied,
        run_id=effective_run_id,
        generated_at=effective_generated_at,
    )
    _write_json(odir / "anti_hallucination_report.json", anti_hallucination_report)
    _write_json(odir / "parts_v01.json", {
        "case_id": case_id,
        "version": "v1.0-p0",
        "run_id": effective_run_id,
        "generated_at": effective_generated_at,
        "evidence_policy": evidence_policy,
        "elements": exported_elements,
    })
    _write_json(odir / "debug_f1_raw_wall_segs.json", arch_data["raw_wall_segs_f1"])

    ifc_path = odir / f"{case_id}.ifc"
    export_summary = export_elements_to_ifc(
        elements=exported_elements, storeys=storeys,
        out_ifc_path=ifc_path, project_name=f"CAD2BIM_p0_{case_id}",
    )
    ifc_mtime = (
        format_epoch_local_iso(ifc_path.stat().st_mtime)
        if ifc_path.is_file()
        else effective_generated_at
    )
    verify_report = verify_ifc_independent(ifc_path, expected_count=len(exported_elements))
    _write_json(odir / "verify_readback.json", {
        **verify_report,
        "run_id": effective_run_id,
        "generated_at": effective_generated_at,
    })

    elapsed_s = round(time.perf_counter() - t0, 2)
    summary = build_pipeline_summary(
        case_id=case_id,
        evidence_policy=evidence_policy,
        elapsed_s=elapsed_s,
        views=views,
        storeys=storeys,
        elevations=elevations,
        codex_status=codex_ctx["status"],
        alignment_summary=alignment_summary,
        frame_structure_audit=frame_structure_audit,
        exported_elements=exported_elements,
        frames=frames,
        export_summary=export_summary,
        p08_audit=p08_audit,
        anti_hallucination_report=anti_hallucination_report,
        held_items=held_items,
        decisions_res=decisions_res,
        verify_report=verify_report,
        ifc_path=ifc_path,
        run_id=effective_run_id,
        generated_at=effective_generated_at,
    )
    ai_stats_summary = dict(relation_ledger_report.get("ai_stats") or {})
    relation_ledger_summary = {
        "mode": relation_ledger_report.get("mode", ai_mode),
        "ai_commit_policy": relation_ledger_report.get("ai_commit_policy", ai_commit_policy),
        "rounds_executed": relation_ledger_report.get("rounds_executed", 0),
        **(relation_ledger_report.get("summary") or {}),
        "ai_stats": ai_stats_summary,
        **{
            k: v
            for k, v in ai_stats_summary.items()
            if k not in {"mode", "rounds_executed", "ai_commit_policy"}
        },
    }
    summary["ifc_mtime"] = ifc_mtime
    summary["output_dir"] = str(odir)
    summary["cross_discipline_audit_status"] = cross_audit["status"]
    summary["cross_discipline_audit_summary"] = cross_audit["summary"]
    summary["relation_ledger_summary"] = relation_ledger_summary
    summary["coverage_summary"] = coverage_doc["summary"]
    write_json_atomic(odir / "pipeline_summary.json", summary)
    write_json_atomic(odir / RUN_META_FILENAME, {
        "schema_version": 1,
        "kind": "case",
        "case_id": case_id,
        "run_id": effective_run_id,
        "generated_at": effective_generated_at,
        "ifc_path": str(ifc_path),
        "ifc_mtime": ifc_mtime,
        "evidence_policy": evidence_policy,
        "elapsed_seconds": elapsed_s,
    })
    if timestamped_subdir:
        write_latest_pointer(
            base_out_dir,
            odir,
            run_id=effective_run_id,
            generated_at=effective_generated_at,
            kind="case",
            extra={"case_id": case_id, "ifc_path": str(ifc_path)},
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="CAD2BIM 八类全构件端到端程序（严禁读取 reference.ifc）")
    parser.add_argument("--case-dir", required=True, help="单题目录（含 input/ 和 instruction.md）")
    parser.add_argument("--out-dir", required=True, help="中间产物与输出 IFC 目录")
    parser.add_argument(
        "--evidence-policy",
        choices=list(EVIDENCE_POLICIES),
        default="balanced",
        help="证据门禁策略：strict 仅导出 T1+T2，balanced 允许高置信 T1+T2 与带告警的必要 T3",
    )
    parser.add_argument(
        "--allow-heuristic-footing",
        action="store_true",
        help="显式开启（默认关闭）：无真实基础图元时按柱外扩 1.15x/750 mm 合成独基（T3，高幻觉风险）",
    )
    parser.add_argument(
        "--timestamped",
        action="store_true",
        help="在 --out-dir 下自动创建 run_YYYYMMDD_HHMMSS/ 子目录并原子更新 LATEST.json",
    )
    parser.add_argument(
        "--ai-mode",
        choices=sorted(VALID_AI_MODES),
        default="offline_deterministic",
        help="AI 消歧模式：offline_deterministic（默认离线零网络）或 openai_compatible",
    )
    parser.add_argument(
        "--ai-commit-policy",
        choices=sorted(VALID_AI_COMMIT_POLICIES),
        default="off",
        help="AI 闭环消融策略：off（基线 B）、shadow（对照 C 只记日志不改几何）、commit（对照 D 试建校验提交/回滚）",
    )
    args = parser.parse_args()
    summary = run_pipeline_v01(
        args.case_dir,
        args.out_dir,
        evidence_policy=args.evidence_policy,
        allow_heuristic_footing=args.allow_heuristic_footing,
        timestamped_subdir=args.timestamped,
        ai_mode=args.ai_mode,
        ai_commit_policy=args.ai_commit_policy,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
