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

命令行示例：
    python -m cad2bim.pipeline_v01 --case-dir data/sample\\001 --out-dir artifacts/sample\\001
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path

import ezdxf
import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree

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
    apply_revision_packet_trial,
    run_relation_ledger_loop,
    summarize_unified_ai_telemetry,
)
from cad2bim.agent.contract_compiler import (
    check_model_against_contract,
    compile_building_contract,
)
from cad2bim.agent.disambiguator import MultiProviderClient, scrub_secrets
from cad2bim.agent.evidence_graph import EvidenceGraph, apply_verified_host_relinks
from cad2bim.agent.read_views import extract_verified_binding_values, review_view_packet
from cad2bim.agent.section_z_audit import (
    audit_bim_vs_cad_section_z,
    audit_slab_z_and_local_steps_from_ifc,
)
from cad2bim.agent.sheet_index import build_sheet_index
from cad2bim.agent.validators import build_coverage_checklist, classify_foundation_gap
from cad2bim.agent.vector_cropper import render_view_pair_pngs
from cad2bim.agent.visual_commit_gate import (
    evaluate_gate1_visual_gate,
    render_local_subset_overlay,
    review_top_visual_gate_v1,
)
from cad2bim.elements.top_storey_solver import (
    apply_top_storey_elevation_and_parapet_solver,
    reanchor_ambiguous_local_struct_views,
)
from cad2bim.elements.beam_detector import (
    detect_beams_from_struct,
    parse_beam_schedule_table,
    project_sloped_roof_beams_to_facets,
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
from cad2bim.elements.slab_detector import (
    build_approx_slabs_from_walls,
    build_penthouse_wall_enclosure_roofs,
)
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
    refine_and_recover_rf_parapet_walls,
    split_rf_walls_parapet_vs_penthouse,
)
from cad2bim.elements.wall_rebuilder import consolidate_walls_with_openings
from cad2bim.geo.elevation_extractor import extract_storey_elevations
from cad2bim.geo.grid_aligner import (
    align_all_floor_views,
    apply_transform_2d,
    resolve_dual_drawing_spacing_overrides,
)
from cad2bim.ifc_engine.builder import VALID_WALL_OPENING_MODES, export_elements_to_ifc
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
    remap_storey_clone_relations as _remap_storey_clone_relations,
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
from cad2bim.views.dxf_utils import get_text_anchor_xy, get_text_content
from cad2bim.views.plan_splitter import detect_floor_plan_views
from cad2bim.views.struct_splitter import (
    detect_and_align_struct_views,
    has_struct_fill_to_arch_note,
)


def _clamp_m1_walls_to_cap_slabs(
    walls: list[dict],
    slabs: list[dict],
    openings: list[dict] | None = None,
) -> int:
    """若机房层（M1）存在显式盖板（如 S-M1-CAP）且其板底低于非女儿墙顶 50..1000 mm，将墙顶收口至盖板底防穿板越界，且不截断门窗洞顶。"""
    max_op_head_by_host: dict[str, float] = {}
    for op in openings or ():
        hid = str(op.get("host_id") or "")
        op_zt = op.get("z_top_mm")
        if hid and op_zt is not None:
            prev = max_op_head_by_host.get(hid)
            if prev is None or float(op_zt) > prev:
                max_op_head_by_host[hid] = float(op_zt)
    cap_infos: list[tuple[Polygon, float, str]] = []
    for sl in slabs or ():
        if sl.get("ifc_class") != "IfcSlab" or str(sl.get("storey_id") or "") != "M1":
            continue
        eid = str(sl.get("element_id") or "")
        if "CAP" not in eid.upper() and sl.get("predefined_type") != "ROOF":
            continue
        zb = sl.get("z_bottom_mm")
        prof = sl.get("profile_mm") or []
        if zb is None or len(prof) < 3:
            continue
        try:
            pg = Polygon(prof)
            if not pg.is_valid:
                pg = pg.buffer(0)
            if pg.is_empty or pg.area <= 1.0:
                continue
            cap_infos.append((pg.buffer(300.0, join_style=2), float(zb), eid))
        except Exception:
            continue

    if not cap_infos:
        return 0

    clamped = 0
    for w in walls or ():
        if str(w.get("storey_id") or "") != "M1":
            continue
        prov = w.setdefault("provenance", {})
        if str(prov.get("source_type") or "") == "roof_parapet_wall" or prov.get("rf_wall_role") == "parapet":
            continue
        w_zb = w.get("z_bottom_mm")
        w_zt = w.get("z_top_mm")
        prof = w.get("profile_mm") or []
        if w_zb is None or w_zt is None or len(prof) < 3:
            continue
        try:
            wp = Polygon(prof)
            if not wp.is_valid:
                wp = wp.buffer(0)
            if wp.is_empty or wp.area <= 1.0:
                continue
        except Exception:
            continue

        best_cap: tuple[float, float, str] | None = None
        for cbuf, c_zb, c_eid in cap_infos:
            if c_zb <= float(w_zb) + 1000.0:
                continue
            if not (50.0 <= float(w_zt) - c_zb <= 1000.0):
                continue
            if wp.intersects(cbuf):
                ia = wp.intersection(cbuf).area
                if ia / wp.area >= 0.35:
                    if best_cap is None or ia > best_cap[0]:
                        best_cap = (ia, c_zb, c_eid)
        if best_cap is not None:
            op_head = max_op_head_by_host.get(str(w.get("element_id") or ""))
            if op_head is not None and best_cap[1] < op_head + 50.0:
                continue
            w["z_top_mm"] = round(best_cap[1], 2)
            prov["clamped_to_cap_slab"] = best_cap[2]
            clamped += 1
    return clamped


def _filter_open_roof_vent_flue_walls(
    walls: list[dict],
    slabs: list[dict],
    beams: list[dict],
    openings: list[dict] | None = None,
) -> tuple[list[dict], int]:
    """
    通用过滤局部出屋面机房层（M1）露天屋面上的孤立薄壁烟风道/排气道小方盒（如 排气道出屋面）：
    - 仅当 M1 存在高于 M1 底标高 1500..4500 mm 的局部机房盖板且盖板面积占比 < 55%（确认 M1 大部为露天屋面）时触发；
    - 仅过滤厚度 <= 125 mm、不挂载门窗、不接触任何盖板/高标高梁（+500 mm）、不接触 >= 180 mm 实墙（+150 mm）、
      且连通簇包络 <= 2200×1200 mm 的孤立薄壁风道盒，防止把露天排气道拉伸成 3.9 m 满层高房间墙。
    """
    m1_walls = [w for w in walls if str(w.get("storey_id") or "") == "M1"]
    if len(m1_walls) < 4:
        return list(walls), 0

    m1_zbs = [float(w["z_bottom_mm"]) for w in m1_walls if w.get("z_bottom_mm") is not None]
    if not m1_zbs:
        return list(walls), 0
    m1_z = sorted(m1_zbs)[len(m1_zbs) // 2]

    # 收集 M1 上方局部机房盖板（可位于 M1 或 RF 层）与高标高梁
    cap_polys: list[Polygon] = []
    for sl in slabs or ():
        if sl.get("ifc_class") != "IfcSlab":
            continue
        szb = sl.get("z_bottom_mm")
        if szb is None or not (m1_z + 1500.0 <= float(szb) <= m1_z + 4500.0):
            continue
        prof = sl.get("profile_mm") or []
        if len(prof) >= 3:
            pg = Polygon(prof)
            if not pg.is_valid:
                pg = pg.buffer(0)
            if not pg.is_empty and pg.area > 1e5:
                cap_polys.append(pg)
    if not cap_polys:
        return list(walls), 0

    # 确认 M1 地板/屋面大部为露天（盖板面积 < 55% M1 地板面积）
    m1_floor_polys = []
    for sl in slabs or ():
        if sl.get("ifc_class") != "IfcSlab":
            continue
        szt = sl.get("z_top_mm")
        if szt is not None and abs(float(szt) - m1_z) <= 250.0 and len(sl.get("profile_mm") or []) >= 3:
            pg = Polygon(sl["profile_mm"])
            if not pg.is_valid:
                pg = pg.buffer(0)
            if not pg.is_empty and pg.area > 1e6:
                m1_floor_polys.append(pg)
    if not m1_floor_polys:
        return list(walls), 0
    floor_area = unary_union(m1_floor_polys).area
    cap_union = unary_union(cap_polys)
    if floor_area <= 0.0 or (cap_union.area / floor_area) >= 0.55:
        return list(walls), 0

    overhead_zones: list[Polygon] = [cap_union.buffer(500.0)]
    for bm in beams or ():
        bzt = bm.get("z_top_mm")
        if bzt is not None and (m1_z + 1500.0 <= float(bzt) <= m1_z + 4500.0) and len(bm.get("profile_mm") or []) >= 3:
            pg = Polygon(bm["profile_mm"])
            if not pg.is_valid:
                pg = pg.buffer(0)
            if not pg.is_empty and pg.area > 100.0:
                overhead_zones.append(pg.buffer(500.0))
    overhead_union = unary_union(overhead_zones)

    hosted_wall_ids = {str(op.get("host_id") or "") for op in (openings or ()) if op.get("host_id")}
    thick_m1_polys: list[Polygon] = []
    thin_cands: list[tuple[dict, Polygon]] = []
    for w in m1_walls:
        prof = w.get("profile_mm") or []
        if len(prof) < 3:
            continue
        pg = Polygon(prof)
        if not pg.is_valid:
            pg = pg.buffer(0)
        if pg.is_empty or pg.area < 100.0:
            continue
        th = float(w.get("thickness_mm") or 0.0)
        if th >= 180.0:
            thick_m1_polys.append(pg)
        elif th <= 125.0 and str(w.get("element_id") or "") not in hosted_wall_ids and not pg.intersects(overhead_union):
            thin_cands.append((w, pg))

    if not thin_cands:
        return list(walls), 0

    thick_union_buf = unary_union(thick_m1_polys).buffer(150.0) if thick_m1_polys else None
    n_t = len(thin_cands)
    visited = [False] * n_t
    drop_ids: set[str] = set()
    for i in range(n_t):
        if visited[i]:
            continue
        comp = []
        stack = [i]
        visited[i] = True
        while stack:
            cur = stack.pop()
            comp.append(cur)
            pcur = thin_cands[cur][1].buffer(250.0)
            for j in range(n_t):
                if not visited[j] and pcur.intersects(thin_cands[j][1]):
                    visited[j] = True
                    stack.append(j)
        comp_union = unary_union([thin_cands[k][1] for k in comp])
        minx, miny, maxx, maxy = comp_union.bounds
        dx, dy = maxx - minx, maxy - miny
        if max(dx, dy) <= 2200.0 and min(dx, dy) <= 1200.0:
            if thick_union_buf is None or not comp_union.intersects(thick_union_buf):
                for k in comp:
                    drop_ids.add(str(thin_cands[k][0].get("element_id") or ""))

    if not drop_ids:
        return list(walls), 0
    kept = [w for w in walls if str(w.get("element_id") or "") not in drop_ids]
    return kept, len(drop_ids)


_RF_PARAPET_INLINE_AFTER_RE = re.compile(
    r"女儿墙(?:顶标高|顶高|顶)?\s*[:：=]?\s*\+?(\d+(?:\.\d{1,3})?)(?!\s*(?:mm|MM|毫米))"
)
_RF_PARAPET_INLINE_BEFORE_RE = re.compile(
    r"\+?(\d+(?:\.\d{1,3})?)\s*[(（]\s*女儿墙(?:顶|高度|顶标高)?\s*[)）]"
)
_RF_PARAPET_LABEL_ONLY_RE = re.compile(
    r"(?:女儿墙顶标高|^\s*[(（]?\s*女儿墙(?:顶|高度|顶标高)?\s*[)）]?\s*$)"
)
_RF_STANDALONE_ELEV_M_RE = re.compile(r"^\s*\+?(\d+\.\d{1,3})\s*(?:m|M)?\s*$")


def _extract_rf_parapet_top_z_mm(
    doc_arch,
    rf_bbox_mm: list[float] | tuple[float, float, float, float] | None,
    rf_z_mm: float,
    *,
    min_height_mm: float = 400.0,
    max_height_mm: float = 3500.0,
    pair_dist_mm: float = 2000.0,
) -> float | None:
    """
    通用解析屋顶层（RF）建筑平面图中的显式女儿墙顶标高（毫米）：
    - 支持行内写法：`女儿墙顶标高24.900`、`21.3(女儿墙)`、`23(女儿墙高度)` 等；
    - 支持引出线分离文字对：`女儿墙顶标高` / `(女儿墙)` 与邻近（<= 2000 mm）独立米制标高数字配对；
    - 仅采纳相对屋面标高满足 `400 <= (top_z - rf_z) <= 3500 mm` 的有效值，多值时取中位数。
    """
    if doc_arch is None or not rf_bbox_mm or len(rf_bbox_mm) < 4:
        return None
    x0, y0, x1, y1 = (float(rf_bbox_mm[0]), float(rf_bbox_mm[1]), float(rf_bbox_mm[2]), float(rf_bbox_mm[3]))
    rf_z = float(rf_z_mm)

    valid_zs: list[float] = []
    label_pts: list[tuple[float, float]] = []
    elev_pts: list[tuple[float, float, float]] = []

    for ent in doc_arch.modelspace().query("TEXT MTEXT"):
        txt = get_text_content(ent)
        if not txt or len(txt) > 80:
            continue
        tx, ty = get_text_anchor_xy(ent)
        if not (x0 <= tx <= x1 and y0 <= ty <= y1):
            continue

        matched_inline = False
        if "女儿墙" in txt:
            for pat in (_RF_PARAPET_INLINE_AFTER_RE, _RF_PARAPET_INLINE_BEFORE_RE):
                for m in pat.finditer(txt):
                    try:
                        val_mm = float(m.group(1)) * 1000.0
                    except ValueError:
                        continue
                    diff = val_mm - rf_z
                    if float(min_height_mm) <= diff <= float(max_height_mm):
                        valid_zs.append(val_mm)
                        matched_inline = True
            if not matched_inline and _RF_PARAPET_LABEL_ONLY_RE.search(txt):
                label_pts.append((float(tx), float(ty)))
        else:
            m_ev = _RF_STANDALONE_ELEV_M_RE.match(txt)
            if m_ev:
                try:
                    val_mm = float(m_ev.group(1)) * 1000.0
                except ValueError:
                    continue
                diff = val_mm - rf_z
                if float(min_height_mm) <= diff <= float(max_height_mm):
                    elev_pts.append((float(tx), float(ty), val_mm))

    if label_pts and elev_pts:
        for lx, ly in label_pts:
            best: tuple[float, float] | None = None
            for ex, ey, ez in elev_pts:
                d = math.hypot(ex - lx, ey - ly)
                if d <= float(pair_dist_mm) and (best is None or d < best[0]):
                    best = (d, ez)
            if best is not None:
                valid_zs.append(best[1])

    if not valid_zs:
        return None
    valid_zs.sort()
    mid = len(valid_zs) // 2
    med = valid_zs[mid] if (len(valid_zs) % 2 == 1) else 0.5 * (valid_zs[mid - 1] + valid_zs[mid])
    return round(float(med), 2)


def _wall_2d_poly_and_endpoints(w: dict) -> tuple[Polygon | None, tuple[float, float] | None, tuple[float, float] | None, float]:
    prof = w.get("profile_mm") or []
    poly: Polygon | None = None
    if len(prof) >= 3:
        try:
            pg = Polygon(prof)
            if not pg.is_valid:
                pg = pg.buffer(0)
            if not pg.is_empty and pg.area > 0.0:
                if pg.geom_type == "MultiPolygon":
                    pg = max(pg.geoms, key=lambda g: g.area)
                poly = pg
        except Exception:
            poly = None
    p0: tuple[float, float] | None = None
    p1: tuple[float, float] | None = None
    length = float(w.get("length_mm") or 0.0)
    cl = w.get("centerline_mm") or []
    if len(cl) >= 2:
        p0 = (float(cl[0][0]), float(cl[0][1]))
        p1 = (float(cl[-1][0]), float(cl[-1][1]))
        if length <= 0.0:
            length = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    elif poly is not None:
        mrr = poly.minimum_rotated_rectangle
        if mrr.geom_type == "Polygon" and len(mrr.exterior.coords) >= 5:
            cs = list(mrr.exterior.coords)
            e1 = math.hypot(cs[1][0] - cs[0][0], cs[1][1] - cs[0][1])
            e2 = math.hypot(cs[2][0] - cs[1][0], cs[2][1] - cs[1][1])
            if e1 >= e2:
                p0 = (0.5 * (cs[0][0] + cs[3][0]), 0.5 * (cs[0][1] + cs[3][1]))
                p1 = (0.5 * (cs[1][0] + cs[2][0]), 0.5 * (cs[1][1] + cs[2][1]))
                length = max(length, e1)
            else:
                p0 = (0.5 * (cs[0][0] + cs[1][0]), 0.5 * (cs[0][1] + cs[1][1]))
                p1 = (0.5 * (cs[2][0] + cs[3][0]), 0.5 * (cs[2][1] + cs[3][1]))
                length = max(length, e2)
    return poly, p0, p1, length


def _refine_rf_penthouse_vs_parapet_walls(
    pp_walls: list[dict],
    ph_walls: list[dict],
    rf_z_mm: float,
    *,
    all_slabs: list[dict] | None = None,
    all_beams: list[dict] | None = None,
    rf_openings: list[dict] | None = None,
    rf_columns: list[dict] | None = None,
    stairwells_by_storey: dict[str, list[Polygon]] | None = None,
    storey_elev_map: dict[str, dict] | None = None,
    explicit_parapet_top_z_mm: float | None = None,
    parapet_h_mm: float = 1100.0,
    default_penthouse_h_mm: float = 3000.0,
) -> tuple[list[dict], list[dict]]:
    """
    通用复核 RF 屋顶层女儿墙与出屋面楼梯间/机房通高墙分流（防内墙/楼梯间围合墙误压为低女儿墙）：
    - 结合主屋面外轮廓边带（800 mm）、RF 柱簇、RF 洞口、下层顶层楼梯井及高标高梁板；
    - 对紧凑出屋面围合簇（占屋面面积 <= 45% 且含既有通高墙 / 门窗 / >=2 根 RF 柱 / 下层楼梯井 / 室内闭合墙簇）
      整组提升为 penthouse 通高墙；
    - 对非紧凑大环中的独立室内墙（非建筑外边带）与短围合端墙按拓扑补全，同时保持真正的外圈女儿墙停留在 `parapet_top_z`。
    """
    if not pp_walls:
        return pp_walls, ph_walls

    rf_z = float(rf_z_mm)
    min_overhead_z = rf_z + 1800.0

    # 1. 构建主屋面外轮廓与外边带（区分建筑外圈女儿墙 vs 屋面内部机房/楼梯间墙）
    rf_fp_polys: list[Polygon] = []
    fallback_fp_polys: list[tuple[float, Polygon]] = []
    overhead_targets: list[tuple[Polygon, float, str]] = []
    for sl in all_slabs or ():
        s_prov = sl.get("provenance") or {}
        s_src = str(s_prov.get("source_detail") or s_prov.get("source_type") or "")
        s_zt = sl.get("z_top_mm")
        s_zb = sl.get("z_bottom_mm")
        s_prof = sl.get("profile_mm") or []
        if s_zt is None or len(s_prof) < 3:
            continue
        try:
            sp = Polygon(s_prof, sl.get("holes_mm") or [])
            if not sp.is_valid:
                sp = sp.buffer(0)
            if sp.is_empty or sp.area <= 1.0:
                continue
        except Exception:
            continue
        if (
            s_src not in ("penthouse_high_beam_roof", "penthouse_wall_enclosure_roof")
            and abs(float(s_zt) - rf_z) <= 500.0
        ):
            rf_fp_polys.append(sp)
        elif sl.get("predefined_type") == "FLOOR":
            fallback_fp_polys.append((float(s_zt), sp))
        if (
            (sl.get("ifc_class") != "IfcRoof" or s_src == "penthouse_high_beam_roof")
            and float(s_zt) > min_overhead_z
        ):
            tz = float(s_zb) if (s_zb is not None and float(s_zb) > min_overhead_z) else float(s_zt)
            overhead_targets.append((sp.buffer(600.0, join_style=2), tz, f"overhead_slab:{sl.get('element_id') or ''}"))

    for bm in all_beams or ():
        b_zt = bm.get("z_top_mm")
        b_prof = bm.get("profile_mm") or []
        if b_zt is None or float(b_zt) <= min_overhead_z or len(b_prof) < 3:
            continue
        try:
            bp = Polygon(b_prof)
            if not bp.is_valid:
                bp = bp.buffer(0)
            if not bp.is_empty and bp.area > 1.0:
                overhead_targets.append((bp.buffer(600.0, join_style=2), float(b_zt), "overhead_high_beam"))
        except Exception:
            continue

    roof_fp = None
    if rf_fp_polys:
        roof_fp = unary_union(rf_fp_polys)
    elif fallback_fp_polys:
        top_fl_z = max(z for z, _ in fallback_fp_polys)
        roof_fp = unary_union([p for z, p in fallback_fp_polys if abs(z - top_fl_z) <= 500.0])
    outer_perim_band = roof_fp.boundary.buffer(800.0, join_style=2) if (roof_fp is not None and not roof_fp.is_empty) else None
    roof_area = float(roof_fp.area) if (roof_fp is not None and not roof_fp.is_empty) else 0.0

    # 2. 收集顶层下方常规楼层楼梯井、RF 柱与 RF 洞口几何
    top_stairwells: list[Polygon] = []
    if stairwells_by_storey:
        if storey_elev_map:
            non_rf_sids = sorted(
                [s for s in stairwells_by_storey if s != "RF" and s in storey_elev_map and stairwells_by_storey[s]],
                key=lambda s: float(storey_elev_map[s]["z_bottom_mm"]),
            )
            if non_rf_sids:
                top_stairwells.extend(p for p in stairwells_by_storey[non_rf_sids[-1]] if p.is_valid and p.area > 0.0)
        if not top_stairwells:
            for sw_list in stairwells_by_storey.values():
                top_stairwells.extend(p for p in sw_list if p.is_valid and p.area > 0.0)

    rf_col_polys: list[Polygon] = []
    for col in rf_columns or ():
        cprof = col.get("profile_mm") or []
        if len(cprof) < 3:
            continue
        try:
            cp = Polygon(cprof)
            if not cp.is_valid:
                cp = cp.buffer(0)
            if not cp.is_empty and cp.area > 0.0:
                rf_col_polys.append(cp)
        except Exception:
            continue

    rf_op_polys: list[Polygon] = []
    for op in rf_openings or ():
        oprof = op.get("profile_mm") or []
        if len(oprof) < 3:
            continue
        try:
            opg = Polygon(oprof)
            if not opg.is_valid:
                opg = opg.buffer(0)
            if not opg.is_empty and opg.area > 0.0:
                rf_op_polys.append(opg)
        except Exception:
            continue

    # 3. 统一索引现有 pp_walls 与 ph_walls
    infos: list[dict] = []
    for role_is_ph, lst in ((False, pp_walls), (True, ph_walls)):
        for w in lst:
            poly, p0, p1, length = _wall_2d_poly_and_endpoints(w)
            perim_ratio = 1.0
            if poly is not None and poly.area > 0.0 and outer_perim_band is not None:
                perim_ratio = float(poly.intersection(outer_perim_band).area / poly.area)
            infos.append({
                "wall": w,
                "poly": poly,
                "p0": p0,
                "p1": p1,
                "length": length,
                "perim_ratio": perim_ratio,
                "is_interior": perim_ratio < 0.35,
                "is_parapet_recovery": str((w.get("provenance") or {}).get("source_detail") or "") == "rf_perimeter_parapet_recovery",
                "is_ph": role_is_ph,
                "was_ph": role_is_ph,
                "reasons": list((w.get("provenance") or {}).get("penthouse_reasons") or []),
                "inherited_z": float(w["z_top_mm"]) if (role_is_ph and w.get("z_top_mm") is not None) else None,
                "inherited_z_src": (w.get("provenance") or {}).get("penthouse_z_source") if role_is_ph else None,
            })

    # 4. 阶段一：紧凑出屋面围合簇（楼梯间/机房）整组提升（外圈恢复女儿墙不参与连通传播，防沿转角被误吸为机房通高墙）
    close_r = 950.0
    comp_shapes: list[Polygon] = [
        it["poly"].buffer(close_r, join_style=2)
        for it in infos
        if it["poly"] is not None and (it["is_ph"] or not it["is_parapet_recovery"])
    ]
    comp_shapes.extend(cp.buffer(close_r, join_style=2) for cp in rf_col_polys)
    comp_shapes.extend(opg.buffer(close_r, join_style=2) for opg in rf_op_polys)
    if comp_shapes:
        u_all = unary_union(comp_shapes)
        comps = [u_all] if u_all.geom_type == "Polygon" else list(getattr(u_all, "geoms", []))
        for comp in comps:
            if comp.geom_type != "Polygon" or comp.is_empty:
                continue
            c_idxs = [i for i, it in enumerate(infos) if it["poly"] is not None and comp.intersects(it["poly"])]
            if not c_idxs:
                continue
            comp_closed = Polygon(comp.exterior).buffer(-close_r, join_style=2)
            comp_area = float(comp_closed.area) if not comp_closed.is_empty else 0.0
            c_dx = c_dy = 0.0
            if not comp_closed.is_empty:
                cbx0, cby0, cbx1, cby1 = comp_closed.bounds
                c_dx, c_dy = cbx1 - cbx0, cby1 - cby0
            is_compact = (roof_area <= 0.0) or (comp_area <= 0.45 * roof_area)
            if not is_compact:
                continue

            has_existing_ph = any(infos[i]["is_ph"] for i in c_idxs)
            has_op = any(comp.intersects(opg) for opg in rf_op_polys)
            n_cols = sum(1 for cp in rf_col_polys if comp.intersects(cp))
            # 楼梯间出屋面机房必须具备真实房间尺度（>= 4 m² 且短边 >= 1.5 m）并实质围合楼梯井（而非紧贴井边的小烟风道盒）
            has_stairwell = False
            if not comp_closed.is_empty and comp_area >= 4_000_000.0 and min(c_dx, c_dy) >= 1500.0:
                comp_sw_zone = comp_closed.buffer(250.0, join_style=2)
                for sw in top_stairwells:
                    if not sw.is_valid or sw.area <= 0.0:
                        continue
                    ov_sw = comp_sw_zone.intersection(sw).area
                    if ov_sw >= max(2_000_000.0, 0.35 * sw.area):
                        has_stairwell = True
                        break
            has_interior_room = (
                any(infos[i]["is_interior"] for i in c_idxs)
                and len(c_idxs) >= 3
                and comp_area >= 4_000_000.0
                and min(c_dx, c_dy) >= 1500.0
            )
            if not (has_existing_ph or has_op or n_cols >= 2 or has_stairwell or has_interior_room):
                continue

            # 若簇内已有通高墙标高则继承其中位数，确保同房间四面墙齐平
            ex_ph_zs = sorted(
                float(infos[i]["inherited_z"])
                for i in c_idxs
                if infos[i]["was_ph"] and infos[i]["inherited_z"] is not None and float(infos[i]["inherited_z"]) > min_overhead_z
            )
            comp_ref_z: float | None = None
            comp_ref_src: str | None = None
            if ex_ph_zs:
                m_i = len(ex_ph_zs) // 2
                comp_ref_z = ex_ph_zs[m_i] if (len(ex_ph_zs) % 2 == 1) else 0.5 * (ex_ph_zs[m_i - 1] + ex_ph_zs[m_i])
                comp_ref_src = next(
                    (infos[i]["inherited_z_src"] for i in c_idxs if infos[i]["was_ph"] and infos[i]["inherited_z_src"]),
                    "sibling_penthouse_wall",
                )

            comp_reasons: list[str] = ["compact_penthouse_enclosure"]
            if has_stairwell:
                comp_reasons.append("encloses_stairwell")
            if n_cols >= 2:
                comp_reasons.append("penthouse_column_cluster")
            if has_op:
                comp_reasons.append("encloses_rf_opening")
            for i in c_idxs:
                if not infos[i]["is_ph"] and not infos[i]["is_parapet_recovery"]:
                    infos[i]["is_ph"] = True
                    infos[i]["reasons"].extend(comp_reasons)
                    if infos[i]["is_interior"]:
                        infos[i]["reasons"].append("interior_rf_wall")
                    if comp_ref_z is not None:
                        infos[i]["inherited_z"] = comp_ref_z
                        infos[i]["inherited_z_src"] = comp_ref_src

    # 5. 阶段二：非紧凑大环中的独立室内墙提升 + 短端墙围合补全（保护外圈真女儿墙）
    for info in infos:
        if info["is_ph"] or info["is_parapet_recovery"] or info["poly"] is None or not info["is_interior"]:
            continue
        pg = info["poly"]
        touches_col = any(pg.distance(cp) <= 500.0 for cp in rf_col_polys)
        touches_op = any(pg.distance(opg) <= 300.0 for opg in rf_op_polys)
        touches_sw = (
            info["length"] >= 1500.0
            and any(pg.distance(sw) <= 500.0 for sw in top_stairwells)
        )
        touches_ph = any(
            it["is_ph"] and it["poly"] is not None and pg.distance(it["poly"]) <= 600.0
            for it in infos
        )
        under_oh = any(pg.intersects(oz) and (pg.intersection(oz).area / pg.area) >= 0.35 for oz, _, _ in overhead_targets)
        if touches_col or touches_op or touches_sw or touches_ph or under_oh:
            info["is_ph"] = True
            info["reasons"].append("interior_rf_wall")

    for _ in range(3):
        ph_polys = [it["poly"] for it in infos if it["is_ph"] and it["poly"] is not None]
        if not ph_polys:
            break
        anchor_polys = list(ph_polys)
        anchor_polys.extend(cp for cp in rf_col_polys if any(cp.distance(pp) <= 500.0 for pp in ph_polys))
        anchor_polys.extend(opg for opg in rf_op_polys if any(opg.distance(pp) <= 500.0 for pp in ph_polys))
        changed = False
        for info in infos:
            if info["is_ph"] or info["is_parapet_recovery"] or info["length"] > 12000.0 or info["p0"] is None or info["p1"] is None:
                continue
            pt0 = Point(info["p0"][0], info["p0"][1])
            pt1 = Point(info["p1"][0], info["p1"][1])
            if any(ap.distance(pt0) <= 600.0 for ap in anchor_polys) and any(ap.distance(pt1) <= 600.0 for ap in anchor_polys):
                info["is_ph"] = True
                info["reasons"].append("penthouse_enclosure_completion")
                changed = True
        if not changed:
            break

    # 6. 为提升为 penthouse 的墙体设定可靠顶标高与溯源，外圈真女儿墙保持 parapet_top_z
    out_pp: list[dict] = []
    out_ph: list[dict] = []
    for info in infos:
        w = info["wall"]
        prov = w.setdefault("provenance", {})
        if not info["is_ph"]:
            w["z_bottom_mm"] = round(rf_z, 2)
            w["z_top_mm"] = round(rf_z + float(parapet_h_mm), 2)
            prov["source_type"] = "roof_parapet_wall"
            prov["rf_wall_role"] = "parapet"
            out_pp.append(w)
            continue

        if not info["was_ph"]:
            pg = info["poly"]
            zt_pick: float | None = None
            z_src: str | None = None
            # 优先级 1：上方高标高盖板/梁
            if pg is not None and pg.area > 0.0 and overhead_targets:
                best_oh: tuple[float, float, str] | None = None
                for oz, oz_val, oz_src in overhead_targets:
                    if pg.intersects(oz):
                        ia = pg.intersection(oz).area
                        if ia / pg.area >= 0.35 and (best_oh is None or ia > best_oh[0]):
                            best_oh = (ia, oz_val, oz_src)
                if best_oh is not None:
                    zt_pick, z_src = best_oh[1], best_oh[2]
            # 优先级 2：同房间已有通高墙标高
            if zt_pick is None and info["inherited_z"] is not None:
                zt_pick = float(info["inherited_z"])
                z_src = str(info["inherited_z_src"] or "sibling_penthouse_wall")
            # 优先级 3：邻近已有通高墙标高
            if zt_pick is None and pg is not None:
                near_refs = [
                    (pg.distance(it["poly"]), float(it["inherited_z"]), str(it["inherited_z_src"] or "sibling_penthouse_wall"))
                    for it in infos
                    if it["was_ph"] and it["poly"] is not None and it["inherited_z"] is not None
                ]
                if near_refs:
                    near_refs.sort(key=lambda x: x[0])
                    if near_refs[0][0] <= 2000.0:
                        zt_pick, z_src = near_refs[0][1], near_refs[0][2]
            # 优先级 4：默认机房净高（不低于显式女儿墙顶标高，绝不压成 1100 mm）
            if zt_pick is None:
                base_ph_top = rf_z + float(default_penthouse_h_mm)
                if explicit_parapet_top_z_mm is not None and float(explicit_parapet_top_z_mm) >= base_ph_top:
                    zt_pick = float(explicit_parapet_top_z_mm)
                    z_src = "rf_explicit_parapet_top_elev"
                else:
                    zt_pick = max(base_ph_top, rf_z + float(parapet_h_mm))
                    z_src = "penthouse_default_height"
                    fb = list(w.get("fallback_reasons") or [])
                    if "penthouse_height_default_fallback" not in fb:
                        fb.append("penthouse_height_default_fallback")
                    w["fallback_reasons"] = fb
                    prov["fallback_reasons"] = list(fb)

            w["z_bottom_mm"] = round(rf_z, 2)
            w["z_top_mm"] = round(float(zt_pick), 2)
            prov["source_type"] = "computed_double_line"
            prov["rf_wall_role"] = "penthouse"
            prov["penthouse_reasons"] = list(dict.fromkeys(info["reasons"]))
            if z_src:
                prov["penthouse_z_source"] = z_src
        else:
            # 既有兜底型通高墙不得低于显式女儿墙顶标高
            if (
                explicit_parapet_top_z_mm is not None
                and "penthouse_height_default_fallback" in (w.get("fallback_reasons") or [])
                and float(explicit_parapet_top_z_mm) > float(w.get("z_top_mm") or rf_z)
            ):
                w["z_top_mm"] = round(float(explicit_parapet_top_z_mm), 2)
                prov["penthouse_z_source"] = "rf_explicit_parapet_top_elev"
        out_ph.append(w)

    return out_pp, out_ph


def _extend_rf_columns_to_penthouse_roof(
    rf_cols: list[dict],
    rf_z_mm: float,
    all_slabs: list[dict],
    all_beams: list[dict],
    *,
    all_walls: list[dict] | None = None,
    min_penthouse_clearance_mm: float = 1500.0,
) -> int:
    """将位于出屋面机房盖板/高标高梁/通高机房墙下方的 RF 柱顶延伸至对应盖板底、梁顶或机房墙顶。"""
    if not rf_cols:
        return 0
    min_top_z = float(rf_z_mm) + float(min_penthouse_clearance_mm)
    targets: list[tuple[Polygon, float]] = []
    for sl in all_slabs or ():
        s_src = str((sl.get("provenance") or {}).get("source_type") or "")
        if sl.get("ifc_class") == "IfcRoof" and s_src != "penthouse_high_beam_roof":
            continue
        zt, zb = sl.get("z_top_mm"), sl.get("z_bottom_mm")
        prof = sl.get("profile_mm") or []
        if zt is None or float(zt) <= min_top_z or len(prof) < 3:
            continue
        try:
            sp = Polygon(prof)
            if not sp.is_valid:
                sp = sp.buffer(0)
            if not sp.is_empty:
                tz = float(zb) if (zb is not None and float(zb) > min_top_z) else float(zt)
                targets.append((sp.buffer(500.0, join_style=2), tz))
        except Exception:
            continue
    for bm in all_beams or ():
        zt = bm.get("z_top_mm")
        prof = bm.get("profile_mm") or []
        if zt is None or float(zt) <= min_top_z or len(prof) < 3:
            continue
        try:
            bp = Polygon(prof)
            if not bp.is_valid:
                bp = bp.buffer(0)
            if not bp.is_empty:
                targets.append((bp.buffer(400.0, join_style=2), float(zt)))
        except Exception:
            continue
    for w in all_walls or ():
        if str(w.get("storey_id") or "") != "RF":
            continue
        w_prov = w.get("provenance") or {}
        if (
            w_prov.get("rf_wall_role") == "parapet"
            or str(w_prov.get("source_type") or "") == "roof_parapet_wall"
            or str(w_prov.get("source_detail") or "") == "roof_parapet_wall"
        ):
            continue
        zt = w.get("z_top_mm")
        prof = w.get("profile_mm") or []
        if zt is None or float(zt) <= min_top_z or len(prof) < 3:
            continue
        try:
            wp = Polygon(prof)
            if not wp.is_valid:
                wp = wp.buffer(0)
            if not wp.is_empty:
                targets.append((wp.buffer(400.0, join_style=2), float(zt)))
        except Exception:
            continue
    if not targets:
        return 0

    extended = 0
    for col in rf_cols:
        prof = col.get("profile_mm") or []
        if len(prof) < 3:
            continue
        try:
            cp = Polygon(prof)
            if not cp.is_valid:
                cp = cp.buffer(0)
            if cp.is_empty:
                continue
        except Exception:
            continue
        hits = [tz for zone, tz in targets if zone.intersects(cp)]
        if hits:
            best_zt = max(hits)
            cur_zt = float(col.get("z_top_mm") or rf_z_mm)
            if best_zt > cur_zt + 50.0:
                col["z_top_mm"] = round(best_zt, 2)
                col.setdefault("provenance", {})["rf_col_extended_to_penthouse"] = round(best_zt, 1)
                extended += 1
    return extended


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
    roof_raw_walls: list[dict] = []
    roof_openings: list[dict] = []
    roof_curtains: list[dict] = []
    roof_z_mm: float | None = None
    raw_wall_segs_f1: list[dict] = []
    all_walls: list[dict] = []
    all_columns: list[dict] = []
    all_openings: list[dict] = []
    all_curtains: list[dict] = []
    lineage_edges: list[dict] = []

    for v in views:
        vid = v["view_id"]
        if vid not in frames:
            continue
        if v.get("is_roof") or vid == "RF":
            rf_elev = storey_elev_map.get("RF")
            if rf_elev is not None:
                rf_z = float(rf_elev["z_bottom_mm"])
                rf_top_init = float(rf_elev.get("z_top_mm", rf_z + 1500.0))
                rf_scan_top = max(rf_top_init, rf_z + 3000.0)
                roof_z_mm = rf_z
                rw, _ = detect_walls_in_view(doc_arch, v, frames[vid], z_bottom_mm=rf_z, z_top_mm=rf_scan_top)
                for idx_rw, w in enumerate(rw, start=1):
                    w["element_id"] = f"W-RF-{idx_rw:03d}"
                    w["storey_id"] = "RF"
                    w["storey_name"] = rf_elev["storey_name"]
                rf_dw, rf_cw = detect_openings_in_view(
                    doc_arch, v, frames[vid], rw, rf_z, rf_scan_top, schedule=opening_schedule
                )
                for idx_dw, op in enumerate(rf_dw, start=1):
                    op["element_id"] = f"DW-RF-{idx_dw:03d}"
                    op["storey_id"] = "RF"
                    op["storey_name"] = rf_elev["storey_name"]
                for idx_cw, cw_el in enumerate(rf_cw, start=1):
                    cw_el["element_id"] = f"CW-RF-{idx_cw:03d}"
                    cw_el["storey_id"] = "RF"
                    cw_el["storey_name"] = rf_elev["storey_name"]
                _rebind_opening_hosts(rf_dw, rw)
                rf_cols = detect_columns_in_arch_view(doc_arch, v, frames[vid], rf_z, rf_top_init, include_hatch=False)
                for idx_rc, col in enumerate(rf_cols, start=1):
                    col["element_id"] = f"C-RF-{idx_rc:03d}"
                    col["storey_id"] = "RF"
                    col["storey_name"] = rf_elev["storey_name"]
                columns_by_storey.setdefault("RF", []).extend(rf_cols)
                all_columns.extend(rf_cols)
                roof_raw_walls.extend(rw)
                roof_openings.extend(rf_dw)
                roof_curtains.extend(rf_cw)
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
        split_lineage: list[dict] = []
        voided_walls = apply_openings_to_walls(
            raw_walls, base_dw, b_zb, b_zt, lineage_out=split_lineage
        )
        base_cols = detect_columns_in_arch_view(doc_arch, v, frames[vid], b_zb, b_zt, include_hatch=False)

        expanded = len(target_sids) > 1
        for sid in target_sids:
            elev = storey_elev_map[sid]
            wall_id_map: dict[str, str] = {}
            opening_id_map: dict[str, str] = {}
            cw = _clone_to_storey(voided_walls, "W", sid, elev, b_zb, vid, expanded, id_map_out=wall_id_map)
            cc = _clone_to_storey(base_cols, "C", sid, elev, b_zb, vid, expanded)
            cdw = _clone_to_storey(base_dw, "DW", sid, elev, b_zb, vid, expanded, id_map_out=opening_id_map)
            ccw = _clone_to_storey(base_cw, "CW", sid, elev, b_zb, vid, expanded)
            _remap_storey_clone_relations(
                cw,
                cdw,
                wall_id_map,
                opening_id_map,
                split_lineage=split_lineage,
                storey_id=sid,
                lineage_edges_out=lineage_edges,
            )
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
        "roof_raw_walls": roof_raw_walls,
        "roof_openings": roof_openings,
        "roof_curtains": roof_curtains,
        "roof_z_mm": roof_z_mm,
        "raw_wall_segs_f1": raw_wall_segs_f1,
        "all_walls": all_walls,
        "all_columns": all_columns,
        "all_openings": all_openings,
        "all_curtains": all_curtains,
        "all_stairs": [e for lst in stairs_by_storey.values() for e in lst],
        "all_railings": [e for lst in railings_by_storey.values() for e in lst],
        "lineage_edges": lineage_edges,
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
    arch_frames: dict | None = None,
) -> tuple[
    dict,
    list[dict],
    dict[str, list[dict]],
    dict[str, list[dict]],
    dict[str, list[dict]],
]:
    """阶段二：结构图分幅对齐、跨专业局部重锚定(M2)、补齐标高、识别结构柱/剪力墙、Phase 2 支座分跨平法梁及竖向柱补缺。"""
    struct_info = detect_and_align_struct_views(
        doc_struct, f1_frame, storeys, spec, exclusion_keywords=exclusion_keywords
    )
    reanchored_local_views = (
        reanchor_ambiguous_local_struct_views(
            doc_struct, struct_info, arch_frames, arch_data, storeys
        )
        if arch_frames
        else []
    )
    struct_info["reanchored_local_views"] = reanchored_local_views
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
        "reanchored_local_views": reanchored_local_views,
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


_BASEMENT_STOREY_RE = re.compile(r"^B\d+$", re.IGNORECASE)
_SECRET_KEY_SUBSTRINGS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "authorization",
    "secret",
    "password",
    "bearer",
    "access_token",
)


def _scrub_artifact_secrets(obj):
    """递归脱敏字典键与字符串值（覆盖 DEEPSEEK_API_KEY 等所有已知环境变量密钥）。"""
    if isinstance(obj, dict):
        cleaned = {}
        for k, v in obj.items():
            ks = str(k)
            if any(sub in ks.lower() for sub in _SECRET_KEY_SUBSTRINGS):
                continue
            cleaned[scrub_secrets(ks)] = _scrub_artifact_secrets(v)
        return cleaned
    if isinstance(obj, list):
        return [_scrub_artifact_secrets(item) for item in obj]
    if isinstance(obj, str):
        return scrub_secrets(obj)
    return _scrub_secrets(obj)


def _is_basement_storey(storey_id: str) -> bool:
    return bool(_BASEMENT_STOREY_RE.fullmatch(str(storey_id or "").strip()))


def _safe_elem_polygon(el: dict) -> Polygon | None:
    prof = el.get("profile_mm")
    if not prof or len(prof) < 3:
        return None
    try:
        pg = Polygon(prof)
        if not pg.is_valid:
            pg = pg.buffer(0)
        if pg.is_empty or pg.area <= 0.0:
            return None
        return pg
    except Exception:
        return None


def _build_basement_envelopes(
    main_env: Polygon,
    walls_by_storey: dict[str, list[dict]],
    *,
    wall_margin_mm: float = 2500.0,
    min_area_mm2: float = 15_000_000.0,
) -> dict[str, Polygon]:
    """为地下层（B*）构建融合当层相连地下墙体后的有效包络 b_env。"""
    b_envs: dict[str, Polygon] = {}
    for sid, wlist in walls_by_storey.items():
        if not _is_basement_storey(sid) or not wlist:
            continue
        w_polys: list[Polygon] = []
        for w in wlist:
            pg = _safe_elem_polygon(w)
            if pg is not None:
                w_polys.append(pg.buffer(wall_margin_mm, join_style=2))
        if not w_polys:
            continue
        u = unary_union(w_polys)
        if u.is_empty:
            continue
        parts: list[Polygon] = [main_env]
        geoms = list(u.geoms) if u.geom_type == "MultiPolygon" else [u]
        for g in geoms:
            if g.geom_type != "Polygon" or g.is_empty:
                continue
            filled = Polygon(g.exterior)
            if not filled.is_valid:
                filled = filled.buffer(0)
            if not filled.is_empty and filled.area >= min_area_mm2 and filled.intersects(main_env):
                parts.append(filled)
        if len(parts) > 1:
            merged = unary_union(parts)
            if not merged.is_empty:
                b_envs[sid] = merged
    return b_envs


def _canonical_storey_rank(sid: str) -> tuple[int, float, str]:
    s = str(sid or "").strip().upper()
    m_b = re.fullmatch(r"B(\d+)", s)
    if m_b:
        return (0, -float(int(m_b.group(1))), s)
    m_f = re.fullmatch(r"F(\d+)", s)
    if m_f:
        return (1, float(int(m_f.group(1))), s)
    if s in {"ATTIC", "MEZZ"}:
        return (2, 0.0, s)
    if s in {"RF", "ROOF"}:
        return (3, 0.0, s)
    m_m = re.fullmatch(r"(?:M|PH)(\d*)", s)
    if m_m:
        idx = int(m_m.group(1)) if m_m.group(1) else 1
        return (4, float(idx), s)
    return (5, 0.0, s)


def _build_adjacent_storey_map(
    storey_ids: set[str],
    storey_elev_map: dict[str, dict] | None,
    elem_z_samples: dict[str, list[float]],
) -> dict[str, set[str]]:
    """按标高（全部可解析时）或标准楼层序构造紧邻楼层映射。"""
    sids = sorted(s for s in storey_ids if s)
    z_map: dict[str, float] = {}
    for sid in sids:
        zb_val = None
        if storey_elev_map and sid in storey_elev_map:
            zb_val = storey_elev_map[sid].get("z_bottom_mm")
        if zb_val is not None:
            try:
                z_map[sid] = float(zb_val)
                continue
            except (TypeError, ValueError):
                pass
        zs = elem_z_samples.get(sid)
        if zs:
            zs_sorted = sorted(zs)
            z_map[sid] = zs_sorted[len(zs_sorted) // 2]
    if len(z_map) == len(sids):
        ordered = sorted(sids, key=lambda sid: (z_map[sid], sid))
    else:
        ordered = sorted(sids, key=_canonical_storey_rank)
    adj: dict[str, set[str]] = {s: set() for s in ordered}
    for i, sid in enumerate(ordered):
        if i > 0:
            adj[sid].add(ordered[i - 1])
        if i + 1 < len(ordered):
            adj[sid].add(ordered[i + 1])
    return adj


def _rescue_connected_outside_elements(
    kept_walls_by_storey: dict[str, list[dict]],
    kept_cols_by_storey: dict[str, list[dict]],
    dropped_cols_by_storey: dict[str, list[dict]],
    kept_beams: list[dict],
    dropped_beams: list[dict],
    *,
    has_main_building_only: bool,
    storey_elev_map: dict[str, dict] | None = None,
    col_continuity_tol_mm: float = 100.0,
    struct_connect_tol_mm: float = 200.0,
) -> tuple[dict[str, list[dict]], dict[str, list[dict]], list[dict], list[dict], int]:
    """
    依据结构连续性挽回被包络切掉的柱/梁（仅在 not has_main_building_only 时启用）：
    (a) 柱形心与紧邻楼层已保留柱形心距 <= 100 mm（竖向连续柱）；
    (b) 柱/梁平面多边形与当层已保留主体墙/柱/梁距离 <= 200 mm（物理连接雨棚/门廊/外扩跨）。
    """
    if has_main_building_only:
        return kept_cols_by_storey, dropped_cols_by_storey, kept_beams, dropped_beams, 0

    all_sids: set[str] = set(kept_walls_by_storey) | set(kept_cols_by_storey) | set(dropped_cols_by_storey)
    elem_z_samples: dict[str, list[float]] = {}
    for b in kept_beams + dropped_beams:
        sid = str(b.get("storey_id") or "")
        if sid:
            all_sids.add(sid)
        zb = b.get("z_bottom_mm")
        if sid and zb is not None:
            try:
                elem_z_samples.setdefault(sid, []).append(float(zb))
            except (TypeError, ValueError):
                pass
    for src in (kept_walls_by_storey, kept_cols_by_storey, dropped_cols_by_storey):
        for sid, lst in src.items():
            for el in lst:
                zb = el.get("z_bottom_mm")
                if zb is not None:
                    try:
                        elem_z_samples.setdefault(sid, []).append(float(zb))
                    except (TypeError, ValueError):
                        pass

    adj_map = _build_adjacent_storey_map(all_sids, storey_elev_map, elem_z_samples)

    anchor_polys_by_storey: dict[str, list[Polygon]] = {}
    for sid, wlist in kept_walls_by_storey.items():
        for w in wlist:
            pg = _safe_elem_polygon(w)
            if pg is not None:
                anchor_polys_by_storey.setdefault(sid, []).append(pg)
    for sid, clist in kept_cols_by_storey.items():
        for c in clist:
            pg = _safe_elem_polygon(c)
            if pg is not None:
                anchor_polys_by_storey.setdefault(sid, []).append(pg)
    for b in kept_beams:
        sid = str(b.get("storey_id") or "")
        pg = _safe_elem_polygon(b)
        if sid and pg is not None:
            anchor_polys_by_storey.setdefault(sid, []).append(pg)

    anchor_trees: dict[str, tuple[list[Polygon], STRtree]] = {
        sid: (polys, STRtree(polys))
        for sid, polys in anchor_polys_by_storey.items()
        if polys
    }

    def _connected_to_anchor(sid: str, pg: Polygon) -> bool:
        entry = anchor_trees.get(sid)
        if entry is None:
            return False
        polys, tree = entry
        q = pg.buffer(struct_connect_tol_mm)
        for idx in tree.query(q):
            if pg.distance(polys[int(idx)]) <= struct_connect_tol_mm:
                return True
        return False

    rescued_count = 0
    out_kept_cols: dict[str, list[dict]] = {sid: list(lst) for sid, lst in kept_cols_by_storey.items()}
    remaining_cols_by_storey: dict[str, list[dict]] = {sid: list(lst) for sid, lst in dropped_cols_by_storey.items()}

    # 规则 (a) 优先执行并迭代至不动点：紧邻楼层已保留柱形心距 <= 100 mm
    kept_col_centroids: dict[str, list[Point]] = {}
    for sid, clist in out_kept_cols.items():
        for c in clist:
            pg = _safe_elem_polygon(c)
            if pg is not None:
                kept_col_centroids.setdefault(sid, []).append(pg.centroid)

    while True:
        progress = False
        for sid in sorted(remaining_cols_by_storey):
            dlist = remaining_cols_by_storey[sid]
            if not dlist:
                continue
            adj_sids = adj_map.get(sid) or set()
            adj_pts = [pt for a_sid in adj_sids for pt in (kept_col_centroids.get(a_sid) or ())]
            if not adj_pts:
                continue
            still_dropped: list[dict] = []
            for c in dlist:
                pg = _safe_elem_polygon(c)
                if pg is not None:
                    cen = pg.centroid
                    if any(cen.distance(ap) <= col_continuity_tol_mm for ap in adj_pts):
                        c.setdefault("provenance", {})["envelope_rescued_reason"] = "adjacent_storey_column_continuity"
                        out_kept_cols.setdefault(sid, []).append(c)
                        kept_col_centroids.setdefault(sid, []).append(cen)
                        rescued_count += 1
                        progress = True
                        continue
                still_dropped.append(c)
            remaining_cols_by_storey[sid] = still_dropped
        if not progress:
            break

    # 规则 (b)：与当层初始已保留主体墙/柱/梁距离 <= 200 mm
    out_kept_beams = list(kept_beams)
    out_dropped_beams: list[dict] = []
    for b in dropped_beams:
        sid = str(b.get("storey_id") or "")
        pg = _safe_elem_polygon(b)
        if pg is not None and _connected_to_anchor(sid, pg):
            b.setdefault("provenance", {})["envelope_rescued_reason"] = "connected_to_kept_structure"
            out_kept_beams.append(b)
            rescued_count += 1
        else:
            out_dropped_beams.append(b)

    final_dropped_cols: dict[str, list[dict]] = {}
    for sid, dlist in remaining_cols_by_storey.items():
        rem: list[dict] = []
        for c in dlist:
            pg = _safe_elem_polygon(c)
            if pg is not None and _connected_to_anchor(sid, pg):
                c.setdefault("provenance", {})["envelope_rescued_reason"] = "connected_to_kept_structure"
                out_kept_cols.setdefault(sid, []).append(c)
                rescued_count += 1
            else:
                rem.append(c)
        final_dropped_cols[sid] = rem

    return out_kept_cols, final_dropped_cols, out_kept_beams, out_dropped_beams, rescued_count


def _apply_envelope_and_rebind(
    f1_frame: dict | None,
    arch_data: dict,
    all_beams: list[dict],
    columns_by_storey: dict[str, list[dict]],
    has_main_building_only: bool,
    held_items: list[dict],
    *,
    storey_elev_map: dict[str, dict] | None = None,
) -> tuple[dict, list[dict], dict[str, list[dict]], dict[str, list[dict]], int, int]:
    """阶段三：按主楼包络（地下层融合当层墙体）过滤外围杂构件，挽回结构连续柱/梁并重绑定宿主。"""
    walls_by_storey = arch_data["walls_by_storey"]
    all_walls = arch_data["all_walls"]
    all_openings = arch_data["all_openings"]
    all_curtains = arch_data["all_curtains"]
    all_stairs = arch_data["all_stairs"]
    all_railings = arch_data["all_railings"]
    roof_parapet_walls = arch_data["roof_parapet_walls"]
    roof_raw_walls = arch_data.get("roof_raw_walls") or []
    roof_openings = arch_data.get("roof_openings") or []
    roof_curtains = arch_data.get("roof_curtains") or []
    stairwells_by_storey = arch_data["stairwells_by_storey"]
    env_reason_code = "outside_main_building_restriction" if has_main_building_only else "outside_main_building_envelope"
    envelope_rescued_count = 0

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
        b_envs = (
            {}
            if has_main_building_only
            else _build_basement_envelopes(main_env, walls_by_storey)
        )

        def _partition_with_basement_env(
            elems: list[dict],
            storey_fallback: str | None = None,
        ) -> tuple[list[dict], list[dict]]:
            nonlocal envelope_rescued_count
            if not b_envs or not elems:
                return _partition_elements_by_envelope(elems, main_env)
            kept_list: list[dict] = []
            dropped_list: list[dict] = []
            for el in elems:
                km, _ = _partition_elements_by_envelope([el], main_env)
                if km:
                    kept_list.append(el)
                    continue
                sid = str(storey_fallback if storey_fallback is not None else (el.get("storey_id") or ""))
                b_env = b_envs.get(sid)
                if b_env is not None:
                    kb, _ = _partition_elements_by_envelope([el], b_env)
                    if kb:
                        el.setdefault("provenance", {})["envelope_rescued_reason"] = "basement_wall_envelope"
                        kept_list.append(el)
                        envelope_rescued_count += 1
                        continue
                dropped_list.append(el)
            return kept_list, dropped_list

        new_wbs: dict[str, list[dict]] = {}
        for sid, lst in walls_by_storey.items():
            kw, dw = _partition_with_basement_env(lst, sid)
            new_wbs[sid] = kw
            _hold_dropped(dw)
        walls_by_storey = new_wbs
        all_walls = [w for lst in walls_by_storey.values() for w in lst]

        kept_cbs: dict[str, list[dict]] = {}
        dropped_cbs: dict[str, list[dict]] = {}
        for sid, lst in columns_by_storey.items():
            kc, dc = _partition_with_basement_env(lst, sid)
            kept_cbs[sid] = kc
            dropped_cbs[sid] = dc

        kept_beams, dropped_beams = _partition_with_basement_env(all_beams)

        columns_by_storey, dropped_cbs, all_beams, dropped_beams, rescued_conn = (
            _rescue_connected_outside_elements(
                walls_by_storey,
                kept_cbs,
                dropped_cbs,
                kept_beams,
                dropped_beams,
                has_main_building_only=has_main_building_only,
                storey_elev_map=storey_elev_map,
            )
        )
        envelope_rescued_count += rescued_conn
        for dc in dropped_cbs.values():
            _hold_dropped(dc)
        _hold_dropped(dropped_beams)

        all_stairs, ds = _partition_with_basement_env(all_stairs)
        _hold_dropped(ds)
        all_railings, dr = _partition_with_basement_env(all_railings)
        _hold_dropped(dr)
        all_openings, do = _partition_with_basement_env(all_openings)
        _hold_dropped(do)
        all_curtains, dcw = _partition_with_basement_env(all_curtains)
        _hold_dropped(dcw)
        roof_parapet_walls, dp = _partition_elements_by_envelope(roof_parapet_walls, main_env)
        _hold_dropped(dp)
        roof_raw_walls, drw = _partition_elements_by_envelope(roof_raw_walls, main_env)
        _hold_dropped(drw)
        roof_openings, dro = _partition_elements_by_envelope(roof_openings, main_env)
        _hold_dropped(dro)
        roof_curtains, drc = _partition_elements_by_envelope(roof_curtains, main_env)
        _hold_dropped(drc)
        stairwells_by_storey = {
            sid: [w for w in ws if w.is_valid and b_envs.get(sid, main_env).contains(w.centroid)]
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
        "roof_raw_walls": roof_raw_walls,
        "roof_openings": roof_openings,
        "roof_curtains": roof_curtains,
        "all_walls": all_walls,
        "all_openings": all_openings,
        "all_curtains": all_curtains,
        "all_stairs": all_stairs,
        "all_railings": all_railings,
        "envelope_rescued_count": envelope_rescued_count,
    }
    return updated_arch, all_beams, beams_by_storey, columns_by_storey, rebound_hosts, rebound_rail_hosts


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_telemetry_counters(llm_client) -> dict[str, int]:
    defaults = {
        "relation_calls": 0,
        "vision_calls": 0,
        "table_calls": 0,
        "http_attempts": 0,
    }
    if llm_client is not None and hasattr(llm_client, "telemetry_counters") and callable(llm_client.telemetry_counters):
        snap = llm_client.telemetry_counters()
        if isinstance(snap, dict):
            return {k: int(snap.get(k, 0) or 0) for k in defaults}
    return defaults


def _element_bbox_xyz_mm(el: dict) -> tuple[float, float, float, float, float, float] | None:
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    verts = el.get("vertices_mm")
    if isinstance(verts, list) and verts:
        for v in verts:
            if isinstance(v, (list, tuple)) and len(v) >= 3:
                try:
                    xs.append(float(v[0]))
                    ys.append(float(v[1]))
                    zs.append(float(v[2]))
                except (TypeError, ValueError):
                    continue
    if not xs:
        prof = el.get("void_profile_mm") or el.get("profile_mm")
        if isinstance(prof, list) and prof:
            for pt in prof:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    try:
                        xs.append(float(pt[0]))
                        ys.append(float(pt[1]))
                    except (TypeError, ValueError):
                        continue
        zb = el.get("z_bottom_mm")
        zt = el.get("z_top_mm")
        try:
            if zb is not None and zt is not None:
                zs.extend([float(zb), float(zt)])
        except (TypeError, ValueError):
            pass
    if not xs or not ys or not zs:
        return None
    return (
        round(min(xs), 2),
        round(min(ys), 2),
        round(min(zs), 2),
        round(max(xs), 2),
        round(max(ys), 2),
        round(max(zs), 2),
    )


def _build_evidence_graph_and_host_audit(
    case_id: str,
    sheet_index: dict,
    building_contract: dict,
    exported_elements: list[dict],
    all_elements: list[dict],
    *,
    lineage_edges: list[dict] | None = None,
) -> tuple[EvidenceGraph, dict]:
    graph = EvidenceGraph(project=case_id)
    for v in (sheet_index.get("views") or []):
        if isinstance(v, dict):
            graph.record_view(v)
    for rev in (sheet_index.get("revisions") or []):
        if isinstance(rev, dict):
            graph.record_view({**rev, "view_kind": "revision"})
    for reg in (sheet_index.get("unassigned_regions") or []):
        if isinstance(reg, dict):
            graph.record_view({**reg, "view_kind": "unassigned"})
    for cl in (building_contract.get("clauses") or []):
        if isinstance(cl, dict):
            graph.record_clause(cl)

    obs_by_key: dict[tuple[str, str, tuple[str, ...], str], str] = {}
    for el in (exported_elements or []):
        if not isinstance(el, dict):
            continue
        eid = str(el.get("element_id") or "").strip()
        if not eid:
            continue
        prov = el.get("provenance") if isinstance(el.get("provenance"), dict) else {}
        fe = prov.get("field_evidence") if isinstance(prov.get("field_evidence"), dict) else {}
        field_states = {
            k: {
                "tier": v.get("tier"),
                "status": v.get("status"),
                "source": v.get("source"),
            }
            for k, v in fe.items()
            if isinstance(v, dict)
        }
        bbox_xyz = _element_bbox_xyz_mm(el)
        src_file = str(prov.get("file") or "")
        view_id = str(prov.get("view_id") or el.get("storey_id") or "")
        insert_path = tuple(str(p) for p in (prov.get("insert_path") or []) if p)
        obs_ids_for_el: list[str] = []
        raw_handles = prov.get("handles") or ([prov.get("handle")] if prov.get("handle") else [])
        for raw_h in raw_handles:
            h_str = str(raw_h or "").strip()
            if not h_str:
                continue
            okey = (src_file, view_id, insert_path, h_str)
            oid = obs_by_key.get(okey)
            if oid is None:
                oid = graph.record_observation({
                    "file_id": src_file,
                    "view_id": view_id,
                    "handle": h_str,
                    "insert_path": list(insert_path),
                    "raw_text": prov.get("code") or el.get("code") or prov.get("label"),
                    "value": el.get("width_mm") or el.get("thickness_mm") or el.get("height_mm"),
                    "unit": str(el.get("unit") or "mm"),
                    "crop_bbox_mm": list(bbox_xyz[:4]) if bbox_xyz is not None else None,
                    "category": el.get("category"),
                })
                obs_by_key[okey] = oid
            obs_ids_for_el.append(oid)

        graph.record_instance({
            "element_id": eid,
            "project": case_id,
            "storey_id": el.get("storey_id"),
            "axis_span": el.get("axis_span"),
            "code": el.get("code") or prov.get("code"),
            "host_id": el.get("host_id"),
            "bbox_xyz_mm": list(bbox_xyz) if bbox_xyz is not None else None,
            "category": el.get("category"),
            "field_states": field_states,
            "observation_ids": obs_ids_for_el,
        })
        host_id = str(el.get("host_id") or "").strip()
        if host_id:
            graph.record_relation({
                "src_id": eid,
                "dst_id": host_id,
                "kind": "hosted_by",
                "scope": el.get("storey_id"),
                "support_ids": obs_ids_for_el or list(prov.get("handles") or []),
                "status": "active",
            })
        if el.get("category") == "slab" and prov.get("surface_role"):
            src_detail = str(prov.get("source_detail") or prov.get("source_type") or "")
            if src_detail in (
                "struct_legend_drop_slab",
                "struct_legend_local_thickness",
                "struct_shaded_drop_slab",
                "struct_beam_grid_roof_cap",
            ):
                graph.record_relation({
                    "src_id": eid,
                    "dst_id": str(prov.get("view_id") or el.get("storey_id") or "SLAB_RULE"),
                    "kind": f"slab_elevation_bound:{prov.get('surface_role')}",
                    "scope": el.get("storey_id"),
                    "support_ids": obs_ids_for_el or list(prov.get("handles") or []),
                    "status": "active",
                })

    seen_lineage_keys: set[tuple[str, tuple[str, ...], str]] = set()
    for edge in (lineage_edges or []):
        if not isinstance(edge, dict):
            continue
        old_id = str(edge.get("old_id") or "").strip()
        new_ids = [str(x).strip() for x in (edge.get("new_ids") or []) if str(x).strip()]
        reason = str(edge.get("reason") or "split")
        if not old_id or not new_ids:
            continue
        lkey = (old_id, tuple(new_ids), reason)
        if lkey in seen_lineage_keys:
            continue
        seen_lineage_keys.add(lkey)
        graph.record_lineage(
            old_id,
            new_ids,
            reason=reason,
            handles=list(edge.get("handles") or []),
        )

    host_audit = graph.audit_hosts_readonly(all_elements)
    try:
        from cad2bim.geo.opening_lineage import reconcile_infill as _reconcile_infill

        _, infill_rep = _reconcile_infill(exported_elements)
        host_audit["infill_lineage_audit"] = dict(infill_rep.get("summary") or {})
    except Exception as exc:
        host_audit["infill_lineage_audit"] = {"error": f"{type(exc).__name__}: {exc}"}
    return graph, host_audit


_AXIS_LABEL_SUFFIX_RE = re.compile(r"轴$")
_REV_OPENING_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:MLC|BYC|TLC|LC|GC|TC|MC|BC|SC|PC|JC|YC|AC|C|M|FM)\d{4}[A-Za-z0-9']*(?:\.\d{2})?(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def _is_finite_num(val) -> bool:
    if isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _norm_axis_key(raw) -> str:
    return _AXIS_LABEL_SUFFIX_RE.sub("", str(raw or "").replace(" ", "").replace("\u3000", "").strip().upper())


def _frame_global_axes_mm(frame: dict) -> tuple[dict[str, float], dict[str, float]]:
    gx = {
        _norm_axis_key(k): float(v)
        for k, v in (frame.get("global_x_axes_mm") or {}).items()
        if _is_finite_num(v)
    }
    gy = {
        _norm_axis_key(k): float(v)
        for k, v in (frame.get("global_y_axes_mm") or {}).items()
        if _is_finite_num(v)
    }
    if gx and gy:
        return gx, gy
    t_raw = frame.get("transform_2d")
    v_loc = frame.get("v_axes_dxf_mm") or {}
    h_loc = frame.get("h_axes_dxf_mm") or {}
    if t_raw is None or not (v_loc or h_loc):
        return gx, gy
    try:
        m = np.asarray(t_raw, dtype=float)
        if m.shape != (3, 3) or not np.isfinite(m).all():
            return gx, gy
    except (TypeError, ValueError):
        return gx, gy
    if abs(m[0, 0]) >= abs(m[0, 1]):
        for k, x_loc in v_loc.items():
            if _is_finite_num(x_loc):
                gx[_norm_axis_key(k)] = float(m[0, 0] * float(x_loc) + m[0, 2])
        for k, y_loc in h_loc.items():
            if _is_finite_num(y_loc):
                gy[_norm_axis_key(k)] = float(m[1, 1] * float(y_loc) + m[1, 2])
    else:
        for k, y_loc in h_loc.items():
            if _is_finite_num(y_loc):
                gx[_norm_axis_key(k)] = float(m[0, 1] * float(y_loc) + m[0, 2])
        for k, x_loc in v_loc.items():
            if _is_finite_num(x_loc):
                gy[_norm_axis_key(k)] = float(m[1, 0] * float(x_loc) + m[1, 2])
    return gx, gy


def _resolve_revision_axis_bbox(
    rev: dict,
    frames: dict[str, dict],
    *,
    pad_mm: float = 500.0,
) -> list[float] | None:
    """Resolve `rev['axis_span']` into global `[x0, y0, x1, y1]` mm via aligned `frames`."""
    if not isinstance(rev, dict) or not isinstance(frames, dict) or not frames:
        return None
    existing = rev.get("axis_bbox_xy_mm")
    if isinstance(existing, (list, tuple)) and len(existing) == 4 and all(_is_finite_num(v) for v in existing):
        ex0, ey0, ex1, ey1 = (float(v) for v in existing)
        if ex0 < ex1 and ey0 < ey1:
            return [round(ex0, 2), round(ey0, 2), round(ex1, 2), round(ey1, 2)]
        return None
    span = rev.get("axis_span")
    if not isinstance(span, dict) or not span:
        return None
    letter_axes = [_norm_axis_key(a) for a in (span.get("letter_axes") or []) if str(a).strip()]
    number_range = [_norm_axis_key(a) for a in (span.get("number_range") or []) if str(a).strip()]
    if not letter_axes or not number_range:
        return None

    scope_floors = [str(f).strip().upper() for f in (rev.get("scope_floors") or []) if str(f).strip()]
    retains_raw = list(rev.get("retains_floors") or [])
    if isinstance(rev.get("retains_scope"), dict):
        retains_raw.extend(rev["retains_scope"].get("floors") or [])
    retains_set = {str(f).strip().upper() for f in retains_raw if str(f).strip()}
    candidate_keys = [f for f in scope_floors if f not in retains_set]
    candidate_keys.extend(k for k in ("F1",) if k not in candidate_keys)
    candidate_keys.extend(k for k in frames.keys() if k not in candidate_keys)

    for fk in candidate_keys:
        frame = frames.get(fk)
        if not isinstance(frame, dict):
            continue
        gx, gy = _frame_global_axes_mm(frame)
        if not gx or not gy:
            continue
        let_in_y = [gy[a] for a in letter_axes if a in gy]
        num_in_x = [gx[a] for a in number_range if a in gx]
        let_in_x = [gx[a] for a in letter_axes if a in gx]
        num_in_y = [gy[a] for a in number_range if a in gy]

        x_vals: list[float] | None = None
        y_vals: list[float] | None = None
        if len(let_in_y) == len(letter_axes) and len(num_in_x) == len(number_range):
            x_vals, y_vals = num_in_x, let_in_y
        elif len(let_in_x) == len(letter_axes) and len(num_in_y) == len(number_range):
            x_vals, y_vals = let_in_x, num_in_y
        if x_vals is None or y_vals is None:
            continue

        x0, x1 = min(x_vals), max(x_vals)
        y0, y1 = min(y_vals), max(y_vals)
        if abs(x1 - x0) < 1e-6:
            x0 -= pad_mm
            x1 += pad_mm
        if abs(y1 - y0) < 1e-6:
            y0 -= pad_mm
            y1 += pad_mm
        if x0 < x1 and y0 < y1:
            return [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]
    return None


def _extract_revision_target_codes(rev: dict) -> list[str]:
    texts: list[str] = []
    if rev.get("title"):
        texts.append(str(rev["title"]))
    rep_scope = rev.get("replaces_scope")
    if isinstance(rep_scope, dict) and rep_scope.get("raw"):
        texts.append(str(rep_scope["raw"]))
    for t in (rev.get("texts_sample") or []):
        if t:
            texts.append(str(t))
    codes: list[str] = []
    seen: set[str] = set()
    for txt in texts:
        for m in _REV_OPENING_CODE_RE.finditer(txt):
            tok = m.group(0).upper()
            if tok not in seen:
                seen.add(tok)
                codes.append(tok)
    return codes


def _prepare_revision_scopes_for_ledger(raw_revisions: list[dict] | None, frames: dict[str, dict]) -> list[dict]:
    """Return a copy of `raw_revisions` enriched with resolved `axis_bbox_xy_mm` and `target_codes`."""
    out: list[dict] = []
    for rev in raw_revisions or []:
        if not isinstance(rev, dict):
            continue
        rc = dict(rev)
        if rc.get("axis_bbox_xy_mm") is None:
            resolved_bbox = _resolve_revision_axis_bbox(rc, frames)
            if resolved_bbox is not None:
                rc["axis_bbox_xy_mm"] = resolved_bbox
        if rc.get("target_codes") is None:
            extracted_codes = _extract_revision_target_codes(rc)
            if extracted_codes:
                rc["target_codes"] = extracted_codes
        out.append(rc)
    return out


_REV_HEADER_FLOOR_RE = re.compile(
    r"(?:(?:地下)?([一二三四五六七八九十两首\d]+)\s*层|(?<![A-Za-z0-9])(B\d+|F\d+|\d+F)(?![A-Za-z0-9]))",
    re.IGNORECASE,
)
_REV_CN_FLOOR_NUM = {
    "首": 1, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}
_REV_SCHED_DIM_RE = re.compile(r"\d{3,4}\s*[×xX\*]\s*\d{3,4}")


_REV_MULTI_FLOOR_RANGE_RE = re.compile(
    r"[一二三四五六七八九十两首\d]+\s*(?:至|～|~|、|及)\s*[一二三四五六七八九十两首\d]+\s*层"
)


def _extract_single_storey_id_from_header(text: str) -> str | None:
    s = str(text or "").strip()
    if not s or len(s) > 48:
        return None
    if _REV_MULTI_FLOOR_RANGE_RE.search(s):
        return None
    hits: set[str] = set()
    for m in _REV_HEADER_FLOOR_RE.finditer(s):
        g1, g2 = m.group(1), m.group(2)
        if g1:
            is_ug = "地下" in s[max(0, m.start() - 3):m.start() + 2]
            if g1.isdigit():
                num = int(g1)
            else:
                num = _REV_CN_FLOOR_NUM.get(g1, 0)
            if 1 <= num <= 50:
                hits.add(f"B{num}" if is_ug else f"F{num}")
        elif g2:
            gu = g2.upper()
            if gu.endswith("F") and gu[:-1].isdigit():
                hits.add(f"F{int(gu[:-1])}")
            else:
                hits.add(gu)
    return next(iter(hits)) if len(hits) == 1 else None


def _localize_revision_detail_sub_bbox(
    doc,
    rev_bbox_mm: list[float],
    storey_id: str,
    opening_code: str = "",
) -> list[float]:
    """
    When a revision sheet contains multiple side-by-side storey detail nodes, narrow the
    detail crop to the specific horizontal column matching `(storey_id, opening_code)` so
    duplicate tokens from other floors do not pollute numeric-chain validation or slow VLM.
    """
    if doc is None or not (isinstance(rev_bbox_mm, (list, tuple)) and len(rev_bbox_mm) == 4):
        return list(rev_bbox_mm)
    rx0, ry0, rx1, ry1 = (float(v) for v in rev_bbox_mm)
    sid_up = str(storey_id or "").strip().upper()
    code_up = str(opening_code or "").strip().upper()
    if not sid_up:
        return [rx0, ry0, rx1, ry1]

    try:
        from cad2bim.views.dxf_utils import get_text_anchor_xy, get_text_content
        texts_in_rev: list[tuple[float, float, str]] = []
        for ent in doc.modelspace().query("TEXT MTEXT"):
            tx, ty = get_text_anchor_xy(ent)
            if rx0 <= tx <= rx1 and ry0 <= ty <= ry1:
                txt = get_text_content(ent)
                if txt:
                    texts_in_rev.append((float(tx), float(ty), txt))
    except Exception:
        return [rx0, ry0, rx1, ry1]

    # Collect short single-storey node headers (preferring those with axis/code/node cues)
    headers: list[tuple[float, float, str, str]] = []
    for tx, ty, txt in texts_in_rev:
        if len(txt) > 48:
            continue
        hs = _extract_single_storey_id_from_header(txt)
        if not hs:
            continue
        if any(k in txt for k in ("轴", "节点", "樘", "C", "M", "窗", "门", "详图")):
            headers.append((tx, ty, hs, txt))

    if len(headers) < 2:
        return [rx0, ry0, rx1, ry1]

    # Group headers into horizontal rows (|dy| <= 1500 mm, horizontal spacing >= 2500 mm)
    headers.sort(key=lambda h: (-h[1], h[0]))
    rows: list[list[tuple[float, float, str, str]]] = []
    for h in headers:
        placed = False
        for r in rows:
            if abs(h[1] - r[0][1]) <= 1500.0 and all(abs(h[0] - prev[0]) >= 2500.0 for prev in r):
                r.append(h)
                placed = True
                break
        if not placed:
            rows.append([h])

    for r in rows:
        if len(r) < 2:
            continue
        r.sort(key=lambda h: h[0])
        matched_indices = [
            i for i, h in enumerate(r)
            if h[2] == sid_up and (not code_up or code_up in h[3].upper() or not _REV_OPENING_CODE_RE.search(h[3]))
        ]
        if len(matched_indices) != 1:
            continue
        idx = matched_indices[0]
        hx, hy = r[idx][0], r[idx][1]
        col_steps = [r[k + 1][0] - r[k][0] for k in range(len(r) - 1)]
        med_col = float(np.median(col_steps)) if col_steps else 6000.0
        headers_left_aligned = (r[0][0] - rx0) < 0.35 * med_col
        if headers_left_aligned:
            pad_l = min(500.0, max(200.0, 0.08 * med_col))
            cx0 = max(rx0, hx - pad_l) if idx > 0 else rx0
            cx1 = min(rx1, r[idx + 1][0] - pad_l) if idx + 1 < len(r) else min(rx1, hx + med_col)
        else:
            cx0 = max(rx0, 0.5 * (r[idx - 1][0] + hx)) if idx > 0 else max(rx0, hx - 0.5 * med_col)
            cx1 = min(rx1, 0.5 * (hx + r[idx + 1][0])) if idx + 1 < len(r) else min(rx1, hx + 0.5 * med_col)
        # Vertical bottom divider: highest sheet-wide scope/note/table header strictly below the detail row
        lower_dividers = [
            ty for tx, ty, txt in texts_in_rev
            if ty < hy - 2500.0
            and any(k in txt for k in ("替代范围", "修订范围", "设计说明", "注：", "附注", "修订表"))
        ]
        cy0 = max(ry0, max(lower_dividers) + 250.0) if lower_dividers else max(ry0, hy - med_col * 1.1)
        cy1 = min(ry1, hy + 650.0)
        if cx1 - cx0 >= 2000.0 and cy1 - cy0 >= 2000.0:
            return [round(cx0, 2), round(cy0, 2), round(cx1, 2), round(cy1, 2)]

    return [rx0, ry0, rx1, ry1]


def _extract_revision_table_row_tokens(
    doc,
    rev_bbox_mm: list[float],
    opening_code: str,
) -> list[dict]:
    """Find revision-local schedule row tokens (e.g. `C1528B` + `1500×2800`) inside `rev_bbox_mm`."""
    code_up = str(opening_code or "").strip().upper()
    if doc is None or not code_up or not (isinstance(rev_bbox_mm, (list, tuple)) and len(rev_bbox_mm) == 4):
        return []
    rx0, ry0, rx1, ry1 = (float(v) for v in rev_bbox_mm)
    try:
        from cad2bim.views.dxf_utils import get_effective_handle, get_text_anchor_xy, get_text_content
        row_items: list[tuple[float, float, str, str]] = []
        for ent in doc.modelspace().query("TEXT MTEXT"):
            tx, ty = get_text_anchor_xy(ent)
            if rx0 <= tx <= rx1 and ry0 <= ty <= ry1:
                txt = get_text_content(ent)
                hdl = get_effective_handle(ent) or ""
                if txt and hdl:
                    row_items.append((float(tx), float(ty), hdl, txt))
    except Exception:
        return []

    code_rows = [it for it in row_items if it[3].strip().upper() == code_up]
    for cx, cy, ch, ct in code_rows:
        same_y = [
            it for it in row_items
            if abs(it[1] - cy) <= 220.0 and it[0] >= cx - 500.0 and it[0] <= cx + 8000.0
        ]
        if any(_REV_SCHED_DIM_RE.search(it[3]) for it in same_y):
            same_y.sort(key=lambda it: it[0])
            return [{"handle": it[2], "text": it[3]} for it in same_y]
    return []


def _find_unique_beam_above_window(
    elements: list[dict],
    win: dict,
    *,
    new_z_top_mm: float,
    target_soffit_mm: float | None = None,
) -> str | None:
    """Locate the single overlapping beam directly above `win` (returns None if 0 or ambiguous)."""
    w_prof = win.get("void_profile_mm") or win.get("profile_mm")
    if not w_prof or len(w_prof) < 3:
        return None
    try:
        w_poly = Polygon(w_prof).buffer(150.0)
        if not w_poly.is_valid or w_poly.is_empty:
            return None
    except Exception:
        return None

    ref_z = float(target_soffit_mm) if target_soffit_mm is not None else float(new_z_top_mm)
    cands: list[tuple[float, str]] = []
    for el in elements or []:
        if not isinstance(el, dict) or str(el.get("category") or "").lower() != "beam":
            continue
        if str(el.get("geometry_type") or "").strip().lower() == "triangulated_mesh":
            continue
        b_id = str(el.get("element_id") or "").strip()
        b_zb = el.get("z_bottom_mm")
        b_zt = el.get("z_top_mm")
        if not b_id or not (_is_finite_num(b_zb) and _is_finite_num(b_zt)):
            continue
        zb_f, zt_f = float(b_zb), float(b_zt)
        if zt_f <= ref_z + 150.0:
            continue
        if abs(zb_f - ref_z) > 1200.0:
            continue
        b_prof = el.get("profile_mm")
        if not b_prof or len(b_prof) < 3:
            continue
        try:
            b_poly = Polygon(b_prof)
            if not b_poly.is_valid or b_poly.is_empty or not b_poly.intersects(w_poly):
                continue
            inter_area = float(b_poly.intersection(w_poly).area)
            if inter_area < 20000.0:
                continue
        except Exception:
            continue
        cands.append((abs(zb_f - ref_z), b_id))

    if len(cands) == 1:
        return cands[0][1]
    return None


def _apply_verified_vision_commits(
    all_elements: list[dict],
    vision_reviews: list[dict],
    storeys: list[dict],
    case_ctx: dict,
    *,
    ai_commit_policy: str,
) -> list[dict]:
    """
    Commit verified dual-view vision bindings ONLY when `ai_commit_policy == "commit"`.
    In `off` / `shadow` modes this is a strict no-op (zero geometry mutation).
    Each commit runs through `apply_revision_packet_trial` with atomic rollback on clash/error.
    """
    if ai_commit_policy != "commit" or not vision_reviews:
        return all_elements
    cur = all_elements
    for cap in vision_reviews:
        if not isinstance(cap, dict) or cap.get("status") != "shadow_match":
            continue
        vals = cap.get("verified_values")
        target_id = str(cap.get("target_element_id") or "").strip()
        if not isinstance(vals, dict) or not target_id:
            continue
        win = next((e for e in cur if isinstance(e, dict) and str(e.get("element_id") or "") == target_id), None)
        if win is None:
            continue
        beam_id = _find_unique_beam_above_window(
            cur,
            win,
            new_z_top_mm=float(vals["z_top_mm"]),
            target_soffit_mm=vals.get("beam_soffit_mm"),
        )
        if vals.get("beam_soffit_mm") is not None and not beam_id:
            cap["commit_rollback_reason"] = "beam_above_window_not_unique"
            continue
        binding = {
            "revision_id": cap.get("revision_id") or cap.get("packet_id"),
            "target_element_id": target_id,
            "sill_mm": vals["sill_mm"],
            "z_bottom_mm": vals["z_bottom_mm"],
            "z_top_mm": vals["z_top_mm"],
            "beam_id": beam_id,
            "beam_soffit_mm": vals.get("beam_soffit_mm"),
            "gap_mm": vals.get("gap_mm"),
            "tolerance_mm": 2.0,
            "evidence_ids": list(vals.get("evidence_ids") or []),
            "require_host_verified": True,
        }
        ok, rb_reason, nxt, rb_info = apply_revision_packet_trial(cur, binding, storeys, case_ctx=case_ctx)
        if ok and rb_info.get("evidence_sufficient") is True:
            cur = nxt
            cap["committed"] = True
            cap["commit_info"] = rb_info
        else:
            cap["committed"] = False
            cap["commit_rollback_reason"] = rb_reason or "evidence_not_sufficient"
    return cur


def _format_unit_note_text(units_declared: dict | None) -> str:
    if not isinstance(units_declared, dict) or not units_declared:
        return ""
    unit_zh = {"m": "米", "mm": "毫米", "cm": "厘米", "米": "米", "毫米": "毫米", "厘米": "厘米"}
    e_raw = str(units_declared.get("elevation") or "").strip().lower()
    d_raw = str(units_declared.get("dimension") or "").strip().lower()
    e_u = unit_zh.get(e_raw, e_raw)
    d_u = unit_zh.get(d_raw, d_raw)
    if e_u and d_u:
        return f"标高以{e_u}计，其余尺寸以{d_u}计"
    if e_u:
        return f"标高以{e_u}计"
    if d_u:
        return f"其余尺寸以{d_u}计"
    return ""


def _build_schedule_row_tokens(el: dict, opening_schedule: dict | None) -> list[dict]:
    if not isinstance(opening_schedule, dict) or not opening_schedule:
        return []
    prov = el.get("provenance") if isinstance(el.get("provenance"), dict) else {}
    raw_code = str(el.get("code") or prov.get("code") or "").strip().upper()
    norm_code = raw_code.replace(" ", "").replace("\u3000", "")
    if not norm_code:
        return []
    entry = opening_schedule.get(norm_code) or opening_schedule.get(norm_code.split(".")[0])
    if not isinstance(entry, dict):
        return []
    s_handle = str(entry.get("handle") or f"SCHED-{norm_code}")
    w_mm = entry.get("width_mm")
    h_mm = entry.get("height_mm")
    parts: list[str] = [str(entry.get("code") or norm_code)]
    if _is_finite_num(w_mm) and _is_finite_num(h_mm):
        wf, hf = float(w_mm), float(h_mm)
        ws = f"{int(round(wf))}" if abs(wf - round(wf)) < 1e-3 else f"{wf:g}"
        hs = f"{int(round(hf))}" if abs(hf - round(hf)) < 1e-3 else f"{hf:g}"
        parts.append(f"{ws}x{hs}mm")
    if _is_finite_num(entry.get("sill_mm")):
        sf = float(entry["sill_mm"])
        ss = f"{int(round(sf))}" if abs(sf - round(sf)) < 1e-3 else f"{sf:g}"
        parts.append(f"窗台{ss}mm")
    return [{"handle": s_handle, "text": " ".join(parts)}]


def _run_dual_view_shadow_reviews(
    llm_client,
    doc_arch,
    sheet_index: dict,
    agent_conflicts: list[dict],
    all_elements: list[dict],
    views: list[dict],
    frames: dict[str, dict],
    *,
    ai_mode: str,
    ai_commit_policy: str = "off",
    doc_struct=None,
    opening_schedule: dict | None = None,
    max_reviews: int = 8,
    budget_s: float = 90.0,
    max_visual_rechecks: int = 0,
) -> list[dict]:
    """Optional shadow-only dual-view visual reviews (`committed=False`, never mutates geometry)."""
    if ai_mode != "openai_compatible" or ai_commit_policy == "off" or llm_client is None:
        return []
    max_n = max(0, int(max_reviews))
    if max_n == 0:
        return []

    all_revs: list[dict] = []
    revs_by_id: dict[str, list[dict]] = {}
    revs_by_view_id: dict[str, dict] = {}
    for rev in (sheet_index.get("revisions") or []):
        if not isinstance(rev, dict):
            continue
        all_revs.append(rev)
        vid = str(rev.get("view_id") or "").strip()
        if vid:
            revs_by_view_id[vid] = rev
        rid = str(rev.get("revision_id") or "").strip()
        if rid:
            revs_by_id.setdefault(rid, []).append(rev)
    if not all_revs:
        return []

    elems_by_id = {
        str(el["element_id"]): el
        for el in (all_elements or [])
        if isinstance(el, dict) and el.get("element_id")
    }
    frames_by_storey: dict[str, dict] = dict(frames or {})
    for v in (views or []):
        vid = v.get("view_id")
        if vid in frames:
            for sid in v.get("storey_ids") or []:
                frames_by_storey.setdefault(str(sid), frames[vid])

    reviews: list[dict] = []
    t_start = time.monotonic()
    for cf in (agent_conflicts or []):
        if len(reviews) >= max_n:
            break
        if budget_s is not None and (time.monotonic() - t_start) >= float(budget_s):
            break
        if not isinstance(cf, dict) or cf.get("code") != "REVISION_SCOPE_REVIEW":
            continue
        details = cf.get("details") if isinstance(cf.get("details"), dict) else {}
        eids = cf.get("element_ids") or []
        if not eids:
            continue
        el = elems_by_id.get(str(eids[0]))
        if not el:
            continue
        sid = str(el.get("storey_id") or "")
        sid_up = sid.strip().upper()
        view_id_ref = str(details.get("view_id") or "").strip()
        rev_id = str(details.get("revision_id") or cf.get("revision_id") or "").strip()
        rev: dict | None = None
        if view_id_ref and view_id_ref in revs_by_view_id:
            rev = revs_by_view_id[view_id_ref]
        elif rev_id and rev_id in revs_by_id:
            cands = revs_by_id[rev_id]
            rev = next(
                (
                    r for r in cands
                    if sid_up
                    and sid_up in {str(f).strip().upper() for f in (r.get("scope_floors") or [])}
                    and isinstance(r.get("bbox_mm"), (list, tuple))
                    and len(r["bbox_mm"]) == 4
                ),
                next(
                    (r for r in cands if isinstance(r.get("bbox_mm"), (list, tuple)) and len(r["bbox_mm"]) == 4),
                    cands[0],
                ),
            )
        elif not rev_id:
            rev = next(
                (
                    r for r in all_revs
                    if not r.get("revision_id")
                    and isinstance(r.get("bbox_mm"), (list, tuple))
                    and len(r["bbox_mm"]) == 4
                ),
                None,
            )
        if not rev:
            continue
        detail_bbox = rev.get("bbox_mm")
        if not (isinstance(detail_bbox, (list, tuple)) and len(detail_bbox) == 4):
            continue
        frame = frames_by_storey.get(sid)
        if not isinstance(frame, dict) or frame.get("transform_2d") is None:
            continue
        bbox_xyz = _element_bbox_xyz_mm(el)
        if bbox_xyz is None:
            continue
        pad = 1500.0
        plan_bbox_mm = [
            bbox_xyz[0] - pad,
            bbox_xyz[1] - pad,
            bbox_xyz[3] + pad,
            bbox_xyz[4] + pad,
        ]
        outline_mm = el.get("void_profile_mm") or el.get("profile_mm") or []
        detail_doc = doc_struct if (rev.get("source_file") == "structure.dxf" and doc_struct is not None) else doc_arch
        prov = el.get("provenance") if isinstance(el.get("provenance"), dict) else {}
        op_code_str = str(el.get("code") or prov.get("code") or "").strip()
        sub_detail_bbox = _localize_revision_detail_sub_bbox(
            detail_doc, list(detail_bbox), sid, op_code_str
        )
        try:
            t_mat = np.asarray(frame["transform_2d"], dtype=float)
            if t_mat.shape != (3, 3) or not np.isfinite(t_mat).all():
                continue
            global_to_local_mat = np.linalg.inv(t_mat)
            if detail_doc is doc_arch:
                pair = render_view_pair_pngs(
                    doc_arch,
                    plan_bbox_mm=plan_bbox_mm,
                    target_outline_mm=outline_mm,
                    detail_bbox_mm=list(sub_detail_bbox),
                    global_to_local_mat=global_to_local_mat,
                )
                if not pair.get("rendered"):
                    continue
                plan_png = pair["plan_png"]
                detail_png = pair["detail_png"]
                plan_tokens = pair.get("plan_tokens") or []
                detail_tokens = pair.get("detail_tokens") or []
            else:
                plan_pair = render_view_pair_pngs(
                    doc_arch,
                    plan_bbox_mm=plan_bbox_mm,
                    target_outline_mm=outline_mm,
                    detail_bbox_mm=plan_bbox_mm,
                    global_to_local_mat=global_to_local_mat,
                )
                detail_pair = render_view_pair_pngs(
                    detail_doc,
                    plan_bbox_mm=list(sub_detail_bbox),
                    target_outline_mm=outline_mm,
                    detail_bbox_mm=list(sub_detail_bbox),
                    global_to_local_mat=global_to_local_mat,
                )
                if not plan_pair.get("rendered") or not detail_pair.get("rendered"):
                    continue
                plan_png = plan_pair["plan_png"]
                detail_png = detail_pair["detail_png"]
                plan_tokens = plan_pair.get("plan_tokens") or []
                detail_tokens = detail_pair.get("detail_tokens") or []

            handles = prov.get("handles") or []
            matched_plan_mark = next(
                (
                    {"handle": str(t.get("handle") or ""), "text": str(t.get("text") or "")}
                    for t in plan_tokens
                    if op_code_str and str(t.get("text") or "").strip().upper() == op_code_str.upper() and t.get("handle")
                ),
                None,
            )
            plan_mark_obj = matched_plan_mark or {
                "handle": str(handles[0]) if handles else "",
                "text": op_code_str,
            }
            rev_sched_tokens = _extract_revision_table_row_tokens(detail_doc, list(detail_bbox), op_code_str)
            sched_row = rev_sched_tokens or _build_schedule_row_tokens(el, opening_schedule)
            unit_text = _format_unit_note_text(rev.get("units_declared"))
            packet_rev_key = rev_id or str(rev.get("view_id") or "REV")
            packet = {
                "packet_id": f"{packet_rev_key}_{el['element_id']}",
                "scope": {
                    "storey_id": sid,
                    "revision_id": rev.get("revision_id"),
                    "axis_span": rev.get("axis_span") or {},
                },
                "plan_mark": plan_mark_obj,
                "plan_outline": str(handles[0]) if handles else "",
                "plan_tokens": [
                    {"handle": t.get("handle"), "text": t.get("text")}
                    for t in plan_tokens
                ],
                "detail_tokens": [
                    {"handle": t.get("handle"), "text": t.get("text")}
                    for t in detail_tokens
                ],
                "unit_note": (
                    {"handle": f"UNIT-{packet_rev_key}", "text": unit_text}
                    if unit_text
                    else None
                ),
                "schedule_row": sched_row,
                "revision_clauses": list(rev.get("texts_sample") or [])[:8],
            }
            capsule = review_view_packet(
                llm_client,
                packet,
                plan_png=plan_png,
                detail_png=detail_png,
                timeout_s=45.0,
            )
            capsule["target_element_id"] = str(el["element_id"])
            capsule["revision_id"] = rev.get("revision_id")
            capsule["detail_sub_bbox_mm"] = list(sub_detail_bbox)
            capsule["d1_status"] = capsule.get("status")
            capsule["rounds_executed"] = 1
            capsule["round_history"] = [{"round": 1, "status": capsule.get("status"), "dpi": 160}]
            if capsule.get("status") == "shadow_match":
                verified_vals = extract_verified_binding_values(packet, capsule.get("bindings") or {})
                if verified_vals is not None:
                    capsule["verified_values"] = verified_vals
            # Stage V2 Multi-Round Targeted Requery (D2): when Round 1 returns `requery` and budget allows,
            # re-render detail crop with expanded bbox (+25%) + higher DPI (220) for up to `max_visual_rechecks` (<=2) rounds.
            eff_rechecks = max(0, min(2, int(max_visual_rechecks)))
            for rc_idx in range(1, eff_rechecks + 1):
                if capsule.get("status") not in {"requery", "missing_visual_reply"}:
                    break
                if budget_s is not None and (time.monotonic() - t_start) >= float(budget_s):
                    break
                dx_span = max(1000.0, float(sub_detail_bbox[2]) - float(sub_detail_bbox[0]))
                dy_span = max(1000.0, float(sub_detail_bbox[3]) - float(sub_detail_bbox[1]))
                expand_f = 0.25 * rc_idx
                exp_detail_bbox = [
                    float(sub_detail_bbox[0]) - dx_span * expand_f,
                    float(sub_detail_bbox[1]) - dy_span * expand_f,
                    float(sub_detail_bbox[2]) + dx_span * expand_f,
                    float(sub_detail_bbox[3]) + dy_span * expand_f,
                ]
                re_dpi = 200 + 20 * rc_idx
                if detail_doc is doc_arch:
                    re_pair = render_view_pair_pngs(
                        doc_arch,
                        plan_bbox_mm=plan_bbox_mm,
                        target_outline_mm=outline_mm,
                        detail_bbox_mm=exp_detail_bbox,
                        global_to_local_mat=global_to_local_mat,
                        dpi=re_dpi,
                    )
                    if not re_pair.get("rendered"):
                        break
                    re_plan_png = re_pair["plan_png"]
                    re_detail_png = re_pair["detail_png"]
                    re_detail_tokens = re_pair.get("detail_tokens") or detail_tokens
                else:
                    re_detail_pair = render_view_pair_pngs(
                        detail_doc,
                        plan_bbox_mm=exp_detail_bbox,
                        target_outline_mm=outline_mm,
                        detail_bbox_mm=exp_detail_bbox,
                        global_to_local_mat=global_to_local_mat,
                        dpi=re_dpi,
                    )
                    if not re_detail_pair.get("rendered"):
                        break
                    re_plan_png = plan_png
                    re_detail_png = re_detail_pair["detail_png"]
                    re_detail_tokens = re_detail_pair.get("detail_tokens") or detail_tokens
                re_packet = {
                    **packet,
                    "detail_tokens": [
                        {"handle": t.get("handle"), "text": t.get("text")}
                        for t in re_detail_tokens
                    ],
                }
                re_cap = review_view_packet(
                    llm_client,
                    re_packet,
                    plan_png=re_plan_png,
                    detail_png=re_detail_png,
                    timeout_s=45.0,
                )
                capsule["rounds_executed"] = 1 + rc_idx
                capsule["round_history"].append({
                    "round": 1 + rc_idx,
                    "status": re_cap.get("status"),
                    "dpi": re_dpi,
                    "expanded_bbox": [round(v, 1) for v in exp_detail_bbox],
                })
                if re_cap.get("status") == "shadow_match":
                    re_vals = extract_verified_binding_values(re_packet, re_cap.get("bindings") or {})
                    if re_vals is not None:
                        capsule["status"] = "shadow_match"
                        capsule["bindings"] = re_cap.get("bindings") or {}
                        capsule["verified_values"] = re_vals
                        capsule["images_sha256"] = re_cap.get("images_sha256")
                        capsule["latency_ms"] = (capsule.get("latency_ms") or 0.0) + (re_cap.get("latency_ms") or 0.0)
                        break
                elif re_cap.get("status") != "requery":
                    # Stop immediately if no longer requery (e.g. abstain / reject_evidence)
                    break

            d1_s = capsule.get("d1_status")
            dn_s = capsule.get("status")
            if d1_s == "shadow_match" and dn_s == "shadow_match":
                capsule["transition_quadrant"] = "kept_verified"
            elif d1_s != "shadow_match" and dn_s == "shadow_match":
                capsule["transition_quadrant"] = "unresolved_to_resolved"
            elif d1_s == "shadow_match" and dn_s != "shadow_match":
                capsule["transition_quadrant"] = "right_to_wrong"
            else:
                capsule["transition_quadrant"] = "unresolved_to_unresolved"
            reviews.append(capsule)
        except (np.linalg.LinAlgError, ValueError, KeyError, TypeError):
            continue
    return reviews


def _write_jsonl(path: Path, records: list[dict]) -> None:
    """Write UTF-8 JSONL audit file atomically via temp file + `os.replace` with secret scrubbing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(_scrub_artifact_secrets(rec), ensure_ascii=False)
        for rec in (records or [])
    ]
    text = ("\n".join(lines) + "\n") if lines else ""
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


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
    wall_opening_mode: str = "elevation_extrusion",
    consolidate_walls: bool = True,
    max_visual_rechecks: int = 0,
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
    if wall_opening_mode not in VALID_WALL_OPENING_MODES:
        raise ValueError(
            f"不支持的墙洞口导出模式: {wall_opening_mode!r}，仅允许 {sorted(VALID_WALL_OPENING_MODES)}"
        )
    enable_live_ai = ai_mode == "openai_compatible" and ai_commit_policy != "off"
    effective_ai_mode = "openai_compatible" if enable_live_ai else "offline_deterministic"
    llm_client = (
        MultiProviderClient(mode="openai_compatible", allow_image_fallback=False)
        if enable_live_ai
        else None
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
            arch_frames=frames,
        )
    )
    arch_sha256 = _sha256_file(inputs["arch_dxf"])
    struct_sha256 = _sha256_file(inputs["struct_dxf"])
    known_bboxes = [
        list(v["bbox_mm"])
        for v in views
        if isinstance(v.get("bbox_mm"), (list, tuple)) and len(v["bbox_mm"]) == 4
    ]
    sheet_index = build_sheet_index(
        doc_arch,
        doc_struct,
        arch_sha256=arch_sha256,
        struct_sha256=struct_sha256,
        known_bboxes=known_bboxes,
        client=(llm_client if enable_live_ai else None),
        mode=effective_ai_mode,
    )
    write_json_atomic(odir / "sheet_index.json", _scrub_artifact_secrets({
        **sheet_index,
        "case_id": case_id,
        "run_id": effective_run_id,
        "generated_at": effective_generated_at,
        "arch_sha256": arch_sha256,
        "struct_sha256": struct_sha256,
    }))

    contract_spec = {
        **spec,
        "raw_text": inputs["instruction_md"].read_text(encoding="utf-8"),
    }
    building_contract = compile_building_contract(
        case_id,
        contract_spec,
        doc_arch=doc_arch,
        doc_struct=doc_struct,
        views=views,
        storeys=storeys,
        struct_info=struct_info,
        sheet_index=sheet_index,
        mode=effective_ai_mode,
        client=(llm_client if enable_live_ai else None),
    )
    write_json_atomic(odir / "building_contract.json", _scrub_artifact_secrets({
        **building_contract,
        "run_id": effective_run_id,
        "generated_at": effective_generated_at,
    }))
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
            f1_frame,
            arch_data,
            all_beams,
            columns_by_storey,
            has_main_building_only,
            held_items,
            storey_elev_map=storey_elev_map,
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
            if float(f_top_z) <= low_z - 20.0:
                for w in walls_by_storey[low_sid]:
                    if abs(float(w["z_bottom_mm"]) - low_z) <= 50.0:
                        w["z_bottom_mm"] = round(float(f_top_z), 2)
                        w.setdefault("provenance", {})["z_bottom_extended_to_raft"] = round(float(f_top_z), 1)
                # 底层贴地门洞/落地幕墙（sill=0）下方补建基础裙墙 Z[f_top_z, min(op_zb, low_z)]，
                # 消除首层地面与筏板顶之间沿门/幕墙洞口留下的整圈悬空缝隙
                sub_wall_polys: list[Polygon] = []
                for w in walls_by_storey[low_sid]:
                    if float(w.get("z_bottom_mm", 0.0)) <= float(f_top_z) + 100.0 and len(w.get("profile_mm") or []) >= 3:
                        try:
                            wp = Polygon(w["profile_mm"]).buffer(0)
                            if wp.is_valid and wp.area > 1000.0:
                                sub_wall_polys.append(wp)
                        except Exception:
                            pass
                sub_union = unary_union(sub_wall_polys) if sub_wall_polys else None
                low_sname = str(storey_elev_map[low_sid].get("storey_name") or low_sid)
                plinth_seq = 0
                for op in list(arch_data["all_openings"]) + list(arch_data["all_curtains"]):
                    if str(op.get("storey_id") or "") != low_sid:
                        continue
                    op_zb = float(op.get("z_bottom_mm") if op.get("z_bottom_mm") is not None else low_z)
                    plinth_top = min(op_zb, low_z)
                    if (plinth_top - float(f_top_z)) < 100.0:
                        continue
                    prof_p = op.get("void_profile_mm") or op.get("profile_mm")
                    if not prof_p or len(prof_p) < 3:
                        continue
                    try:
                        op_poly = Polygon(prof_p).buffer(0)
                    except Exception:
                        continue
                    if not op_poly.is_valid or op_poly.area < 10_000.0:
                        continue
                    if sub_union is not None and not sub_union.is_empty:
                        if (op_poly.intersection(sub_union).area / op_poly.area) >= 0.40:
                            continue
                    plinth_seq += 1
                    op_prov = op.get("provenance") or {}
                    p_handles = list(op_prov.get("handles") or [])
                    if not p_handles and op_prov.get("handle"):
                        p_handles = [str(op_prov["handle"])]
                    plinth_w = {
                        "element_id": f"W-{low_sid}-PLINTH-{plinth_seq:03d}",
                        "category": "wall",
                        "ifc_class": "IfcWall",
                        "predefined_type": None,
                        "storey_id": low_sid,
                        "storey_name": low_sname,
                        "geometry_type": "vertical_extrusion",
                        "profile_mm": prof_p,
                        "thickness_mm": float(op.get("host_thickness_mm") or op.get("thickness_mm") or 240.0),
                        "length_mm": float(op.get("width_mm") or 0.0),
                        "z_bottom_mm": round(float(f_top_z), 2),
                        "z_top_mm": round(plinth_top, 2),
                        "host_id": None,
                        "parent_id": None,
                        "provenance": {
                            "file": str(op_prov.get("file") or "architecture.dxf"),
                            "view_id": low_sid,
                            "handles": p_handles,
                            "insert_path": list(op_prov.get("insert_path") or []),
                            "source_type": "opening_infill_wall",
                            "source_detail": "opening_infill_wall",
                            "sub_role": "foundation_plinth",
                            "opening_id": op.get("element_id"),
                            "source_opening_id": op.get("element_id"),
                            "parent_wall_id": op.get("host_id"),
                            "z_bottom_extended_to_raft": round(float(f_top_z), 1),
                        },
                        "confidence": 0.72,
                        "warnings": [],
                    }
                    walls_by_storey[low_sid].append(plinth_w)
                    all_walls.append(plinth_w)
                    sub_wall_polys.append(op_poly)
                    sub_union = unary_union(sub_wall_polys)
    if arch_data["roof_parapet_walls"] and not is_pitched_roof:
        all_walls = all_walls + arch_data["roof_parapet_walls"]

    # 5b. 过梁补墙（opening_infill_wall / lintel）按同轴上方结构梁底标高裁剪，消除与结构梁实体穿插重叠
    if all_beams and all_walls:
        beam_geom_recs: list[tuple[Polygon, float, float]] = []
        for bm in all_beams:
            bp = bm.get("profile_mm")
            if not bp or len(bp) < 3 or bm.get("z_bottom_mm") is None or bm.get("z_top_mm") is None:
                continue
            try:
                bpoly = Polygon(bp).buffer(0)
                if bpoly.is_valid and bpoly.area > 5000.0:
                    beam_geom_recs.append((bpoly, float(bm["z_bottom_mm"]), float(bm["z_top_mm"])))
            except Exception:
                continue
        if beam_geom_recs:
            bm_tree = STRtree([r[0] for r in beam_geom_recs])
            kept_walls_after_beam_trim: list[dict] = []
            removed_lintel_ids: set[str] = set()
            for w in all_walls:
                w_prov = w.get("provenance") or {}
                if (
                    str(w_prov.get("source_detail") or w_prov.get("source_type") or "") in ("opening_infill_wall", "opening_infill_band")
                    and str(w_prov.get("sub_role") or "") == "lintel"
                    and len(w.get("profile_mm") or []) >= 3
                ):
                    try:
                        wpoly = Polygon(w["profile_mm"]).buffer(0)
                    except Exception:
                        wpoly = None
                    if wpoly is not None and wpoly.is_valid and wpoly.area > 1000.0:
                        w_zb = float(w["z_bottom_mm"])
                        w_zt = float(w["z_top_mm"])
                        ov_beams: list[tuple[Polygon, float]] = []
                        for bi in bm_tree.query(wpoly):
                            bp, b_zb, b_zt = beam_geom_recs[int(bi)]
                            if b_zb >= w_zt - 50.0 or b_zt < w_zt - 250.0:
                                continue
                            if not wpoly.intersects(bp):
                                continue
                            if wpoly.intersection(bp).area > 5000.0:
                                ov_beams.append((bp, b_zb))
                        if ov_beams:
                            bm_union = unary_union([bp for bp, _ in ov_beams])
                            if (wpoly.intersection(bm_union).area / wpoly.area) >= 0.65:
                                min_b_zb = min(b_zb for _, b_zb in ov_beams)
                                new_zt = min(w_zt, min_b_zb)
                                if (new_zt - w_zb) < 100.0:
                                    removed_lintel_ids.add(str(w.get("element_id") or ""))
                                    continue
                                w["z_top_mm"] = round(new_zt, 2)
                                w_prov["z_top_trimmed_to_beam_soffit"] = round(new_zt, 1)
                kept_walls_after_beam_trim.append(w)
            if removed_lintel_ids:
                all_walls = kept_walls_after_beam_trim
                for sid_k in list(walls_by_storey.keys()):
                    walls_by_storey[sid_k] = [
                        w for w in walls_by_storey[sid_k]
                        if str(w.get("element_id") or "") not in removed_lintel_ids
                    ]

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

    # 6b. 坡屋面折梁/斜梁按 IfcRoof 坡面三角网弯折为水密闭合网格
    project_sloped_roof_beams_to_facets(all_beams, all_slabs)

    # 6c. 屋顶层女儿墙 vs 出屋面机房/楼梯间通高墙分流（显式女儿墙顶标高解析、闭合屋面盖板补齐与 RF 柱顶延伸）
    rf_raw_walls = arch_data.get("roof_raw_walls") or []
    rf_openings = arch_data.get("roof_openings") or []
    rf_curtains = arch_data.get("roof_curtains") or []
    rf_z_val = arch_data.get("roof_z_mm")
    if rf_z_val is not None:
        rf_cols = columns_by_storey.get("RF", [])
        rf_view_meta = next((v for v in views if v.get("is_roof") or v.get("view_id") == "RF"), None)
        explicit_parapet_top_z = _extract_rf_parapet_top_z_mm(
            doc_arch,
            rf_view_meta.get("bbox_mm") if rf_view_meta else None,
            float(rf_z_val),
        )
        contract_parapet_h = (building_contract.get("enclosure_contract") or {}).get("parapet_height_mm")
        if explicit_parapet_top_z is not None:
            resolved_parapet_h = float(explicit_parapet_top_z) - float(rf_z_val)
        elif contract_parapet_h is not None and 400.0 <= float(contract_parapet_h) <= 3500.0:
            resolved_parapet_h = float(contract_parapet_h)
        else:
            resolved_parapet_h = 1100.0

        _extend_rf_columns_to_penthouse_roof(rf_cols, float(rf_z_val), all_slabs, all_beams)
        # W3：图层无关屋面女儿墙外圈恢复 + 悬挑薄挑檐（<=105mm）与内侧假天沟（>=350mm）剔除
        if rf_view_meta is not None and rf_view_meta["view_id"] in frames and not is_pitched_roof:
            below_sids = sorted(
                [
                    sid for sid, st_e in storey_elev_map.items()
                    if sid != "RF" and float(st_e["z_bottom_mm"]) < float(rf_z_val) - 500.0
                    and walls_by_storey.get(sid)
                ],
                key=lambda s: float(storey_elev_map[s]["z_bottom_mm"]),
            )
            if below_sids:
                top_below_sid = below_sids[-1]
                top_below_walls = walls_by_storey[top_below_sid]
                top_below_ops = openings_by_storey.get(top_below_sid, [])
                top_below_cws = [
                    cw for cw in (arch_data.get("all_curtains") or [])
                    if str(cw.get("storey_id", "")) == top_below_sid
                ]
                top_below_cols = columns_by_storey.get(top_below_sid, [])
                rf_elev_meta = storey_elev_map.get("RF") or {}
                rf_raw_walls = refine_and_recover_rf_parapet_walls(
                    doc_arch,
                    rf_view_meta,
                    frames[rf_view_meta["view_id"]],
                    rf_raw_walls,
                    top_below_walls,
                    float(rf_z_val),
                    float(rf_z_val) + float(resolved_parapet_h),
                    storey_name=str(rf_elev_meta.get("storey_name") or "屋顶层"),
                    below_openings=top_below_ops,
                    below_curtains=top_below_cws,
                    below_columns=top_below_cols,
                    roof_slabs=all_slabs,
                )
        rf_final_walls: list[dict] = []
        if rf_raw_walls:
            pp_walls, ph_walls = split_rf_walls_parapet_vs_penthouse(
                rf_raw_walls,
                float(rf_z_val),
                rf_openings=rf_openings,
                rf_columns=rf_cols,
                overhead_slabs=all_slabs,
                overhead_beams=all_beams,
                parapet_h_mm=resolved_parapet_h,
            )
            pp_walls, ph_walls = _refine_rf_penthouse_vs_parapet_walls(
                pp_walls,
                ph_walls,
                float(rf_z_val),
                all_slabs=all_slabs,
                all_beams=all_beams,
                rf_openings=rf_openings,
                rf_columns=rf_cols,
                stairwells_by_storey=arch_data.get("stairwells_by_storey"),
                storey_elev_map=storey_elev_map,
                explicit_parapet_top_z_mm=explicit_parapet_top_z,
                parapet_h_mm=resolved_parapet_h,
            )
            for idx_pp, pw in enumerate(pp_walls, start=1):
                pw["element_id"] = f"W-RF-PP-{idx_pp:03d}"
            for idx_ph, hw in enumerate(ph_walls, start=1):
                hw["element_id"] = f"W-RF-PH-{idx_ph:03d}"

            voided_ph_walls: list[dict] = []
            if ph_walls:
                if rf_openings:
                    _rebind_opening_hosts(rf_openings, ph_walls)
                    by_zpair: dict[tuple[float, float], list[dict]] = {}
                    for hw in ph_walls:
                        zkey = (round(float(hw["z_bottom_mm"]), 2), round(float(hw["z_top_mm"]), 2))
                        by_zpair.setdefault(zkey, []).append(hw)
                    for (zb_g, zt_g), g_walls in by_zpair.items():
                        g_ids = {hw["element_id"] for hw in g_walls}
                        g_ops = [op for op in rf_openings if op.get("host_id") in g_ids]
                        rf_split_lin: list[dict] = []
                        voided_ph_walls.extend(
                            apply_openings_to_walls(
                                g_walls, g_ops, zb_g, zt_g, lineage_out=rf_split_lin
                            )
                            if g_ops
                            else g_walls
                        )
                        arch_data.setdefault("lineage_edges", []).extend(rf_split_lin)
                    # 去重重编号：防止多个 (zb, zt) 分组各自生成 W-RF-SL-001 / W-RF-LN-001 撞号
                    seen_wids: set[str] = set()
                    sl_seq = 0
                    ln_seq = 0
                    other_seq = 0
                    for vw in voided_ph_walls:
                        wid = str(vw.get("element_id") or "")
                        if wid in seen_wids:
                            st_tag = str(vw.get("storey_id") or "RF")
                            if "-SL-" in wid:
                                sl_seq += 1
                                new_wid = f"W-{st_tag}-SL-{sl_seq:03d}"
                                while new_wid in seen_wids:
                                    sl_seq += 1
                                    new_wid = f"W-{st_tag}-SL-{sl_seq:03d}"
                            elif "-LN-" in wid:
                                ln_seq += 1
                                new_wid = f"W-{st_tag}-LN-{ln_seq:03d}"
                                while new_wid in seen_wids:
                                    ln_seq += 1
                                    new_wid = f"W-{st_tag}-LN-{ln_seq:03d}"
                            else:
                                other_seq += 1
                                new_wid = f"{wid}-D{other_seq:02d}"
                                while new_wid in seen_wids:
                                    other_seq += 1
                                    new_wid = f"{wid}-D{other_seq:02d}"
                            vw["element_id"] = new_wid
                            seen_wids.add(new_wid)
                        else:
                            seen_wids.add(wid)
                    rebound_hosts += _rebind_opening_hosts(rf_openings, voided_ph_walls)
                else:
                    voided_ph_walls = ph_walls

            rf_final_walls = voided_ph_walls + (pp_walls if not is_pitched_roof else [])
            if rf_final_walls:
                all_walls = all_walls + rf_final_walls
                walls_by_storey.setdefault("RF", []).extend(rf_final_walls)
            if ph_walls and not is_pitched_roof:
                ph_wall_caps = build_penthouse_wall_enclosure_roofs(
                    ph_walls,
                    all_slabs,
                    storey_elev_map,
                    slab_thickness_mm=float(struct_info.get("default_slab_thickness_mm", 120.0)),
                    rf_openings=rf_openings,
                    rf_columns=rf_cols,
                )
                if ph_wall_caps:
                    all_slabs.extend(ph_wall_caps)
            _extend_rf_columns_to_penthouse_roof(
                rf_cols,
                float(rf_z_val),
                all_slabs,
                all_beams,
                all_walls=rf_final_walls,
            )
            if rf_openings:
                valid_rf_wall_ids = {w["element_id"] for w in rf_final_walls}
                kept_rf_ops = [op for op in rf_openings if op.get("host_id") in valid_rf_wall_ids]
                dropped_rf_ops = [op for op in rf_openings if op.get("host_id") not in valid_rf_wall_ids]
                arch_data["all_openings"].extend(kept_rf_ops)
                for dop in dropped_rf_ops:
                    held_items.append({
                        "element_id": dop.get("element_id"),
                        "category": dop.get("category", "opening"),
                        "storey_id": dop.get("storey_id", "RF"),
                        "reason_code": "rf_opening_host_unresolved",
                        "evidence_summary": {
                            "host_id": dop.get("host_id"),
                            "handles": (dop.get("provenance") or {}).get("handles") or [],
                        },
                    })
            if rf_curtains:
                arch_data["all_curtains"].extend(rf_curtains)

    # 6d. M1 机房层墙顶向显式盖板（如 S-M1-CAP）底标高收口 + 露天孤立薄壁烟风道盒过滤
    _clamp_m1_walls_to_cap_slabs(all_walls, all_slabs, openings=arch_data.get("all_openings"))
    all_walls, _m1_flue_filtered = _filter_open_roof_vent_flue_walls(
        all_walls, all_slabs, all_beams, openings=arch_data.get("all_openings")
    )
    if _m1_flue_filtered > 0 and "M1" in walls_by_storey:
        _kept_m1_ids = {str(w.get("element_id") or "") for w in all_walls if str(w.get("storey_id") or "") == "M1"}
        walls_by_storey["M1"] = [w for w in walls_by_storey["M1"] if str(w.get("element_id") or "") in _kept_m1_ids]

    # 6e. 顶层确定性四票制高屋面标高仲裁 + 实测女儿墙升级 + 二级出屋面小女儿墙补齐（M1）
    _walls_before_m1 = len(all_walls)
    top_storey_solver_summary = apply_top_storey_elevation_and_parapet_solver(
        all_walls,
        all_columns,
        all_beams,
        all_slabs,
        storeys,
        doc_arch=doc_arch,
        views=views,
    )
    top_storey_solver_summary["reanchored_local_views"] = list(struct_info.get("reanchored_local_views") or [])
    if len(all_walls) > _walls_before_m1:
        for _nw in all_walls[_walls_before_m1:]:
            walls_by_storey.setdefault(str(_nw.get("storey_id") or "RF"), []).append(_nw)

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
    revision_scopes_for_ledger = _prepare_revision_scopes_for_ledger(
        sheet_index.get("revisions"),
        frames,
    )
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
        "revision_scopes": revision_scopes_for_ledger,
        "held_items": list(held_items),
        "doc_arch": doc_arch,  # in-memory only; never serialized into JSON
    }
    all_elements, relation_ledger_report, agent_conflicts = run_relation_ledger_loop(
        case_ctx,
        all_elements,
        storeys,
        mode=effective_ai_mode,
        llm_client=llm_client,
        ai_commit_policy=ai_commit_policy,
        skip_blind_weak_only_llm=True,
    )
    vision_reviews = _run_dual_view_shadow_reviews(
        llm_client,
        doc_arch,
        sheet_index,
        agent_conflicts,
        all_elements,
        views,
        frames,
        ai_mode=ai_mode,
        ai_commit_policy=ai_commit_policy,
        doc_struct=doc_struct,
        opening_schedule=opening_schedule,
        max_visual_rechecks=max_visual_rechecks,
    )
    all_elements = _apply_verified_vision_commits(
        all_elements,
        vision_reviews,
        storeys,
        case_ctx,
        ai_commit_policy=ai_commit_policy,
    )
    # Render fast post-trial local subset overlays for every committed vision edit (verifiable audit trail)
    for _cap in vision_reviews:
        if _cap.get("committed") is True and _cap.get("target_element_id"):
            _tid = str(_cap["target_element_id"])
            _ci = _cap.get("commit_info") if isinstance(_cap.get("commit_info"), dict) else {}
            _rel_ids = {_tid}
            for _k in ("updated_sill_wall_ids", "updated_lintel_wall_ids", "synthesized_wall_ids"):
                _rel_ids.update(str(x) for x in (_ci.get(_k) or []) if x)
            if _ci.get("beam_id"):
                _rel_ids.add(str(_ci["beam_id"]))
            _subset = [e for e in all_elements if isinstance(e, dict) and str(e.get("element_id") or "") in _rel_ids]
            _vals = _cap.get("verified_values") if isinstance(_cap.get("verified_values"), dict) else {}
            _ref_zs = [float(_vals[k]) for k in ("finish_mm", "z_bottom_mm", "z_top_mm", "beam_soffit_mm") if _vals.get(k) is not None]
            _ov = render_local_subset_overlay(
                _subset,
                title=f"Post-Trial {_tid}",
                target_ids={_tid},
                reference_z_lines_mm=_ref_zs,
            )
            if _ov.get("rendered") and _ov.get("png_bytes"):
                _vg_dir = odir / "visual_gate"
                _vg_dir.mkdir(parents=True, exist_ok=True)
                _ov_path = _vg_dir / f"local_trial_{_tid}.png"
                _ov_path.write_bytes(_ov["png_bytes"])
                _cap["post_trial_overlay"] = {"path": str(_ov_path), "sha256": _ov["sha256"]}
    _write_jsonl(odir / "vision_reviews.jsonl", vision_reviews)
    telemetry_counters = _get_telemetry_counters(llm_client)
    unified_ai_telemetry = summarize_unified_ai_telemetry(
        relation_ledger_report,
        vision_reviews,
        telemetry_counters,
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
    _write_json(odir / "relation_ledger.json", _scrub_artifact_secrets({
        "case_id": case_id,
        **relation_ledger_report,
        "telemetry_counters": telemetry_counters,
        "unified_ai_telemetry": unified_ai_telemetry,
        "run_id": effective_run_id,
        "generated_at": effective_generated_at,
        "conflicts": agent_conflicts,
    }))
    normalize_provenance_for_p08(all_elements)

    contract_check = check_model_against_contract(building_contract, all_elements, storeys)
    if any(
        isinstance(v, dict) and v.get("kind") == "lowest_storey_foundation_support"
        for v in (contract_check.get("violations") or [])
    ):
        try:
            diag = classify_foundation_gap(
                doc_struct,
                struct_info,
                all_elements,
                storey_elev_map,
            )
            contract_check = {**contract_check, "foundation_gap_diagnosis": diag}
        except Exception as exc:
            contract_check = {
                **contract_check,
                "foundation_gap_diagnosis": {
                    "diagnosis": "error",
                    "error": scrub_secrets(f"{type(exc).__name__}: {exc}"),
                },
            }
    write_json_atomic(odir / "contract_check.json", _scrub_artifact_secrets({
        **contract_check,
        "case_id": case_id,
        "run_id": effective_run_id,
        "generated_at": effective_generated_at,
    }))

    candidate_audit = audit_batch_with_p08(all_elements, storeys)
    exported_elements, policy_held = apply_evidence_policy(all_elements, policy=evidence_policy)
    held_items.extend(policy_held)
    before_host_audit = EvidenceGraph(project=case_id).audit_hosts_readonly(exported_elements)
    exported_elements, relink_meta = apply_verified_host_relinks(
        exported_elements,
        doc_arch=doc_arch,
        frames_by_view=frames,
    )
    pre_consolidation_elements = exported_elements
    wall_consolidation_enabled = bool(consolidate_walls and wall_opening_mode != "split_legacy")
    wall_consolidation_audit: dict = {
        "enabled": wall_consolidation_enabled,
        "wall_opening_mode": wall_opening_mode,
        "walls_before": sum(1 for e in exported_elements if e.get("category") == "wall"),
        "walls_after": sum(1 for e in exported_elements if e.get("category") == "wall"),
        "walls_reduced": 0,
        "infills_before": 0,
        "infills_after": 0,
        "infills_absorbed": 0,
        "max_elevation_sym_diff_mm2": 0.0,
        "wall_connections": [],
    }
    wall_lineage_edges: list[dict] = []
    if wall_consolidation_enabled:
        exported_elements, wall_consolidation_audit, wall_lineage_edges = consolidate_walls_with_openings(
            exported_elements,
            preserve_tee_breakpoints=True,
        )
        wall_consolidation_audit["enabled"] = True
        wall_consolidation_audit["wall_opening_mode"] = wall_opening_mode
        normalize_provenance_for_p08(exported_elements)

    combined_lineage_edges = list(arch_data.get("lineage_edges") or []) + wall_lineage_edges
    evidence_graph, host_audit = _build_evidence_graph_and_host_audit(
        case_id,
        sheet_index,
        building_contract,
        exported_elements,
        pre_consolidation_elements,
        lineage_edges=combined_lineage_edges,
    )
    before_relink_summary = {
        k: v
        for k, v in before_host_audit.items()
        if k != "traces_sample"
    }
    wall_consolidation_summary = {
        k: v
        for k, v in wall_consolidation_audit.items()
        if k not in ("wall_connections", "accepted_groups_sample", "rejected_groups_sample", "rejected_openings_sample")
    }
    host_audit_payload = {
        **host_audit,
        "before_relink": before_relink_summary,
        **relink_meta,
        "wall_consolidation": wall_consolidation_summary,
    }
    write_json_atomic(odir / "wall_consolidation_audit.json", _scrub_artifact_secrets({
        **wall_consolidation_audit,
        "case_id": case_id,
        "run_id": effective_run_id,
        "generated_at": effective_generated_at,
    }))
    write_json_atomic(odir / "evidence_graph.json", _scrub_artifact_secrets({
        **evidence_graph.to_dict(),
        "run_id": effective_run_id,
        "generated_at": effective_generated_at,
    }))
    write_json_atomic(odir / "host_audit.json", _scrub_artifact_secrets({
        **host_audit_payload,
        "case_id": case_id,
        "run_id": effective_run_id,
        "generated_at": effective_generated_at,
    }))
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
        wall_opening_mode=wall_opening_mode,
        wall_connections=wall_consolidation_audit.get("wall_connections"),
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

    section_z_audit = audit_bim_vs_cad_section_z(
        exported_elements,
        storey_elev_map,
        struct_info=struct_info,
        sheet_index=sheet_index,
    )
    ifc_slab_z_audit = audit_slab_z_and_local_steps_from_ifc(
        exported_elements,
        ifc_path=ifc_path,
        held_items=held_items,
        step_tol_mm=5.0,
    )
    write_json_atomic(odir / "slab_z_audit.json", _scrub_artifact_secrets({
        "case_id": case_id,
        "run_id": effective_run_id,
        "generated_at": effective_generated_at,
        "section_z_audit": section_z_audit,
        "ifc_slab_z_audit": ifc_slab_z_audit,
    }))

    visual_gate_report = evaluate_gate1_visual_gate(
        exported_elements,
        storeys,
        doc_arch=doc_arch,
        views=views,
        frames=frames,
        section_z_audit={
            "section_z_audit": section_z_audit,
            "ifc_slab_z_audit": ifc_slab_z_audit,
        },
        out_dir=odir,
        render_views=True,
    )
    gate2_review: dict | None = None
    if enable_live_ai and llm_client is not None:
        _png_map = visual_gate_report.get("_view_pngs") or {}
        # Use V1_PLAN + V2_FRONT_ELEV (2 crisp views) with 60s budget to avoid multi-image reasoning timeouts
        _gate2_keys = [k for k in ("V1_PLAN", "V2_FRONT_ELEV") if _png_map.get(k)]
        _gate2_pngs = [_png_map[k] for k in _gate2_keys]
        if _gate2_pngs:
            _gate2_pkt = {
                "packet_id": f"{case_id}_top_visual_gate",
                "views": _gate2_keys,
                "storeys": [{"storey_id": s.get("storey_id"), "elevation_mm": s.get("elevation_mm")} for s in storeys],
            }
            gate2_review = review_top_visual_gate_v1(
                llm_client,
                _gate2_pkt,
                view_pngs=_gate2_pngs,
                gate1_report=visual_gate_report,
                timeout_s=60.0,
            )
            # Refresh telemetry counters after Gate-2 visual inspection call
            telemetry_counters = _get_telemetry_counters(llm_client)
            unified_ai_telemetry = summarize_unified_ai_telemetry(
                relation_ledger_report,
                vision_reviews,
                telemetry_counters,
            )
    visual_gate_payload = {
        "case_id": case_id,
        "run_id": effective_run_id,
        "generated_at": effective_generated_at,
        **{k: v for k, v in visual_gate_report.items() if k != "_view_pngs"},
        "gate2_review": gate2_review,
    }
    write_json_atomic(odir / "visual_gate_report.json", _scrub_artifact_secrets(visual_gate_payload))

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
    summary["ai_mode"] = ai_mode
    summary["ai_commit_policy"] = ai_commit_policy
    summary["contract_passed"] = bool(contract_check.get("passed", False))
    summary["contract_violation_count"] = len(contract_check.get("violations") or [])
    summary["envelope_rescued_count"] = int(arch_data.get("envelope_rescued_count", 0))
    summary["cross_discipline_audit_status"] = cross_audit["status"]
    summary["cross_discipline_audit_summary"] = cross_audit["summary"]
    summary["relation_ledger_summary"] = relation_ledger_summary
    summary["coverage_summary"] = coverage_doc["summary"]
    summary["slab_z_audit_summary"] = {
        "section_z_passed": bool(section_z_audit.get("passed", True)),
        "section_z_anomaly_count": int(section_z_audit.get("anomaly_count", 0)),
        "readback_source": ifc_slab_z_audit.get("readback_source"),
        "drop_zone_count": int(ifc_slab_z_audit.get("drop_zone_count", 0)),
        "drop_zone_passed_count": int(ifc_slab_z_audit.get("drop_zone_passed_count", 0)),
        "verified_drop_area_m2": ifc_slab_z_audit.get("verified_drop_area_m2"),
        "local_step_recovery_rate": ifc_slab_z_audit.get("local_step_recovery_rate"),
        "top_z_err_max_mm": ifc_slab_z_audit.get("top_z_err_max_mm"),
        "bottom_z_err_max_mm": ifc_slab_z_audit.get("bottom_z_err_max_mm"),
    }
    summary["wall_consolidation_summary"] = wall_consolidation_summary
    summary["wall_opening_mode"] = wall_opening_mode
    summary["telemetry_counters"] = telemetry_counters
    summary["unified_ai_telemetry"] = unified_ai_telemetry
    summary["top_storey_solver"] = top_storey_solver_summary
    summary["visual_gate_summary"] = {
        "verdict": visual_gate_report.get("verdict"),
        "passed": bool(visual_gate_report.get("passed", False)),
        "defect_count": len(visual_gate_report.get("defects") or []),
        "defect_codes": sorted({d.get("defect_code") for d in (visual_gate_report.get("defects") or []) if d.get("defect_code")}),
        "views_rendered": sorted((visual_gate_report.get("views_rendered") or {}).keys()),
        "gate2_vlm_verdict": gate2_review.get("vlm_verdict") if isinstance(gate2_review, dict) else None,
        "gate2_final_verdict": gate2_review.get("final_verdict") if isinstance(gate2_review, dict) else None,
    }
    write_json_atomic(odir / "pipeline_summary.json", _scrub_artifact_secrets(summary))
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
    parser.add_argument(
        "--wall-opening-mode",
        choices=sorted(VALID_WALL_OPENING_MODES),
        default="elevation_extrusion",
        help="整墙多洞 IFC 导出模式：elevation_extrusion（立面净轮廓拉伸，默认）、ifc_native_void（原生 IfcOpeningElement+Voids/Fills）或 split_legacy（旧拆分模式）",
    )
    parser.add_argument(
        "--no-consolidate-walls",
        action="store_true",
        help="禁用等几何整墙多洞整合（用于基线前后对照实验）",
    )
    parser.add_argument(
        "--max-visual-rechecks",
        type=int,
        default=0,
        help="多轮视觉定向补查上限（0=单轮 D1，1-2=多轮 D2 补图重算与局部回投复核）",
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
        wall_opening_mode=args.wall_opening_mode,
        consolidate_walls=not args.no_consolidate_walls,
        max_visual_rechecks=args.max_visual_rechecks,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
