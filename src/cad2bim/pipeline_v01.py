# -*- coding: utf-8 -*-
"""
CAD2BIM v0.5 八类全构件端到端主程序。

合规铁律：
- 仅读取 `<case_dir>/input/architecture.dxf`、`<case_dir>/input/structure.dxf`
  与 `<case_dir>/instruction.md`；
- 代码内严禁出现对 `reference.ifc` 的任何读取逻辑。

命令行示例：
    python -m cad2bim.pipeline_v01 --case-dir d:\\开发003\\data\\sample\\001 --out-dir d:\\开发003\\artifacts\\sample\\001
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import ezdxf
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree

from collections import Counter

from cad2bim.adapters.codex_bridge import (
    EVIDENCE_POLICIES,
    EVIDENCE_TIER_T1,
    EVIDENCE_TIER_T2,
    EVIDENCE_TIER_T3,
    apply_evidence_policy,
    audit_batch_with_p08,
    audit_frame_structure_consistency,
    extract_codex_levels_and_exclusions,
    normalize_provenance_for_p08,
    run_case_decisions,
)

from cad2bim.defaults import REQUIRED_INPUT_FILES, SPEC_UNIT_TO_MM_MAP
from cad2bim.elements.beam_detector import detect_beams_from_struct
from cad2bim.elements.column_detector import (
    detect_columns_from_struct,
    detect_columns_in_arch_view,
    extend_columns_z_extents,
)
from cad2bim.elements.opening_detector import (
    apply_openings_to_walls,
    detect_openings_in_view,
    parse_opening_schedule,
)
from cad2bim.elements.slab_detector import build_approx_slabs_from_walls
from cad2bim.elements.stair_railing_detector import build_stairs_and_railings_across_storeys
from cad2bim.elements.wall_detector import detect_walls_in_view
from cad2bim.exceptions import MissingInputError, UnitConflictError
from cad2bim.geo.elevation_extractor import extract_storey_elevations
from cad2bim.geo.grid_aligner import align_all_floor_views, apply_transform_2d
from cad2bim.ifc_engine.builder import export_elements_to_ifc
from cad2bim.ifc_engine.verifier import verify_ifc_independent
from cad2bim.io.spec_parser import parse_instruction
from cad2bim.views.dxf_utils import get_text_anchor_xy, get_text_content, is_grid_bubble_layer, iter_grid_entities
from cad2bim.views.plan_splitter import detect_floor_plan_views
from cad2bim.views.struct_splitter import detect_and_align_struct_views, has_struct_fill_to_arch_note

ROOF_SPOT_Z_RE = re.compile(r"^(?:%%[pP]|±|\+)?(\d+\.\d{2,3})$")
ROOF_SLOPE_PCT_RE = re.compile(r"(\d{2}(?:\.\d+)?)\s*%")


def _is_pitched_roof_building(
    doc_arch,
    doc_struct,
    views: list[dict],
    roof_spot_pts_mm: list[tuple[float, float, float]],
    top_eave_z_mm: float,
    roof_lines_mm: list[tuple[tuple[float, float], tuple[float, float]]] | None = None,
) -> bool:
    """
    通用坡屋面判定（零题号硬编码）：
    必须同时具备真实几何斜线/坡度证据，严禁仅因总说明引用《坡屋面工程技术规范》而误判平屋顶：
    1. 高程点跨度特征：≥6 点、≥3 个高程台阶、含檐口与高于檐口 >500 mm 的屋脊；
    2. 几何斜线证据：屋顶 `ROOF` 图层存在 ≥2 条非水平/非竖直的斜坡脊线（10°..80°），
       或屋顶平面图内含 15%..80% 的真实坡度百分比标注；
    3. 排除“规范/图集/GB”等纯文字引用。
    """
    if len(roof_spot_pts_mm) < 6:
        return False
    zs = [float(p[2]) for p in roof_spot_pts_mm]
    if max(zs) <= float(top_eave_z_mm) + 800.0:
        return False
    if not any(abs(z - float(top_eave_z_mm)) <= 600.0 for z in zs):
        return False
    if len({round(z / 100.0) for z in zs}) < 3:
        return False

    # 几何强证据 1：屋顶矢量层含 ≥2 条真实斜脊线（角度 10°..80° 且长度 ≥1000 mm）
    diag_cnt = 0
    for (ax, ay), (bx, by) in (roof_lines_mm or []):
        dx, dy = float(bx) - float(ax), float(by) - float(ay)
        ln = math.hypot(dx, dy)
        if ln < 1000.0:
            continue
        ang_deg = abs(math.degrees(math.atan2(abs(dy), abs(dx))))
        if 10.0 <= ang_deg <= 80.0:
            diag_cnt += 1
    if diag_cnt >= 2:
        return True

    # 几何强证据 2：屋顶平面图内存在 15%..80% 真实坡度标注
    roof_views = [v for v in views if v.get("is_roof") or v.get("view_id") == "RF"]
    for rv in roof_views:
        x0, y0, x1, y1 = rv["bbox_mm"]
        for ent in doc_arch.modelspace().query("TEXT MTEXT"):
            tx, ty = get_text_anchor_xy(ent)
            if not (x0 <= tx <= x1 and y0 <= ty <= y1):
                continue
            txt = get_text_content(ent)
            for m in ROOF_SLOPE_PCT_RE.finditer(txt):
                val = float(m.group(1))
                if 15.0 <= val <= 80.0:
                    return True
    return False


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _check_required_inputs(case_dir: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for key, rel in REQUIRED_INPUT_FILES.items():
        p = case_dir / rel
        if not p.exists() or p.stat().st_size == 0:
            raise MissingInputError(f"缺少必需输入文件或文件为空：{p}")
        paths[key] = p
    return paths


def _check_dxf_unit_compat(doc, spec_unit: str, label: str) -> dict:
    insunits = doc.header.get("$INSUNITS", 0)
    expected_factor = SPEC_UNIT_TO_MM_MAP[spec_unit]
    if insunits == 0:
        return {
            "file": label,
            "insunits": 0,
            "spec_unit": spec_unit,
            "factor_to_mm": expected_factor,
            "status": "warning_insunits_zero",
            "message": "DXF 文件头 $INSUNITS=0（未指定），按题规声明采用毫米，由轴距自检复核。",
        }
    ins_map = {1: 25.4, 2: 304.8, 4: 1.0, 5: 10.0, 6: 1000.0}
    actual_factor = ins_map.get(insunits)
    if actual_factor is not None and abs(actual_factor - expected_factor) > 1e-6:
        raise UnitConflictError(f"{label} 文件头 $INSUNITS={insunits} 与题规单位 {spec_unit} 冲突！")
    return {
        "file": label,
        "insunits": int(insunits),
        "spec_unit": spec_unit,
        "factor_to_mm": expected_factor,
        "status": "confirmed",
        "message": "文件头与题规单位一致。",
    }


def _extract_sheet_exclusion_keywords(exclusions: list[str]) -> list[str]:
    """从题面 exclusions 提取用于整幅图框过滤的关键词（跳过钢筋/家具等通用构件排除词）。"""
    generic_parts = {"钢筋", "家具", "设备", "图签文字", "装饰线脚", "标注", "文字"}
    kws: list[str] = []
    seen: set[str] = set()
    for raw in exclusions or []:
        term = str(raw).strip()
        if not term or term in generic_parts:
            continue
        if term.startswith("独立") or term.endswith(("工艺详图", "池", "构筑物")):
            kw = term.removeprefix("独立").strip()
            if kw and kw not in seen:
                seen.add(kw)
                kws.append(kw)
    return kws


_CN_STOREY_MAP = {
    "首": 1, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}


def _parse_storeys_from_decision_text(text: str) -> list[str]:
    """从题面条款对象描述中通用解析楼层编号（如 '一至四层'、'五层'、'负一层'）。"""
    if not text:
        return []
    m_rng = re.search(r"([首一二三四五六七八九十\d]+)\s*[至~～\-—到]\s*([一二三四五六七八九十\d]+)\s*层", text)
    if m_rng:
        a_tok, b_tok = m_rng.group(1), m_rng.group(2)
        n1 = _CN_STOREY_MAP.get(a_tok, int(a_tok) if a_tok.isdigit() else None)
        n2 = _CN_STOREY_MAP.get(b_tok, int(b_tok) if b_tok.isdigit() else None)
        if n1 is not None and n2 is not None and 1 <= n1 <= n2 <= 20:
            return [f"F{k}" for k in range(n1, n2 + 1)]
    m_b = re.search(r"(?:负|地下)\s*([一二三\d]+)\s*层", text)
    if m_b:
        tok = m_b.group(1)
        nb = _CN_STOREY_MAP.get(tok, int(tok) if tok.isdigit() else None)
        if nb is not None:
            return [f"B{nb}"]
    m_s = re.search(r"([首一二三四五六七八九十\d]+)\s*层", text)
    if m_s:
        tok = m_s.group(1)
        ns = _CN_STOREY_MAP.get(tok, int(tok) if tok.isdigit() else None)
        if ns is not None:
            return [f"F{ns}"]
    return []


def _rect_profile_from_center(cx: float, cy: float, ang_rad: float, width_mm: float, thick_mm: float) -> list[list[float]]:
    ux, uy = math.cos(ang_rad), math.sin(ang_rad)
    nx, ny = -uy, ux
    hw, ht = width_mm * 0.5, thick_mm * 0.5
    return [
        [round(cx - ux * hw - nx * ht, 2), round(cy - uy * hw - ny * ht, 2)],
        [round(cx + ux * hw - nx * ht, 2), round(cy + uy * hw - ny * ht, 2)],
        [round(cx + ux * hw + nx * ht, 2), round(cy + uy * hw + ny * ht, 2)],
        [round(cx - ux * hw + nx * ht, 2), round(cy - uy * hw + ny * ht, 2)],
    ]


def _build_column_negative_zones(
    stairwells_by_storey: dict[str, list],
    beams_by_storey: dict[str, list[dict]],
    storey_elev_map: dict[str, dict],
) -> dict[str, list[tuple[Polygon, str]]]:
    """
    柱竖向补缺的负证据区：楼梯井（stairwell）与转换梁区（深梁 h >= 900 mm 的跨中段，两端各留 800 mm 柱位）。
    转换梁取“本层与上一层”两张梁图（深梁位于柱顶）。
    """
    from shapely.geometry import LineString

    sorted_sids = sorted(storey_elev_map, key=lambda s: float(storey_elev_map[s]["z_bottom_mm"]))
    out: dict[str, list[tuple[Polygon, str]]] = {}
    for i, sid in enumerate(sorted_sids):
        zones: list[tuple[Polygon, str]] = []
        for w in stairwells_by_storey.get(sid, []) or []:
            if w is not None and getattr(w, "is_valid", False) and w.area > 0:
                zones.append((w, "stairwell"))
        near_sids = [sid] + ([sorted_sids[i + 1]] if i + 1 < len(sorted_sids) else [])
        for ns in near_sids:
            for b in beams_by_storey.get(ns, []) or []:
                if float(b.get("height_mm") or 0.0) < 900.0 or not b.get("centerline_mm"):
                    continue
                (ax, ay), (bx, by) = b["centerline_mm"]
                ln = math.hypot(bx - ax, by - ay)
                if ln <= 2000.0:
                    continue
                ux, uy = (bx - ax) / ln, (by - ay) / ln
                core = LineString([(ax + ux * 800.0, ay + uy * 800.0), (bx - ux * 800.0, by - uy * 800.0)])
                zones.append((core.buffer(0.4 * float(b.get("width_mm") or 300.0), cap_style=2), "transfer_beam"))
        if zones:
            out[sid] = zones
    return out


def _apply_case_decisions(
    decisions_res: dict,
    all_walls: list[dict],
    all_openings: list[dict],
    all_stairs: list[dict],
    all_railings: list[dict],
    all_slabs: list[dict],
    held_items: list[dict],
) -> list[dict]:
    """
    将 Codex `run_case_decisions()` 的选中分支真正落实到下游构件集合：
    - 门宽二选一：仅按选中宽度执行，将命中未选宽度的对应楼层门规整到选中宽并标注 `decision_id`；
    - 楼梯踏步二选一：将目标楼层梯段（及随梯布置栏杆）标注选中分支 `decision_id`；
    - 卫生间降板二选一：标注目标楼层楼板的 `decision_id` 与选中方案；
    - 实体栏板（墙 vs 栏杆）二选一：选中“墙”时，将与墙体高度重叠的非梯段栏杆转入 `held.json`，严禁双建。
    """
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
        target_sids = set(_parse_storeys_from_decision_text(obj))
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
                        op["profile_mm"] = _rect_profile_from_center(cx, cy, ang, sel_w, body_t)
                        op["void_profile_mm"] = _rect_profile_from_center(cx, cy, ang, sel_w, host_t)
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


def _resolve_storey_elevations(
    views: list[dict],
    elevations: list[dict],
    dual_levels: dict[str, dict] | None = None,
    *,
    struct_fill_to_arch: bool = False,
) -> tuple[list[dict], dict[str, dict]]:
    """
    根据完整完成面标高表与 Codex 双轨标高建立 `arch_finish_z_mm` / `struct_top_z_mm` 双轨映射。
    - 缺值层显式标记 `struct_level_fallback=True` / `arch_level_fallback=True`，严禁静默混用；
    - 当结构总说明显式声明“结构标高与建筑不符”（轻质填料填至建筑标高）且 Codex 给出低于完成面的结构标高时，
      仍保留 `raw_struct_top_z_mm` 供审计，并将有效 `struct_top_z_mm` 抬平至 `arch_finish_z_mm`（标注 `struct_fill_to_arch_applied=True`）。
    """
    dual = dual_levels or {}
    finish_elevs = [e for e in elevations if e.get("kind", "arch_finish") == "arch_finish"]
    finish_elevs.sort(key=lambda e: e["elevation_mm"])
    elev_by_id = {e["storey_id"]: e for e in finish_elevs}

    storeys = [
        {"storey_id": e["storey_id"], "storey_name": e["storey_name"], "elevation_mm": e["elevation_mm"]}
        for e in finish_elevs
    ]

    def _resolve_one(sid: str, fallback_arch_z: float) -> tuple[float, float, float | None, bool, bool, bool, str]:
        d_row = dual.get(sid) or {}
        d_arch = d_row.get("arch_finish_z_mm")
        d_struct = d_row.get("struct_top_z_mm")
        raw_struct_z = float(d_struct) if d_struct is not None else None
        if d_arch is not None:
            arch_z = float(d_arch)
            arch_fb = False
        else:
            arch_z = float(fallback_arch_z)
            arch_fb = sid in dual  # Codex 返回了该层但缺值
        fill_applied = False
        if raw_struct_z is not None:
            if struct_fill_to_arch and raw_struct_z < arch_z:
                struct_z = arch_z
                fill_applied = True
            else:
                struct_z = raw_struct_z
            struct_fb = False
        else:
            struct_z = arch_z
            struct_fb = True
        status = str(d_row.get("status") or ("缺双轨记录" if not dual else "缺值回退"))
        return arch_z, struct_z, raw_struct_z, arch_fb, struct_fb, fill_applied, status

    storey_elev_map: dict[str, dict] = {}
    for i, e in enumerate(finish_elevs):
        sid = e["storey_id"]
        zb_arch, zb_struct, raw_zb_struct, arch_fb, struct_fb, fill_applied, d_status = _resolve_one(
            sid, float(e["elevation_mm"])
        )
        if i + 1 < len(finish_elevs):
            nxt = finish_elevs[i + 1]
            zt_arch, zt_struct, _, _, nxt_struct_fb, _, _ = _resolve_one(
                nxt["storey_id"], float(nxt["elevation_mm"])
            )
            storey_elev_map[sid] = {
                "storey_name": e["storey_name"],
                "z_bottom_mm": zb_arch,
                "z_top_mm": zt_arch,
                "arch_finish_z_mm": zb_arch,
                "struct_top_z_mm": zb_struct,
                "raw_struct_top_z_mm": raw_zb_struct,
                "struct_fill_to_arch_applied": fill_applied,
                "struct_next_top_z_mm": zt_struct,
                "arch_level_fallback": arch_fb,
                "struct_level_fallback": struct_fb,
                "struct_next_level_fallback": nxt_struct_fb,
                "level_drop_mm": round(zb_arch - zb_struct, 2),
                "dual_level_status": d_status,
                "add_top_cap_slab": (i + 1 == len(finish_elevs) - 1),
                "cap_storey_id": nxt["storey_id"],
                "cap_storey_name": nxt["storey_name"],
                "cap_struct_top_z_mm": zt_struct,
                "cap_struct_level_fallback": nxt_struct_fb,
            }
        else:
            storey_elev_map[sid] = {
                "storey_name": e["storey_name"],
                "z_bottom_mm": zb_arch,
                "z_top_mm": zb_arch + 1500.0,
                "arch_finish_z_mm": zb_arch,
                "struct_top_z_mm": zb_struct,
                "raw_struct_top_z_mm": raw_zb_struct,
                "struct_fill_to_arch_applied": fill_applied,
                "struct_next_top_z_mm": zb_struct + 1500.0,
                "arch_level_fallback": arch_fb,
                "struct_level_fallback": struct_fb,
                "struct_next_level_fallback": True,
                "level_drop_mm": round(zb_arch - zb_struct, 2),
                "dual_level_status": d_status,
                "add_top_cap_slab": False,
            }

    for v in views:
        vid = v["view_id"]
        if vid not in elev_by_id and v.get("is_roof") and finish_elevs:
            top_e = finish_elevs[-1]
            top_map = storey_elev_map.get(top_e["storey_id"], {})
            zb_arch = float(top_map.get("arch_finish_z_mm", top_e["elevation_mm"]))
            zb_struct = float(top_map.get("struct_top_z_mm", zb_arch))
            storey_elev_map[vid] = {
                "storey_name": top_e["storey_name"],
                "z_bottom_mm": zb_arch,
                "z_top_mm": zb_arch + 1500.0,
                "arch_finish_z_mm": zb_arch,
                "struct_top_z_mm": zb_struct,
                "raw_struct_top_z_mm": top_map.get("raw_struct_top_z_mm"),
                "struct_fill_to_arch_applied": bool(top_map.get("struct_fill_to_arch_applied", False)),
                "struct_next_top_z_mm": zb_struct + 1500.0,
                "arch_level_fallback": bool(top_map.get("arch_level_fallback", False)),
                "struct_level_fallback": bool(top_map.get("struct_level_fallback", True)),
                "struct_next_level_fallback": True,
                "level_drop_mm": round(zb_arch - zb_struct, 2),
                "dual_level_status": str(top_map.get("dual_level_status", "缺值回退")),
                "add_top_cap_slab": False,
            }
    return storeys, storey_elev_map


def _backfill_struct_elevs_from_plans(
    storey_elev_map: dict[str, dict],
    struct_plan_elevs_mm: dict[str, float],
    *,
    struct_fill_to_arch: bool = False,
) -> list[str]:
    """
    仅对 Codex 双轨标高缺值层（struct_level_fallback=True）且已通过 P07 对齐的
    梁/板图标题提供一致显式标高时补齐 `struct_top_z_mm`，不覆盖已有实测值。
    """
    if not storey_elev_map or not struct_plan_elevs_mm:
        return []
    updated: list[str] = []
    for sid, z_val in struct_plan_elevs_mm.items():
        em = storey_elev_map.get(sid)
        if not em or not em.get("struct_level_fallback"):
            continue
        raw_z = float(z_val)
        arch_z = float(em.get("arch_finish_z_mm", em.get("z_bottom_mm", 0.0)))
        fill_applied = False
        if struct_fill_to_arch and raw_z < arch_z:
            eff_z = arch_z
            fill_applied = True
        else:
            eff_z = raw_z
        em["raw_struct_top_z_mm"] = raw_z
        em["struct_top_z_mm"] = eff_z
        em["struct_fill_to_arch_applied"] = fill_applied
        em["struct_level_fallback"] = False
        em["struct_level_source"] = "struct_plan_title"
        em["level_drop_mm"] = round(arch_z - eff_z, 2)
        em["dual_level_status"] = "结构图标题补齐"
        updated.append(sid)

    if updated:
        updated_set = set(updated)
        ordered = sorted(
            [s for s in storey_elev_map if s != "RF"],
            key=lambda s: float(storey_elev_map[s]["z_bottom_mm"]),
        )
        for i in range(len(ordered) - 1):
            cur_sid, nxt_sid = ordered[i], ordered[i + 1]
            if nxt_sid in updated_set:
                nxt_em = storey_elev_map[nxt_sid]
                cur_em = storey_elev_map[cur_sid]
                cur_em["struct_next_top_z_mm"] = float(nxt_em["struct_top_z_mm"])
                cur_em["struct_next_level_fallback"] = False
                if cur_em.get("cap_storey_id") == nxt_sid:
                    cur_em["cap_struct_top_z_mm"] = float(nxt_em["struct_top_z_mm"])
                    cur_em["cap_struct_level_fallback"] = False
    return updated


def _build_main_building_envelope(
    f1_frame: dict | None,
    walls_by_storey: dict[str, list[dict]],
    grid_margin_mm: float = 3000.0,
    wall_margin_mm: float = 2500.0,
) -> Polygon | None:
    """
    基于首层主轴网外接框与全楼层墙体主要连通块（兼容 T 型/裙房+主楼多翼建筑）构建通用建筑主包络，
    自动剔除飘落在建筑外的图签、节点大样与杂线误检构件（零依赖 reference.ifc）。
    """
    parts: list[Polygon] = []
    if f1_frame:
        gx = f1_frame.get("global_x_axes_mm") or {}
        gy = f1_frame.get("global_y_axes_mm") or {}
        if len(gx) >= 2 and len(gy) >= 2:
            x0, x1 = min(gx.values()), max(gx.values())
            y0, y1 = min(gy.values()), max(gy.values())
            if (x1 - x0) >= 2000.0 and (y1 - y0) >= 2000.0:
                parts.append(box(x0 - grid_margin_mm, y0 - grid_margin_mm, x1 + grid_margin_mm, y1 + grid_margin_mm))

    w_polys = []
    for storey_walls in walls_by_storey.values():
        for w in storey_walls:
            prof = w.get("profile_mm")
            if prof and len(prof) >= 3:
                p = Polygon(prof)
                if p.is_valid and p.area > 0:
                    w_polys.append(p.buffer(wall_margin_mm, join_style=2))
    if w_polys:
        u = unary_union(w_polys)
        if not u.is_empty:
            if u.geom_type == "MultiPolygon":
                max_area = max(g.area for g in u.geoms)
                for g in u.geoms:
                    if g.area >= max(15_000_000.0, 0.10 * max_area):
                        parts.append(Polygon(g.exterior))
            else:
                parts.append(Polygon(u.exterior))

    if not parts:
        return None
    env = unary_union(parts)
    return env if not env.is_empty else None


def _is_roof_line_layer(layer_name: str) -> bool:
    u = layer_name.upper()
    if not (("ROOF" in u) or ("屋" in layer_name)):
        return False
    return not any(
        s in u for s in ("TEXT", "DIM", "SYMB", "HATCH", "NOTE", "GRID", "DRNG", "DRAIN", "SLOPE")
    ) and not any(s in layer_name for s in ("标注", "文字", "填充", "排水", "坡度", "找坡"))


def _extract_roof_skeleton_lines_with_handles(
    doc_arch,
    views: list[dict],
    frames: dict[str, dict],
) -> tuple[list[tuple[tuple[float, float], tuple[float, float]]], list[str]]:
    """
    从已对齐的屋顶平面图（`is_roof=True` 或 `view_id == 'RF'`）提取屋面坡线/屋脊/檐口 `LINE` 骨架与真实句柄。
    """
    roof_views = [v for v in views if (v.get("is_roof") or v.get("view_id") == "RF") and v["view_id"] in frames]
    if not roof_views:
        return [], []

    out_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    out_handles: list[str] = []
    for rv in roof_views:
        x0, y0, x1, y1 = rv["bbox_mm"]
        mat = frames[rv["view_id"]]["transform_2d"]
        for ent in doc_arch.modelspace().query("LINE"):
            if not _is_roof_line_layer(ent.dxf.layer):
                continue
            s, t = ent.dxf.start, ent.dxf.end
            mx, my = (float(s.x) + float(t.x)) * 0.5, (float(s.y) + float(t.y)) * 0.5
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            ga = apply_transform_2d((float(s.x), float(s.y)), mat)
            gb = apply_transform_2d((float(t.x), float(t.y)), mat)
            if math.hypot(gb[0] - ga[0], gb[1] - ga[1]) >= 300.0:
                out_segs.append(((float(ga[0]), float(ga[1])), (float(gb[0]), float(gb[1]))))
                raw_h = ent.dxf.get("handle", None)
                out_handles.append(str(raw_h).strip() if (raw_h is not None and str(raw_h).strip()) else "")
    return out_segs, out_handles


def _extract_roof_skeleton_lines(
    doc_arch,
    views: list[dict],
    frames: dict[str, dict],
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """
    从已对齐的屋顶平面图（`is_roof=True` 或 `view_id == 'RF'`）提取屋面坡线/屋脊/檐口 `LINE` 骨架，
    返回全局坐标系下的线段列表 `[((x1, y1), (x2, y2)), ...]`（过滤 <300 mm 短线）。
    """
    segs, _ = _extract_roof_skeleton_lines_with_handles(doc_arch, views, frames)
    return segs


def _extract_void_texts_by_storey(
    doc_arch,
    views: list[dict],
    frames: dict[str, dict],
) -> dict[str, list[tuple[float, float, str]]]:
    """从各层已对齐建筑平面图收集明确洞口/中庭/挑空文字（仅用于楼板正证据留洞判定）。"""
    void_kws = ("洞", "挑空", "上空", "天井", "中庭", "采光井", "板洞", "电梯井")
    out: dict[str, list[tuple[float, float, str]]] = {}
    for v in views:
        vid = v["view_id"]
        if vid not in frames or v.get("is_roof") or vid == "RF":
            continue
        x0, y0, x1, y1 = v["bbox_mm"]
        mat = frames[vid]["transform_2d"]
        sids = list(v.get("storey_ids", [vid]))
        for ent in doc_arch.modelspace().query("TEXT MTEXT"):
            tx, ty = get_text_anchor_xy(ent)
            if not (x0 <= tx <= x1 and y0 <= ty <= y1):
                continue
            txt = get_text_content(ent).strip()
            if not txt or len(txt) > 16:
                continue
            if any(kw in txt for kw in void_kws):
                gx, gy = apply_transform_2d((tx, ty), mat)
                for sid in sids:
                    out.setdefault(sid, []).append((float(gx), float(gy), txt))
    return out


def _extract_roof_spot_elevations(
    doc_arch,
    views: list[dict],
    frames: dict[str, dict],
    top_eave_z_mm: float,
) -> list[tuple[float, float, float]]:
    """
    从已对齐的屋顶平面图（`is_roof=True` 或 `view_id == 'RF'`）提取全局坐标系下的屋面高程点
    `[(gx, gy, z_mm), ...]`，自动排除轴号圆圈内数字及坡度百分数文字。
    """
    roof_views = [v for v in views if (v.get("is_roof") or v.get("view_id") == "RF") and v["view_id"] in frames]
    if not roof_views:
        return []

    axis_circles: list[tuple[float, float, float]] = []
    for ent in iter_grid_entities(doc_arch):
        if ent.dxftype() == "CIRCLE" and is_grid_bubble_layer(ent.dxf.layer):
            r = float(ent.dxf.radius)
            if 120.0 <= r <= 1500.0:
                c = ent.dxf.center
                axis_circles.append((float(c.x), float(c.y), r))

    z_lo = float(top_eave_z_mm) - 500.0
    z_hi = float(top_eave_z_mm) + 6000.0
    spot_pts: list[tuple[float, float, float]] = []

    for rv in roof_views:
        x0, y0, x1, y1 = rv["bbox_mm"]
        mat = frames[rv["view_id"]]["transform_2d"]
        local_circles = [
            (cx, cy, r) for cx, cy, r in axis_circles
            if (x0 - r) <= cx <= (x1 + r) and (y0 - r) <= cy <= (y1 + r)
        ]
        for ent in doc_arch.modelspace().query("TEXT MTEXT"):
            tx, ty = get_text_anchor_xy(ent)
            if not (x0 <= tx <= x1 and y0 <= ty <= y1):
                continue
            txt = get_text_content(ent).strip()
            if not txt or "%" in txt:
                continue
            m = ROOF_SPOT_Z_RE.match(txt)
            if not m:
                continue
            zm = float(m.group(1)) * 1000.0
            if not (z_lo <= zm <= z_hi):
                continue
            if any(math.hypot(tx - cx, ty - cy) <= r * 1.15 for cx, cy, r in local_circles):
                continue
            gx, gy = apply_transform_2d((tx, ty), mat)
            spot_pts.append((float(gx), float(gy), float(zm)))
    return spot_pts


def _partition_elements_by_envelope(
    elems: list[dict],
    env_poly: Polygon | None,
) -> tuple[list[dict], list[dict]]:
    """划分主楼包络内保留构件与包络外暂缓构件（严禁静默丢弃）。"""
    if env_poly is None or not elems:
        return elems, []
    kept: list[dict] = []
    dropped: list[dict] = []
    for el in elems:
        prof = el.get("profile_mm")
        if not prof or len(prof) < 3:
            dropped.append(el)
            continue
        p = Polygon(prof)
        if not p.is_valid:
            dropped.append(el)
            continue
        if env_poly.contains(p.centroid):
            kept.append(el)
        else:
            dropped.append(el)
    return kept, dropped


def _filter_elements_by_envelope(elems: list[dict], env_poly: Polygon | None) -> list[dict]:
    """仅保留平面质心落在主楼有效包络内的构件（兼容既有调用方）。"""
    kept, _ = _partition_elements_by_envelope(elems, env_poly)
    return kept


def _rebind_opening_hosts(openings: list[dict], walls: list[dict]) -> int:
    """
    通用宿主重绑定：在标准层展开（重写 element_id）与墙体留洞切分（-P1/-SL1/-LN1）之后，
    确保门窗/幕墙的 host_id 指向当层真实存在的墙体 ID，消除跨名/断链引用。
    返回重绑定数量。
    """
    if not openings or not walls:
        return 0
    wall_by_storey: dict[str, list[dict]] = {}
    for w in walls:
        wall_by_storey.setdefault(str(w.get("storey_id", "")), []).append(w)

    tree_cache: dict[str, tuple[list[dict], list[Polygon], STRtree]] = {}
    rebound = 0
    for op in openings:
        sid = str(op.get("storey_id", ""))
        swalls = wall_by_storey.get(sid)
        if not swalls:
            continue
        id_set = {w["element_id"] for w in swalls}
        hid = op.get("host_id")
        if hid in id_set:
            continue
        prof = op.get("void_profile_mm") or op.get("profile_mm")
        if not prof or len(prof) < 3:
            op["host_id"] = None
            continue
        op_poly = Polygon(prof)
        if not op_poly.is_valid or op_poly.area <= 0:
            op["host_id"] = None
            continue
        if sid not in tree_cache:
            w_list: list[dict] = []
            w_polys: list[Polygon] = []
            for w in swalls:
                wp = Polygon(w["profile_mm"]) if w.get("profile_mm") else None
                if wp is not None and wp.is_valid and wp.area > 0:
                    w_list.append(w)
                    w_polys.append(wp)
            if not w_polys:
                op["host_id"] = None
                continue
            tree_cache[sid] = (w_list, w_polys, STRtree(w_polys))
        w_list, w_polys, w_tree = tree_cache[sid]
        query_geom = op_poly.buffer(80.0)
        best_id = None
        best_score = None
        for idx in w_tree.query(query_geom):
            idx = int(idx)
            wp = w_polys[idx]
            inter_a = op_poly.buffer(30.0).intersection(wp).area
            dist_v = op_poly.distance(wp)
            if dist_v > 150.0 and inter_a <= 0.0:
                continue
            # 优先实体段（非窗台/过梁碎片），其次相交面积大、距离近
            wid = w_list[idx]["element_id"]
            is_infill = 1 if ("-SL" in wid or "-LN" in wid) else 0
            score = (is_infill, -inter_a, dist_v)
            if best_score is None or score < best_score:
                best_score = score
                best_id = wid
        if best_id is not None:
            op["host_id"] = best_id
            rebound += 1
        else:
            op["host_id"] = None
    return rebound


def _clone_to_storey(
    elems: list[dict],
    prefix: str,
    sid: str,
    elev: dict,
    base_zb: float,
    view_id: str,
    is_expanded: bool,
) -> list[dict]:
    """将标准层识别出的构件平移复制到指定楼层标高并分配全局唯一 element_id。"""
    dz = float(elev["z_bottom_mm"]) - base_zb
    cloned: list[dict] = []
    for idx, el in enumerate(elems, start=1):
        ce = dict(el)
        ce["element_id"] = f"{prefix}-{sid}-{idx:03d}"
        ce["storey_id"] = sid
        ce["storey_name"] = elev["storey_name"]
        ce["z_bottom_mm"] = round(float(el["z_bottom_mm"]) + dz, 2)
        ce["z_top_mm"] = round(float(el["z_top_mm"]) + dz, 2)
        if is_expanded:
            ce["provenance"] = {**el.get("provenance", {}), "expanded_from_view": view_id}
        cloned.append(ce)
    return cloned


def run_pipeline_v01(
    case_dir: str | Path,
    out_dir: str | Path,
    *,
    evidence_policy: str = "balanced",
    allow_heuristic_footing: bool = False,
) -> dict:
    """
    执行八类全构件端到端转化闭环（含 P0 证据分级、双轨标高、决策落地与 P07 对齐门禁），
    输出中间 JSON、`held.json`、`anti_hallucination_report.json`、`<case_id>.ifc` 与独立回读报告。
    """
    if evidence_policy not in EVIDENCE_POLICIES:
        raise ValueError(f"不支持的证据策略: {evidence_policy!r}，仅允许 {EVIDENCE_POLICIES}")
    t0 = time.perf_counter()
    cdir = Path(case_dir).resolve()
    odir = Path(out_dir).resolve()
    odir.mkdir(parents=True, exist_ok=True)
    case_id = cdir.name
    held_items: list[dict] = []

    # 1. 白名单输入检查（绝不触碰 reference.ifc）
    inputs = _check_required_inputs(cdir)

    # 2. 解析题规 instruction.md + 只读调用 Codex 方案决策（无盘薄适配）
    spec = parse_instruction(inputs["instruction_md"])
    _write_json(odir / "spec.json", spec)
    decisions_res = run_case_decisions(cdir)
    exclusion_keywords = _extract_sheet_exclusion_keywords(decisions_res.get("exclusions") or [])
    has_main_building_only = any(
        "主体建筑" in str(r.get("rule", "")) for r in (decisions_res.get("restrictions") or [])
    )

    # 3. 读取建筑与结构 DXF 并核对单位
    doc_arch = ezdxf.readfile(str(inputs["arch_dxf"]))
    doc_struct = ezdxf.readfile(str(inputs["struct_dxf"]))
    unit_audit = [
        _check_dxf_unit_compat(doc_arch, spec["unit"], "architecture.dxf"),
        _check_dxf_unit_compat(doc_struct, spec["unit"], "structure.dxf"),
    ]
    _write_json(odir / "unit_audit.json", unit_audit)

    # 3.5 只读调用 Codex 提取双轨标高（建筑完成面 / 结构板顶）与排除图框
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

    # 4. 建筑图自动分幅（应用题面排除词）
    arch_excluded: list[dict] = []
    views = detect_floor_plan_views(
        doc_arch,
        discipline="arch",
        exclusion_keywords=exclusion_keywords,
        excluded_out=arch_excluded,
    )
    held_items.extend(arch_excluded)
    _write_json(odir / "views.json", views)

    # 5. 建筑图轴网识别与多层对齐（首层优先 + P07 对齐硬门禁）
    arch_held_views: list[dict] = []
    frames = align_all_floor_views(doc_arch, views, spec, held_views=arch_held_views)
    held_items.extend(arch_held_views)
    _write_json(odir / "frames.json", frames)

    # 6. 自动提取/复用楼层标高表 + 融合 Codex 双轨标高映射（尊重“结构标高与建筑不符”轻质回填说明）
    struct_fill_to_arch = has_struct_fill_to_arch_note(doc_struct)
    elevations = extract_storey_elevations(doc_arch, views, spec, doc_struct=doc_struct)
    _write_json(odir / "elevations.json", elevations)
    storeys, storey_elev_map = _resolve_storey_elevations(
        views,
        elevations,
        dual_levels=codex_ctx["dual_levels"],
        struct_fill_to_arch=struct_fill_to_arch,
    )

    # 7. 解析建筑图门窗表
    opening_schedule = parse_opening_schedule(doc_arch)

    # 8. 建筑图全楼层识别：墙 + 门窗 + 幕墙 + 留洞 + 柱（屋顶 RF 仅提女儿墙）
    walls_by_storey: dict[str, list[dict]] = {}
    columns_by_storey: dict[str, list[dict]] = {}
    stairwells_by_storey: dict[str, list] = {}
    stair_floor_entries: list[dict] = []
    roof_parapet_walls: list[dict] = []
    raw_wall_segs_f1: list[dict] = []

    all_walls: list[dict] = []
    all_columns: list[dict] = []
    all_openings: list[dict] = []
    all_curtains: list[dict] = []
    all_stairs: list[dict] = []
    all_railings: list[dict] = []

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
        b_zb = float(base_elev["z_bottom_mm"])
        b_zt = float(base_elev["z_top_mm"])

        # 8.1 双线墙
        raw_walls, raw_segs = detect_walls_in_view(
            doc_arch, v, frames[vid], z_bottom_mm=b_zb, z_top_mm=b_zt
        )
        # 8.2 门、窗、幕墙
        base_dw, base_cw = detect_openings_in_view(
            doc_arch, v, frames[vid], raw_walls, b_zb, b_zt, schedule=opening_schedule
        )
        # 8.3 墙体留洞 + 窗台/过梁墙
        voided_walls = apply_openings_to_walls(raw_walls, base_dw, b_zb, b_zt)
        # 8.4 建筑图柱（默认关闭通用填充层避免误采墙体短段）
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

    # 8.5 跨楼层竖向楼梯井筒对齐 + 首层双跑补全 + 顶层停跑过滤 + 三通道栏杆生成
    stairs_by_storey, stairwells_by_storey, railings_by_storey = build_stairs_and_railings_across_storeys(
        doc_arch, stair_floor_entries
    )
    all_stairs = [e for lst in stairs_by_storey.values() for e in lst]
    all_railings = [e for lst in railings_by_storey.values() for e in lst]

    # 9. 结构图分幅对齐（含排除词与 P07 对齐硬门禁）-> 补齐柱 + 识别平法梁 + 默认板厚
    f1_frame = frames.get("F1")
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

    # 先识别结构梁（供柱竖向补缺的“转换梁区”负证据使用）
    all_beams = detect_beams_from_struct(doc_struct, struct_info, storey_elev_map)
    beams_by_storey: dict[str, list[dict]] = {}
    for b in all_beams:
        beams_by_storey.setdefault(b["storey_id"], []).append(b)
    col_neg_zones = _build_column_negative_zones(stairwells_by_storey, beams_by_storey, storey_elev_map)

    # 结构柱优先：若某楼层从已对齐的结构柱图检出 ≥4 根柱，直接采用结构柱（精度最高且无墙体填充误采）
    struct_cols_by_storey = detect_columns_from_struct(
        doc_struct, struct_info, storey_elev_map, columns_by_storey,
        negative_zones_by_storey=col_neg_zones, held_out=held_items,
    )
    final_columns_by_storey: dict[str, list[dict]] = {}
    all_sids_cols = set(columns_by_storey) | set(struct_cols_by_storey)
    for sid in sorted(all_sids_cols):
        scols = struct_cols_by_storey.get(sid, [])
        acols = columns_by_storey.get(sid, [])
        final_columns_by_storey[sid] = scols if len(scols) >= 4 else (acols if acols else scols)
    all_columns = [c for lst in final_columns_by_storey.values() for c in lst]
    columns_by_storey = final_columns_by_storey

    # 10. 通用建筑主包络过滤（暂缓飘出主楼外的大样杂构件，严禁静默丢弃）
    rebound_hosts = 0
    rebound_rail_hosts = 0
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

        all_beams, dropped_beams = _partition_elements_by_envelope(all_beams, main_env)
        _hold_dropped(dropped_beams)
        beams_by_storey = {}
        for b in all_beams:
            beams_by_storey.setdefault(b["storey_id"], []).append(b)

        all_stairs, dropped_stairs = _partition_elements_by_envelope(all_stairs, main_env)
        _hold_dropped(dropped_stairs)
        all_railings, dropped_railings = _partition_elements_by_envelope(all_railings, main_env)
        _hold_dropped(dropped_railings)
        all_openings, dropped_openings = _partition_elements_by_envelope(all_openings, main_env)
        _hold_dropped(dropped_openings)
        all_curtains, dropped_curtains = _partition_elements_by_envelope(all_curtains, main_env)
        _hold_dropped(dropped_curtains)
        roof_parapet_walls, dropped_pp = _partition_elements_by_envelope(roof_parapet_walls, main_env)
        _hold_dropped(dropped_pp)
        stairwells_by_storey = {
            sid: [w for w in ws if w.is_valid and main_env.contains(w.centroid)]
            for sid, ws in stairwells_by_storey.items()
        }

    # 包络过滤后二次确认门窗宿主重绑定，确保零悬空引用
    rebound_hosts = _rebind_opening_hosts(all_openings, all_walls)
    valid_host_ids = {w["element_id"] for w in all_walls} | {o["element_id"] for o in all_openings}
    for r in all_railings:
        if r.get("host_id") and r["host_id"] not in valid_host_ids:
            r["host_id"] = None
            rebound_rail_hosts += 1

    # 10.5 通用柱 Z 轴延伸（底：基础顶标高；顶：仅确认为坡屋面时才按屋面高程曲面延伸）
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
        columns_by_storey,
        storey_elev_map,
        foundation_top_z_mm=f_top_z,
        roof_spot_pts_mm=(roof_spot_pts if is_pitched_roof else []),
    )
    all_columns = [c for lst in columns_by_storey.values() for c in lst]

    # 10.6 筏板基础建筑：最低层贴地墙向下延伸至筏板顶标高（独基+地梁建筑保持原位不动）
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
    if roof_parapet_walls and not is_pitched_roof:
        all_walls = all_walls + roof_parapet_walls

    # 11. 生成扣楼梯井洞口的楼板、屋顶盖板（含 3D 坡屋面与出屋面小屋面）与结构基础
    slab_thick = float(struct_info.get("default_slab_thickness_mm", 120.0))
    all_slabs = build_approx_slabs_from_walls(
        walls_by_storey,
        storey_elev_map,
        slab_thickness_mm=slab_thick,
        columns_by_storey=columns_by_storey,
        stairwells_by_storey=stairwells_by_storey,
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
        allow_auto_pad_footing=allow_heuristic_footing,
        allow_delaunay_fallback=False,
        strict_pitched_roof=True,
        held_out=held_items,
    )

    # 10.7 落实 Codex 方案决策选中分支（禁止未选分支并存）
    decisions_applied = _apply_case_decisions(
        decisions_res, all_walls, all_openings, all_stairs, all_railings, all_slabs, held_items
    )
    _write_json(odir / "decisions_summary.json", {
        "status": decisions_res["status"],
        "choices": decisions_res["choices"],
        "exclusions": decisions_res["exclusions"],
        "restrictions": decisions_res["restrictions"],
        "decisions_applied": decisions_applied,
        "errors": decisions_res["errors"],
    })

    all_elements = (
        all_walls
        + all_columns
        + all_beams
        + all_slabs
        + all_openings
        + all_curtains
        + all_stairs
        + all_railings
    )
    # 11.5 严格溯源标准化（严禁洗白）+ P08 真实体检 + 双策略证据门禁
    normalize_provenance_for_p08(all_elements)
    candidate_audit = audit_batch_with_p08(all_elements, storeys)
    exported_elements, policy_held = apply_evidence_policy(all_elements, policy=evidence_policy)
    held_items.extend(policy_held)
    p08_audit = audit_batch_with_p08(exported_elements, storeys)
    p08_audit["rebound_opening_hosts"] = rebound_hosts
    p08_audit["rebound_railing_hosts"] = rebound_rail_hosts
    frame_structure_audit = audit_frame_structure_consistency(
        columns_by_storey, beams_by_storey, all_slabs, storeys
    )

    _write_json(odir / "held.json", {
        "case_id": case_id,
        "evidence_policy": evidence_policy,
        "held_count": len(held_items),
        "items": held_items,
    })

    total_exp = len(exported_elements)
    t_counts = p08_audit["tier_counts"]
    held_by_reason = Counter(str(it.get("reason_code") or "unknown") for it in held_items)
    held_by_cat = Counter(str(it.get("category") or "unknown") for it in held_items)
    alignment_summary = {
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
    dual_levels_summary = {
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
    anti_hallucination_report = {
        "case_id": case_id,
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
        "dual_levels_status": codex_ctx["status"],
        "dual_levels_summary": dual_levels_summary,
        "alignment_gate_summary": alignment_summary,
        "frame_structure_audit": frame_structure_audit,
        "decisions_applied": decisions_applied,
    }
    _write_json(odir / "anti_hallucination_report.json", anti_hallucination_report)

    _write_json(odir / "parts_v01.json", {
        "case_id": case_id,
        "version": "v1.0-p0",
        "evidence_policy": evidence_policy,
        "elements": exported_elements,
    })
    _write_json(odir / "debug_f1_raw_wall_segs.json", raw_wall_segs_f1)

    # 12. 导出合规 IFC4（毫米单位，闭合 Body 几何）
    ifc_path = odir / f"{case_id}.ifc"
    export_summary = export_elements_to_ifc(
        elements=exported_elements,
        storeys=storeys,
        out_ifc_path=ifc_path,
        project_name=f"CAD2BIM_p0_{case_id}",
    )

    # 13. 独立几何回读校验
    verify_report = verify_ifc_independent(ifc_path, expected_count=len(exported_elements))
    _write_json(odir / "verify_readback.json", verify_report)

    elapsed_s = round(time.perf_counter() - t0, 2)
    category_counts = {
        "wall": sum(1 for e in exported_elements if e["category"] == "wall"),
        "column": sum(1 for e in exported_elements if e["category"] == "column"),
        "beam": sum(1 for e in exported_elements if e["category"] == "beam"),
        "slab": sum(1 for e in exported_elements if e["category"] == "slab"),
        "door": sum(1 for e in exported_elements if e["category"] == "door"),
        "window": sum(1 for e in exported_elements if e["category"] == "window"),
        "stair": sum(1 for e in exported_elements if e["category"] == "stair"),
        "railing": sum(1 for e in exported_elements if e["category"] == "railing"),
    }
    elevation_source = elevations[0].get("source_type", "unknown") if elevations else "none"
    summary = {
        "case_id": case_id,
        "version": "v1.0-p0",
        "evidence_policy": evidence_policy,
        "elapsed_seconds": elapsed_s,
        "views_detected": [v["view_id"] for v in views],
        "storeys": storeys,
        "elevation_source": elevation_source,
        "dual_levels_status": codex_ctx["status"],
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
    }
    _write_json(odir / "pipeline_summary.json", summary)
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
    args = parser.parse_args()
    summary = run_pipeline_v01(
        args.case_dir, args.out_dir,
        evidence_policy=args.evidence_policy,
        allow_heuristic_footing=args.allow_heuristic_footing,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
