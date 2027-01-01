# -*- coding: utf-8 -*-
"""
Codex 成果只读薄适配桥（零修改 Codex 文件，零读取 reference.ifc，零题号硬编码）。

P0 反幻觉治理核心职责：
1. `run_case_decisions(case_dir)`：复用 `io/requirements.py`、`decision_evidence.py`、`decisions.py`
   对单题执行无盘方案决策，返回结构化 `choices` / `exclusions` / `restrictions`；
2. `extract_codex_levels_and_exclusions(doc_arch, doc_struct, spec_codex, case_key)` 与
   `extract_dual_levels_via_codex(...)`：通过带块缓存的轻量化 `_FastLevelBlockReader`
   复用 `io/blocks.py`、`views/catalog.py`、`views/view_index.py`、`geo/levels.py`
   提取双轨独立标高（建筑完成面 / 结构板顶）与题面排除图框，缺值层保留 `None`；
3. `normalize_provenance_for_p08(elements)`：严禁“伪造洗白”（不再将缺失句柄伪造为 `"NONE"`、
   不再给无源构件硬填默认 `file="architecture.dxf"` 或默认 `confidence=0.7`），
   并为所有构件计算统一证据分级字段（`evidence_tier`、`fallback_reasons`、`derivation_basis`）；
4. `audit_batch_with_p08(elements, storeys)`：直接调用 `ifc_engine/records.py:validate_batch`
   输出真实拒收数、缺失句柄数、T1/T2/T3 分布及兜底原因统计；
5. `apply_evidence_policy(elements, policy)`：执行 `strict` / `balanced` 双策略门禁，
   被拦截或证据不足的构件统一转入 `held.json` 列表，严禁静默丢弃或伪装放行。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from cad2bim.decisions import compare
from cad2bim.decision_evidence import collect as collect_decision_evidence
from cad2bim.ifc_engine.record_schema import CLASSES, SOURCE_TYPES
from cad2bim.ifc_engine.records import validate_batch
from cad2bim.io.blocks import BlockReader
from cad2bim.io.requirements import read_spec
from cad2bim.views.catalog import FRAME as _CATALOG_FRAME_RE, catalog as catalog_build
from cad2bim.views.dxf_utils import is_grid_line_layer
from cad2bim.views.view_index import build_index

_VALID_SOURCE_TYPES = set(SOURCE_TYPES)
_VALID_GEOM_TYPES = {"vertical_extrusion", "opening"}
_INVALID_HANDLE_TOKENS = {"", "none", "null", "polygonized"}

EVIDENCE_TIER_T1 = "T1_EXPLICIT"
EVIDENCE_TIER_T2 = "T2_CONSTRAINED"
EVIDENCE_TIER_T3 = "T3_HEURISTIC"
EVIDENCE_POLICIES = ("balanced", "strict")

_T1_SOURCE_DETAILS = {
    "computed_double_line",
    "consolidated_whole_wall",
    "rf_perimeter_parapet_recovery",
    "struct_double_line_beam",
    "struct_shear_wall",
    "struct_shear_wall_supplemented",
    "column_contour",
    "insert_block",
    "vector_cluster",
    "curtain_double_line",
    "curtain_single_line",
    "struct_foundation_poly",
    "railing_layer_line",
    "roof_parapet_wall",
}

_T2_DERIVATION_BASIS: dict[str, str] = {
    "opening_infill_wall": "host_wall_span + opening_sill_head_z_constraints",
    "opening_infill_band": "host_wall_span + multi_opening_sill_head_z_constraints",
    "stair_stepped_waist_flight": "parallel_tread_lines + storey_elevation_delta",
    "stair_step_flight": "parallel_tread_lines + storey_elevation_delta",
    "stair_mid_landing": "paired_stair_flights + mid_storey_elevation",
    "stair_inner_sloped_balustrade": "paired_stair_flights + inner_well_gap_geometry",
    "stair_outer_sloped_handrail": "stair_flight_edge + storey_elevation_slope",
    "stair_landing_balustrade": "mid_landing_edge + inner_well_gap_geometry",
    "stair_outer_landing_side": "mid_landing_edge + enclosing_back_wall_constraint",
    "stair_outer_landing_back": "mid_landing_edge + enclosing_back_wall_constraint",
    "straight_skeleton_roof_facet": "roof_ridge_eave_skeleton + spot_elevation_planes",
    "struct_raft_foundation": "lowest_storey_footprint + explicit_raft_elevation_and_thickness",
    "wall_col_beam_envelope_slab": "walls_columns_beams_envelope + stairwell_void_deduction",
    "wall_col_beam_envelope_roof": "top_storey_envelope + upper_elevation_constraint",
    "struct_beam_grid_roof_cap": "upper_storey_beam_grid_closure + explicit_roof_elevation",
    "struct_beam_grid_roof_cap_with_eaves": "upper_storey_beam_grid_closure + cantilevered_eave_envelope",
    "struct_legend_drop_slab": "struct_legend_swatch_hatch_match + explicit_relative_drop_rule",
    "struct_legend_local_thickness": "struct_legend_swatch_hatch_match + explicit_local_thickness_rule",
    "verified_tier2_roof_parapet": "verified_cad_elevation_column + upper_roof_slab_perimeter_boundary",
    "struct_shaded_drop_slab": "struct_shaded_note_hatch_match + explicit_drop_offset_rule",
    "setback_podium_roof": "lower_vs_upper_storey_envelope_diff + beam_elevation_check",
    "penthouse_high_beam_roof": "elevated_beam_cluster_envelope + explicit_beam_z_top",
    "beam_col_polygonize_slab": "aligned_beam_column_edge_polygonize + stairwell_void_single_deduction",
    "struct_stepped_foundation": "nested_foundation_contours + bottom_up_stacking_containment",
}

_T3_SOURCE_DETAILS = {
    "column_pad_footing_auto",
    "text_anchored_window_guardrail",
    "vertical_continuity_fill",
    "delaunay_pitched_roof",
    "stair_auto_railing",
}

_T3_FALLBACK_REASONS = {
    "slab_envelope_fallback",
    "beam_height_fallback",
    "opening_dim_fallback",
    "column_pad_footing_auto_heuristic",
    "text_anchored_window_guardrail_heuristic",
    "vertical_continuity_fill",
    "delaunay_pitched_roof_fallback",
    "stair_auto_railing_heuristic",
}


def run_case_decisions(case_dir: str | Path) -> dict[str, Any]:
    """
    对单题执行内存态方案决策（绕开 P01 磁盘清单强校验），异常时安全降级为空决策。
    """
    cdir = Path(case_dir).resolve()
    inst_path = cdir / "instruction.md"
    arch_path = cdir / "input" / "architecture.dxf"
    out: dict[str, Any] = {
        "status": "skipped",
        "spec": None,
        "choices": [],
        "exclusions": [],
        "restrictions": [],
        "errors": [],
    }
    try:
        spec = read_spec(inst_path, cdir.name)
        out["spec"] = spec
        out["exclusions"] = list(spec.get("exclusions") or [])
        out["restrictions"] = list(spec.get("restrictions") or [])
    except Exception as exc:
        out["errors"].append(f"read_spec: {type(exc).__name__}: {exc}")
        return out

    raw_choices = spec.get("choices") or []
    if not raw_choices:
        out["status"] = "ok_no_choices"
        return out

    try:
        evidences = collect_decision_evidence(arch_path, spec)
        resolved = []
        for idx, (group, (rows, note)) in enumerate(zip(raw_choices, evidences, strict=True), start=1):
            dec = compare(group, rows, note)
            picked = dec["automatic"]
            resolved.append({
                "id": f"{cdir.name}:{idx}",
                "object": dec["object"],
                "condition": dec.get("condition"),
                "selected": picked,
                "option": dec["options"]["AB".index(picked)],
                "basis": dec["rule"],
                "reason": dec["reason"],
            })
        out["choices"] = resolved
        out["status"] = "ok"
    except Exception as exc:
        # 证据采集失败时仍保留题面原文默认选项（按先列出的 A，不做越界推断）
        out["errors"].append(f"collect: {type(exc).__name__}: {exc}")
        out["choices"] = [
            {
                "id": f"{cdir.name}:{idx}",
                "object": g["object"],
                "condition": g.get("condition"),
                "selected": "A",
                "option": g["options"][0],
                "basis": "first_permitted_fallback",
                "reason": str(exc),
            }
            for idx, g in enumerate(raw_choices, start=1)
        ]
        out["status"] = "ok_fallback"
    return out


class _FastLevelBlockReader(BlockReader):
    """
    轻量化只读 BlockReader 子类（不修改 Codex `io/blocks.py`）：
    通过块级记忆化剪枝，仅展开确实包含文字、图框多段线或轴线的 INSERT 块，
    显著降低 `extract_codex_levels_and_exclusions()` 的内存与耗时。
    """

    def __init__(self, emit, source_file: str, factor: float = 1.0, max_depth: int = 8):
        super().__init__(emit, source_file, factor=factor, max_depth=max_depth)
        self._blk_has_wanted: dict[tuple[str, str], bool] = {}
        self._doc = None

    def _has_wanted(self, name: str, parent_layer: str, depth: int = 0) -> bool:
        key = (name, parent_layer)
        cached = self._blk_has_wanted.get(key)
        if cached is not None:
            return cached
        if depth > self.max_depth or self._doc is None:
            return False
        try:
            blk = self._doc.blocks.get(name)
        except Exception:
            self._blk_has_wanted[key] = False
            return False
        if blk is None:
            self._blk_has_wanted[key] = False
            return False
        # 先置 False 防递归环
        self._blk_has_wanted[key] = False
        for child in blk:
            et = child.dxftype()
            if et in ("TEXT", "MTEXT", "ATTRIB"):
                self._blk_has_wanted[key] = True
                return True
            ly = child.dxf.get("layer", "0")
            eff = parent_layer if ly == "0" else ly
            if et in ("LWPOLYLINE", "POLYLINE") and _CATALOG_FRAME_RE.search(eff):
                self._blk_has_wanted[key] = True
                return True
            if et == "LINE" and is_grid_line_layer(eff):
                self._blk_has_wanted[key] = True
                return True
            if et == "INSERT":
                sub = child.dxf.get("name", "")
                if sub and self._has_wanted(sub, eff, depth + 1):
                    self._blk_has_wanted[key] = True
                    return True
        return False

    def read(self, doc):
        self._doc = doc
        super().read(doc)

    def visit(self, e, m, path, visited, owner):
        et = e.dxftype()
        d = e.dxf
        layer = d.get("layer", "0")
        eff = owner["layer"] if owner and layer == "0" else layer
        if et == "INSERT":
            if not e.attribs and not self._has_wanted(d.name, eff):
                return
            super().visit(e, m, path, visited, owner)
            return
        if et in ("TEXT", "MTEXT", "ATTRIB"):
            super().visit(e, m, path, visited, owner)
            return
        if et in ("LWPOLYLINE", "POLYLINE") and _CATALOG_FRAME_RE.search(eff):
            super().visit(e, m, path, visited, owner)
            return
        if et == "LINE" and is_grid_line_layer(eff):
            super().visit(e, m, path, visited, owner)
            return


def _build_codex_exclusion_rules(exclusions: list[Any]) -> list[dict[str, Any]]:
    """将题面排除词字符串列表转为 Codex `catalog()` 所需的规则字典列表。"""
    rules: list[dict[str, Any]] = []
    for item in exclusions or []:
        if isinstance(item, dict) and item.get("keyword"):
            rules.append(item)
            continue
        if not isinstance(item, str):
            continue
        term = item.strip()
        if not term:
            continue
        if term.startswith("独立") or term.endswith("工艺详图"):
            kw = term.removeprefix("独立").strip()
            if kw:
                rules.append({"keyword": kw, "term": term})
    return rules


def extract_codex_levels_and_exclusions(
    doc_arch,
    doc_struct,
    spec_codex: dict | None,
    case_key: str = "case",
) -> dict[str, Any]:
    """
    复用 Codex `_FastLevelBlockReader` + `views/catalog` + `views/view_index` + `geo/levels`
    一次性提取双轨标高与题面排除图框。
    """
    out: dict[str, Any] = {
        "status": "skipped",
        "dual_levels": {},
        "excluded_frames": {"architecture": [], "structure": []},
        "notes": [],
        "error": None,
    }
    if not spec_codex:
        return out
    try:
        import re
        from ezdxf.lldxf.encoding import decode_mif_to_unicode
        from cad2bim.geo.levels import extract as extract_levels
    except Exception as exc:
        out["status"] = "error"
        out["error"] = f"import: {type(exc).__name__}: {exc}"
        return out

    try:
        docs_by_disc: dict[str, dict] = {}
        texts_by_disc: dict[str, list[dict]] = {}
        exclusion_rules = _build_codex_exclusion_rules(spec_codex.get("exclusions") or [])
        for disc, doc, fname in (
            ("architecture", doc_arch, "architecture.dxf"),
            ("structure", doc_struct, "structure.dxf"),
        ):
            rows: list[dict] = []

            def _emit(row: dict, _rows=rows) -> None:
                if not row.get("invisible"):
                    _rows.append(row)

            reader = _FastLevelBlockReader(_emit, fname, factor=1.0, max_depth=8)
            reader.read(doc)
            texts_by_disc[disc] = [
                {
                    "id": r["id"],
                    "layer": r["layer"],
                    "x": r["anchor_mm"][0],
                    "y": r["anchor_mm"][1],
                    "text": re.sub(r"\s+", "", decode_mif_to_unicode(r["text"]))
                    .replace("%%p", "±")
                    .replace("%%P", "±"),
                }
                for r in rows
                if r["type"] in ("TEXT", "MTEXT", "ATTRIB") and r.get("text")
            ]
            cat_doc, _, _ = catalog_build(rows, case_key, disc, exclusion_rules)
            del rows
            docs_by_disc[disc] = cat_doc
            out["excluded_frames"][disc] = [
                {
                    "frame_id": f.get("frame_id"),
                    "title": f.get("title"),
                    "sheet_number": f.get("sheet_number"),
                    "bbox_mm": f.get("bbox_mm"),
                    "exclusion": f.get("exclusion"),
                }
                for f in cat_doc.get("frames", [])
                if f.get("exclusion")
            ]

        index = build_index(docs_by_disc["architecture"], docs_by_disc["structure"])
        levels_res = extract_levels(spec_codex, index, docs_by_disc, texts_by_disc)
        dual: dict[str, dict[str, Any]] = {}
        for fl in levels_res.get("floors", []):
            az = fl.get("arch_finish_z_mm")
            sz = fl.get("struct_top_z_mm")
            drop = (float(az) - float(sz)) if (az is not None and sz is not None) else None
            dual[fl["storey_id"]] = {
                "arch_finish_z_mm": float(az) if az is not None else None,
                "struct_top_z_mm": float(sz) if sz is not None else None,
                "drop_mm": drop,
                "status": fl.get("status"),
                "issues": list(fl.get("issues") or []),
            }
        out["dual_levels"] = dual
        out["notes"] = list(levels_res.get("notes") or [])
        out["status"] = "ok"
        return out
    except Exception as exc:
        out["status"] = "error"
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out


def extract_dual_levels_via_codex(
    doc_arch,
    doc_struct,
    spec_codex: dict | None,
    case_key: str = "case",
) -> dict[str, dict[str, Any]]:
    """
    复用 Codex `BlockReader` + `views/catalog` + `views/view_index` + `geo/levels` 提取双轨标高。
    返回 `{storey_id: {"arch_finish_z_mm": ..., "struct_top_z_mm": ..., "drop_mm": ..., "status": ...}}`。
    """
    res = extract_codex_levels_and_exclusions(doc_arch, doc_struct, spec_codex, case_key=case_key)
    return res["dual_levels"]


def clean_handles(prov: dict | None) -> list[str]:
    """提取真实、非空、非伪造的 DXF 图元句柄列表（过滤 None/"NONE"/"polygonized" 等假句柄）。"""
    if not isinstance(prov, dict):
        return []
    raw_items: list[Any] = []
    if isinstance(prov.get("handles"), (list, tuple)):
        raw_items.extend(prov["handles"])
    if "handle" in prov:
        raw_items.append(prov.get("handle"))
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        if item is None:
            continue
        s = str(item).strip()
        if s.lower() in _INVALID_HANDLE_TOKENS:
            continue
        if s not in seen:
            seen.add(s)
            cleaned.append(s)
    return cleaned


def _has_real_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def parse_codex_beam_mark(text: str) -> tuple[str, int, str, tuple[int, int]] | None:
    """只读复用 Codex `geo/framing.py:beam_mark(allow_wkl=True)` 解析平法集中标注。"""
    if not text:
        return None
    try:
        from cad2bim.geo.framing import beam_mark
        return beam_mark(text, allow_wkl=True)
    except Exception:
        return None


def parse_codex_beam_section(text: str) -> tuple[int, int] | None:
    """只读复用 Codex `geo/framing.py:section()` 解析梁截面尺寸。"""
    if not text:
        return None
    try:
        from cad2bim.geo.framing import section
        return section(text)
    except Exception:
        return None


def classify_evidence_tier(el: dict) -> tuple[str, list[str], str]:
    """
    统一证据分级与兜底原因码汇总：
    - `T1_EXPLICIT`：具备真实 DXF 几何实体句柄 + 显式图元/标注/表格证据，且未触发启发式兜底；
    - `T2_CONSTRAINED`：由 ≥2 项独立几何或拓扑约束唯一闭合推导（记录 `derivation_basis`）；
    - `T3_HEURISTIC`：依赖弱启发式假设、缺源/无句柄（应有句柄类）或默认参数兜底。
    """
    prov = el.get("provenance") if isinstance(el.get("provenance"), dict) else {}
    detail = str(prov.get("source_detail") or prov.get("source_type") or "").strip()
    real_handles = clean_handles(prov)
    cat = str(el.get("category") or "")

    reasons: list[str] = []
    seen_r: set[str] = set()

    def _add_reason(r: str) -> None:
        rs = str(r).strip()
        if rs and rs not in seen_r:
            seen_r.add(rs)
            reasons.append(rs)

    for src_list in (el.get("fallback_reasons"), prov.get("fallback_reasons")):
        if isinstance(src_list, (list, tuple)):
            for r in src_list:
                _add_reason(r)

    if detail == "column_pad_footing_auto":
        _add_reason("column_pad_footing_auto_heuristic")
    elif detail == "text_anchored_window_guardrail":
        _add_reason("text_anchored_window_guardrail_heuristic")
    elif detail == "vertical_continuity_fill":
        _add_reason("vertical_continuity_fill")
    elif detail == "delaunay_pitched_roof":
        _add_reason("delaunay_pitched_roof_fallback")
    elif detail == "stair_auto_railing":
        _add_reason("stair_auto_railing_heuristic")

    lbl_src = prov.get("label_source")
    if detail == "struct_double_line_beam" and not prov.get("label"):
        _add_reason("beam_height_fallback")
    if detail == "struct_double_line_beam" and lbl_src == "same_mark_lookup":
        _add_reason("beam_height_same_mark_lookup")
    elif detail == "struct_double_line_beam" and lbl_src == "chain_central_propagation":
        _add_reason("beam_height_chain_propagation")
    elif detail == "struct_double_line_beam" and lbl_src == "plan_note_default":
        _add_reason("beam_height_plan_note_default")
    if prov.get("dim_source") == "fallback":
        _add_reason("opening_dim_fallback")
    if prov.get("level_fallback") or prov.get("level_fallback_bottom") or prov.get("level_fallback_top"):
        _add_reason("level_fallback")

    has_file = _has_real_str(prov.get("file"))
    has_conf = el.get("confidence") is not None and isinstance(el.get("confidence"), (int, float))
    if not has_file:
        _add_reason("missing_source_file")
    if not real_handles:
        _add_reason("missing_dxf_handle")

    derivation_basis = _T2_DERIVATION_BASIS.get(detail, "")

    is_t3 = (
        detail in _T3_SOURCE_DETAILS
        or prov.get("source_type") == "inferred_ai"
        or any(r in _T3_FALLBACK_REASONS for r in reasons)
        or (cat in {"wall", "column", "beam", "door", "window"} and not real_handles)
        or not has_file
        or not has_conf
    )
    if is_t3:
        return EVIDENCE_TIER_T3, reasons, derivation_basis

    if detail == "struct_double_line_beam" and lbl_src == "same_mark_lookup" and real_handles:
        return EVIDENCE_TIER_T2, reasons, "paired_beam_edges + same_mark_centralized_section"
    if detail == "struct_double_line_beam" and lbl_src == "chain_central_propagation" and real_handles:
        return EVIDENCE_TIER_T2, reasons, "paired_beam_edges + collinear_chain_central_label"
    if detail == "struct_double_line_beam" and lbl_src == "plan_note_default" and real_handles:
        return EVIDENCE_TIER_T2, reasons, "paired_beam_edges + plan_note_default_section"

    if real_handles and detail in _T1_SOURCE_DETAILS:
        return EVIDENCE_TIER_T1, reasons, derivation_basis

    if detail in _T2_DERIVATION_BASIS:
        return EVIDENCE_TIER_T2, reasons, derivation_basis

    if not real_handles:
        return EVIDENCE_TIER_T3, reasons, derivation_basis

    return EVIDENCE_TIER_T2, reasons, derivation_basis or "explicit_source_derived"


def normalize_provenance_for_p08(elements: list[dict]) -> None:
    """
    严格溯源标准化（严禁洗白）：
    - 严禁把缺失句柄伪造为 `"NONE"` 或 `"None"`；
    - 严禁给无源构件硬填默认 `file="architecture.dxf"`、`view_id` 或默认 `confidence=0.7`；
    - 保留原有 `handles` 与 `source_detail`，计算并写入 `evidence_tier`、`fallback_reasons`、
      `derivation_basis` 与显式兜底告警。
    """
    for el in elements:
        prov = el.get("provenance")
        if not isinstance(prov, dict):
            prov = {}
            el["provenance"] = prov

        # handle / handles：仅保留真实非空句柄，严禁伪造 "NONE" / "None"
        real_handles = clean_handles(prov)
        prov["handles"] = real_handles
        if real_handles:
            prov["handle"] = real_handles[0]
        else:
            prov.pop("handle", None)

        # insert_path：规范为字符串列表（无嵌套时为 []，符合 P08 schema）
        if not isinstance(prov.get("insert_path"), list):
            prov["insert_path"] = []
        else:
            prov["insert_path"] = [str(p).strip() for p in prov["insert_path"] if p is not None and str(p).strip()]

        # file / view_id：缺失时真实保留缺失，严禁伪造默认值
        if not _has_real_str(prov.get("file")):
            prov.pop("file", None)
        else:
            prov["file"] = prov["file"].strip()
        if not _has_real_str(prov.get("view_id")):
            prov.pop("view_id", None)
        else:
            prov["view_id"] = prov["view_id"].strip()

        # source_type：保留原细分类型到 source_detail；缺失时不伪造 "computed"
        stype = prov.get("source_type")
        if stype not in _VALID_SOURCE_TYPES:
            if _has_real_str(stype):
                detail = str(stype).strip()
                prov.setdefault("source_detail", detail)
                if any(k in detail for k in ("explicit", "insert_block", "double_line", "layer_line", "step_flight", "table", "shear_wall")):
                    prov["source_type"] = "explicit_drawing"
                elif any(k in detail for k in ("auto", "inferred", "approx", "fallback", "text_anchored")):
                    prov["source_type"] = "inferred_ai"
                else:
                    prov["source_type"] = "computed"
            else:
                prov.pop("source_type", None)

        # 顶层基础结构字段（严禁填默认 confidence=0.7）
        el.setdefault("unit", "mm")
        el.setdefault("predefined_type", None)
        el.setdefault("host_id", None)
        el.setdefault("parent_id", None)
        if not isinstance(el.get("warnings"), list):
            el["warnings"] = []

        # 统一证据分级与兜底原因
        tier, fallback_reasons, derivation_basis = classify_evidence_tier(el)
        el["evidence_tier"] = tier
        el["fallback_reasons"] = fallback_reasons
        prov["evidence_tier"] = tier
        prov["fallback_reasons"] = fallback_reasons
        if derivation_basis:
            prov["derivation_basis"] = derivation_basis

        # T3 或含标高回退时写入显式 warnings
        if tier == EVIDENCE_TIER_T3 or any(r.startswith("level_fallback") for r in fallback_reasons):
            existing_w = {str(w) for w in el["warnings"]}
            for r in fallback_reasons:
                tag = f"fallback:{r}"
                if tag not in existing_w:
                    el["warnings"].append(tag)
                    existing_w.add(tag)


def build_codex_pitched_roof(
    roof_lines_mm: list[tuple[tuple[float, float], tuple[float, float]]],
    roof_spot_pts_mm: list[tuple[float, float, float]] | None,
    storey_id: str,
    storey_name: str,
    top_eave_z_mm: float,
    roof_thickness_mm: float = 220.0,
    roof_line_handles: list[str] | None = None,
    *,
    snap_tol_mm: float = 600.0,
) -> list[dict] | None:
    """
    只读复用 Codex `geo/subroof.py`（facets / solve / mesh）进行严格等坡屋面重构：
    - 每片闭合坡面必须具备唯一水平檐边；
    - 将高程文字锚点精确投影至最近檐边或内脊线（容差 <= snap_tol_mm）；
    - 控制点坡度残差 <= 1 mm 且接缝高差 < 0.01 mm；
    - 若不满足严格等坡条件返回 None，交由调用方安全回退。
    """
    if not roof_lines_mm or len(roof_lines_mm) < 4 or not roof_spot_pts_mm:
        return None
    try:
        import math
        from shapely.geometry import LineString, Point
        from shapely.ops import nearest_points
        from cad2bim.geo import subroof

        segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
        valid_handles: list[str] = []
        seen_h: set[str] = set()
        for idx, (a, b) in enumerate(roof_lines_mm):
            sa = (round(float(a[0]), -1), round(float(a[1]), -1))
            sb = (round(float(b[0]), -1), round(float(b[1]), -1))
            if math.hypot(sb[0] - sa[0], sb[1] - sa[1]) >= 200.0:
                segs.append((sa, sb))
                if roof_line_handles and idx < len(roof_line_handles):
                    h = str(roof_line_handles[idx] or "").strip()
                    if h and h.lower() not in _INVALID_HANDLE_TOKENS and h not in seen_h:
                        seen_h.add(h)
                        valid_handles.append(h)
        if len(segs) < 4:
            return None

        cover, planes = subroof.facets(segs)

        # 收集内脊线段（不落在外檐边界上的公共棱线）
        ridge_segs: list[LineString] = []
        for face, _edge in planes:
            cs = list(face.exterior.coords)
            for p1, p2 in zip(cs, cs[1:]):
                seg = LineString([p1, p2])
                if seg.length < 200.0:
                    continue
                if not cover.boundary.covers(seg):
                    ridge_segs.append(seg)

        eave_z = float(top_eave_z_mm)
        # 1 个精确檐口控制点（取最接近外檐边界的 eave_z 标高文字）
        eave_cands: list[tuple[float, tuple[float, float]]] = []
        high_by_z: dict[int, tuple[float, tuple[float, float], float]] = {}
        for sx, sy, sz in roof_spot_pts_mm:
            zf = float(sz)
            sp = Point(float(sx), float(sy))
            if abs(zf - eave_z) <= 50.0:
                np_pt = nearest_points(sp, cover.boundary)[1]
                d = sp.distance(np_pt)
                if d <= snap_tol_mm:
                    eave_cands.append((d, (float(np_pt.x), float(np_pt.y))))
            elif zf > eave_z + 300.0 and ridge_segs:
                best_d = None
                best_xy = None
                for rs in ridge_segs:
                    np_pt = nearest_points(sp, rs)[1]
                    d = sp.distance(np_pt)
                    if d <= snap_tol_mm and (best_d is None or d < best_d):
                        best_d = d
                        best_xy = (float(np_pt.x), float(np_pt.y))
                if best_xy is not None and best_d is not None:
                    zk = int(round(zf))
                    prev = high_by_z.get(zk)
                    if prev is None or best_d < prev[0]:
                        high_by_z[zk] = (best_d, best_xy, zf)

        if not eave_cands or not high_by_z:
            return None
        eave_cands.sort(key=lambda it: it[0])
        controls = [{"xy_mm": eave_cands[0][1], "z_mm": eave_z}]
        for _d, xy, zf in sorted(high_by_z.values(), key=lambda it: it[2]):
            controls.append({"xy_mm": xy, "z_mm": zf})

        low, slope, checks = subroof.solve(planes, controls)
        # 校验所有落在屋面坡面内部（非棱线吸附）的高程点，残差 > 1.0 mm 立即拒收交回严格校验
        for sx, sy, sz in roof_spot_pts_mm:
            zf = float(sz)
            if zf <= eave_z + 300.0:
                continue
            sp = Point(float(sx), float(sy))
            if not cover.buffer(1.0).contains(sp):
                continue
            if ridge_segs and min(rs.distance(sp) for rs in ridge_segs) <= snap_tol_mm:
                continue
            for face, edge in planes:
                if face.buffer(1.0).contains(sp):
                    z_exp = low + subroof.run_mm(edge, (float(sx), float(sy))) * slope
                    if abs(z_exp - zf) > 1.0:
                        return None
                    break
        thick = float(roof_thickness_mm)
        out: list[dict] = []
        handles_top = valid_handles[:16]
        for k, (face, edge) in enumerate(planes, start=1):
            verts, faces = subroof.mesh(face, edge, low, slope, thick)
            high_z = low + slope * max(subroof.run_mm(edge, q) for q in face.exterior.coords)
            out.append({
                "element_id": f"RF-{storey_id}-FACET-{k:02d}",
                "category": "slab",
                "ifc_class": "IfcRoof",
                "predefined_type": "FREEFORM",
                "storey_id": storey_id,
                "storey_name": storey_name,
                "geometry_type": "triangulated_mesh",
                "vertices_mm": [[round(float(x), 3), round(float(y), 3), round(float(z), 3)] for x, y, z in verts],
                "faces": [[int(a), int(b), int(c)] for a, b, c in faces],
                "z_bottom_mm": round(float(low - thick), 2),
                "z_top_mm": round(float(high_z), 2),
                "host_id": None,
                "parent_id": None,
                "provenance": {
                    "file": "architecture.dxf",
                    "view_id": "RF",
                    "handles": list(handles_top),
                    "source_type": "straight_skeleton_roof_facet",
                    "codex_subroof": True,
                    "slope": round(float(slope), 5),
                    "roof_eave_z_mm": round(float(low), 2),
                    "roof_dangling_endpoints": 0,
                    "roof_control_points": len(checks),
                    "roof_control_residual_mm": round(
                        max((abs(float(c["error_mm"])) for c in checks), default=0.0), 3
                    ),
                },
                "confidence": 0.90,
                "warnings": [],
            })
        return out
    except Exception:
        return None


def validate_codex_stepped_foundation(
    steps: list[tuple[Any, float, str]],
    bottom_mm: float,
    ctx: dict,
) -> list[dict] | None:
    """只读复用 Codex `geo/subroof.py:foundation()` 校验分阶基础自下而上叠放与上阶不越界。"""
    if not steps:
        return None
    try:
        from cad2bim.geo import subroof
        return subroof.foundation(steps, float(bottom_mm), ctx)
    except Exception:
        return None


def audit_frame_structure_consistency(
    columns_by_storey: dict[str, list[dict]],
    beams_by_storey: dict[str, list[dict]],
    slabs: list[dict],
    storeys: list[dict],
    *,
    z_gap_tol_mm: float = 10.0,
) -> dict[str, Any]:
    """
    只读框架结构一致性体检（借鉴 Codex `geo/p25_structure.py:validate_structure` 规则）：
    1. 相邻上下层对齐柱（质心距 <= 150 mm）竖向标高断层/重叠告警；
    2. 同层梁板异常深重叠统计（仅统计供诊断，不阻断合法相接）；
    3. 结构四大件（column / beam / slab / footing）缺句柄统计。
    """
    from shapely.geometry import Polygon

    ordered = [
        s["storey_id"]
        for s in sorted(storeys, key=lambda x: float(x.get("elevation_mm", 0.0)))
        if s.get("storey_id") and s["storey_id"] != "RF"
    ]
    col_gaps: list[dict] = []
    for i in range(len(ordered) - 1):
        s_lo, s_hi = ordered[i], ordered[i + 1]
        lo_cols = columns_by_storey.get(s_lo) or []
        hi_cols = columns_by_storey.get(s_hi) or []
        if not lo_cols or not hi_cols:
            continue
        hi_meta = []
        for hc in hi_cols:
            prof = hc.get("profile_mm") or []
            if len(prof) < 3:
                continue
            pg = Polygon(prof)
            if pg.is_valid and pg.area > 0:
                hi_meta.append((pg.centroid, hc))
        for lc in lo_cols:
            prof = lc.get("profile_mm") or []
            if len(prof) < 3:
                continue
            pg = Polygon(prof)
            if not pg.is_valid or pg.area <= 0:
                continue
            pt = pg.centroid
            match = min(
                ((pt.distance(hp), hc) for hp, hc in hi_meta),
                key=lambda it: it[0],
                default=(99999.0, None),
            )
            if match[1] is None or match[0] > 150.0:
                continue
            hc = match[1]
            diff = float(hc["z_bottom_mm"]) - float(lc["z_top_mm"])
            if abs(diff) > z_gap_tol_mm:
                col_gaps.append({
                    "lower": lc.get("element_id"),
                    "upper": hc.get("element_id"),
                    "lower_storey": s_lo,
                    "upper_storey": s_hi,
                    "gap_mm": round(diff, 2),
                })

    beam_slab_deep_overlaps = 0
    slabs_by_s: dict[str, list[Polygon]] = defaultdict(list)
    for sl in slabs:
        if sl.get("geometry_type", "vertical_extrusion") != "vertical_extrusion":
            continue
        prof = sl.get("profile_mm") or []
        if len(prof) < 3:
            continue
        if sl.get("predefined_type") in ("BASESLAB", "PAD_FOOTING", "ROOF"):
            continue
        pg = Polygon(prof, sl.get("holes_mm") or [])
        if pg.is_valid and pg.area > 0:
            slabs_by_s[str(sl.get("storey_id") or "")].append(pg)
    for sid, blist in beams_by_storey.items():
        spolys = slabs_by_s.get(sid) or []
        if not spolys:
            continue
        for b in blist:
            prof = b.get("profile_mm") or []
            if len(prof) < 3:
                continue
            # 仅检查同一 Z 高程完全侵入主楼板的异常深重叠（合法相接梁顶<=板顶）
            bp = Polygon(prof)
            if not bp.is_valid or bp.area <= 0:
                continue
            b_zb = float(b.get("z_bottom_mm", 0.0))
            b_zt = float(b.get("z_top_mm", 0.0))
            if b_zt - b_zb <= 150.0:
                for sp in spolys:
                    if bp.intersects(sp) and bp.intersection(sp).area > 10_000.0:
                        beam_slab_deep_overlaps += 1
                        break

    missing_handles = {"column": 0, "beam": 0, "slab": 0}
    for lst in columns_by_storey.values():
        for c in lst:
            if not clean_handles(c.get("provenance") or {}):
                missing_handles["column"] += 1
    for lst in beams_by_storey.values():
        for b in lst:
            if not clean_handles(b.get("provenance") or {}):
                missing_handles["beam"] += 1
    for sl in slabs:
        if not clean_handles(sl.get("provenance") or {}):
            missing_handles["slab"] += 1

    return {
        "column_vertical_gap_count": len(col_gaps),
        "column_vertical_gaps_sample": col_gaps[:10],
        "beam_slab_deep_overlap_count": beam_slab_deep_overlaps,
        "missing_handles_by_struct_category": missing_handles,
        "all_struct_handles_present": sum(missing_handles.values()) == 0,
    }


def extract_dim_eccentricity_hints(
    doc_struct,
    plan_bbox: list[float],
    mat: list[list[float]],
) -> list[dict]:
    """借鉴 Codex `geo/column_sections.py:dimensions()` 只读提取结构柱图 DIMENSION 界线与实测值。"""
    if doc_struct is None:
        return []
    x0, y0, x1, y1 = plan_bbox
    hints: list[dict] = []
    try:
        dim_ents = list(doc_struct.modelspace().query("DIMENSION"))
    except Exception:
        return hints
    from cad2bim.geo.grid_aligner import apply_transform_2d

    for ent in dim_ents:
        try:
            d2 = ent.dxf.get("defpoint2")
            d3 = ent.dxf.get("defpoint3")
            if d2 is None or d3 is None:
                continue
            p2 = (float(d2.x), float(d2.y))
            p3 = (float(d3.x), float(d3.y))
            if not (x0 <= p2[0] <= x1 and y0 <= p2[1] <= y1):
                continue
            raw_txt = str(ent.dxf.get("text", "") or "").strip()
            val: float | None = None
            if raw_txt and raw_txt != "<>":
                try:
                    val = float(raw_txt)
                except ValueError:
                    val = None
            if val is None:
                m = ent.dxf.get("actual_measurement")
                if m is not None:
                    val = float(m)
            gp2 = apply_transform_2d(p2, mat)
            gp3 = apply_transform_2d(p3, mat)
            if val is None:
                dx_g = float(gp3[0]) - float(gp2[0])
                dy_g = float(gp3[1]) - float(gp2[1])
                if abs(dy_g) <= 5.0 and abs(dx_g) > 1.0:
                    val = abs(dx_g)
                elif abs(dx_g) <= 5.0 and abs(dy_g) > 1.0:
                    val = abs(dy_g)
            if val is None or val <= 0.0 or val > 5000.0:
                continue
            raw_h = ent.dxf.get("handle", None)
            clean_h = str(raw_h).strip() if (raw_h is not None and str(raw_h).strip()) else None
            hints.append({
                "p2_mm": [round(float(gp2[0]), 2), round(float(gp2[1]), 2)],
                "p3_mm": [round(float(gp3[0]), 2), round(float(gp3[1]), 2)],
                "mm": round(float(val), 2),
                "handle": clean_h,
            })
        except Exception:
            continue
    return hints


def apply_evidence_policy(
    elements: list[dict],
    policy: str = "balanced",
) -> tuple[list[dict], list[dict]]:
    """
    依据证据策略对构件列表执行门禁分流，返回 `(exported_elements, held_items)`。
    - `strict`：仅导出 `T1_EXPLICIT` + `T2_CONSTRAINED`，全部 `T3_HEURISTIC` 与缺源件转入 `held.json`；
    - `balanced`：保留 T1/T2 与必要 T3（带显式 warning），仅拦截缺源/畸形构件。
    """
    if policy not in EVIDENCE_POLICIES:
        raise ValueError(f"不支持的证据策略: {policy!r}，仅允许 {EVIDENCE_POLICIES}")

    exported: list[dict] = []
    held: list[dict] = []
    held_ids: set[str] = set()

    for el in elements:
        prov = el.get("provenance") if isinstance(el.get("provenance"), dict) else {}
        tier = el.get("evidence_tier") or prov.get("evidence_tier")
        reasons = list(el.get("fallback_reasons") or prov.get("fallback_reasons") or [])
        if not tier:
            tier, reasons, _ = classify_evidence_tier(el)
            el["evidence_tier"] = tier
            el["fallback_reasons"] = reasons

        eid = el.get("element_id")
        cat = str(el.get("category") or "unknown")
        sid = str(el.get("storey_id") or "UNK")
        gtype = el.get("geometry_type", "vertical_extrusion")
        missing_geom = (
            (gtype == "triangulated_mesh" and (not el.get("vertices_mm") or not el.get("faces")))
            or (gtype not in ("triangulated_mesh", "aggregate_container") and not el.get("profile_mm"))
        )
        missing_file = not _has_real_str(prov.get("file"))
        missing_conf = el.get("confidence") is None

        hold_code: str | None = None
        if missing_geom:
            hold_code = "invalid_or_missing_geometry"
        elif missing_file:
            hold_code = "missing_source_file"
        elif policy == "strict":
            if missing_conf:
                hold_code = "policy_strict_missing_provenance"
            elif tier == EVIDENCE_TIER_T3:
                hold_code = "policy_strict_t3_heuristic"

        if hold_code is not None:
            if eid:
                held_ids.add(str(eid))
            held.append({
                "element_id": eid,
                "category": cat,
                "storey_id": sid,
                "reason_code": hold_code,
                "evidence_tier": tier,
                "fallback_reasons": reasons,
                "evidence_summary": {
                    "source_detail": prov.get("source_detail") or prov.get("source_type"),
                    "handles_count": len(clean_handles(prov)),
                    "file": prov.get("file"),
                    "confidence": el.get("confidence"),
                    "host_id": el.get("host_id"),
                },
            })
        else:
            exported.append(el)

    # 清理导出构件中指向已暂缓宿主的悬空引用（例如门窗被 strict 暂缓时，非 T3 栏杆保留但清空失效 host_id）
    if held_ids:
        for el in exported:
            hid = el.get("host_id")
            if hid and str(hid) in held_ids:
                el["host_id"] = None
                el.setdefault("warnings", []).append(f"host_held:{hid}")

    return exported, held


def audit_batch_with_p08(elements: list[dict], storeys: list[dict]) -> dict[str, Any]:
    """
    直接调用 Codex `ifc_engine/records.py:validate_batch` 做只读前置体检。
    真实保留缺失句柄/缺源/缺置信度缺陷，并按类别汇总 T1/T2/T3 与兜底原因。
    对 IFC4 聚合容器（`geometry_type == "aggregate_container"`）执行独立元数据/溯源/标高校验，
    对 `IfcPlate` / `IfcMember` 子构件在体检副本上做只读类别适配（不修改 Codex `record_schema.py`）。
    """
    import math

    storey_set = {s["storey_id"] for s in storeys if s.get("storey_id")}
    id_counts = Counter(
        str(el["element_id"])
        for el in elements
        if isinstance(el, dict) and isinstance(el.get("element_id"), str) and el["element_id"].strip()
    )
    mesh_count = 0
    agg_container_count = 0
    accepted_agg_count = 0
    rejected_agg_count = 0
    valid_agg_ids: set[str] = set()
    agg_issue_counts: Counter[str] = Counter()
    agg_rejected_by_cat: Counter[str] = Counter()

    adapted: list[dict] = []
    tier_counts: Counter[str] = Counter()
    tier_by_cat: dict[str, Counter[str]] = defaultdict(Counter)
    fallback_counts: Counter[str] = Counter()
    missing_handle_count = 0
    missing_file_count = 0
    missing_confidence_count = 0

    for el in elements:
        cat = str(el.get("category") or "unknown")
        prov = el.get("provenance") if isinstance(el.get("provenance"), dict) else {}
        if not clean_handles(prov):
            missing_handle_count += 1
        if not _has_real_str(prov.get("file")):
            missing_file_count += 1
        if el.get("confidence") is None:
            missing_confidence_count += 1

        tier = el.get("evidence_tier") or prov.get("evidence_tier")
        reasons = el.get("fallback_reasons")
        if not tier or reasons is None:
            tier, reasons, _ = classify_evidence_tier(el)
        tier_counts[tier] += 1
        tier_by_cat[cat][tier] += 1
        for r in (reasons or []):
            fallback_counts[str(r)] += 1

        gtype = el.get("geometry_type", "vertical_extrusion")
        if gtype == "aggregate_container":
            agg_container_count += 1
            agg_issues: list[str] = []
            eid = el.get("element_id")
            if not _has_real_str(eid):
                agg_issues.append("missing")
            elif id_counts[str(eid)] > 1:
                agg_issues.append("duplicate")
            sid = el.get("storey_id")
            if not _has_real_str(sid):
                agg_issues.append("missing")
            elif storey_set and str(sid) not in storey_set:
                agg_issues.append("unknown_storey")
            if not _has_real_str(prov.get("file")):
                agg_issues.append("missing")
            if not clean_handles(prov):
                agg_issues.append("missing")
            if not _has_real_str(prov.get("view_id")):
                agg_issues.append("missing")
            if prov.get("source_type") not in _VALID_SOURCE_TYPES:
                agg_issues.append("enum")
            conf = el.get("confidence")
            if not (isinstance(conf, (int, float)) and not isinstance(conf, bool) and math.isfinite(conf) and 0.0 <= float(conf) <= 1.0):
                agg_issues.append("missing" if conf is None else "minimum")
            zb = el.get("z_bottom_mm")
            zt = el.get("z_top_mm")
            if zb is not None and zt is not None:
                if not (
                    isinstance(zb, (int, float)) and not isinstance(zb, bool) and math.isfinite(zb)
                    and isinstance(zt, (int, float)) and not isinstance(zt, bool) and math.isfinite(zt)
                    and float(zt) > float(zb)
                ):
                    agg_issues.append("height")
            if agg_issues:
                rejected_agg_count += 1
                agg_rejected_by_cat[cat] += 1
                for code in agg_issues:
                    agg_issue_counts[code] += 1
            else:
                accepted_agg_count += 1
                valid_agg_ids.add(str(eid))
            continue

        if gtype not in _VALID_GEOM_TYPES:
            mesh_count += 1
            continue
        item = dict(el)
        # 仅在体检副本上校正类别别名（IfcRoof/IfcFooting/IfcCurtainWall/IfcPlate/IfcMember）
        ifc_cls = item.get("ifc_class")
        if cat == "slab" and ifc_cls == "IfcRoof":
            item["category"] = "roof"
        elif cat == "slab" and ifc_cls == "IfcFooting":
            item["category"] = "footing"
        elif cat == "window" and ifc_cls == "IfcCurtainWall":
            item["category"] = "curtain_wall"
        elif ifc_cls in ("IfcPlate", "IfcMember"):
            item["category"] = "curtain_wall"
            item["ifc_class"] = "IfcCurtainWall"
        if item.get("category") in CLASSES and item.get("ifc_class") in CLASSES[item["category"]]:
            pass
        adapted.append(item)

    # 仅在体检副本上解除指向已通过聚合容器的 parent_id，避免 validate_batch 误报 unresolved
    if valid_agg_ids:
        for item in adapted:
            pid = item.get("parent_id")
            if isinstance(pid, str) and pid in valid_agg_ids:
                item["parent_id"] = None

    accepted, entries = validate_batch(adapted, unit="mm", storeys=storey_set)
    issue_counts = Counter(iss["code"] for row in entries for iss in row["issues"])
    issue_counts.update(agg_issue_counts)
    rejected_by_cat: Counter[str] = Counter(agg_rejected_by_cat)
    for row, item in zip(entries, adapted):
        if row["issues"]:
            rejected_by_cat[str(item.get("category") or "unknown")] += 1
    host_unresolved = sum(1 for row in entries for iss in row["issues"] if iss["code"] == "unresolved")
    host_required = sum(1 for row in entries for iss in row["issues"] if iss["code"] == "host_required")
    host_wrong_storey = sum(1 for row in entries for iss in row["issues"] if iss["code"] == "host_storey")

    return {
        "total_elements": len(elements),
        "checked_extrusion_count": len(adapted),
        "skipped_mesh_count": mesh_count,
        "aggregate_container_count": agg_container_count,
        "accepted_count": len(accepted) + accepted_agg_count,
        "rejected_count": (len(adapted) - len(accepted)) + rejected_agg_count,
        "missing_handle_count": missing_handle_count,
        "missing_file_count": missing_file_count,
        "missing_confidence_count": missing_confidence_count,
        "tier_counts": {
            EVIDENCE_TIER_T1: int(tier_counts.get(EVIDENCE_TIER_T1, 0)),
            EVIDENCE_TIER_T2: int(tier_counts.get(EVIDENCE_TIER_T2, 0)),
            EVIDENCE_TIER_T3: int(tier_counts.get(EVIDENCE_TIER_T3, 0)),
        },
        "tier_counts_by_category": {
            c: {
                EVIDENCE_TIER_T1: int(cnt.get(EVIDENCE_TIER_T1, 0)),
                EVIDENCE_TIER_T2: int(cnt.get(EVIDENCE_TIER_T2, 0)),
                EVIDENCE_TIER_T3: int(cnt.get(EVIDENCE_TIER_T3, 0)),
            }
            for c, cnt in sorted(tier_by_cat.items())
        },
        "fallback_reason_counts": dict(fallback_counts),
        "rejected_by_category": dict(rejected_by_cat),
        "host_unresolved_count": host_unresolved,
        "host_required_missing_count": host_required,
        "host_wrong_storey_count": host_wrong_storey,
        "issue_counts": dict(issue_counts),
    }


def merge_collinear_wall_runs_via_codex(
    walls: list[dict],
    openings: list[dict] | None = None,
    *,
    corner_gap_tol_mm: float = 400.0,
    collinear_gap_tol_mm: float = 80.0,
    preserve_tee_breakpoints: bool = True,
) -> list[dict]:
    """
    只读复用 Codex `geo/wall_topology.py`（P15 轴向参数化 `unit()` / `point()` 与墙跑归并原则），
    按楼层执行两步拓扑整理：
    1. L/T 墙角端头延伸与收口裁剪（仅在延伸区不越过洞口且不穿透无关墙体时收口）；
    2. 共线墙跑归并（厚度差 <= 15 mm、Z 上下界差 <= 5 mm、中心线侧偏 <= 15 mm、间隙 <= `collinear_gap_tol_mm`，
       且交接处无任何门/窗/幕墙洞口阻隔），严格保留并去重合并全部来源 `provenance["handles"]`。
    """
    if not walls:
        return []

    import copy
    import math
    from shapely.geometry import LineString, Polygon
    from shapely.strtree import STRtree
    from cad2bim.geo import wall_topology as _p15_wall_topo

    def _to_seg(w: dict) -> dict | None:
        if w.get("geometry_type", "vertical_extrusion") != "vertical_extrusion":
            return None
        zb = w.get("z_bottom_mm")
        zt = w.get("z_top_mm")
        if zb is None or zt is None or float(zt) <= float(zb):
            return None

        prof = w.get("profile_mm") or []
        pg_check: Polygon | None = None
        if len(prof) >= 3:
            pg_check = Polygon(prof)
            if not pg_check.is_valid or pg_check.area <= 1.0:
                return None
            mrr_check = pg_check.minimum_rotated_rectangle
            if not mrr_check.is_valid or mrr_check.area <= 0.0 or (pg_check.area / mrr_check.area) < 0.95:
                return None

        cl = w.get("centerline_mm")
        thick = w.get("thickness_mm")
        a = b = None
        if isinstance(cl, (list, tuple)) and len(cl) == 2 and thick is not None and float(thick) > 1.0:
            a = (float(cl[0][0]), float(cl[0][1]))
            b = (float(cl[1][0]), float(cl[1][1]))
            thick_f = float(thick)
        else:
            if pg_check is None or len(prof) < 4:
                return None
            mrr = pg_check.minimum_rotated_rectangle
            cs = list(mrr.exterior.coords)
            e1 = math.hypot(cs[1][0] - cs[0][0], cs[1][1] - cs[0][1])
            e2 = math.hypot(cs[2][0] - cs[1][0], cs[2][1] - cs[1][1])
            if e1 <= e2:
                thick_f = e1
                a = (0.5 * (cs[0][0] + cs[1][0]), 0.5 * (cs[0][1] + cs[1][1]))
                b = (0.5 * (cs[2][0] + cs[3][0]), 0.5 * (cs[2][1] + cs[3][1]))
            else:
                thick_f = e2
                a = (0.5 * (cs[1][0] + cs[2][0]), 0.5 * (cs[1][1] + cs[2][1]))
                b = (0.5 * (cs[3][0] + cs[0][0]), 0.5 * (cs[3][1] + cs[0][1]))
        if a is None or b is None or math.dist(a, b) <= _p15_wall_topo.TOL_MM or thick_f <= 1.0:
            return None
        ux, uy, length = _p15_wall_topo.unit(a, b)
        if ux < -_p15_wall_topo.PARALLEL_DOT or (abs(ux) <= _p15_wall_topo.PARALLEL_DOT and uy < 0.0):
            ux, uy = -ux, -uy
        off = a[0] * (-uy) + a[1] * ux
        ta = a[0] * ux + a[1] * uy
        tb = b[0] * ux + b[1] * uy
        start, end = min(ta, tb), max(ta, tb)
        if end - start <= _p15_wall_topo.TOL_MM:
            return None
        wprov = w.get("provenance") if isinstance(w.get("provenance"), dict) else {}
        is_infill = (
            str(wprov.get("source_detail") or "") in ("opening_infill_wall", "opening_infill_band")
            or str(wprov.get("source_type") or "") in ("opening_infill_wall", "opening_infill_band")
        )
        return {
            "wall": copy.deepcopy(w),
            "ux": ux,
            "uy": uy,
            "off": off,
            "start": start,
            "end": end,
            "thickness": thick_f,
            "zb": float(zb),
            "zt": float(zt),
            "predefined_type": w.get("predefined_type"),
            "material": w.get("material"),
            "is_infill": is_infill,
            "trimmed": False,
        }

    def _seg_poly(seg: dict, s0: float | None = None, s1: float | None = None, thick: float | None = None) -> Polygon | None:
        a_lo = seg["start"] if s0 is None else float(s0)
        a_hi = seg["end"] if s1 is None else float(s1)
        t_val = seg["thickness"] if thick is None else float(thick)
        if a_hi - a_lo <= 1.0 or t_val <= 1.0:
            return None
        ht = 0.5 * t_val
        pts = [
            _p15_wall_topo.point(seg, a_lo, -ht),
            _p15_wall_topo.point(seg, a_hi, -ht),
            _p15_wall_topo.point(seg, a_hi, ht),
            _p15_wall_topo.point(seg, a_lo, ht),
        ]
        pg = Polygon(pts)
        return pg if (pg.is_valid and pg.area > 0.0) else None

    def _seg_coords(seg: dict) -> tuple[list[list[float]], list[list[float]]]:
        ht = 0.5 * seg["thickness"]
        p_s = _p15_wall_topo.point(seg, seg["start"], 0.0)
        p_e = _p15_wall_topo.point(seg, seg["end"], 0.0)
        prof = [
            _p15_wall_topo.point(seg, seg["start"], -ht),
            _p15_wall_topo.point(seg, seg["end"], -ht),
            _p15_wall_topo.point(seg, seg["end"], ht),
            _p15_wall_topo.point(seg, seg["start"], ht),
        ]
        cl_out = [[round(p_s[0], 2), round(p_s[1], 2)], [round(p_e[0], 2), round(p_e[1], 2)]]
        prof_out = [[round(pt[0], 2), round(pt[1], 2)] for pt in prof]
        return cl_out, prof_out

    # 按楼层准备洞口（门 / 窗 / 幕墙）空间索引，附带方向单位向量以区分平行洞口与垂直支墙洞口
    openings_by_storey: dict[str, list[tuple[Polygon, float | None, float | None, tuple[float, float] | None]]] = defaultdict(list)
    for op in openings or []:
        sid = str(op.get("storey_id") or "")
        prof = op.get("profile_mm") or []
        pg: Polygon | None = None
        if len(prof) >= 3:
            cand_pg = Polygon(prof)
            if not cand_pg.is_valid:
                cand_pg = cand_pg.buffer(0)
            if cand_pg.geom_type == "Polygon" and not cand_pg.is_empty and cand_pg.area > 0.0:
                pg = cand_pg
        elif isinstance(op.get("centerline_mm"), (list, tuple)) and len(op["centerline_mm"]) == 2:
            ln = LineString(op["centerline_mm"])
            if ln.length > 1.0:
                pg = ln.buffer(max(float(op.get("thickness_mm") or 200.0) * 0.5, 50.0))
        if pg is not None:
            o_zb = float(op["z_bottom_mm"]) if op.get("z_bottom_mm") is not None else None
            o_zt = float(op["z_top_mm"]) if op.get("z_top_mm") is not None else None
            o_axis: tuple[float, float] | None = None
            if op.get("angle_rad") is not None:
                ang = float(op["angle_rad"])
                o_axis = (math.cos(ang), math.sin(ang))
            else:
                mrr_o = pg.minimum_rotated_rectangle
                cs_o = list(mrr_o.exterior.coords)
                if len(cs_o) >= 5:
                    e1 = (cs_o[1][0] - cs_o[0][0], cs_o[1][1] - cs_o[0][1])
                    e2 = (cs_o[2][0] - cs_o[1][0], cs_o[2][1] - cs_o[1][1])
                    l1, l2 = math.hypot(*e1), math.hypot(*e2)
                    if l1 >= 1.8 * max(l2, 1.0):
                        o_axis = (e1[0] / l1, e1[1] / l1)
                    elif l2 >= 1.8 * max(l1, 1.0):
                        o_axis = (e2[0] / l2, e2[1] / l2)
            openings_by_storey[sid].append((pg, o_zb, o_zt, o_axis))

    def _opening_blocks(
        region: Polygon | None,
        zb: float,
        zt: float,
        op_tree: STRtree | None,
        op_items: list[tuple[Polygon, float | None, float | None, tuple[float, float] | None]],
        *,
        wall_axis: tuple[float, float] | None = None,
        gap_mm: float | None = None,
    ) -> bool:
        if region is None or op_tree is None or not op_items:
            return False
        buf_r = 5.0 if (gap_mm is not None and gap_mm <= 1.0) else 15.0
        probe = region.buffer(buf_r)
        for oi in op_tree.query(probe):
            op_poly, o_zb, o_zt, o_axis = op_items[int(oi)]
            if o_zb is not None and o_zt is not None:
                if min(o_zt, zt) <= max(o_zb, zb) + 1.0:
                    continue
            # 垂直支墙上的门窗紧贴纵墙交点时，不得阻断零间隙/极小间隙共线纵墙的合并（修复 004 270 对误阻断）
            if (
                wall_axis is not None
                and o_axis is not None
                and gap_mm is not None
                and gap_mm <= 5.0
                and abs(wall_axis[0] * o_axis[0] + wall_axis[1] * o_axis[1]) < 0.35
            ):
                continue
            if probe.intersects(op_poly):
                inter = probe.intersection(op_poly)
                if inter.area > 10.0 or region.intersects(op_poly):
                    return True
        return False

    # 按楼层分组输入墙体
    walls_by_storey: dict[str, list[dict]] = defaultdict(list)
    storey_order: list[str] = []
    seen_s: set[str] = set()
    for w in walls:
        sid = str(w.get("storey_id") or "")
        walls_by_storey[sid].append(w)
        if sid not in seen_s:
            seen_s.add(sid)
            storey_order.append(sid)

    result: list[dict] = []
    ortho_sin_tol = math.sin(math.radians(3.0))
    parallel_cos_tol = math.cos(math.radians(1.5))

    for sid in storey_order:
        op_items = openings_by_storey.get(sid) or []
        op_tree = STRtree([it[0] for it in op_items]) if op_items else None

        segs: list[dict] = []
        passthrough: list[dict] = []
        for w in walls_by_storey[sid]:
            sg = _to_seg(w)
            if sg is None:
                passthrough.append(copy.deepcopy(w))
            else:
                segs.append(sg)

        # ---- Step 1: L/T 墙角端头延伸与收口裁剪 ----
        if len(segs) >= 2 and corner_gap_tol_mm > 0.0:
            seg_polys = [_seg_poly(s) for s in segs]
            valid_idx = [i for i, pg in enumerate(seg_polys) if pg is not None]
            valid_polys = [seg_polys[i] for i in valid_idx]
            wall_tree = STRtree(valid_polys) if valid_polys else None

            def _hits_third_wall(strip: Polygon | None, skip_a: int, skip_b: int, zb: float, zt: float) -> bool:
                if strip is None or wall_tree is None:
                    return False
                shrunk = strip.buffer(-5.0)
                if shrunk.is_empty:
                    return False
                for ti in wall_tree.query(shrunk):
                    wi = valid_idx[int(ti)]
                    if wi == skip_a or wi == skip_b:
                        continue
                    if min(segs[wi]["zt"], zt) <= max(segs[wi]["zb"], zb) + 1.0:
                        continue
                    wpg = seg_polys[wi]
                    if wpg is not None and shrunk.intersects(wpg) and shrunk.intersection(wpg).area > 25.0:
                        return True
                return False

            t_junctions: list[tuple[float, int, int, float, float]] = []
            l_corners: list[tuple[float, int, int, float, float]] = []
            if wall_tree is not None:
                for pos_a, ia in enumerate(valid_idx):
                    sa = segs[ia]
                    if sa["is_infill"]:
                        continue
                    pa = seg_polys[ia]
                    assert pa is not None
                    for ti_b in wall_tree.query(pa.buffer(corner_gap_tol_mm + 50.0)):
                        ib = valid_idx[int(ti_b)]
                        if ib <= ia:
                            continue
                        sb = segs[ib]
                        if sb["is_infill"]:
                            continue
                        if abs(sa["zb"] - sb["zb"]) > 5.0 or abs(sa["zt"] - sb["zt"]) > 5.0:
                            continue
                        dot = sa["ux"] * sb["ux"] + sa["uy"] * sb["uy"]
                        if abs(dot) > ortho_sin_tol:
                            continue
                        cross = sa["ux"] * sb["uy"] - sa["uy"] * sb["ux"]
                        if abs(cross) <= _p15_wall_topo.PARALLEL_DOT:
                            continue
                        oa = _p15_wall_topo.point(sa, sa["start"], 0.0)
                        ob = _p15_wall_topo.point(sb, sb["start"], 0.0)
                        dx_o, dy_o = ob[0] - oa[0], ob[1] - oa[1]
                        along_a = (dx_o * sb["uy"] - dy_o * sb["ux"]) / cross
                        ix = oa[0] + along_a * sa["ux"]
                        iy = oa[1] + along_a * sa["uy"]
                        ta = ix * sa["ux"] + iy * sa["uy"]
                        tb = ix * sb["ux"] + iy * sb["uy"]

                        ext_a = max(0.0, sa["start"] - ta, ta - sa["end"])
                        ext_b = max(0.0, sb["start"] - tb, tb - sb["end"])
                        if ext_a > corner_gap_tol_mm or ext_b > corner_gap_tol_mm:
                            continue

                        through_a = (sa["start"] + 1.0) < ta < (sa["end"] - 1.0)
                        through_b = (sb["start"] + 1.0) < tb < (sb["end"] - 1.0)
                        if through_a and through_b:
                            continue
                        if through_a and not through_b:
                            t_junctions.append((ext_b, ia, ib, ta, tb))
                        elif through_b and not through_a:
                            t_junctions.append((ext_a, ib, ia, tb, ta))
                        else:
                            l_corners.append((ext_a + ext_b, ia, ib, ta, tb))

            locked_ends: set[tuple[int, str]] = set()

            # 先处理 T 型丁字口：支墙端头延伸/裁剪至主墙贴面
            t_junctions.sort(key=lambda it: it[0])
            for _dist, i_thru, i_abut, _t_thru, t_abut in t_junctions:
                s_thru = segs[i_thru]
                s_abut = segs[i_abut]
                mid_abut = 0.5 * (s_abut["start"] + s_abut["end"])
                if mid_abut >= t_abut:
                    slot = "start"
                    target = t_abut + 0.5 * s_thru["thickness"]
                    old_val = s_abut["start"]
                    if (i_abut, slot) in locked_ends:
                        continue
                    if abs(target - old_val) > corner_gap_tol_mm or (s_abut["end"] - target) < 100.0:
                        continue
                    if target < old_val - 1.0:
                        strip = _seg_poly(s_abut, target, old_val)
                        if _opening_blocks(strip, s_abut["zb"], s_abut["zt"], op_tree, op_items):
                            continue
                        if _hits_third_wall(strip, i_thru, i_abut, s_abut["zb"], s_abut["zt"]):
                            continue
                    if abs(target - old_val) > 0.5:
                        s_abut["start"] = target
                        s_abut["trimmed"] = True
                    locked_ends.add((i_abut, slot))
                else:
                    slot = "end"
                    target = t_abut - 0.5 * s_thru["thickness"]
                    old_val = s_abut["end"]
                    if (i_abut, slot) in locked_ends:
                        continue
                    if abs(target - old_val) > corner_gap_tol_mm or (target - s_abut["start"]) < 100.0:
                        continue
                    if target > old_val + 1.0:
                        strip = _seg_poly(s_abut, old_val, target)
                        if _opening_blocks(strip, s_abut["zb"], s_abut["zt"], op_tree, op_items):
                            continue
                        if _hits_third_wall(strip, i_thru, i_abut, s_abut["zb"], s_abut["zt"]):
                            continue
                    if abs(target - old_val) > 0.5:
                        s_abut["end"] = target
                        s_abut["trimmed"] = True
                    locked_ends.add((i_abut, slot))

            # 再处理 L 型转角：主墙延至外皮齐平，次墙收口至主墙内皮（零缺口、零角部重叠）
            l_corners.sort(key=lambda it: it[0])
            for _dist, ia, ib, ta, tb in l_corners:
                sa, sb = segs[ia], segs[ib]
                len_a = sa["end"] - sa["start"]
                len_b = sb["end"] - sb["start"]
                if len_a >= len_b:
                    ip, iq, tp, tq = ia, ib, ta, tb
                else:
                    ip, iq, tp, tq = ib, ia, tb, ta
                sp, sq = segs[ip], segs[iq]

                mid_p = 0.5 * (sp["start"] + sp["end"])
                if mid_p <= tp:
                    slot_p = "end"
                    old_p = sp["end"]
                    new_p = tp + 0.5 * sq["thickness"]
                    rem_p = new_p - sp["start"]
                    strip_p = _seg_poly(sp, old_p, new_p) if new_p > old_p + 1.0 else None
                else:
                    slot_p = "start"
                    old_p = sp["start"]
                    new_p = tp - 0.5 * sq["thickness"]
                    rem_p = sp["end"] - new_p
                    strip_p = _seg_poly(sp, new_p, old_p) if new_p < old_p - 1.0 else None

                mid_q = 0.5 * (sq["start"] + sq["end"])
                if mid_q <= tq:
                    slot_q = "end"
                    old_q = sq["end"]
                    new_q = tq - 0.5 * sp["thickness"]
                    rem_q = new_q - sq["start"]
                    strip_q = _seg_poly(sq, old_q, new_q) if new_q > old_q + 1.0 else None
                else:
                    slot_q = "start"
                    old_q = sq["start"]
                    new_q = tq + 0.5 * sp["thickness"]
                    rem_q = sq["end"] - new_q
                    strip_q = _seg_poly(sq, new_q, old_q) if new_q < old_q - 1.0 else None

                if (ip, slot_p) in locked_ends or (iq, slot_q) in locked_ends:
                    continue
                if rem_p < 100.0 or rem_q < 100.0:
                    continue
                if abs(new_p - old_p) > (corner_gap_tol_mm + 0.5 * sq["thickness"] + 10.0):
                    continue
                if abs(new_q - old_q) > (corner_gap_tol_mm + 0.5 * sp["thickness"] + 10.0):
                    continue
                if _opening_blocks(strip_p, sp["zb"], sp["zt"], op_tree, op_items):
                    continue
                if _opening_blocks(strip_q, sq["zb"], sq["zt"], op_tree, op_items):
                    continue
                if _hits_third_wall(strip_p, ip, iq, sp["zb"], sp["zt"]) or _hits_third_wall(strip_q, ip, iq, sq["zb"], sq["zt"]):
                    continue

                if abs(new_p - old_p) > 0.5:
                    sp[slot_p] = new_p
                    sp["trimmed"] = True
                if abs(new_q - old_q) > 0.5:
                    sq[slot_q] = new_q
                    sq["trimmed"] = True
                locked_ends.add((ip, slot_p))
                locked_ends.add((iq, slot_q))

        # ---- Step 2: 共线墙跑归并（洞口阻断 + 成对 T 口建筑分界保护 + 严格句柄并集保留）----
        full_transverse_cache: list[tuple[dict, Polygon]] = []
        if preserve_tee_breakpoints:
            for sg_t in segs:
                if sg_t["is_infill"] or (sg_t["end"] - sg_t["start"]) < 1000.0:
                    continue
                pg_t = _seg_poly(sg_t)
                if pg_t is not None:
                    full_transverse_cache.append((sg_t, pg_t))
        transverse_tree = STRtree([pg_t for _, pg_t in full_transverse_cache]) if full_transverse_cache else None

        def _has_transverse_tee_at(
            s_cut: float,
            ux_r: float,
            uy_r: float,
            off_r: float,
            thick_r: float,
            zb_r: float,
            zt_r: float,
            skip_ids: set[int],
        ) -> bool:
            if transverse_tree is None:
                return False
            jx = s_cut * ux_r + off_r * (-uy_r)
            jy = s_cut * uy_r + off_r * ux_r
            pad = thick_r + 80.0
            probe = Polygon([(jx - pad, jy - pad), (jx + pad, jy - pad), (jx + pad, jy + pad), (jx - pad, jy + pad)])
            for ti in transverse_tree.query(probe):
                sg_t, pg_t = full_transverse_cache[int(ti)]
                if id(sg_t) in skip_ids:
                    continue
                if min(sg_t["zt"], zt_r) <= max(sg_t["zb"], zb_r) + 100.0:
                    continue
                if abs(ux_r * sg_t["ux"] + uy_r * sg_t["uy"]) > 0.20:
                    continue
                if pg_t.intersects(probe):
                    dist_ax = abs(jx * (-sg_t["uy"]) + jy * sg_t["ux"] - sg_t["off"])
                    if dist_ax <= 0.5 * sg_t["thickness"] + 60.0:
                        return True
            return False

        clusters: list[list[dict]] = []
        for sg in segs:
            placed = False
            mid_s = _p15_wall_topo.point(sg, 0.5 * (sg["start"] + sg["end"]), 0.0)
            for cl in clusters:
                rep = cl[0]
                if abs(sg["ux"] * rep["ux"] + sg["uy"] * rep["uy"]) < parallel_cos_tol:
                    continue
                if abs(sg["thickness"] - rep["thickness"]) > 15.0:
                    continue
                if abs(sg["zb"] - rep["zb"]) > 5.0 or abs(sg["zt"] - rep["zt"]) > 5.0:
                    continue
                if sg["predefined_type"] != rep["predefined_type"] or sg["material"] != rep["material"]:
                    continue
                # 计算本段中点到代表轴线的法向侧偏（<= 15 mm）
                perp = abs(mid_s[0] * (-rep["uy"]) + mid_s[1] * rep["ux"] - rep["off"])
                if perp > 15.0:
                    continue
                cl.append(sg)
                placed = True
                break
            if not placed:
                clusters.append([sg])

        for cl in clusters:
            rep = cl[0]
            # 统一投影到代表方向，按起点排序
            for sg in cl:
                p0 = _p15_wall_topo.point(sg, sg["start"], 0.0)
                p1 = _p15_wall_topo.point(sg, sg["end"], 0.0)
                t0 = p0[0] * rep["ux"] + p0[1] * rep["uy"]
                t1 = p1[0] * rep["ux"] + p1[1] * rep["uy"]
                sg["_r_start"] = min(t0, t1)
                sg["_r_end"] = max(t0, t1)
                sg["_r_off"] = 0.5 * ((p0[0] + p1[0]) * (-rep["uy"]) + (p0[1] + p1[1]) * rep["ux"])
            cl.sort(key=lambda s: (s["_r_start"], s["_r_end"]))

            runs: list[list[dict]] = [[cl[0]]]
            run_end = cl[0]["_r_end"]
            for cur in cl[1:]:
                prev_group = runs[-1]
                prev_last = prev_group[-1]
                gap = cur["_r_start"] - run_end
                can_merge = (
                    gap <= collinear_gap_tol_mm
                    and abs(cur["thickness"] - prev_last["thickness"]) <= 15.0
                    and abs(cur["zb"] - prev_last["zb"]) <= 5.0
                    and abs(cur["zt"] - prev_last["zt"]) <= 5.0
                    and abs(cur["_r_off"] - prev_last["_r_off"]) <= 15.0
                )
                if (
                    can_merge
                    and preserve_tee_breakpoints
                    and (not prev_last["is_infill"])
                    and (not cur["is_infill"])
                ):
                    prev_run_len = run_end - prev_group[0]["_r_start"]
                    cur_len = cur["_r_end"] - cur["_r_start"]
                    if prev_run_len >= 1500.0 and cur_len >= 1500.0:
                        s_cut = 0.5 * (run_end + cur["_r_start"])
                        if _has_transverse_tee_at(
                            s_cut,
                            rep["ux"],
                            rep["uy"],
                            0.5 * (prev_last["_r_off"] + cur["_r_off"]),
                            max(prev_last["thickness"], cur["thickness"]),
                            prev_last["zb"],
                            prev_last["zt"],
                            {id(prev_last), id(cur)},
                        ):
                            can_merge = False
                if can_merge:
                    j_pad = 5.0 if gap <= 1.0 else 20.0
                    j_th_pad = 0.0 if gap <= 1.0 else 20.0
                    j_lo = min(run_end, cur["_r_start"]) - j_pad
                    j_hi = max(run_end, cur["_r_start"]) + j_pad
                    j_seg = {
                        "ux": rep["ux"],
                        "uy": rep["uy"],
                        "off": 0.5 * (prev_last["_r_off"] + cur["_r_off"]),
                        "start": j_lo,
                        "end": j_hi,
                        "thickness": max(prev_last["thickness"], cur["thickness"]) + j_th_pad,
                    }
                    j_poly = _seg_poly(j_seg)
                    if _opening_blocks(
                        j_poly,
                        prev_last["zb"],
                        prev_last["zt"],
                        op_tree,
                        op_items,
                        wall_axis=(rep["ux"], rep["uy"]),
                        gap_mm=gap,
                    ):
                        can_merge = False
                if can_merge:
                    prev_group.append(cur)
                    run_end = max(run_end, cur["_r_end"])
                else:
                    runs.append([cur])
                    run_end = cur["_r_end"]

            for members in runs:
                if len(members) == 1:
                    sg = members[0]
                    w_out = sg["wall"]
                    if sg["trimmed"]:
                        cl_out, prof_out = _seg_coords(sg)
                        pg = Polygon(prof_out)
                        if pg.is_valid and pg.area > 0.0:
                            w_out["centerline_mm"] = cl_out
                            w_out["profile_mm"] = prof_out
                            w_out["length_mm"] = round(sg["end"] - sg["start"], 2)
                            w_out.setdefault("provenance", {})["p15_corner_trimmed"] = True
                    result.append(w_out)
                    continue

                # 合并为单条连续墙跑，严格并集保留全部来源 handles
                total_len = sum(max(m["_r_end"] - m["_r_start"], 1.0) for m in members)
                avg_thick = sum(m["thickness"] * max(m["_r_end"] - m["_r_start"], 1.0) for m in members) / total_len
                avg_off = sum(m["_r_off"] * max(m["_r_end"] - m["_r_start"], 1.0) for m in members) / total_len
                merged_seg = {
                    "ux": rep["ux"],
                    "uy": rep["uy"],
                    "off": avg_off,
                    "start": min(m["_r_start"] for m in members),
                    "end": max(m["_r_end"] for m in members),
                    "thickness": avg_thick,
                }
                cl_out, prof_out = _seg_coords(merged_seg)
                pg = Polygon(prof_out)
                if not pg.is_valid or pg.area <= 0.0:
                    for m in members:
                        result.append(m["wall"])
                    continue

                base = copy.deepcopy(members[0]["wall"])
                merged_handles: list[str] = []
                seen_h: set[str] = set()
                merged_layers: list[str] = []
                seen_ly: set[str] = set()
                merged_ids: list[str] = []
                merged_opening_ids: list[str] = []
                seen_op: set[str] = set()
                has_infill_member = False
                for m in members:
                    mw = m["wall"]
                    if mw.get("element_id"):
                        merged_ids.append(str(mw["element_id"]))
                    mprov = mw.get("provenance") if isinstance(mw.get("provenance"), dict) else {}
                    if mprov.get("source_detail") in ("opening_infill_wall", "opening_infill_band"):
                        has_infill_member = True
                    for raw_oid in (
                        [mprov.get("opening_id")]
                        + list(mprov.get("opening_ids") or [])
                    ):
                        if isinstance(raw_oid, str) and raw_oid.strip() and raw_oid.strip() not in seen_op:
                            seen_op.add(raw_oid.strip())
                            merged_opening_ids.append(raw_oid.strip())
                    for h in clean_handles(mprov):
                        if h not in seen_h:
                            seen_h.add(h)
                            merged_handles.append(h)
                    for ly in mprov.get("layers") or []:
                        lys = str(ly)
                        if lys and lys not in seen_ly:
                            seen_ly.add(lys)
                            merged_layers.append(lys)

                base["centerline_mm"] = cl_out
                base["profile_mm"] = prof_out
                base["thickness_mm"] = round(avg_thick, 2)
                base["length_mm"] = round(merged_seg["end"] - merged_seg["start"], 2)
                bprov = base.get("provenance") if isinstance(base.get("provenance"), dict) else {}
                bprov["handles"] = merged_handles
                if merged_handles:
                    bprov["handle"] = merged_handles[0]
                if merged_layers:
                    bprov["layers"] = merged_layers
                bprov["merged_from_ids"] = merged_ids
                bprov["p15_merged_count"] = len(members)
                if has_infill_member:
                    bprov["source_detail"] = "opening_infill_band"
                    if bprov.get("source_type") == "opening_infill_wall":
                        bprov["source_type"] = "computed"
                    bprov.pop("opening_id", None)
                    if merged_opening_ids:
                        bprov["opening_ids"] = merged_opening_ids
                if any(m["trimmed"] for m in members):
                    bprov["p15_corner_trimmed"] = True
                base["provenance"] = bprov
                result.append(base)

        result.extend(passthrough)

    return result
