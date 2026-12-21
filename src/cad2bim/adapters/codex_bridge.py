# -*- coding: utf-8 -*-
"""
Codex 成果只读薄适配桥（零修改 Codex 文件，零读取 reference.ifc，零题号硬编码）。

提供三项内存态复用能力：
1. `run_case_decisions(case_dir)`：复用 `io/requirements.py`、`decision_evidence.py`、`decisions.py`
   对单题执行无盘方案决策，返回结构化 `choices` / `exclusions` / `restrictions`；
2. `extract_dual_levels_via_codex(doc_arch, doc_struct, spec_codex, case_key)`：
   轻量化复用 `io/blocks.py`、`views/catalog.py`、`views/view_index.py`、`geo/levels.py`
   提取双轨独立标高（建筑完成面 / 结构板顶），缺值层保留 `None` 供上游兜底；
3. `normalize_provenance_for_p08(elements)` 与 `audit_batch_with_p08(elements, storeys)`：
   在不破坏 `builder.py` 读取 `provenance["handles"]` 的前提下补齐 P08 必需溯源字段，
   并直接调用 `ifc_engine/records.py:validate_batch` 执行只读前置体检。
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from cad2bim.decisions import compare
from cad2bim.decision_evidence import collect as collect_decision_evidence
from cad2bim.ifc_engine.record_schema import CLASSES, SOURCE_TYPES
from cad2bim.ifc_engine.records import validate_batch
from cad2bim.io.blocks import BlockReader
from cad2bim.io.requirements import read_spec
from cad2bim.views.catalog import catalog as catalog_build
from cad2bim.views.view_index import build_index

_VALID_SOURCE_TYPES = set(SOURCE_TYPES)
_VALID_GEOM_TYPES = {"vertical_extrusion", "opening"}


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


def _read_lightweight_doc_rows(doc, source_name: str, factor: float = 1.0, max_depth: int = 8) -> list[dict]:
    """用 Codex BlockReader 在内存中读取轻量化对象（跳过填充/点/标注几何以控制内存与耗时）。"""
    rows: list[dict] = []

    def _emit(row: dict) -> None:
        if row.get("invisible"):
            return
        if row["type"] in ("TEXT", "MTEXT", "ATTRIB", "LINE", "LWPOLYLINE", "POLYLINE"):
            rows.append(row)

    reader = BlockReader(_emit, source_name, factor=factor, max_depth=max_depth)
    reader.read(doc)
    return rows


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
    if not spec_codex:
        return {}
    try:
        import re
        from ezdxf.lldxf.encoding import decode_mif_to_unicode
        from cad2bim.geo.levels import extract as extract_levels
    except Exception:
        return {}

    try:
        docs_by_disc: dict[str, dict] = {}
        texts_by_disc: dict[str, list[dict]] = {}
        exclusions = spec_codex.get("exclusions") or []
        for disc, doc, fname in (
            ("architecture", doc_arch, "architecture.dxf"),
            ("structure", doc_struct, "structure.dxf"),
        ):
            rows = _read_lightweight_doc_rows(doc, fname, factor=1.0, max_depth=8)
            texts_by_disc[disc] = [
                {
                    "id": r["id"],
                    "layer": r["layer"],
                    "x": r["anchor_mm"][0],
                    "y": r["anchor_mm"][1],
                    "text": re.sub(r"\s+", "", decode_mif_to_unicode(r["text"])).replace("%%p", "±").replace("%%P", "±"),
                }
                for r in rows
                if r["type"] in ("TEXT", "MTEXT", "ATTRIB") and r.get("text")
            ]
            cat_doc, _, _ = catalog_build(rows, case_key, disc, exclusions)
            del rows
            docs_by_disc[disc] = cat_doc

        index = build_index(docs_by_disc["architecture"], docs_by_disc["structure"])
        levels_res = extract_levels(spec_codex, index, docs_by_disc, texts_by_disc)
        out: dict[str, dict[str, Any]] = {}
        for fl in levels_res.get("floors", []):
            az = fl.get("arch_finish_z_mm")
            sz = fl.get("struct_top_z_mm")
            drop = (float(az) - float(sz)) if (az is not None and sz is not None) else None
            out[fl["storey_id"]] = {
                "arch_finish_z_mm": float(az) if az is not None else None,
                "struct_top_z_mm": float(sz) if sz is not None else None,
                "drop_mm": drop,
                "status": fl.get("status"),
                "issues": list(fl.get("issues") or []),
            }
        return out
    except Exception:
        return {}


def normalize_provenance_for_p08(elements: list[dict]) -> None:
    """
    原地补齐 P08 必需的溯源字段（保留原有 `handles` 与明细 `source_detail`，不破坏 builder.py 兼容性）。
    """
    for el in elements:
        prov = el.get("provenance")
        if not isinstance(prov, dict):
            prov = {}
            el["provenance"] = prov

        # handle：优先取既有 handle，其次取 handles[0]
        raw_handle = prov.get("handle")
        if not isinstance(raw_handle, str) or not raw_handle.strip():
            handles = prov.get("handles") or []
            first_h = next((str(h).strip() for h in handles if str(h).strip()), "NONE")
            prov["handle"] = first_h

        # insert_path：默认空列表
        if not isinstance(prov.get("insert_path"), list):
            prov["insert_path"] = []
        else:
            prov["insert_path"] = [str(p) for p in prov["insert_path"] if str(p).strip()]

        # file / view_id
        if not isinstance(prov.get("file"), str) or not prov["file"].strip():
            prov["file"] = "architecture.dxf"
        if not isinstance(prov.get("view_id"), str) or not prov["view_id"].strip():
            prov["view_id"] = str(el.get("storey_id") or "UNK")

        # source_type：保留原细分类型到 source_detail，映射为 P08 合法三值枚举
        stype = prov.get("source_type")
        if stype not in _VALID_SOURCE_TYPES:
            detail = str(stype) if stype else "unknown"
            prov.setdefault("source_detail", detail)
            if any(k in detail for k in ("explicit", "insert_block", "double_line", "layer_line", "step_flight", "table")):
                prov["source_type"] = "explicit_drawing"
            elif any(k in detail for k in ("auto", "inferred", "approx", "fallback", "text_anchored")):
                prov["source_type"] = "inferred_ai"
            else:
                prov["source_type"] = "computed"

        # 顶层通用元数据默认值
        el.setdefault("unit", "mm")
        el.setdefault("predefined_type", None)
        el.setdefault("host_id", None)
        el.setdefault("parent_id", None)
        el.setdefault("confidence", 0.7)
        el.setdefault("warnings", [])


def audit_batch_with_p08(elements: list[dict], storeys: list[dict]) -> dict[str, Any]:
    """
    直接调用 Codex `ifc_engine/records.py:validate_batch` 做只读前置体检。
    对 `triangulated_mesh` 与混合 IFC 类别（如 slab 下的 IfcRoof/IfcFooting）单独统计，
    确保不会误改主模型数据同时精准暴露几何/标高/宿主真问题。
    """
    storey_set = {s["storey_id"] for s in storeys if s.get("storey_id")}
    mesh_count = 0
    adapted: list[dict] = []
    for el in elements:
        gtype = el.get("geometry_type", "vertical_extrusion")
        if gtype not in _VALID_GEOM_TYPES:
            mesh_count += 1
            continue
        item = dict(el)
        # 仅在体检副本上校正类别别名（IfcRoof/IfcFooting/IfcCurtainWall 在赛题口径分别并入 slab/window）
        cat = item.get("category")
        ifc_cls = item.get("ifc_class")
        if cat == "slab" and ifc_cls == "IfcRoof":
            item["category"] = "roof"
        elif cat == "slab" and ifc_cls == "IfcFooting":
            item["category"] = "footing"
        elif cat == "window" and ifc_cls == "IfcCurtainWall":
            item["category"] = "curtain_wall"
        # 体检副本中忽略 door/window 的空 host_id? 不忽略！保留真实宿主缺陷统计！
        if item.get("category") in CLASSES and item.get("ifc_class") in CLASSES[item["category"]]:
            pass
        adapted.append(item)

    accepted, entries = validate_batch(adapted, unit="mm", storeys=storey_set)
    issue_counts = Counter(iss["code"] for row in entries for iss in row["issues"])
    host_unresolved = sum(1 for row in entries for iss in row["issues"] if iss["code"] == "unresolved")
    host_required = sum(1 for row in entries for iss in row["issues"] if iss["code"] == "host_required")
    host_wrong_storey = sum(1 for row in entries for iss in row["issues"] if iss["code"] == "host_storey")
    return {
        "total_elements": len(elements),
        "checked_extrusion_count": len(adapted),
        "skipped_mesh_count": mesh_count,
        "accepted_count": len(accepted),
        "rejected_count": len(adapted) - len(accepted),
        "host_unresolved_count": host_unresolved,
        "host_required_missing_count": host_required,
        "host_wrong_storey_count": host_wrong_storey,
        "issue_counts": dict(issue_counts),
    }
