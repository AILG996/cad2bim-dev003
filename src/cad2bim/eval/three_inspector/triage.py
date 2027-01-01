# -*- coding: utf-8 -*-
"""
三维检验窗口人工空间反馈自动定位与 CAD 溯源分诊工具（100% 离线，零 reference.ifc 依赖）。

用途：
读取用户在 Three.js 检视窗口中导出的 `review_feedback_*.json`，按每条评价的 BIM 全局毫米坐标
`(X, Y, Z)`、楼层与命中构件，自动反查对应转换批次目录下的：
1. `parts_v01.json`：精确命中与半径内邻近构件的完整溯源（`handles`、`layers`、`source_type`、
   `source_detail`、`fallback_reasons`、`field_evidence`、`logical_wall_id`）；
2. `held.json`：该坐标附近被过滤/拦截的候选构件及 `reason_code`（快速定位漏建根因）；
3. `cross_discipline_audit.json`：该区域跨专业自检告警；
4. 输出结构化修改建议报告（Markdown / JSON），供技术负责人快速定位模块与原图 CAD 图元。

命令行示例：
    python -m cad2bim.eval.three_inspector.triage review_feedback_003_20261227_182751.json --out-root artifacts\\sample_runs
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from cad2bim.pipeline.run_registry import resolve_latest_run_dir

_CAT_MODULE_HINTS: dict[str, str] = {
    "wall": "src/cad2bim/elements/wall_detector.py · wall_rebuilder.py · pipeline_v01.py (Step 6c/6d)",
    "slab": "src/cad2bim/elements/slab_detector.py · agent/slab_elevation_resolver.py",
    "roof": "src/cad2bim/elements/slab_detector.py · geo/roof_recovery.py",
    "foundation": "src/cad2bim/elements/slab_detector.py · views/struct_splitter.py",
    "column": "src/cad2bim/elements/column_detector.py · geo/column_infill.py",
    "beam": "src/cad2bim/elements/beam_detector.py · views/struct_splitter.py",
    "door": "src/cad2bim/elements/opening_detector.py · geo/opening_refinement.py",
    "window": "src/cad2bim/elements/opening_detector.py · geo/opening_refinement.py",
    "stair": "src/cad2bim/elements/stair_railing_detector.py",
    "railing": "src/cad2bim/elements/stair_railing_detector.py",
}


def _safe_read_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _elem_bbox_mm(el: dict[str, Any]) -> tuple[float, float, float, float, float, float] | None:
    verts = el.get("vertices_mm")
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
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
            for p in prof:
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    try:
                        xs.append(float(p[0]))
                        ys.append(float(p[1]))
                    except (TypeError, ValueError):
                        continue
        elif isinstance(el.get("center_mm"), (list, tuple)) and len(el["center_mm"]) >= 2:
            cx, cy = float(el["center_mm"][0]), float(el["center_mm"][1])
            hw = 0.5 * float(el.get("width_mm") or 200.0)
            xs.extend([cx - hw, cx + hw])
            ys.extend([cy - hw, cy + hw])
        else:
            ev = el.get("evidence_summary")
            if isinstance(ev, dict) and isinstance(ev.get("bbox_mm"), (list, tuple)) and len(ev["bbox_mm"]) >= 4:
                try:
                    bb4 = [float(v) for v in ev["bbox_mm"][:4]]
                    xs.extend([bb4[0], bb4[2]])
                    ys.extend([bb4[1], bb4[3]])
                except (TypeError, ValueError):
                    pass
        zb = el.get("z_bottom_mm")
        zt = el.get("z_top_mm")
        try:
            if zb is not None and zt is not None:
                zs.extend([float(zb), float(zt)])
        except (TypeError, ValueError):
            pass
    if not xs or not ys:
        return None
    if not zs:
        zs = [0.0, 0.0]
    return (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs))


def _pt_to_bbox_dist(pt: tuple[float, float, float], bb: tuple[float, float, float, float, float, float]) -> float:
    dx = max(0.0, bb[0] - pt[0], pt[0] - bb[3])
    dy = max(0.0, bb[1] - pt[1], pt[1] - bb[4])
    dz = max(0.0, bb[2] - pt[2], pt[2] - bb[5])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _summarize_part_provenance(el: dict[str, Any], dist_mm: float) -> dict[str, Any]:
    prov = el.get("provenance") if isinstance(el.get("provenance"), dict) else {}
    return {
        "element_id": str(el.get("element_id") or ""),
        "category": str(el.get("category") or ""),
        "ifc_class": str(el.get("ifc_class") or ""),
        "storey_id": str(el.get("storey_id") or ""),
        "dist_mm": round(dist_mm, 1),
        "z_mm": [el.get("z_bottom_mm"), el.get("z_top_mm")],
        "thickness_mm": el.get("thickness_mm"),
        "file": prov.get("file"),
        "view_id": prov.get("view_id"),
        "source_type": prov.get("source_type"),
        "source_detail": prov.get("source_detail"),
        "layers": list(prov.get("layers") or []),
        "handles": list(prov.get("handles") or [])[:12],
        "logical_wall_id": prov.get("logical_wall_id"),
        "fallback_reasons": list(el.get("fallback_reasons") or prov.get("fallback_reasons") or []),
    }


def _resolve_case_dir(case_id: str, ifc_path: str | None, out_root: Path | None) -> Path | None:
    if ifc_path:
        p = Path(ifc_path)
        if p.is_file():
            return p.parent
        if p.parent.is_dir():
            return p.parent
    if out_root is not None:
        base = out_root.resolve()
        if (base / case_id).is_dir():
            return base / case_id
        try:
            latest = resolve_latest_run_dir(base)
            if (latest / case_id).is_dir():
                return latest / case_id
        except Exception:
            pass
    return None


def _suggest_fix_directions(
    note: dict[str, Any],
    matched_parts: list[dict[str, Any]],
    nearby_held: list[dict[str, Any]],
) -> list[str]:
    suggestions: list[str] = []
    issue = str(note.get("issue_type") or "")
    hit = note.get("hit_element") if isinstance(note.get("hit_element"), dict) else None

    cats = set()
    if hit and hit.get("cat"):
        cats.add(str(hit["cat"]).lower())
    for mp in matched_parts[:3]:
        if mp.get("category"):
            cats.add(str(mp["category"]).lower())

    if nearby_held:
        reasons = sorted({str(h.get("reason_code") or "unknown") for h in nearby_held})
        suggestions.append(
            f"在点击点周围发现 {len(nearby_held)} 条被拦截/暂缓候选（reason_code={', '.join(reasons)}），优先核查门禁是否过严导致漏建。"
        )
    if issue == "漏建/缺失" and not nearby_held:
        suggestions.append("周围无 held 拦截记录，说明原始 DXF 抽取阶段未召回该实体（优先检查图层过滤词表、线长/壁厚阈值或块嵌套展开）。")
    if issue == "多建/多余" and matched_parts:
        srcs = sorted({str(p.get("source_detail") or p.get("source_type") or "") for p in matched_parts[:3] if p.get("source_detail") or p.get("source_type")})
        lys = sorted({ly for p in matched_parts[:3] for ly in (p.get("layers") or [])})
        suggestions.append(f"多建构件来源 source={srcs or ['unknown']}、layers={lys or ['unknown']}，建议针对该来源增加几何拓扑或语义过滤门禁。")
    if issue in ("位置/标高偏", "尺寸/厚度错") and matched_parts:
        fbs = sorted({fb for p in matched_parts[:3] for fb in (p.get("fallback_reasons") or [])})
        if fbs:
            suggestions.append(f"命中构件触发了兜底回退 fallback_reasons={fbs}，优先排查显式标注/剖面标高/门窗表解析为何未命中。")
        else:
            suggestions.append("优先对照命中构件的 CAD handles 核查双线配对中心线、标高锚定或跨专业对齐矩阵。")
    for cat in sorted(cats):
        if cat in _CAT_MODULE_HINTS:
            suggestions.append(f"建议定位源码模块（{cat}）：`{_CAT_MODULE_HINTS[cat]}`")
    if not suggestions:
        suggestions.append("请按点击坐标 `(X, Y, Z)` 与楼层在对应 DXF 视图局部裁剪核查原始图元。")
    return suggestions


def triage_feedback_payload(
    payload: dict[str, Any],
    *,
    out_root: Path | None = None,
    search_radius_mm: float = 1800.0,
) -> dict[str, Any]:
    """将反馈 JSON 关联到本地批次 `parts_v01.json` 与 `held.json`，产出可直接用于排障的诊断结构。"""
    cases_in = payload.get("cases")
    if not isinstance(cases_in, list):
        if isinstance(payload.get("notes"), list):
            cases_in = [{
                "case_id": str(payload.get("case_id") or "001"),
                "ifc_path": str(payload.get("ifc_path") or ""),
                "notes": payload["notes"],
            }]
        else:
            cases_in = []

    triaged_cases: list[dict[str, Any]] = []
    for c_item in cases_in:
        if not isinstance(c_item, dict):
            continue
        cid = str(c_item.get("case_id") or "unknown")
        ifc_path = str(c_item.get("ifc_path") or "")
        notes = c_item.get("notes") if isinstance(c_item.get("notes"), list) else []
        case_dir = _resolve_case_dir(cid, ifc_path, out_root)

        parts_elems: list[dict[str, Any]] = []
        held_items: list[dict[str, Any]] = []
        if case_dir is not None:
            pdoc = _safe_read_json(case_dir / "parts_v01.json")
            if isinstance(pdoc, dict):
                parts_elems = list(pdoc.get("elements") or pdoc.get("parts") or [])
            elif isinstance(pdoc, list):
                parts_elems = pdoc
            hdoc = _safe_read_json(case_dir / "held.json")
            if isinstance(hdoc, list):
                held_items = [x for x in hdoc if isinstance(x, dict)]
            elif isinstance(hdoc, dict) and isinstance(hdoc.get("items"), list):
                held_items = [x for x in hdoc["items"] if isinstance(x, dict)]

        parts_by_id = {str(e.get("element_id") or ""): e for e in parts_elems if isinstance(e, dict)}
        parts_with_bb = [(e, bb) for e in parts_elems if isinstance(e, dict) and (bb := _elem_bbox_mm(e)) is not None]

        triaged_notes: list[dict[str, Any]] = []
        for idx, note in enumerate(notes, start=1):
            if not isinstance(note, dict):
                continue
            pt_raw = note.get("point_mm") or [0.0, 0.0, 0.0]
            pt = (float(pt_raw[0]), float(pt_raw[1]), float(pt_raw[2]))
            storey = str(note.get("storey") or "")

            matched_parts: list[dict[str, Any]] = []
            seen_ids: set[str] = set()
            hit = note.get("hit_element") if isinstance(note.get("hit_element"), dict) else None
            if hit:
                for cand_id in (hit.get("name"), hit.get("id")):
                    if cand_id and str(cand_id) in parts_by_id and str(cand_id) not in seen_ids:
                        el = parts_by_id[str(cand_id)]
                        bb = _elem_bbox_mm(el)
                        d = _pt_to_bbox_dist(pt, bb) if bb else 0.0
                        matched_parts.append(_summarize_part_provenance(el, d))
                        seen_ids.add(str(cand_id))

            near_cands: list[tuple[float, dict[str, Any]]] = []
            for el, bb in parts_with_bb:
                eid = str(el.get("element_id") or "")
                if eid in seen_ids:
                    continue
                d = _pt_to_bbox_dist(pt, bb)
                if d <= search_radius_mm:
                    near_cands.append((d, el))
            near_cands.sort(key=lambda x: x[0])
            for d, el in near_cands[:6]:
                matched_parts.append(_summarize_part_provenance(el, d))

            # 反查同楼层/邻近 held.json 拦截记录（兼容含几何与仅含 storey_id/handles 的真实 held 结构）
            nearby_held: list[dict[str, Any]] = []
            storey_held_fallback: list[dict[str, Any]] = []
            hit_cat = str(hit.get("cat") or "").lower() if hit else ""
            for h in held_items:
                h_cat = str(h.get("category") or "").lower()
                if h_cat in ("view", "arch_view", "struct_view"):
                    continue
                h_st = str(h.get("storey_id") or "")
                h_bb = _elem_bbox_mm(h)
                ev_sum = h.get("evidence_summary") if isinstance(h.get("evidence_summary"), dict) else {}
                rec = {
                    "element_id": h.get("element_id"),
                    "category": h.get("category"),
                    "storey_id": h_st,
                    "reason_code": h.get("reason_code"),
                    "dist_mm": None,
                    "handles": (ev_sum.get("handles") or [])[:8],
                }
                if h_bb is not None:
                    d_h = _pt_to_bbox_dist(pt, h_bb)
                    if d_h <= max(search_radius_mm, 2000.0):
                        rec["dist_mm"] = round(d_h, 1)
                        nearby_held.append(rec)
                elif storey and h_st == storey:
                    if hit and hit.get("name") and str(h.get("element_id") or "") == str(hit.get("name")):
                        nearby_held.append(rec)
                    elif str(note.get("issue_type") or "") == "漏建/缺失" or (hit_cat and h_cat == hit_cat):
                        storey_held_fallback.append(rec)
            nearby_held.sort(key=lambda r: (r["dist_mm"] is None, r["dist_mm"] if r["dist_mm"] is not None else 1e9))
            if not nearby_held and storey_held_fallback:
                nearby_held = storey_held_fallback[:5]

            suggestions = _suggest_fix_directions(note, matched_parts, nearby_held)
            triaged_notes.append({
                "index": idx,
                "id": note.get("id"),
                "storey": storey,
                "point_mm": [round(pt[0], 1), round(pt[1], 1), round(pt[2], 1)],
                "issue_type": note.get("issue_type"),
                "severity": note.get("severity"),
                "comment": note.get("comment"),
                "hit_element": hit,
                "matched_parts": matched_parts,
                "nearby_held": nearby_held[:5],
                "suggestions": suggestions,
            })

        triaged_cases.append({
            "case_id": cid,
            "case_dir": str(case_dir) if case_dir else "",
            "note_count": len(triaged_notes),
            "notes": triaged_notes,
        })

    return {
        "schema_version": 1,
        "run_id": payload.get("run_id") or "",
        "cases": triaged_cases,
    }


def render_triage_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# CAD2BIM 三维人工反馈 CAD 溯源分诊报告（批次 {report.get('run_id') or '-'}）",
        "",
    ]
    for c in report.get("cases") or []:
        lines.append(f"## 题 {c['case_id']}（共 {c['note_count']} 条 · 目录：`{c.get('case_dir') or '未解析'}`）")
        lines.append("")
        for n in c.get("notes") or []:
            x, y, z = n["point_mm"]
            lines.append(f"### #{n['index']} [{n.get('issue_type') or '问题'}] ({n.get('severity') or 'medium'} · {n['storey']} · `X={x:.0f}, Y={y:.0f}, Z={z:.0f}`)")
            lines.append(f"- **人工反馈**：{n.get('comment') or ''}")
            if n["matched_parts"]:
                lines.append("- **CAD 溯源命中与邻近构件**：")
                for mp in n["matched_parts"][:5]:
                    lines.append(
                        f"  - `{mp['element_id']}` ({mp['category']}/{mp['storey_id']}, 距 `{mp['dist_mm']}mm`, "
                        f"Z=`{mp['z_mm']}`, source=`{mp['source_detail'] or mp['source_type']}`, "
                        f"layers=`{mp['layers']}`, handles=`{mp['handles'][:4]}`)"
                    )
            if n["nearby_held"]:
                lines.append("- **同区域被拦截候选 (`held.json`)**：")
                for hh in n["nearby_held"]:
                    el_lbl = hh.get("element_id") or "(无构件ID/楼层门禁)"
                    dist_lbl = f"距 `{hh['dist_mm']}mm`" if hh.get("dist_mm") is not None else "同楼层记录"
                    lines.append(f"  - `{el_lbl}` ({hh.get('category')}, reason=`{hh.get('reason_code')}`, {dist_lbl}, handles=`{hh.get('handles')}`)")
            lines.append("- **建议修改与核查方向**：")
            for sg in n["suggestions"]:
                lines.append(f"  - {sg}")
            lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="将 Three.js 检验窗口导出的位置评价 JSON 自动反查 CAD 句柄与修改建议")
    parser.add_argument("feedback_json", type=Path, help="由三维检验窗口导出的 review_feedback_*.json 文件")
    parser.add_argument("--out-root", type=Path, default=None, help="可选：批量输出根目录（当 JSON 中 IFC 路径移动时用于定位批次）")
    parser.add_argument("--radius-mm", type=float, default=1800.0, help="周边构件反查半径（默认 1800 mm）")
    parser.add_argument("--json-out", type=Path, default=None, help="可选：输出结构化分诊 JSON 路径")
    args = parser.parse_args(argv)

    payload = json.loads(args.feedback_json.read_text(encoding="utf-8"))
    report = triage_feedback_payload(payload, out_root=args.out_root, search_radius_mm=args.radius_mm)
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(render_triage_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
