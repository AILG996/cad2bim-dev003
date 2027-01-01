# -*- coding: utf-8 -*-
"""通用建筑墙体适配器：多句式墙厚说明解析与无砖填充双平行 WALL 线过滤回退。

兼容 001 标准句式、002（未标注墙厚为100mm或200mm）、003（均为200厚）、
005（外墙200/内墙200/管井60厚）与无明示句式的 004（返回 measured_no_note）。
"""

from __future__ import annotations

from math import dist
import re

from shapely import LineString

from cad2bim.geo.column_audit import text_of
from cad2bim.geo.wall_edges import TOL_MM, clear_columns, measure_pair, project, split_conflicts

_WALL_LAYER_INCLUDE_RE = re.compile(r"^(?:A-Wall|WALL|建筑-墙体)$", re.I)
_WALL_LAYER_EXCLUDE_RE = re.compile(r"Patt|HATCH|DIM|TEXT|SYMB|ANNO|GRID|标注|尺寸|填充|阴影", re.I)

_STRICT_001_RE = re.compile(r"未注明的墙体厚度为(\d+)[，,]窄的为(\d+)")
_ALT_OR_RE = re.compile(r"未标注墙厚为\s*(\d+)\s*mm\s*或\s*(\d+)\s*mm", re.I)
_ALT_DEFAULT_RE = re.compile(r"特殊标明宽度的墙体外[，,]均为\s*(\d+)\s*(?:mm)?厚", re.I)
_ALT_EXT_INT_RE = re.compile(r"(?:外墙体|外墙|内墙)[^。\n；;]{0,16}?采用\s*(\d+)\s*(?:mm)?厚", re.I)
_ALT_SHAFT_RE = re.compile(r"井壁未注明用材者均为\s*(\d+)\s*(?:mm)?厚", re.I)


def parse_wall_thickness_rules(rows: list[dict], doc=None) -> dict:
    """解析多句式墙厚说明；若无明示默认值，返回 `mode='measured_no_note'` 且 `widths_mm=[]`。"""
    text_rows = [e for e in rows if e.get("type") in ("TEXT", "MTEXT", "ATTRIB") and e.get("text")]

    # 1. 优先 001 精确同行拼接句式（保留原文档一致性复核）
    for e in text_rows:
        if "未注明的墙体厚度" not in str(e.get("text") or ""):
            continue
        x, y = e["at"][:2]
        words = sorted(
            (
                w
                for w in text_rows
                if w.get("insert_path") == e.get("insert_path")
                and abs(w["at"][1] - y) <= TOL_MM
                and x <= w["at"][0]
            ),
            key=lambda w: w["at"][0],
        )
        joined = "".join(str(w["text"]) for w in words)
        m = _STRICT_001_RE.search(joined)
        if m:
            evidence = []
            for w in words:
                if doc is not None and text_of(doc, w["id"]) != str(w["text"]).strip():
                    raise ValueError("墙厚原文不一致")
                evidence.append(dict(id=w["id"], text=w["text"]))
                if sum(len(t["text"]) for t in evidence) >= m.end():
                    break
            return dict(
                widths_mm=[int(m.group(1)), int(m.group(2))],
                words=evidence,
                mode="explicit_note",
            )

    # 2. 通用多句式扫描（002 / 003 / 005）
    widths: list[int] = []
    evidence: list[dict] = []
    for e in text_rows:
        t = str(e.get("text") or "").strip()
        matched_vals: list[int] = []
        m_or = _ALT_OR_RE.search(t)
        if m_or:
            matched_vals.extend([int(m_or.group(1)), int(m_or.group(2))])
        m_def = _ALT_DEFAULT_RE.search(t)
        if m_def:
            matched_vals.append(int(m_def.group(1)))
        for m_ei in _ALT_EXT_INT_RE.finditer(t):
            matched_vals.append(int(m_ei.group(1)))
        m_sh = _ALT_SHAFT_RE.search(t)
        if m_sh:
            matched_vals.append(int(m_sh.group(1)))
        valid = [v for v in matched_vals if 50 <= v <= 600]
        if valid:
            if doc is not None and text_of(doc, e["id"]) != t:
                raise ValueError("墙厚原文不一致")
            evidence.append(dict(id=e["id"], text=t))
            for v in valid:
                if v not in widths:
                    widths.append(v)

    if widths:
        return dict(widths_mm=widths, words=evidence, mode="explicit_note")
    return dict(widths_mm=[], words=[], mode="measured_no_note")


def extract_wall_layer_lines(rows: list[dict]) -> list[dict]:
    """提取标准墙体图层（A-Wall / WALL / 建筑-墙体）直线段，排除填充杂线与标注。"""
    out: list[dict] = []
    for e in rows:
        if e.get("type") not in ("LINE", "LWPOLYLINE"):
            continue
        layer = str(e.get("layer") or "")
        if _WALL_LAYER_EXCLUDE_RE.search(layer):
            continue
        if not _WALL_LAYER_INCLUDE_RE.match(layer):
            continue
        paths = e.get("paths") or e.get("paths_mm") or []
        for path_no, path in enumerate(paths):
            if len(path) < 2:
                continue
            for idx, (a, b) in enumerate(zip(path, path[1:])):
                if dist(a[:2], b[:2]) <= 1e-6:
                    continue
                key = e["id"] if e.get("type") == "LINE" else f"{e['id']}:{path_no}:{idx}"
                out.append(
                    dict(
                        id=key,
                        source=e["id"],
                        kind=e["type"],
                        layer=layer,
                        index=idx,
                        xy_mm=[list(a[:2]), list(b[:2])],
                    )
                )
    return out


def filter_parallel_wall_pairs(
    lines: list[dict],
    columns: list[tuple[str, object]],
    *,
    allowed_widths_mm: list[int] | tuple[int, ...] = (),
    min_mm: float = 50.0,
    max_mm: float = 450.0,
    tol_mm: float = TOL_MM,
) -> list[dict]:
    """无砖填充回退：按允许厚度集合与柱边剔除提取双平行墙线对并打源标签。"""
    allowed = [float(w) for w in allowed_widths_mm if min_mm <= float(w) <= max_mm]
    results: list[dict] = []
    seen_keys: set[tuple[str, str]] = set()
    n = len(lines)
    for i in range(n):
        a = lines[i]
        for j in range(i + 1, n):
            b = lines[j]
            pair_key = (min(a["id"], b["id"]), max(a["id"], b["id"]))
            if pair_key in seen_keys:
                continue
            measured = measure_pair(a["xy_mm"], b["xy_mm"])
            if measured is None:
                continue
            thick = float(measured["thickness_mm"])
            if not (min_mm <= thick <= max_mm):
                continue
            if allowed and not any(abs(thick - w) <= tol_mm for w in allowed):
                continue
            # 跳过与 P11 柱内部完全重合的线段
            local, _ = project(a["xy_mm"], b["xy_mm"])
            if columns:
                parts, cuts = clear_columns(local, columns)
            else:
                parts, cuts = [measured], []
            if not parts:
                continue
            for p_idx, part in enumerate(parts):
                line_geom = LineString(part["centerline_mm"])
                if line_geom.length < 100.0:
                    continue
                seen_keys.add(pair_key)
                pid = f"WNOH-{len(results) + 1:04d}" if p_idx == 0 else f"WNOH-{len(results) + 1:04d}-{p_idx}"
                results.append(
                    dict(
                        id=pid,
                        thickness_mm=round(thick, 6),
                        overlap_length_mm=part["overlap_length_mm"],
                        centerline_mm=part["centerline_mm"],
                        sides_mm=part["sides_mm"],
                        profile_mm=part["profile_mm"],
                        edges=[a["id"], b["id"]],
                        cuts=cuts,
                        aliases=[],
                        provenance=dict(
                            wall_source="parallel_wall_layer_no_hatch",
                            note_mode=("explicit_note" if allowed else "measured_no_note"),
                        ),
                    )
                )
    # 剔除因双图层（如 A-Wall 与 WALL 重叠绘制）导致的自交/重叠墙带，优先保留最长有效墙段
    if len(results) > 1:
        ordered = sorted(results, key=lambda r: (-float(r["overlap_length_mm"]), -float(r["thickness_mm"]), r["id"]))
        good, _held = split_conflicts(ordered)
        return good
    return results
