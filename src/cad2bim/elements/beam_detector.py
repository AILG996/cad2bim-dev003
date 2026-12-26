# -*- coding: utf-8 -*-
"""
结构平法梁识别模块（通用版，零题号硬编码）。

核心流程：
1. 在已对齐的结构梁平面图内提取梁边线（`LINE` / `LWPOLYLINE`）；
2. 用 `STRtree` 做双线平行配对（梁宽 150..800 mm，重叠 ≥ 350 mm，容差 1.5°），按宽度从小到大贪心去重；
3. 提取同视图内的平法梁截面标注（如 `KL1(3) 300x600`），就近按方向与宽度匹配梁高 `h_mm`；
4. 按楼面顶标高向下拉伸 `h_mm` 生成闭合 `IfcBeam`（`z_bottom = z_top - h_mm`）。
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import LineString, Point, Polygon
from shapely.strtree import STRtree

from cad2bim.adapters.codex_bridge import parse_codex_beam_mark, parse_codex_beam_section
from cad2bim.elements.wall_detector import pair_wall_edges
from cad2bim.geo.grid_aligner import apply_transform_2d
from cad2bim.views.dxf_utils import (
    decode_dxf_escapes,
    get_effective_handle,
    get_text_anchor_xy,
    get_text_content,
    iter_filtered_entities,
    resolve_entity_handle_and_path,
)

# 按最长前缀优先排序，支持可选连字符（如 KL-1(3)、L-2a(2A)、TCL-2P、CTL1、WL1）
_BEAM_MARK_PREFIX_PATTERN = (
    r"(?:WKL|AKL|PTL|CTL|BKL|KZL|JKL|JZL|TCL|KL|LL|XL|DL|JL|TL|WL|L)"
)
_BEAM_MARK_TOKEN_PATTERN = rf"{_BEAM_MARK_PREFIX_PATTERN}-?\d+(?:-\d+)?[A-Za-z]?"

BEAM_LABEL_RE = re.compile(
    rf"(?<![A-Za-z0-9@%]){_BEAM_MARK_TOKEN_PATTERN}(?:(?:\([^)]+\)\s*)|\s+)(\d{{3,4}})\s*[xX×\*]\s*(\d{{3,4}})(?!\d)"
)
_CENTRAL_LABEL_RE = re.compile(
    rf"(?<![A-Za-z0-9@%])({_BEAM_MARK_TOKEN_PATTERN})(?:(\([^)]*\))\s*|\s+)(\d{{3,4}})\s*[xX×\*]\s*(\d{{3,4}})(?!\d)"
)
_MARK_ONLY_RE = re.compile(
    rf"^\s*({_BEAM_MARK_TOKEN_PATTERN})(\([^)]*\))?\s*$"
)
_BARE_SECTION_RE = re.compile(r"^\s*(\d{3,4})\s*[xX×\*]\s*(\d{3,4})\s*$")
_BEAM_DEFAULT_NOTE_RE = re.compile(r"未注明[^。\n]{0,24}?梁")
_BEAM_SCHEDULE_TITLE_RE = re.compile(r"(?:连|承台|基础|过|框架|次|地|系|屋面)?梁[^\n]{0,12}?表")

# RC 梁合理截面尺寸范围（mm）：过滤角钢 L50x5 等非混凝土梁与异常数
BEAM_MIN_B_MM = 100.0
BEAM_MAX_B_MM = 1500.0
BEAM_MIN_H_MM = 150.0
BEAM_MAX_H_MM = 3000.0

_BEAM_ANN_LAYER_KEYWORDS_CN = (
    "尺寸标注-梁",
    "梁标注",
    "梁表",
    "梁集中标注",
    "梁原位标注",
    "连梁表",
    "承台梁表",
    "基础梁表",
    "过梁表",
)
_BEAM_ANN_LAYER_KEYWORDS_EN = (
    "BEAM_TEXT",
    "BEAMDIM",
    "S-BEAM-TEXT",
    "S_BEAMDIM",
    "PKPM_S_BEAMDIM",
    "BEAM-TEXT",
    "BEAM-DIM",
    "BEAM_DIM",
    "BEAM_LABEL",
)


def _is_valid_beam_section(b_mm: float, h_mm: float) -> bool:
    return (
        BEAM_MIN_B_MM <= float(b_mm) <= BEAM_MAX_B_MM
        and BEAM_MIN_H_MM <= float(h_mm) <= BEAM_MAX_H_MM
    )


def _is_beam_annotation_or_schedule_layer(layer_name: str) -> bool:
    if not layer_name:
        return False
    u = layer_name.upper()
    if any(k in layer_name for k in _BEAM_ANN_LAYER_KEYWORDS_CN):
        return True
    if any(k in u for k in _BEAM_ANN_LAYER_KEYWORDS_EN):
        return True
    return False


def _is_schedule_table_layer(layer_name: str) -> bool:
    if not layer_name:
        return False
    u = layer_name.upper()
    return ("表" in layer_name) or ("TABLE" in u) or ("SCHE" in u)


def _is_leader_callout_layer(layer_name: str) -> bool:
    if not layer_name or _is_beam_layer(layer_name):
        return False
    u = layer_name.upper()
    if _is_beam_annotation_or_schedule_layer(layer_name):
        return True
    if any(k in layer_name for k in ("引线", "标注", "尺寸", "文字")):
        return True
    return any(k in u for k in ("LEADER", "DIM", "TEXT", "ANNO", "LABEL"))


def _get_any_text_content(ent) -> str:
    et = ent.dxftype()
    if et in ("TEXT", "MTEXT"):
        return get_text_content(ent)
    if et == "ATTRIB":
        raw = decode_dxf_escapes(str(ent.dxf.get("text", "") or ""))
        return raw.replace("\r", " ").replace("\n", " ").strip()
    return ""


def _get_any_text_anchor_xy(ent) -> tuple[float, float]:
    et = ent.dxftype()
    if et in ("TEXT", "MTEXT"):
        return get_text_anchor_xy(ent)
    if et == "ATTRIB":
        halign = int(ent.dxf.get("halign", 0) or 0)
        valign = int(ent.dxf.get("valign", 0) or 0)
        if (halign != 0 or valign != 0) and ent.dxf.hasattr("align_point"):
            ap = ent.dxf.align_point
            return (float(ap.x), float(ap.y))
        if ent.dxf.hasattr("insert"):
            ins = ent.dxf.insert
            return (float(ins.x), float(ins.y))
    return (0.0, 0.0)


def _get_text_rotation_rad(ent) -> float:
    try:
        rot_deg = float(ent.dxf.get("rotation", 0.0) or 0.0)
        if abs(rot_deg) > 1e-6:
            return math.radians(rot_deg)
        if ent.dxftype() == "MTEXT" and ent.dxf.hasattr("text_direction"):
            td = ent.dxf.text_direction
            if abs(float(td.x)) > 1e-6 or abs(float(td.y)) > 1e-6:
                return math.atan2(float(td.y), float(td.x))
    except Exception:
        pass
    return 0.0


def _get_text_height_mm(ent) -> float:
    try:
        for attr in ("height", "char_height"):
            v = ent.dxf.get(attr, None)
            if v is not None and float(v) > 1e-3:
                return max(50.0, min(2000.0, float(v)))
    except Exception:
        pass
    return 250.0


def _clean_handles_list(*items) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for it in items:
        if it is None:
            continue
        vals = it if isinstance(it, (list, tuple, set)) else (it,)
        for v in vals:
            if v is None:
                continue
            s = str(v).strip()
            if not s or s.lower() in ("none", "null", "polygonized"):
                continue
            if s not in seen:
                seen.add(s)
                out.append(s)
    return out


def _is_beam_layer(layer_name: str) -> bool:
    u = layer_name.upper()
    if any(s in u for s in ("TEXT", "DIM", "REIN", "HOOP", "HANGER", "DDET", "LOCAL", "MASS", "LABEL")):
        return False
    if any(s in layer_name for s in ("标注", "箍筋", "文字", "编号", "引线", "说明")):
        return False
    return ("BEAM" in u) or ("梁" in layer_name)


def _extract_beam_segments_global(all_beam_ents: list, bbox_mm: list[float], mat: list[list[float]]) -> list[dict]:
    x0, y0, x1, y1 = bbox_mm
    segs: list[dict] = []
    for ent in all_beam_ents:
        et = ent.dxftype()
        raw_pairs = []
        if et == "LINE":
            s, t = ent.dxf.start, ent.dxf.end
            raw_pairs.append(((float(s.x), float(s.y)), (float(t.x), float(t.y))))
        elif et == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in ent.get_points()]
            raw_pairs.extend(zip(pts, pts[1:]))
            if ent.closed and len(pts) >= 3:
                raw_pairs.append((pts[-1], pts[0]))
        clean_h, ins_path = resolve_entity_handle_and_path(ent)
        for pa, pb in raw_pairs:
            mx, my = (pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            ga, gb = apply_transform_2d(pa, mat), apply_transform_2d(pb, mat)
            if math.hypot(gb[0] - ga[0], gb[1] - ga[1]) < 200.0:
                continue
            segs.append({
                "handle": clean_h,
                "insert_path": ins_path,
                "layer": ent.dxf.layer,
                "seg_mm": (ga, gb),
                "geom": LineString([ga, gb]),
            })
    return segs


def _is_beam_text_layer(layer_name: str) -> bool:
    u = layer_name.upper()
    return ("BEAM" in u) or ("梁" in layer_name) or ("TEXT" in u) or ("DIM" in u)


def _text_entity_matches_beam_trigger(ent, inherited_layer: str = "0") -> bool:
    """判定单条 TEXT/MTEXT/ATTRIB 是否触发所在块展开（支持分离双行标注、梁表与说明文字）。"""
    ly = str(ent.dxf.get("layer", "0") or "0")
    eff_ly = inherited_layer if ly == "0" else ly
    if _is_beam_annotation_or_schedule_layer(eff_ly):
        return True
    txt = _get_any_text_content(ent)
    if not txt:
        return False
    if _CENTRAL_LABEL_RE.search(txt) or _MARK_ONLY_RE.match(txt):
        return True
    mb = _BARE_SECTION_RE.match(txt)
    if mb and _is_valid_beam_section(float(mb.group(1)), float(mb.group(2))):
        return True
    if _BEAM_DEFAULT_NOTE_RE.search(txt) or _BEAM_SCHEDULE_TITLE_RE.search(txt):
        return True
    return False


def _attach_text_virtual_provenance(ent, insert_path: tuple[str, ...], inherited_layer: str = "0") -> None:
    resolved_h, eff_path = resolve_entity_handle_and_path(ent, insert_path)
    if resolved_h is not None:
        try:
            setattr(ent, "_cad2bim_resolved_handle", resolved_h)
        except Exception:
            pass
        if ent.dxf.get("handle", None) is None:
            try:
                ent.dxf.handle = resolved_h
            except Exception:
                pass
    if eff_path:
        try:
            setattr(ent, "_cad2bim_insert_path", eff_path)
        except Exception:
            pass
    try:
        if ent.dxf.get("layer", "0") == "0" and inherited_layer and inherited_layer != "0":
            ent.dxf.layer = inherited_layer
    except Exception:
        pass


def _collect_all_beam_label_entities(doc) -> list:
    """
    一次性收集模型空间及含梁标注/分离截面/梁表/梁说明的 INSERT 块内 TEXT/MTEXT/ATTRIB 实体：
    - 放宽块展开判定：任意 TEXT/MTEXT/ATTRIB 命中集中标注、仅编号、纯截面 BxH、梁标注/梁表图层或
      `未注明.*梁` 说明即展开（深度 <= 3，带环路与记忆化守卫）；
    - 对超大型 XREF 块仅拷贝变换 TEXT/MTEXT/ATTRIB 与相关嵌套 INSERT，避免无效拷贝数十万几何线；
    - 通过 `resolve_entity_handle_and_path` 强制保留/回溯真实 DXF 句柄与父级 INSERT 路径。
    """
    ents: list = []
    cache: dict[tuple[str, str], bool] = {}
    max_depth = 3

    def _blk_has_beam_label(bname: str, depth: int, inherited_layer: str = "0") -> bool:
        key = (bname, inherited_layer)
        if key in cache:
            return cache[key]
        if depth > max_depth:
            return False
        try:
            blk = doc.blocks.get(bname)
        except Exception:
            cache[key] = False
            return False
        if blk is None:
            cache[key] = False
            return False
        # 先占位 False 防止块互递归环
        cache[key] = False
        child_inserts: list[tuple[str, str]] = []
        for e in blk:
            et = e.dxftype()
            if et in ("TEXT", "MTEXT", "ATTRIB"):
                if _text_entity_matches_beam_trigger(e, inherited_layer=inherited_layer):
                    cache[key] = True
                    return True
            elif et == "INSERT" and depth < max_depth:
                # 同时检查嵌套 INSERT 自身的 ATTRIB
                for att in (getattr(e, "attribs", None) or ()):
                    if _text_entity_matches_beam_trigger(att, inherited_layer=inherited_layer):
                        cache[key] = True
                        return True
                sub = str(e.dxf.get("name", "") or "")
                sub_ly = str(e.dxf.get("layer", "0") or "0")
                eff_sub_ly = inherited_layer if sub_ly == "0" else sub_ly
                if sub and sub != bname:
                    child_inserts.append((sub, eff_sub_ly))
        for sub, eff_sub_ly in child_inserts:
            if _blk_has_beam_label(sub, depth + 1, inherited_layer=eff_sub_ly):
                cache[key] = True
                return True
        return False

    def _emit_insert_attribs(ins_ent, insert_path: tuple[str, ...], inherited_layer: str) -> None:
        attribs = getattr(ins_ent, "attribs", None)
        if not attribs:
            return
        for att in attribs:
            _attach_text_virtual_provenance(att, insert_path, inherited_layer=inherited_layer)
            ents.append(att)

    def _expand_insert_fast(ins_ent, blk, depth: int, next_path: tuple[str, ...], eff_ly: str) -> bool:
        """大块快速展开路径：仅拷贝并变换 TEXT/MTEXT/ATTRIB 与相关子 INSERT，避免拷贝海量 LINE/HATCH。"""
        row_cnt = int(ins_ent.dxf.get("row_count", 1) or 1)
        col_cnt = int(ins_ent.dxf.get("column_count", 1) or 1)
        if row_cnt > 1 or col_cnt > 1:
            return False
        try:
            m = ins_ent.matrix44()
        except Exception:
            return False
        for child in blk:
            cet = child.dxftype()
            if cet in ("TEXT", "MTEXT", "ATTRIB"):
                src_h, src_path = resolve_entity_handle_and_path(child, next_path)
                try:
                    vc = child.copy()
                    vc.transform(m)
                except Exception:
                    continue
                if src_h is not None:
                    try:
                        setattr(vc, "_cad2bim_resolved_handle", src_h)
                        if vc.dxf.get("handle", None) is None:
                            vc.dxf.handle = src_h
                    except Exception:
                        pass
                if src_path:
                    try:
                        setattr(vc, "_cad2bim_insert_path", src_path)
                    except Exception:
                        pass
                _attach_text_virtual_provenance(vc, next_path, inherited_layer=eff_ly)
                ents.append(vc)
            elif cet == "INSERT" and depth < max_depth:
                sub_name = str(child.dxf.get("name", "") or "")
                sub_ly = str(child.dxf.get("layer", "0") or "0")
                sub_eff_ly = eff_ly if sub_ly == "0" else sub_ly
                has_atts = bool(getattr(child, "attribs", None))
                if not has_atts and not (sub_name and _blk_has_beam_label(sub_name, depth + 1, inherited_layer=sub_eff_ly)):
                    continue
                src_h, src_path = resolve_entity_handle_and_path(child, next_path)
                try:
                    vc = child.copy()
                    vc.transform(m)
                except Exception:
                    continue
                if src_h is not None:
                    try:
                        setattr(vc, "_cad2bim_resolved_handle", src_h)
                    except Exception:
                        pass
                if src_path:
                    try:
                        setattr(vc, "_cad2bim_insert_path", src_path)
                    except Exception:
                        pass
                _walk((vc,), depth, next_path, sub_eff_ly)
        return True

    def _walk(entities, depth: int, insert_path: tuple[str, ...] = (), inherited_layer: str = "0") -> None:
        for e in entities:
            et = e.dxftype()
            if et in ("TEXT", "MTEXT", "ATTRIB"):
                if insert_path:
                    _attach_text_virtual_provenance(e, insert_path, inherited_layer=inherited_layer)
                ents.append(e)
            elif et == "INSERT":
                ins_h, _ = resolve_entity_handle_and_path(e, insert_path)
                next_path = (*insert_path, ins_h) if ins_h else insert_path
                ins_ly = str(e.dxf.get("layer", "0") or "0")
                eff_ly = inherited_layer if ins_ly == "0" else ins_ly
                _emit_insert_attribs(e, next_path, eff_ly)
                if depth >= max_depth:
                    continue
                bname = str(e.dxf.get("name", "") or "")
                if not bname or not _blk_has_beam_label(bname, depth + 1, inherited_layer=eff_ly):
                    continue
                try:
                    blk = doc.blocks.get(bname)
                except Exception:
                    blk = None
                if blk is not None and len(blk) > 300:
                    if _expand_insert_fast(e, blk, depth + 1, next_path, eff_ly):
                        continue
                try:
                    children = list(e.virtual_entities())
                except Exception:
                    continue
                _walk(children, depth + 1, next_path, eff_ly)

    _walk(doc.modelspace(), 0)
    return ents


def _extract_beam_labels_global(doc, bbox_mm: list[float], mat: list[list[float]], precollected_text_ents: list | None = None) -> list[dict]:
    x0, y0, x1, y1 = bbox_mm
    labels: list[dict] = []
    source = precollected_text_ents if precollected_text_ents is not None else _collect_all_beam_label_entities(doc)
    for ent in source:
        tx, ty = _get_any_text_anchor_xy(ent)
        if not (x0 <= tx <= x1 and y0 <= ty <= y1):
            continue
        txt = _get_any_text_content(ent)
        m = BEAM_LABEL_RE.search(txt)
        if not m:
            continue
        b_mm, h_mm = float(m.group(1)), float(m.group(2))
        if not _is_valid_beam_section(b_mm, h_mm):
            continue
        gx, gy = apply_transform_2d((tx, ty), mat)
        labels.append({
            "x": gx,
            "y": gy,
            "b_mm": b_mm,
            "h_mm": h_mm,
            "rot_rad": _get_text_rotation_rad(ent),
            "raw_text": txt[:40],
        })
    return labels


def _match_beam_height(
    centerline: list[list[float]],
    width_mm: float,
    labels: list[dict],
    default_h_mm: float,
) -> tuple[float, str | None]:
    if not labels:
        return default_h_mm, None
    (ax, ay), (bx, by) = centerline
    mx, my = (ax + bx) * 0.5, (ay + by) * 0.5
    ln = math.hypot(bx - ax, by - ay)
    if ln < 1.0:
        return default_h_mm, None
    ux, uy = (bx - ax) / ln, (by - ay) / ln

    best = None
    for lb in labels:
        if abs(lb["b_mm"] - width_mm) > 80.0:
            continue
        # 到梁中心线的垂直距离与沿线投影
        t = (lb["x"] - ax) * ux + (lb["y"] - ay) * uy
        if t < -1500.0 or t > ln + 1500.0:
            continue
        perp = abs(-(lb["x"] - ax) * uy + (lb["y"] - ay) * ux)
        if perp > 1800.0:
            continue
        dist_mid = math.hypot(lb["x"] - mx, lb["y"] - my)
        score = (perp, dist_mid)
        if best is None or score < best[0]:
            best = (score, lb["h_mm"], lb["raw_text"])

    if best is None:
        return default_h_mm, None
    return float(best[1]), best[2]


# 严格匹配容差（P1 反幻觉：收紧旧版 ±80 mm 宽差 / 1800 mm 垂距）
BEAM_LABEL_WIDTH_TOL_MM = 30.0
BEAM_LABEL_PERP_TOL_MM = 600.0
BEAM_LABEL_ALONG_MARGIN_MM = 300.0


def _norm_mark(mark: str, spans: str | None, with_spans: bool = True) -> str:
    m = re.sub(r"\s+", "", mark.upper())
    if with_spans and spans:
        return m + re.sub(r"\s+", "", spans.upper())
    return m


def _extract_span_info(spans_str: str | None) -> tuple[int | None, str]:
    if not spans_str:
        return None, ""
    m = re.match(r"^\(\s*(\d+)\s*([ABab]?)\s*\)$", spans_str.strip())
    if not m:
        return None, ""
    cnt = int(m.group(1))
    return (cnt if cnt > 0 else None), m.group(2).upper()


def _extract_plan_note_default_beam_section(
    doc,
    bbox_mm: list[float],
    precollected_text_ents: list | None = None,
) -> dict | None:
    """从同视图说明文字提取显式默认梁截面（如 '未注明次梁均为 200x400'），无显式声明返回 None。"""
    x0, y0, x1, y1 = bbox_mm
    source = precollected_text_ents if precollected_text_ents is not None else _collect_all_beam_label_entities(doc)
    note_re = re.compile(r"未注明[^。\n]{0,16}?梁[^。\n]{0,12}?(\d{3,4})\s*[xX×\*]\s*(\d{3,4})")
    for ent in source:
        tx, ty = _get_any_text_anchor_xy(ent)
        if not (x0 <= tx <= x1 and y0 <= ty <= y1):
            continue
        txt = _get_any_text_content(ent).replace("\n", " ").strip()
        if "未注明" not in txt or "梁" not in txt:
            continue
        m = note_re.search(txt)
        if m:
            b_v, h_v = float(m.group(1)), float(m.group(2))
            if _is_valid_beam_section(b_v, h_v):
                clean_h = get_effective_handle(ent)
                return {
                    "b_mm": b_v,
                    "h_mm": h_v,
                    "label": txt[:40],
                    "label_handle": clean_h,
                    "source": "plan_note_default",
                }
    return None


def _angle_diff_deg_mod180(rad_a: float, rad_b: float) -> float:
    deg_a = math.degrees(rad_a) % 180.0
    deg_b = math.degrees(rad_b) % 180.0
    d = abs(deg_a - deg_b)
    return min(d, 180.0 - d)


def pair_split_two_line_beam_labels(
    marks: list[dict],
    bare: list[dict],
    max_perp_mm: float = 900.0,
    max_along_mm: float = 1200.0,
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    将空间相邻且文字方向平行的分离双行平法标注（如 `KL2(2)` 与 `300x750`）做全局 1-to-1 最优配对：
    - 支持上下堆叠（垂直于文字阅读方向 `perp <= max_perp_mm`）与同行并列（`along <= max_along_mm`）；
    - 强制文字转角平行容差 `<= 15°`（模 180°）；
    - 按连通分量使用 `scipy.optimize.linear_sum_assignment` 求解全局最小代价最优匹配；
    - 返回 `(paired_centrals, remaining_marks, remaining_bare)`。
    """
    if not marks or not bare:
        return [], list(marks), list(bare)

    n_m = len(marks)
    n_b = len(bare)
    search_r = math.hypot(max_perp_mm, max_along_mm) + 10.0

    bare_pts = [Point(float(b["x"]), float(b["y"])) for b in bare]
    bare_tree = STRtree(bare_pts)

    # 先基于空间距离与角度容差筛出可行边
    adj_m: dict[int, list[tuple[int, float]]] = {}
    adj_b: dict[int, list[int]] = {}
    for mi, mk in enumerate(marks):
        mx, my = float(mk["x"]), float(mk["y"])
        m_rot = float(mk.get("rot_rad", 0.0) or 0.0)
        ux, uy = math.cos(m_rot), math.sin(m_rot)
        mpt = Point(mx, my)
        for bi_raw in bare_tree.query(mpt.buffer(search_r)):
            bi = int(bi_raw)
            br = bare[bi]
            b_rot = float(br.get("rot_rad", m_rot) if "rot_rad" in br else m_rot)
            ang_diff = _angle_diff_deg_mod180(m_rot, b_rot)
            if ang_diff > 15.0:
                continue
            dx = float(br["x"]) - mx
            dy = float(br["y"]) - my
            along = abs(dx * ux + dy * uy)
            perp = abs(-dx * uy + dy * ux)
            if perp > max_perp_mm or along > max_along_mm:
                continue
            cost = math.hypot(perp * 1.15, along * 0.85) + ang_diff * 5.0
            adj_m.setdefault(mi, []).append((bi, cost))
            adj_b.setdefault(bi, []).append(mi)

    if not adj_m:
        return [], list(marks), list(bare)

    # 按二分图连通分量拆分求解，既保证全局最优又避免大图 O(N^3)
    visited_m: set[int] = set()
    visited_b: set[int] = set()
    matched_m: set[int] = set()
    matched_b: set[int] = set()
    matched_pairs: list[tuple[int, int]] = []
    threshold = 1.5 * math.hypot(max_perp_mm, max_along_mm) + 200.0
    inf_cost = 1e9

    for start_m in sorted(adj_m.keys()):
        if start_m in visited_m:
            continue
        comp_m: list[int] = []
        comp_b: list[int] = []
        q_m = [start_m]
        visited_m.add(start_m)
        while q_m:
            cur_m = q_m.pop()
            comp_m.append(cur_m)
            for bi, _ in adj_m.get(cur_m, ()):
                if bi not in visited_b:
                    visited_b.add(bi)
                    comp_b.append(bi)
                    for nb_m in adj_b.get(bi, ()):
                        if nb_m not in visited_m:
                            visited_m.add(nb_m)
                            q_m.append(nb_m)

        cm = len(comp_m)
        cb = len(comp_b)
        b_to_col = {bi: idx for idx, bi in enumerate(comp_b)}
        cost_mat = np.full((cm, cb + cm), inf_cost, dtype=float)
        for r_i, mi in enumerate(comp_m):
            cost_mat[r_i, cb + r_i] = threshold
            for bi, c_val in adj_m.get(mi, ()):
                if c_val < threshold:
                    cost_mat[r_i, b_to_col[bi]] = c_val

        row_ind, col_ind = linear_sum_assignment(cost_mat)
        for r_i, c_i in zip(row_ind, col_ind):
            if c_i < cb and cost_mat[r_i, c_i] < threshold:
                mi = comp_m[int(r_i)]
                bi = comp_b[int(c_i)]
                matched_m.add(mi)
                matched_b.add(bi)
                matched_pairs.append((mi, bi))

    matched_pairs.sort(key=lambda p: p[0])
    paired_centrals: list[dict] = []
    for mi, bi in matched_pairs:
        mk = marks[mi]
        br = bare[bi]
        b_mm = float(br["b_mm"])
        h_mm = float(br["h_mm"])
        mx, my = float(mk["x"]), float(mk["y"])
        bx, by = float(br["x"]), float(br["y"])
        mark_raw = str(mk.get("mark") or mk.get("mark_key") or mk.get("raw_text") or "").strip()
        mark_base = str(mk.get("mark_base") or re.split(r"[(（\s]", mark_raw)[0]).strip().upper()
        sp_cnt = mk.get("span_count")
        cant = str(mk.get("cantilever_code") if "cantilever_code" in mk else mk.get("cantilever", "") or "").upper()
        mark_key = str(mk.get("mark_key") or _norm_mark(mark_base, f"({sp_cnt}{cant})" if sp_cnt else None))
        merged_handles = _clean_handles_list(
            mk.get("handles"), mk.get("handle"), br.get("handles"), br.get("handle")
        )
        paired_centrals.append({
            "x": (mx + bx) * 0.5,
            "y": (my + by) * 0.5,
            "mark_xy": (mx, my),
            "bare_xy": (bx, by),
            "b_mm": b_mm,
            "h_mm": h_mm,
            "mark": mark_raw or mark_key,
            "mark_key": mark_key,
            "mark_base": mark_base,
            "span_count": sp_cnt,
            "cantilever": cant,
            "cantilever_code": cant,
            "source_type": "paired_two_line",
            "rot_rad": float(mk.get("rot_rad", br.get("rot_rad", 0.0)) or 0.0),
            "raw_text": f"{mark_raw or mark_key} {int(round(b_mm))}x{int(round(h_mm))}"[:40],
            "handles": merged_handles,
            "handle": merged_handles[0] if merged_handles else None,
        })

    remaining_marks = [mk for i, mk in enumerate(marks) if i not in matched_m]
    remaining_bare = [br for i, br in enumerate(bare) if i not in matched_b]
    return paired_centrals, remaining_marks, remaining_bare


_SCHEDULE_HEADER_RE = re.compile(r"(?:截面|b\s*[xX×\*]\s*h|尺寸|编号|梁号|宽\s*[xX×\*]\s*高|梁宽|梁高)", re.IGNORECASE)
_INLINE_SCHEDULE_ROW_RE = re.compile(
    rf"^\s*({_BEAM_MARK_TOKEN_PATTERN})(?:\([^)]*\))?\s*[:：=]?\s*(\d{{3,4}})\s*[xX×\*]\s*(\d{{3,4}})\s*$"
)
_NOTE_ALIAS_MARK_RE = re.compile(
    rf"未注明(?:的)?([^。\n,，;；]{{0,14}}?梁)[^。\n,，;；]{{0,10}}?(?:均为|皆为|按|采用|为)\s*({_BEAM_MARK_TOKEN_PATTERN})"
)
_NOTE_DEFAULT_SEC_RE = re.compile(
    r"未注明(?:的)?([^。\n,，;；]{0,14}?梁)[^。\n,，;；]{0,12}?(\d{3,4})\s*[xX×\*]\s*(\d{3,4})"
)
_PURE_INT_MM_RE = re.compile(r"^\s*(\d{3,4})\s*$")


def _is_plan_view_beam_ann_layer(layer_name: str) -> bool:
    """判定是否为平面图梁标注图层（非梁表层），防止平面图散落文字误触发梁表行配对。"""
    if not layer_name or _is_schedule_table_layer(layer_name) or ("梁表" in layer_name):
        return False
    return _is_beam_annotation_or_schedule_layer(layer_name)


def _chinese_beam_type_to_prefix(desc: str) -> str | None:
    if not desc:
        return None
    if "承台梁" in desc:
        return "CTL"
    if "基础梁" in desc or "地基梁" in desc:
        return "JZL"
    if "地框梁" in desc or "地梁" in desc:
        return "DL"
    if "连梁" in desc:
        return "LL"
    if "屋面框架梁" in desc or "屋面梁" in desc:
        return "WKL"
    if "框架梁" in desc or "主梁" in desc:
        return "KL"
    if "悬挑梁" in desc:
        return "XL"
    if "系梁" in desc or "拉梁" in desc:
        return "TL"
    if "次梁" in desc or "非框架梁" in desc:
        return "L"
    return None


def parse_beam_schedule_table(
    doc_struct,
    precollected_text_ents: list | None = None,
) -> dict[str, tuple[float, float]]:
    """
    全图梁表与通用说明解析（支持嵌套块内梁表、连梁表、承台梁表、基础梁表、过梁表）：
    - 在梁表区域（标题/表格层/表头列对齐/多行对齐表格）按同行 Y (`<= 1.2 * text_h`) 或同列 X 关联编号与 `BxH`；
    - 解析通用说明别名（如 `'未注明的承台梁均为CTL1'` -> 自动映射 `CTL` 截面）与直接默认截面
      （如 `'未注明次梁均为200x400'` -> 映射 `L -> (200.0, 400.0)`）；
    - 返回 `{normalized_mark_base: (b_mm, h_mm)}`。
    """
    source = precollected_text_ents if precollected_text_ents is not None else _collect_all_beam_label_entities(doc_struct)
    items: list[dict] = []
    schedule_titles: list[tuple[float, float, float]] = []
    header_pts: list[tuple[float, float, float]] = []

    for ent in source:
        txt = _get_any_text_content(ent).replace("\n", " ").strip()
        if not txt:
            continue
        tx, ty = _get_any_text_anchor_xy(ent)
        th = _get_text_height_mm(ent)
        ly = str(ent.dxf.get("layer", "") or "")
        items.append({"x": tx, "y": ty, "h": th, "txt": txt, "layer": ly})
        if _BEAM_SCHEDULE_TITLE_RE.search(txt) and len(txt) <= 30:
            schedule_titles.append((tx, ty, th))
        elif _SCHEDULE_HEADER_RE.search(txt) and len(txt) <= 20:
            header_pts.append((tx, ty, th))

    def _in_schedule_region(x: float, y: float, layer: str) -> bool:
        if _is_schedule_table_layer(layer) or _is_beam_annotation_or_schedule_layer(layer):
            if _is_schedule_table_layer(layer) or "梁表" in layer:
                return True
        for stx, sty, sth in schedule_titles:
            rx = max(25000.0, 60.0 * sth)
            ry_down = max(30000.0, 80.0 * sth)
            ry_up = max(4000.0, 12.0 * sth)
            if abs(x - stx) <= rx and (sty - ry_down) <= y <= (sty + ry_up):
                return True
        return False

    def _has_aligned_header(x_a: float, x_b: float, y_row: float, th: float) -> bool:
        x_tol = max(2.5 * th, 600.0)
        y_span = max(25000.0, 60.0 * th)
        hit_a = False
        hit_b = False
        for hx, hy, _ in header_pts:
            if y_row < hy <= y_row + y_span:
                if abs(hx - x_a) <= x_tol:
                    hit_a = True
                if abs(hx - x_b) <= x_tol:
                    hit_b = True
                if hit_a and hit_b:
                    return True
        return False

    mark_items: list[dict] = []
    sec_items: list[dict] = []
    num_items: list[dict] = []
    width_headers: list[dict] = []
    height_headers: list[dict] = []
    inline_hits: dict[str, set[tuple[float, float]]] = {}

    for it in items:
        txt = it["txt"]
        if len(txt) <= 12:
            if txt in ("梁宽", "宽", "截面宽", "b", "B", "b(mm)", "B(mm)"):
                width_headers.append(it)
            elif txt in ("梁高", "高", "截面高", "h", "H", "h(mm)", "H(mm)"):
                height_headers.append(it)
        if _is_plan_view_beam_ann_layer(it["layer"]):
            continue
        if len(txt) <= 40:
            m_in = _INLINE_SCHEDULE_ROW_RE.match(txt)
            if m_in and _in_schedule_region(it["x"], it["y"], it["layer"]):
                b_v, h_v = float(m_in.group(2)), float(m_in.group(3))
                if _is_valid_beam_section(b_v, h_v):
                    mk = _norm_mark(m_in.group(1), None, with_spans=False)
                    inline_hits.setdefault(mk, set()).add((b_v, h_v))
                    continue
            mm = _MARK_ONLY_RE.match(txt)
            if mm:
                mark_items.append({
                    **it,
                    "mark_base": _norm_mark(mm.group(1), None, with_spans=False),
                })
                continue
            mb = _BARE_SECTION_RE.match(txt)
            if mb:
                b_v, h_v = float(mb.group(1)), float(mb.group(2))
                if _is_valid_beam_section(b_v, h_v):
                    sec_items.append({**it, "b_mm": b_v, "h_mm": h_v})
                    continue
            mn = _PURE_INT_MM_RE.match(txt)
            if mn:
                val = float(mn.group(1))
                if BEAM_MIN_B_MM <= val <= BEAM_MAX_H_MM:
                    num_items.append({**it, "val": val})

    # 同行 (Y 对齐) 与同列 (X 对齐) 候选配对
    row_pairs: list[tuple[dict, dict]] = []
    col_pairs: list[tuple[dict, dict]] = []
    if mark_items and sec_items:
        sec_pts = [Point(s["x"], s["y"]) for s in sec_items]
        sec_tree = STRtree(sec_pts)
        for mk in mark_items:
            th = mk["h"]
            y_tol = max(1.2 * th, 150.0)
            x_tol = max(1.5 * th, 300.0)
            max_dx = max(25.0 * th, 8000.0)
            max_dy = max(15.0 * th, 4000.0)
            mpt = Point(mk["x"], mk["y"])
            best_row = None
            best_col = None
            for si_raw in sec_tree.query(mpt.buffer(max(max_dx, max_dy))):
                sc = sec_items[int(si_raw)]
                dx = abs(sc["x"] - mk["x"])
                dy = abs(sc["y"] - mk["y"])
                if dy <= y_tol and 50.0 <= dx <= max_dx:
                    if best_row is None or (dx, dy) < best_row[0]:
                        best_row = ((dx, dy), sc)
                if dx <= x_tol and 50.0 <= dy <= max_dy:
                    if best_col is None or (dy, dx) < best_col[0]:
                        best_col = ((dy, dx), sc)
            if best_row is not None:
                row_pairs.append((mk, best_row[1]))
            if best_col is not None:
                col_pairs.append((mk, best_col[1]))

    # 统计满足多行表格列对齐特征的行对（≥3 个不同编号共享编号列 X 与截面列 X，防止平面图偶发两行误触）
    aligned_row_indices: set[int] = set()
    for i, (mk_i, sc_i) in enumerate(row_pairs):
        th_i = mk_i["h"]
        mx_tol = max(2.0 * th_i, 500.0)
        sx_tol = max(3.0 * th_i, 800.0)
        col_mates = {mk_i["mark_base"]}
        mate_idxs = [i]
        for j, (mk_j, sc_j) in enumerate(row_pairs):
            if i == j:
                continue
            if abs(mk_i["x"] - mk_j["x"]) <= mx_tol and abs(sc_i["x"] - sc_j["x"]) <= sx_tol:
                if abs(mk_i["y"] - mk_j["y"]) <= max(40.0 * th_i, 20000.0):
                    col_mates.add(mk_j["mark_base"])
                    mate_idxs.append(j)
        if len(col_mates) >= 3:
            aligned_row_indices.update(mate_idxs)

    aligned_col_indices: set[int] = set()
    for i, (mk_i, sc_i) in enumerate(col_pairs):
        th_i = mk_i["h"]
        my_tol = max(2.0 * th_i, 500.0)
        sy_tol = max(2.0 * th_i, 500.0)
        row_mates = {mk_i["mark_base"]}
        mate_idxs = [i]
        for j, (mk_j, sc_j) in enumerate(col_pairs):
            if i == j:
                continue
            if abs(mk_i["y"] - mk_j["y"]) <= my_tol and abs(sc_i["y"] - sc_j["y"]) <= sy_tol:
                if abs(mk_i["x"] - mk_j["x"]) <= max(40.0 * th_i, 20000.0):
                    row_mates.add(mk_j["mark_base"])
                    mate_idxs.append(j)
        if len(row_mates) >= 3:
            aligned_col_indices.update(mate_idxs)

    candidates: dict[str, set[tuple[float, float]]] = {k: set(v) for k, v in inline_hits.items()}
    for i, (mk, sc) in enumerate(row_pairs):
        if (
            i in aligned_row_indices
            or _in_schedule_region(mk["x"], mk["y"], mk["layer"])
            or _in_schedule_region(sc["x"], sc["y"], sc["layer"])
            or _has_aligned_header(mk["x"], sc["x"], mk["y"], mk["h"])
        ):
            candidates.setdefault(mk["mark_base"], set()).add((sc["b_mm"], sc["h_mm"]))

    for i, (mk, sc) in enumerate(col_pairs):
        if (
            i in aligned_col_indices
            or _in_schedule_region(mk["x"], mk["y"], mk["layer"])
            or _in_schedule_region(sc["x"], sc["y"], sc["layer"])
        ):
            candidates.setdefault(mk["mark_base"], set()).add((sc["b_mm"], sc["h_mm"]))

    # 支持拆分双列表头（`梁宽` + `梁高` 分列）的配筋表行解析
    if mark_items and num_items and width_headers and height_headers:
        wh_pairs: list[tuple[dict, dict]] = []
        for wh in width_headers:
            for hh in height_headers:
                th_h = max(wh["h"], hh["h"])
                if abs(wh["y"] - hh["y"]) <= max(1.5 * th_h, 250.0) and 200.0 <= abs(hh["x"] - wh["x"]) <= max(15.0 * th_h, 4000.0):
                    wh_pairs.append((wh, hh))
        for wh, hh in wh_pairs:
            th_h = max(wh["h"], hh["h"])
            col_tol = max(2.0 * th_h, 500.0)
            y_top = max(wh["y"], hh["y"])
            y_bot = y_top - max(80.0 * th_h, 30000.0)
            row_marks = [
                mk for mk in mark_items
                if y_bot <= mk["y"] < y_top
                and abs(mk["x"] - wh["x"]) <= max(20.0 * th_h, 6000.0)
            ]
            b_nums = [nm for nm in num_items if y_bot <= nm["y"] < y_top and abs(nm["x"] - wh["x"]) <= col_tol]
            h_nums = [nm for nm in num_items if y_bot <= nm["y"] < y_top and abs(nm["x"] - hh["x"]) <= col_tol]
            for mk in row_marks:
                y_tol = max(1.2 * mk["h"], 150.0)
                bs = [nm for nm in b_nums if abs(nm["y"] - mk["y"]) <= y_tol]
                hs = [nm for nm in h_nums if abs(nm["y"] - mk["y"]) <= y_tol]
                if bs and hs:
                    b_v = min(bs, key=lambda nm: abs(nm["y"] - mk["y"]))["val"]
                    h_v = min(hs, key=lambda nm: abs(nm["y"] - mk["y"]))["val"]
                    if _is_valid_beam_section(b_v, h_v):
                        candidates.setdefault(mk["mark_base"], set()).add((b_v, h_v))

    table: dict[str, tuple[float, float]] = {}
    for mk, secs in candidates.items():
        if len(secs) == 1:
            table[mk] = next(iter(secs))

    # 解析通用说明中的编号别名与默认截面（如 '未注明的承台梁均为CTL1'、'未注明次梁均为200x400'）
    for it in items:
        txt = it["txt"]
        if "未注明" not in txt or "梁" not in txt:
            continue
        for m_alias in _NOTE_ALIAS_MARK_RE.finditer(txt):
            beam_desc = m_alias.group(1)
            target_mk = _norm_mark(m_alias.group(2), None, with_spans=False)
            if target_mk in table:
                sec = table[target_mk]
                pm = re.match(r"^([A-Z]+)", target_mk)
                if pm:
                    table.setdefault(pm.group(1), sec)
                cn_pref = _chinese_beam_type_to_prefix(beam_desc)
                if cn_pref:
                    table.setdefault(cn_pref, sec)
        for m_def in _NOTE_DEFAULT_SEC_RE.finditer(txt):
            beam_desc = m_def.group(1)
            b_v, h_v = float(m_def.group(2)), float(m_def.group(3))
            if _is_valid_beam_section(b_v, h_v):
                cn_pref = _chinese_beam_type_to_prefix(beam_desc)
                if cn_pref:
                    table.setdefault(cn_pref, (b_v, h_v))

    return table


def _collect_leaders_in_bbox(doc, bbox_mm: list[float], mat: list[list[float]]) -> list[dict]:
    """收集视图内 LEADER 引线与 2-3 顶点正交/折线引出 LWPOLYLINE，用于集中标注唯一归属。"""
    x0, y0, x1, y1 = bbox_mm
    leaders: list[dict] = []
    try:
        leader_ents = list(doc.modelspace().query("LEADER"))
    except Exception:
        leader_ents = []
    for ent in leader_ents:
        try:
            verts = list(ent.vertices)
        except Exception:
            continue
        if len(verts) < 2:
            continue
        ax, ay = float(verts[0][0]), float(verts[0][1])
        tx, ty = float(verts[-1][0]), float(verts[-1][1])
        if not ((x0 <= ax <= x1 and y0 <= ay <= y1) or (x0 <= tx <= x1 and y0 <= ty <= y1)):
            continue
        g_verts = [apply_transform_2d((float(v[0]), float(v[1])), mat) for v in verts]
        clean_h = get_effective_handle(ent)
        leaders.append({
            "arrow_pt": g_verts[0],
            "text_pt": g_verts[-1],
            "vertices": g_verts,
            "bidirectional": False,
            "is_polyline_callout": False,
            "handle": clean_h,
        })

    # 同时解析标注/引线图层上的 2-3 顶点折线引出 LWPOLYLINE（如竖引线 + 文字底横线）
    try:
        poly_ents = list(doc.modelspace().query("LWPOLYLINE"))
    except Exception:
        poly_ents = []
    for ent in poly_ents:
        if ent.closed:
            continue
        ly = str(ent.dxf.get("layer", "") or "")
        if not _is_leader_callout_layer(ly):
            continue
        try:
            raw_pts = [(float(p[0]), float(p[1])) for p in ent.get_points()]
        except Exception:
            continue
        # 去除连续重复顶点
        pts: list[tuple[float, float]] = []
        for p in raw_pts:
            if not pts or math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) > 1e-3:
                pts.append(p)
        if len(pts) not in (2, 3):
            continue
        if not any(x0 <= px <= x1 and y0 <= py <= y1 for px, py in pts):
            continue
        seg_lens = [math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1]) for k in range(len(pts) - 1)]
        total_len = sum(seg_lens)
        if total_len < 150.0 or total_len > 5500.0 or any(sl < 80.0 or sl > 4500.0 for sl in seg_lens):
            continue
        if len(pts) == 3:
            v1 = (pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
            v2 = (pts[2][0] - pts[1][0], pts[2][1] - pts[1][1])
            dot_u = (v1[0] * v2[0] + v1[1] * v2[1]) / (seg_lens[0] * seg_lens[1])
            # 拒绝 180° 折返线
            if dot_u < -0.95:
                continue
        g_verts = [apply_transform_2d(p, mat) for p in pts]
        clean_h = get_effective_handle(ent)
        leaders.append({
            "arrow_pt": g_verts[0],
            "text_pt": g_verts[-1],
            "vertices": g_verts,
            "bidirectional": True,
            "is_polyline_callout": True,
            "handle": clean_h,
        })
    return leaders


def _label_anchor_points(lb: dict) -> list[tuple[float, float]]:
    pts = [(float(lb["x"]), float(lb["y"]))]
    for k in ("mark_xy", "bare_xy"):
        v = lb.get(k)
        if v is not None and len(v) == 2:
            pts.append((float(v[0]), float(v[1])))
    return pts


def _build_leader_index(leaders: list[dict]) -> dict | None:
    """预构建引线空间索引（STRtree + 预建几何），将标注-引线查询降至 O(log L) 并消除内层重复分配。"""
    if not leaders:
        return None
    entries: list[dict] = []
    index_geoms = []
    for ld in leaders:
        verts = ld.get("vertices")
        if ld.get("bidirectional") and verts and len(verts) >= 2:
            v0 = (float(verts[0][0]), float(verts[0][1]))
            v_last = (float(verts[-1][0]), float(verts[-1][1]))
            end_a = Point(v0)
            end_b = Point(v_last)
            shelf_a = LineString([v0, (float(verts[1][0]), float(verts[1][1]))]) if len(verts) == 3 else None
            shelf_b = LineString([(float(verts[1][0]), float(verts[1][1])), v_last]) if len(verts) == 3 else None
            idx_g = LineString([(float(p[0]), float(p[1])) for p in verts])
            entries.append({
                "bidirectional": True,
                "v0": v0,
                "v_last": v_last,
                "end_a": end_a,
                "end_b": end_b,
                "shelf_a": shelf_a,
                "shelf_b": shelf_b,
                "handle": ld.get("handle"),
            })
            index_geoms.append(idx_g)
        else:
            tp_xy = (float(ld["text_pt"][0]), float(ld["text_pt"][1]))
            ap_xy = (float(ld["arrow_pt"][0]), float(ld["arrow_pt"][1]))
            tp = Point(tp_xy)
            entries.append({
                "bidirectional": False,
                "text_pt": tp,
                "arrow_pt": ap_xy,
                "handle": ld.get("handle"),
            })
            index_geoms.append(tp)
    return {
        "entries": entries,
        "tree": STRtree(index_geoms),
    }


def _resolve_leader_for_label(
    lb: dict,
    leaders: list[dict],
    max_text_dist_mm: float = 800.0,
    leader_index: dict | None = None,
) -> tuple[tuple[float, float], str | None, float] | None:
    """基于 STRtree 索引查找锚定到某条梁标注的引线，返回 `(arrow_pt, leader_handle, text_dist)`。"""
    if leader_index is None:
        if not leaders:
            return None
        leader_index = _build_leader_index(leaders)
    if leader_index is None:
        return None

    entries = leader_index["entries"]
    tree = leader_index["tree"]
    anchor_pts = [Point(p) for p in _label_anchor_points(lb)]

    cand_idxs: set[int] = set()
    for ap in anchor_pts:
        for idx_raw in tree.query(ap.buffer(max_text_dist_mm)):
            cand_idxs.add(int(idx_raw))
    if not cand_idxs:
        return None

    best = None
    for idx in cand_idxs:
        ent = entries[idx]
        if ent["bidirectional"]:
            d_a = min(ap.distance(ent["end_a"]) for ap in anchor_pts)
            d_b = min(ap.distance(ent["end_b"]) for ap in anchor_pts)
            if ent["shelf_a"] is not None:
                d_a = min(d_a, min(ap.distance(ent["shelf_a"]) for ap in anchor_pts))
                d_b = min(d_b, min(ap.distance(ent["shelf_b"]) for ap in anchor_pts))
            if d_b <= d_a and d_b <= max_text_dist_mm:
                cand = (d_b, ent["v0"], ent["handle"])
            elif d_a < d_b and d_a <= max_text_dist_mm:
                cand = (d_a, ent["v_last"], ent["handle"])
            else:
                continue
        else:
            d_t = min(ap.distance(ent["text_pt"]) for ap in anchor_pts)
            if d_t > max_text_dist_mm:
                continue
            cand = (d_t, ent["arrow_pt"], ent["handle"])
        if best is None or cand[0] < best[0]:
            best = cand
    if best is None:
        return None
    return best[1], best[2], best[0]


def extract_beam_annotations(
    doc,
    bbox_mm: list[float],
    mat: list[list[float]],
    precollected_text_ents: list | None = None,
) -> dict[str, list[dict]]:
    """
    一次性抽取三类梁标注与引线（均已变换到对齐坐标系，并执行双行分离平法标注自动配对）：
    - `central`：集中标注 `KL1(3) 250x600` 及双行拼合标注 `paired_two_line`（含编号 + 跨数 + 截面）；
    - `marks`：未配对的仅编号 `KL1(3)`（用于同编号梁集中标注/梁表回查）；
    - `bare`：跨内原位截面 `250x500`（无编号，仅作原位变截面，不得替代集中标注）；
    - `leaders`：标注引线（`LEADER` 与 2-3 顶点折线 `LWPOLYLINE`），辅助精确归属。
    """
    x0, y0, x1, y1 = bbox_mm
    mat_rot = math.atan2(float(mat[1][0]), float(mat[0][0]))
    source = precollected_text_ents if precollected_text_ents is not None else _collect_all_beam_label_entities(doc)
    out: dict[str, list[dict]] = {"central": [], "marks": [], "bare": [], "leaders": []}
    raw_marks: list[dict] = []
    raw_bare: list[dict] = []

    for ent in source:
        tx, ty = _get_any_text_anchor_xy(ent)
        if not (x0 <= tx <= x1 and y0 <= ty <= y1):
            continue
        txt = _get_any_text_content(ent).replace("\n", " ").strip()
        if not txt or len(txt) > 60:
            continue
        gx, gy = apply_transform_2d((tx, ty), mat)
        clean_h = get_effective_handle(ent)
        handles_list = _clean_handles_list(clean_h)
        rot_rad = _get_text_rotation_rad(ent) + mat_rot
        ly = str(ent.dxf.get("layer", "") or "")
        rec = {
            "x": gx,
            "y": gy,
            "raw_text": txt[:40],
            "handle": clean_h,
            "handles": handles_list,
            "rot_rad": rot_rad,
            "layer": ly,
        }

        # 优先复用 Codex framing.beam_mark() 严格解析标准 KL/WKL 集中标注
        cm = parse_codex_beam_mark(txt)
        if cm is not None:
            mk_name, sp_cnt, cant_flag, (cw, ch) = cm
            if _is_valid_beam_section(float(cw), float(ch)):
                mk_key = _norm_mark(mk_name, f"({sp_cnt}{cant_flag})")
                out["central"].append({
                    **rec,
                    "mark": mk_key,
                    "mark_key": mk_key,
                    "mark_base": _norm_mark(mk_name, None, with_spans=False),
                    "span_count": int(sp_cnt),
                    "cantilever": cant_flag,
                    "cantilever_code": cant_flag,
                    "b_mm": float(cw),
                    "h_mm": float(ch),
                    "source_type": "single_line_central",
                })
                continue

        m = _CENTRAL_LABEL_RE.search(txt)
        if m:
            b_mm, h_mm = float(m.group(3)), float(m.group(4))
            if _is_valid_beam_section(b_mm, h_mm):
                sp_cnt, cant_flag = _extract_span_info(m.group(2))
                mk_key = _norm_mark(m.group(1), m.group(2))
                out["central"].append({
                    **rec,
                    "mark": mk_key,
                    "mark_key": mk_key,
                    "mark_base": _norm_mark(m.group(1), None, with_spans=False),
                    "span_count": sp_cnt,
                    "cantilever": cant_flag,
                    "cantilever_code": cant_flag,
                    "b_mm": b_mm,
                    "h_mm": h_mm,
                    "source_type": "single_line_central",
                })
            continue

        mm = _MARK_ONLY_RE.match(txt)
        if mm:
            sp_cnt, cant_flag = _extract_span_info(mm.group(2))
            mk_key = _norm_mark(mm.group(1), mm.group(2))
            raw_marks.append({
                **rec,
                "mark": mk_key,
                "mark_key": mk_key,
                "mark_base": _norm_mark(mm.group(1), None, with_spans=False),
                "span_count": sp_cnt,
                "cantilever": cant_flag,
                "cantilever_code": cant_flag,
            })
            continue

        mb = _BARE_SECTION_RE.match(txt)
        if mb:
            b_mm, h_mm = float(mb.group(1)), float(mb.group(2))
            if _is_valid_beam_section(b_mm, h_mm):
                raw_bare.append({**rec, "b_mm": b_mm, "h_mm": h_mm})

    # 将分离双行标注（如 XREF 块内独立的 KL2(2) + 300x750）最优配对为集中标注
    paired_centrals, rem_marks, rem_bare = pair_split_two_line_beam_labels(raw_marks, raw_bare)
    out["central"].extend(paired_centrals)
    out["marks"] = rem_marks
    # 残余未配对纯截面仅保留合法梁原位截面（一般层要求 h > b 以防方柱 400x400 混入；显式梁标注层允许 h >= b）
    out["bare"] = [
        b for b in rem_bare
        if (b["h_mm"] > b["b_mm"]) or (b["h_mm"] >= b["b_mm"] and _is_beam_annotation_or_schedule_layer(b.get("layer", "")))
    ]
    out["leaders"] = _collect_leaders_in_bbox(doc, bbox_mm, mat)
    return out


BEAM_LABEL_OWNER_MAX_MM = 1800.0
BEAM_LABEL_OWNER_AMBIGUITY_MM = 150.0
BEAM_LEADER_TEXT_MAX_MM = 800.0
BEAM_LEADER_ARROW_MAX_MM = 900.0


def assign_label_owners(
    ann: dict[str, list[dict]],
    centerlines: list[list[list[float]]],
    widths: list[float] | None = None,
) -> None:
    """
    标注归属唯一化（P1 反幻觉 + WP2 引线锚定 + 截面宽匹配优先）：
    - 若标注文字端 800 mm 内存在指向梁的 LEADER 或折线引出线，优先以引线箭端判定唯一归属（<= 900 mm）；
    - 对含显式梁宽 `b_mm` 的集中标注，优先在宽度吻合（<= BEAM_LABEL_WIDTH_TOL_MM）的候选梁中选唯一最近梁，
      避免被紧邻的较窄/较宽正交梁或次梁截胡导致大面积回退；
    - 最近两根候选梁距离差 < 150 mm（归属二义）则置 `owner=None`，杜绝跨跨乱配。
    """
    if not centerlines:
        return
    segs = [LineString([tuple(c[0]), tuple(c[1])]) for c in centerlines]
    tree = STRtree(segs)
    leaders = ann.get("leaders") or []
    leader_index = _build_leader_index(leaders)

    def _pick_unique(cands: list[tuple[float, int]]) -> int | None:
        if not cands:
            return None
        cands.sort(key=lambda x: x[0])
        if len(cands) >= 2 and cands[1][0] - cands[0][0] < BEAM_LABEL_OWNER_AMBIGUITY_MM:
            return None
        return cands[0][1]

    for kind in ("central", "marks"):
        for lb in ann.get(kind, []):
            pt = Point(lb["x"], lb["y"])
            target_b = float(lb["b_mm"]) if (kind == "central" and widths and lb.get("b_mm") is not None) else None
            assigned_via_leader = False
            if leader_index is not None:
                ld_hit = _resolve_leader_for_label(
                    lb, leaders, max_text_dist_mm=BEAM_LEADER_TEXT_MAX_MM, leader_index=leader_index
                )
                if ld_hit is not None:
                    arrow_xy, ld_handle, _ = ld_hit
                    ap = Point(arrow_xy)
                    a_idxs = [int(i) for i in tree.query(ap.buffer(BEAM_LEADER_ARROW_MAX_MM))]
                    a_ds = [(segs[i].distance(ap), i) for i in a_idxs if segs[i].distance(ap) <= BEAM_LEADER_ARROW_MAX_MM]
                    if target_b is not None and widths is not None:
                        w_ds = [d for d in a_ds if abs(widths[d[1]] - target_b) <= BEAM_LABEL_WIDTH_TOL_MM]
                        chosen_l = _pick_unique(w_ds) if w_ds else _pick_unique(a_ds)
                    else:
                        chosen_l = _pick_unique(a_ds)
                    if chosen_l is not None:
                        lb["owner"] = chosen_l
                        lb["leader_anchored"] = True
                        lb["leader_handle"] = ld_handle
                        assigned_via_leader = True
            if assigned_via_leader:
                continue
            idxs = [int(i) for i in tree.query(pt.buffer(BEAM_LABEL_OWNER_MAX_MM))]
            ds = [(segs[i].distance(pt), i) for i in idxs if segs[i].distance(pt) <= BEAM_LABEL_OWNER_MAX_MM]
            if target_b is not None and widths is not None:
                w_ds = [d for d in ds if abs(widths[d[1]] - target_b) <= BEAM_LABEL_WIDTH_TOL_MM]
                lb["owner"] = _pick_unique(w_ds) if w_ds else _pick_unique(ds)
            else:
                lb["owner"] = _pick_unique(ds)


def _label_geometry(centerline, lb: dict) -> tuple[float, float, float]:
    (ax, ay), (bx, by) = centerline
    ln = math.hypot(bx - ax, by - ay)
    ux, uy = (bx - ax) / ln, (by - ay) / ln
    t = (lb["x"] - ax) * ux + (lb["y"] - ay) * uy
    perp = abs(-(lb["x"] - ax) * uy + (lb["y"] - ay) * ux)
    return t, perp, ln


def build_mark_section_table(central: list[dict]) -> dict[str, dict[str, set]]:
    """同编号梁集中标注表：`mark_key -> {sections}`；跨跨数同编号作为 base 级别表。"""
    by_key: dict[str, set] = {}
    by_base: dict[str, set] = {}
    for c in central:
        sec = (c["b_mm"], c["h_mm"])
        by_key.setdefault(c["mark_key"], set()).add(sec)
        by_base.setdefault(c["mark_base"], set()).add(sec)
    return {"by_key": by_key, "by_base": by_base}


def _label_belongs(lb: dict, perp: float, beam_idx: int | None) -> bool:
    """引线锚定或已做归属唯一化时：必须是该梁的唯一归属；否则退回紧垂距 600 mm。"""
    if beam_idx is not None and "owner" in lb:
        if lb["owner"] != beam_idx:
            return False
        if lb.get("leader_anchored"):
            return True
        return perp <= BEAM_LABEL_OWNER_MAX_MM
    return perp <= BEAM_LABEL_PERP_TOL_MM


def match_beam_section(
    centerline: list[list[float]],
    width_mm: float,
    ann: dict[str, list[dict]],
    mark_table: dict[str, dict[str, set]] | None = None,
    beam_idx: int | None = None,
) -> dict | None:
    """
    严格匹配梁截面标注，返回 `{h_mm, b_mm, label, source, label_handle, span_count}` 或 `None`（=> 调用方记 `beam_height_fallback`）。
    优先级：跨内原位截面 `local_span_section` > 邻近/引线集中标注 `direct_label` > 同编号回查 `same_mark_lookup`。
    """
    (ax, ay), (bx, by) = centerline
    if math.hypot(bx - ax, by - ay) < 1.0:
        return None
    tol_w = BEAM_LABEL_WIDTH_TOL_MM

    # 1) 原位变截面（无编号，位于跨内、紧贴梁中线）
    best = None
    for lb in ann.get("bare", []):
        if abs(lb["b_mm"] - width_mm) > tol_w:
            continue
        t, perp, ln = _label_geometry(centerline, lb)
        if not (0.05 * ln <= t <= 0.95 * ln):
            continue
        if perp > 0.5 * width_mm + 300.0:
            continue
        if best is None or perp < best[0]:
            best = (perp, lb)
    if best is not None:
        lb = best[1]
        return {
            "h_mm": lb["h_mm"],
            "b_mm": lb["b_mm"],
            "label": lb["raw_text"],
            "label_handle": lb.get("handle"),
            "span_count": None,
            "source": "local_span_section",
        }

    # 2) 邻近或引线锚定集中标注（编号 + 截面）
    best = None
    for lb in ann.get("central", []):
        if abs(lb["b_mm"] - width_mm) > tol_w:
            continue
        t, perp, ln = _label_geometry(centerline, lb)
        if not lb.get("leader_anchored") and (t < -BEAM_LABEL_ALONG_MARGIN_MM or t > ln + BEAM_LABEL_ALONG_MARGIN_MM):
            continue
        if not _label_belongs(lb, perp, beam_idx):
            continue
        if best is None or perp < best[0]:
            best = (perp, lb)
    if best is not None:
        lb = best[1]
        return {
            "h_mm": lb["h_mm"],
            "b_mm": lb["b_mm"],
            "label": lb["raw_text"],
            "label_handle": lb.get("handle"),
            "span_count": lb.get("span_count"),
            "source": "direct_label",
        }

    # 3) 同编号梁集中标注回查：附近仅有编号文字，查同编号（唯一截面且宽度吻合）
    if mark_table:
        best = None
        for mk in ann.get("marks", []):
            t, perp, ln = _label_geometry(centerline, mk)
            if not mk.get("leader_anchored") and (t < -BEAM_LABEL_ALONG_MARGIN_MM or t > ln + BEAM_LABEL_ALONG_MARGIN_MM):
                continue
            if not _label_belongs(mk, perp, beam_idx):
                continue
            sec = _lookup_mark_table_section(mk.get("mark_key"), mk.get("mark_base"), mark_table)
            if sec is None:
                continue
            b_mm, h_mm = sec
            if abs(b_mm - width_mm) > tol_w:
                continue
            if best is None or perp < best[0]:
                best = (perp, mk, b_mm, h_mm)
        if best is not None:
            _, mk, b_mm, h_mm = best
            return {
                "h_mm": h_mm,
                "b_mm": b_mm,
                "label": f"{mk['raw_text']} {int(b_mm)}x{int(h_mm)}",
                "label_handle": mk.get("handle"),
                "span_count": mk.get("span_count"),
                "source": "same_mark_lookup",
            }
    return None


def build_collinear_beam_chains(
    paired: list[dict],
    *,
    angle_tol_deg: float = 2.0,
    width_tol_mm: float = 30.0,
    max_gap_mm: float = 1500.0,
    max_overlap_mm: float = 300.0,
) -> list[list[int]]:
    """
    将共线且梁宽一致的相邻梁跨聚合为连续梁链（允许跨柱/墙支座净空 <= 1500 mm）。
    返回链列表，每条链内梁序号按沿轴向投影顺序排列。
    """
    n = len(paired)
    if n == 0:
        return []
    cos_tol = math.cos(math.radians(angle_tol_deg))
    meta: list[tuple[float, float, float, float, float, float, float, float]] = []
    # (ax, ay, ux, uy, mx, my, ln, w)
    for cand in paired:
        res = cand["res"]
        (ax, ay), (bx, by) = res["centerline_mm"]
        dx, dy = float(bx) - float(ax), float(by) - float(ay)
        ln = math.hypot(dx, dy)
        if ln < 1.0:
            meta.append((ax, ay, 1.0, 0.0, ax, ay, 0.0, float(res["thickness_mm"])))
            continue
        ux, uy = dx / ln, dy / ln
        # 统一到半平面 [0, 180°)
        if ux < -1e-9 or (abs(ux) <= 1e-9 and uy < 0.0):
            ux, uy = -ux, -uy
            ax, ay, bx, by = bx, by, ax, ay
        mx, my = (float(ax) + float(bx)) * 0.5, (float(ay) + float(by)) * 0.5
        meta.append((float(ax), float(ay), ux, uy, mx, my, ln, float(res["thickness_mm"])))

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # 使用 1D 法向桶快速召回共线候选，避免全对 O(n^2)
    segs = [LineString([tuple(c["res"]["centerline_mm"][0]), tuple(c["res"]["centerline_mm"][1])]) for c in paired]
    tree = STRtree(segs)
    search_r = max_gap_mm + 200.0
    for i in range(n):
        ax1, ay1, ux1, uy1, mx1, my1, ln1, w1 = meta[i]
        if ln1 < 1.0:
            continue
        for j in tree.query(segs[i].buffer(search_r)):
            j = int(j)
            if j <= i:
                continue
            ax2, ay2, ux2, uy2, mx2, my2, ln2, w2 = meta[j]
            if ln2 < 1.0:
                continue
            if abs(w1 - w2) > width_tol_mm:
                continue
            dot = ux1 * ux2 + uy1 * uy2
            if abs(dot) < cos_tol:
                continue
            # 取均向单位矢量（同向）
            if dot < 0.0:
                uxm, uym = ux1 - ux2, uy1 - uy2
            else:
                uxm, uym = ux1 + ux2, uy1 + uy2
            lm = math.hypot(uxm, uym)
            if lm < 1e-6:
                continue
            uxm, uym = uxm / lm, uym / lm
            nxm, nym = -uym, uxm
            perp_dist = abs((mx2 - mx1) * nxm + (my2 - my1) * nym)
            if perp_dist > max(80.0, 0.35 * min(w1, w2)):
                continue
            # 沿均向投影计算端距
            hl1, hl2 = ln1 * 0.5, ln2 * 0.5
            c1 = mx1 * uxm + my1 * uym
            c2 = mx2 * uxm + my2 * uym
            lo1, hi1 = c1 - hl1, c1 + hl1
            lo2, hi2 = c2 - hl2, c2 + hl2
            gap = max(lo2 - hi1, lo1 - hi2)
            if -max_overlap_mm <= gap <= max_gap_mm:
                union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    chains: list[list[int]] = []
    for members in groups.values():
        if len(members) > 1:
            ux0, uy0 = meta[members[0]][2], meta[members[0]][3]
            members.sort(key=lambda idx: meta[idx][4] * ux0 + meta[idx][5] * uy0)
        chains.append(members)
    return chains


def resolve_beam_sections_with_chains(
    paired: list[dict],
    ann: dict[str, list[dict]],
    mark_table: dict[str, dict[str, set]] | None,
    chains: list[list[int]],
    plan_note_default: dict | None = None,
) -> tuple[dict[int, dict], dict[int, int]]:
    """
    两遍梁截面解析：
    - Pass 1：每跨独立调用 `match_beam_section()`（`local_span_section` > `direct_label` > `same_mark_lookup`）；
    - Pass 2：共线连续梁链集中标注传播（`local_span_section` 绝不向外跨传播；冲突截面间留空不猜）；
    - Pass 3：视图显式默认梁截面说明（如 '未注明次梁均为 200x400'）兜底。
    返回 `(resolved_by_beam_idx, chain_id_by_beam_idx)`。
    """
    resolved: dict[int, dict] = {}
    chain_id_map: dict[int, int] = {}

    for i, cand in enumerate(paired):
        res = cand["res"]
        msec = match_beam_section(res["centerline_mm"], res["thickness_mm"], ann, mark_table, beam_idx=i)
        if msec is not None:
            resolved[i] = msec

    for c_idx, chain in enumerate(chains):
        for b_idx in chain:
            chain_id_map[b_idx] = c_idx
        if len(chain) < 2:
            continue
        known: list[tuple[int, int, dict]] = [
            (pos, b_idx, resolved[b_idx])
            for pos, b_idx in enumerate(chain)
            if b_idx in resolved and resolved[b_idx]["source"] in ("direct_label", "same_mark_lookup")
        ]
        if not known:
            continue
        distinct_secs = {(round(r["b_mm"]), round(r["h_mm"])) for _, _, r in known}
        for pos, b_idx in enumerate(chain):
            if b_idx in resolved:
                continue
            w_mm = float(paired[b_idx]["res"]["thickness_mm"])
            chosen: dict | None = None
            if len(distinct_secs) == 1:
                _, _, src = min(known, key=lambda item: abs(item[0] - pos))
                if abs(src["b_mm"] - w_mm) <= BEAM_LABEL_WIDTH_TOL_MM:
                    chosen = src
            else:
                left = next((item for item in reversed(known) if item[0] < pos), None)
                right = next((item for item in known if item[0] > pos), None)
                if left is not None and right is not None:
                    l_sec = (round(left[2]["b_mm"]), round(left[2]["h_mm"]))
                    r_sec = (round(right[2]["b_mm"]), round(right[2]["h_mm"]))
                    if l_sec == r_sec and abs(left[2]["b_mm"] - w_mm) <= BEAM_LABEL_WIDTH_TOL_MM:
                        chosen = left[2]
                elif left is not None:
                    sc = left[2].get("span_count")
                    max_step = (int(sc) - 1) if (sc is not None and int(sc) >= 2) else 1
                    if (pos - left[0]) <= max_step and abs(left[2]["b_mm"] - w_mm) <= BEAM_LABEL_WIDTH_TOL_MM:
                        chosen = left[2]
                elif right is not None:
                    sc = right[2].get("span_count")
                    max_step = (int(sc) - 1) if (sc is not None and int(sc) >= 2) else 1
                    if (right[0] - pos) <= max_step and abs(right[2]["b_mm"] - w_mm) <= BEAM_LABEL_WIDTH_TOL_MM:
                        chosen = right[2]
            if chosen is not None:
                resolved[b_idx] = {
                    "h_mm": chosen["h_mm"],
                    "b_mm": chosen["b_mm"],
                    "label": chosen["label"],
                    "label_handle": chosen.get("label_handle"),
                    "span_count": chosen.get("span_count"),
                    "source": "chain_central_propagation",
                    "chain_id": c_idx,
                }

    if plan_note_default is not None:
        for i, cand in enumerate(paired):
            if i in resolved:
                continue
            if abs(plan_note_default["b_mm"] - float(cand["res"]["thickness_mm"])) <= BEAM_LABEL_WIDTH_TOL_MM:
                resolved[i] = dict(plan_note_default)

    return resolved, chain_id_map


def _seg_proj_interval(seg_mm: tuple[tuple[float, float], tuple[float, float]], res: dict) -> tuple[float, float]:
    """计算配对梁中心线在原始线段方向上的 1D 投影区间（毫米），用于防止已配对边二次跨空隙配对。"""
    (sx1, sy1), (sx2, sy2) = seg_mm
    sdx, sdy = sx2 - sx1, sy2 - sy1
    slen = math.hypot(sdx, sdy)
    if slen < 1e-6:
        return (0.0, 0.0)
    ux, uy = sdx / slen, sdy / slen
    (cx1, cy1), (cx2, cy2) = res["centerline_mm"]
    t1 = (cx1 - sx1) * ux + (cy1 - sy1) * uy
    t2 = (cx2 - sx1) * ux + (cy2 - sy1) * uy
    lo, hi = (t1, t2) if t1 <= t2 else (t2, t1)
    return (max(0.0, lo), min(slen, hi))


def _interval_covered_ratio(intervals: list[tuple[float, float]], t0: float, t1: float) -> float:
    span = t1 - t0
    if span <= 1e-6 or not intervals:
        return 0.0
    clips = sorted((max(a, t0), min(b, t1)) for a, b in intervals if min(b, t1) > max(a, t0))
    if not clips:
        return 0.0
    covered = 0.0
    cur_a, cur_b = clips[0]
    for a, b in clips[1:]:
        if a <= cur_b:
            cur_b = max(cur_b, b)
        else:
            covered += cur_b - cur_a
            cur_a, cur_b = a, b
    covered += cur_b - cur_a
    return covered / span


def _pair_beams_in_plan(segs: list[dict], min_b_mm: float = 150.0, max_b_mm: float = 800.0, min_overlap_mm: float = 350.0) -> list[dict]:
    if len(segs) < 2:
        return []
    tree = STRtree([s["geom"] for s in segs])
    candidates: list[dict] = []
    search_d = max_b_mm + 20.0

    for i, sa in enumerate(segs):
        for j in tree.query(sa["geom"].buffer(search_d)):
            j = int(j)
            if j <= i:
                continue
            res = pair_wall_edges(
                sa["seg_mm"],
                segs[j]["seg_mm"],
                angle_tol_deg=1.5,
                min_thick_mm=min_b_mm,
                max_thick_mm=max_b_mm,
                min_overlap_mm=min_overlap_mm,
            )
            if res is None:
                continue
            poly = Polygon(res["profile_mm"])
            if not poly.is_valid or poly.area < 50000.0:
                continue
            cand_handles = [
                h for h in (sa["handle"], segs[j]["handle"])
                if h is not None and str(h).strip().lower() not in ("", "none", "null")
            ]
            cand_ins_path = list(dict.fromkeys([
                *(sa.get("insert_path") or []),
                *(segs[j].get("insert_path") or []),
            ]))
            candidates.append({
                "i": i,
                "j": j,
                "ti": _seg_proj_interval(sa["seg_mm"], res),
                "tj": _seg_proj_interval(segs[j]["seg_mm"], res),
                "res": res,
                "poly": poly,
                "handles": cand_handles,
                "insert_path": cand_ins_path,
            })

    candidates.sort(key=lambda c: (round(c["res"]["thickness_mm"] / 10.0), -c["res"]["overlap_length_mm"]))
    kept: list[dict] = []
    consumed: dict[int, list[tuple[float, float]]] = {}
    indexed_polys: list[Polygon] = []
    pending_polys: list[Polygon] = []
    acc_tree = None
    for cand in candidates:
        ci, cj = cand["i"], cand["j"]
        t0_i, t1_i = cand["ti"]
        t0_j, t1_j = cand["tj"]
        # 已配对给更窄真实梁的边区间（≥55% 已被占用），禁止再与邻梁边跨空隙配出假宽梁
        if (
            _interval_covered_ratio(consumed.get(ci, ()), t0_i, t1_i) >= 0.55
            or _interval_covered_ratio(consumed.get(cj, ()), t0_j, t1_j) >= 0.55
        ):
            continue
        poly = cand["poly"]
        skip = False
        if acc_tree is not None:
            for hi in acc_tree.query(poly):
                other = indexed_polys[int(hi)]
                if poly.intersects(other) and poly.intersection(other).area / min(poly.area, other.area) > 0.45:
                    skip = True
                    break
        if not skip and pending_polys:
            for other in pending_polys:
                if poly.intersects(other) and poly.intersection(other).area / min(poly.area, other.area) > 0.45:
                    skip = True
                    break
        if skip:
            continue
        kept.append(cand)
        consumed.setdefault(ci, []).append((t0_i, t1_i))
        consumed.setdefault(cj, []).append((t0_j, t1_j))
        pending_polys.append(poly)
        if len(pending_polys) >= 50:
            indexed_polys.extend(pending_polys)
            pending_polys.clear()
            acc_tree = STRtree(indexed_polys)
    return kept


def _iter_geom_components(geom) -> list:
    """将交集几何拆分为独立子图元列表，兼容 Polygon / MultiPolygon / LineString / GeometryCollection。"""
    if geom is None or geom.is_empty:
        return []
    gtype = geom.geom_type
    if gtype in ("MultiPolygon", "MultiLineString", "MultiPoint", "GeometryCollection"):
        parts: list = []
        for sub in geom.geoms:
            parts.extend(_iter_geom_components(sub))
        return parts
    return [geom]


def _extract_geom_coords(geom) -> list[tuple[float, float]]:
    """安全提取任意非空 Shapely 图元的 2D 坐标点集（不假定单一 Polygon.exterior）。"""
    if geom is None or geom.is_empty:
        return []
    gtype = geom.geom_type
    if gtype == "Polygon":
        coords = [(float(p[0]), float(p[1])) for p in geom.exterior.coords]
        for interior in geom.interiors:
            coords.extend((float(p[0]), float(p[1])) for p in interior.coords)
        return coords
    if gtype in ("LineString", "LinearRing"):
        return [(float(p[0]), float(p[1])) for p in geom.coords]
    if gtype == "Point":
        return [(float(geom.x), float(geom.y))]
    if gtype in ("MultiPolygon", "MultiLineString", "MultiPoint", "GeometryCollection"):
        coords: list[tuple[float, float]] = []
        for sub in geom.geoms:
            coords.extend(_extract_geom_coords(sub))
        return coords
    return []


def _point_to_segment_dist_and_proj(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    ln: float,
) -> tuple[float, float, float]:
    """纯标量计算点到线段的精确距离、沿线投影 t 与垂距 perp（零 Shapely 对象分配）。"""
    sux = (bx - ax) / ln
    suy = (by - ay) / ln
    dx = px - ax
    dy = py - ay
    t = dx * sux + dy * suy
    perp = abs(-dx * suy + dy * sux)
    t_clamped = 0.0 if t < 0.0 else (ln if t > ln else t)
    cx = ax + t_clamped * sux
    cy = ay + t_clamped * suy
    return math.hypot(px - cx, py - cy), t, perp


def _make_beam_profile(
    p0: tuple[float, float] | list[float],
    p1: tuple[float, float] | list[float],
    width_mm: float,
) -> list[list[float]]:
    ax, ay = float(p0[0]), float(p0[1])
    bx, by = float(p1[0]), float(p1[1])
    dx, dy = bx - ax, by - ay
    ln = math.hypot(dx, dy)
    if ln < 1e-6:
        hw = width_mm * 0.5
        return [[ax - hw, ay - hw], [ax + hw, ay - hw], [ax + hw, ay + hw], [ax - hw, ay + hw]]
    nx, ny = -dy / ln * (width_mm * 0.5), dx / ln * (width_mm * 0.5)
    return [
        [round(ax - nx, 3), round(ay - ny, 3)],
        [round(bx - nx, 3), round(by - ny, 3)],
        [round(bx + nx, 3), round(by + ny, 3)],
        [round(ax + nx, 3), round(ay + ny, 3)],
    ]


def heal_and_split_beams_at_supports(
    paired: list[dict],
    support_polys: list[Polygon] | None = None,
    width_tol_mm: float = 35.0,
    max_crossing_gap_mm: float = 800.0,
) -> list[dict]:
    """
    梁段两阶段拓扑规整（解决次梁交叉碎片化与连续梁支座分跨）：
    - **Phase 1（正交交叉愈合）**：仅当两条共线、等宽（`|w1-w2| <= width_tol_mm`、夹角 `<= 5°`、
      横向偏移 `<= max(60, 0.35*min(w1,w2))`）的梁段之间存在间隙 `0 <= gap <= max_crossing_gap_mm`，
      且间隙被正交/斜交次梁跨越（`gap <= w_ortho + 60 mm`）或为微小绘图断口（`<= 80 mm`）时合并；
      严禁跨无次梁空洞盲目合并！
    - **Phase 2（柱/墙支座分跨）**：当提供 `support_polys` 时，若愈合后的连续梁干净穿过内部支座
      （支座沿梁投影中心满足 `margin < t_center < L - margin`，`margin = max(250, support_span/2)`），
      在支座中心切分为紧密衔接、无重叠无间隙的独立单跨，并打标 `chain_id` 与 `span_index`。
    """
    n = len(paired)
    if n == 0:
        return []

    cos_par_tol = math.cos(math.radians(5.0))
    cos_ortho_max = math.cos(math.radians(45.0))

    # 规范化输入梁段几何元数据
    seg_meta: list[dict] = []
    seg_geoms: list[LineString] = []
    for idx, cand in enumerate(paired):
        res = cand["res"]
        (ax, ay), (bx, by) = res["centerline_mm"]
        ax, ay, bx, by = float(ax), float(ay), float(bx), float(by)
        dx, dy = bx - ax, by - ay
        ln = math.hypot(dx, dy)
        w = float(res["thickness_mm"])
        if ln >= 1e-6:
            ux, uy = dx / ln, dy / ln
            if ux < -1e-9 or (abs(ux) <= 1e-9 and uy < 0.0):
                ux, uy = -ux, -uy
                ax, ay, bx, by = bx, by, ax, ay
        else:
            ux, uy = 1.0, 0.0
        mx, my = (ax + bx) * 0.5, (ay + by) * 0.5
        prof = res.get("profile_mm") or _make_beam_profile((ax, ay), (bx, by), w)
        poly = cand.get("poly")
        if poly is None:
            poly = Polygon(prof)
        seg_meta.append({
            "idx": idx,
            "p0": (ax, ay),
            "p1": (bx, by),
            "ux": ux,
            "uy": uy,
            "nx": -uy,
            "ny": ux,
            "mx": mx,
            "my": my,
            "ln": ln,
            "w": w,
            "poly": poly,
            "handles": _clean_handles_list(cand.get("handles")),
            "insert_path": list(dict.fromkeys(cand.get("insert_path") or ())),
            "raw": cand,
        })
        seg_geoms.append(LineString([(ax, ay), (bx, by)]))

    tree = STRtree(seg_geoms)

    # ---------------- Phase 1: Orthogonal Crossing Healing ----------------
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    search_r = max_crossing_gap_mm + 200.0
    for i in range(n):
        mi = seg_meta[i]
        if mi["ln"] < 1.0:
            continue
        for j_raw in tree.query(seg_geoms[i].buffer(search_r)):
            j = int(j_raw)
            if j <= i:
                continue
            mj = seg_meta[j]
            if mj["ln"] < 1.0:
                continue
            if abs(mi["w"] - mj["w"]) > width_tol_mm:
                continue
            dot = mi["ux"] * mj["ux"] + mi["uy"] * mj["uy"]
            if abs(dot) < cos_par_tol:
                continue
            if dot < 0.0:
                uxm, uym = mi["ux"] - mj["ux"], mi["uy"] - mj["uy"]
            else:
                uxm, uym = mi["ux"] + mj["ux"], mi["uy"] + mj["uy"]
            lm = math.hypot(uxm, uym)
            if lm < 1e-6:
                continue
            uxm, uym = uxm / lm, uym / lm
            nxm, nym = -uym, uxm
            lat_off = abs((mj["mx"] - mi["mx"]) * nxm + (mj["my"] - mi["my"]) * nym)
            if lat_off > max(60.0, 0.35 * min(mi["w"], mj["w"])):
                continue

            # 轴向区间排序（left_m 在前，right_m 在后）
            ci = mi["mx"] * uxm + mi["my"] * uym
            cj = mj["mx"] * uxm + mj["my"] * uym
            lo_i, hi_i = ci - mi["ln"] * 0.5, ci + mi["ln"] * 0.5
            lo_j, hi_j = cj - mj["ln"] * 0.5, cj + mj["ln"] * 0.5
            if lo_i <= lo_j:
                gap = lo_j - hi_i
                gap_lo, gap_hi = hi_i, lo_j
                lat_c = 0.5 * ((mi["mx"] * nxm + mi["my"] * nym) + (mj["mx"] * nxm + mj["my"] * nym))
            else:
                gap = lo_i - hi_j
                gap_lo, gap_hi = hi_j, lo_i
                lat_c = 0.5 * ((mi["mx"] * nxm + mi["my"] * nym) + (mj["mx"] * nxm + mj["my"] * nym))

            if gap < -10.0 or gap > max_crossing_gap_mm:
                continue

            # 微小绘图断口（<= 80 mm）直接愈合
            if gap <= 80.0:
                _union(i, j)
                continue

            # 否则必须存在正交/斜交梁在间隙处跨越，且 gap <= w_ortho + 60 mm
            t_mid = 0.5 * (gap_lo + gap_hi)
            gx = t_mid * uxm + lat_c * nxm
            gy = t_mid * uym + lat_c * nym
            gap_pt = Point(gx, gy)
            w_main = max(mi["w"], mj["w"])
            bridged = False
            for k_raw in tree.query(gap_pt.buffer(max(w_main, gap) + 400.0)):
                k = int(k_raw)
                if k == i or k == j:
                    continue
                mk = seg_meta[k]
                if mk["ln"] < 1.0:
                    continue
                # 必须为正交/斜交次梁（夹角 >= 45°）
                if abs(mk["ux"] * uxm + mk["uy"] * uym) > cos_ortho_max:
                    continue
                if gap > mk["w"] + 60.0:
                    continue
                # 检查间隙中点落在该正交梁宽度带内，且沿正交梁方向触及/穿过主梁
                dxk = gx - mk["p0"][0]
                dyk = gy - mk["p0"][1]
                tk = dxk * mk["ux"] + dyk * mk["uy"]
                pk = abs(dxk * mk["nx"] + dyk * mk["ny"])
                reach_margin = max(250.0, 0.5 * w_main + 120.0)
                if pk <= 0.5 * mk["w"] + 60.0 and (-reach_margin <= tk <= mk["ln"] + reach_margin):
                    bridged = True
                    break
            if bridged:
                _union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(_find(i), []).append(i)

    # 重建 Phase 1 愈合后的连续梁段
    healed: list[dict] = []
    for g_idx, members in enumerate(groups.values()):
        if len(members) == 1:
            m0 = seg_meta[members[0]]
            ln = m0["ln"]
            p0, p1 = m0["p0"], m0["p1"]
            w = m0["w"]
            healed.append({
                "p0": p0,
                "p1": p1,
                "ux": m0["ux"],
                "uy": m0["uy"],
                "nx": m0["nx"],
                "ny": m0["ny"],
                "ln": ln,
                "w": w,
                "handles": list(m0["handles"]),
                "insert_path": list(m0["insert_path"]),
                "member_spans": [(0.0, ln, list(m0["handles"]), list(m0["insert_path"]))],
                "chain_id": g_idx,
            })
            continue

        # 长度加权平均方向与法向偏距
        ref_ux, ref_uy = seg_meta[members[0]]["ux"], seg_meta[members[0]]["uy"]
        sum_ux, sum_uy, sum_ln, sum_w = 0.0, 0.0, 0.0, 0.0
        for idx in members:
            m = seg_meta[idx]
            sgn = 1.0 if (m["ux"] * ref_ux + m["uy"] * ref_uy) >= 0.0 else -1.0
            sum_ux += sgn * m["ux"] * m["ln"]
            sum_uy += sgn * m["uy"] * m["ln"]
            sum_ln += m["ln"]
            sum_w += m["w"] * m["ln"]
        lm = math.hypot(sum_ux, sum_uy)
        ux, uy = (sum_ux / lm, sum_uy / lm) if lm > 1e-6 else (ref_ux, ref_uy)
        if ux < -1e-9 or (abs(ux) <= 1e-9 and uy < 0.0):
            ux, uy = -ux, -uy
        nx, ny = -uy, ux
        w_merged = sum_w / sum_ln if sum_ln > 1e-6 else seg_meta[members[0]]["w"]
        c_perp = (
            sum((seg_meta[idx]["mx"] * nx + seg_meta[idx]["my"] * ny) * seg_meta[idx]["ln"] for idx in members)
            / sum_ln
            if sum_ln > 1e-6
            else (seg_meta[members[0]]["mx"] * nx + seg_meta[members[0]]["my"] * ny)
        )

        # 计算各原始子段沿合并轴向的投影范围
        raw_intervals: list[tuple[float, float, list[str], list[str]]] = []
        t_min = float("inf")
        t_max = float("-inf")
        all_h: list[str] = []
        all_ip: list[str] = []
        for idx in members:
            m = seg_meta[idx]
            t0 = m["p0"][0] * ux + m["p0"][1] * uy
            t1 = m["p1"][0] * ux + m["p1"][1] * uy
            lo, hi = (t0, t1) if t0 <= t1 else (t1, t0)
            t_min = min(t_min, lo)
            t_max = max(t_max, hi)
            raw_intervals.append((lo, hi, list(m["handles"]), list(m["insert_path"])))
            all_h.extend(m["handles"])
            all_ip.extend(m["insert_path"])

        p0 = (t_min * ux + c_perp * nx, t_min * uy + c_perp * ny)
        p1 = (t_max * ux + c_perp * nx, t_max * uy + c_perp * ny)
        ln_merged = max(0.0, t_max - t_min)
        rel_spans = [(lo - t_min, hi - t_min, hs, ips) for lo, hi, hs, ips in raw_intervals]
        healed.append({
            "p0": p0,
            "p1": p1,
            "ux": ux,
            "uy": uy,
            "nx": nx,
            "ny": ny,
            "ln": ln_merged,
            "w": w_merged,
            "handles": _clean_handles_list(all_h),
            "insert_path": list(dict.fromkeys(all_ip)),
            "member_spans": rel_spans,
            "chain_id": g_idx,
        })

    # ---------------- Phase 2: Support Splitting ----------------
    valid_supports = [
        sp for sp in (support_polys or ())
        if sp is not None and not sp.is_empty and sp.is_valid and sp.area > 1.0
    ]
    sup_tree = STRtree(valid_supports) if valid_supports else None

    out: list[dict] = []
    for h_seg in healed:
        p0, p1 = h_seg["p0"], h_seg["p1"]
        ux, uy = h_seg["ux"], h_seg["uy"]
        nx, ny = h_seg["nx"], h_seg["ny"]
        ln = h_seg["ln"]
        w = h_seg["w"]
        chain_id = h_seg["chain_id"]

        split_ts: list[float] = []
        if sup_tree is not None and ln >= 500.0:
            cl_geom = LineString([p0, p1])
            q_geom = cl_geom.buffer(max(50.0, 0.5 * w + 50.0), cap_style="flat")
            raw_centers: list[float] = []
            for s_raw in sup_tree.query(q_geom):
                sp = valid_supports[int(s_raw)]
                if not sp.intersects(q_geom):
                    continue
                inter = sp.intersection(q_geom)
                if inter.is_empty:
                    continue
                # 仅投影支座与梁带的真实局部交集（正确处理凹形 L/T/U 剪力墙与 MultiPolygon）
                for sub_g in _iter_geom_components(inter):
                    coords = _extract_geom_coords(sub_g)
                    if len(coords) < 2:
                        continue
                    ts = [(x - p0[0]) * ux + (y - p0[1]) * uy for x, y in coords]
                    s_lo, s_hi = min(ts), max(ts)
                    support_span = s_hi - s_lo
                    # 排除与梁平行且覆盖大段梁长的剪力墙误切
                    if support_span > 0.6 * ln:
                        continue
                    t_center = 0.5 * (s_lo + s_hi)
                    margin = max(250.0, support_span * 0.5)
                    if s_lo > 50.0 and s_hi < ln - 50.0 and (margin < t_center < ln - margin):
                        raw_centers.append(t_center)

            # 合并相邻极近支座切点（<= 300 mm）
            if raw_centers:
                raw_centers.sort()
                clusters: list[list[float]] = [[raw_centers[0]]]
                for tc in raw_centers[1:]:
                    if tc - clusters[-1][-1] <= 300.0:
                        clusters[-1].append(tc)
                    else:
                        clusters.append([tc])
                split_ts = [sum(c) / len(c) for c in clusters]

        cuts = [0.0, *split_ts, ln]
        span_idx = 0
        for ta, tb in zip(cuts, cuts[1:]):
            if tb - ta < 200.0 and len(cuts) > 2:
                continue
            sp0 = [round(p0[0] + ta * ux, 3), round(p0[1] + ta * uy, 3)]
            sp1 = [round(p0[0] + tb * ux, 3), round(p0[1] + tb * uy, 3)]
            sp_len = round(tb - ta, 3)
            prof = _make_beam_profile(sp0, sp1, w)
            poly = Polygon(prof)
            if not poly.is_valid or poly.area < 100.0:
                continue

            # 优先继承覆盖该跨区间的原始梁段句柄；若切点恰好在空隙处则回退保留父链全部句柄
            span_h: list[str] = []
            span_ip: list[str] = []
            for m_lo, m_hi, m_h, m_ip in h_seg["member_spans"]:
                if min(tb, m_hi) > max(ta, m_lo) - 5.0:
                    span_h.extend(m_h)
                    span_ip.extend(m_ip)
            final_h = _clean_handles_list(span_h) or list(h_seg["handles"])
            final_ip = list(dict.fromkeys(span_ip)) or list(h_seg["insert_path"])

            out.append({
                "res": {
                    "centerline_mm": [sp0, sp1],
                    "thickness_mm": round(w, 3),
                    "overlap_length_mm": sp_len,
                    "length_mm": sp_len,
                    "profile_mm": prof,
                },
                "poly": poly,
                "handles": final_h,
                "insert_path": final_ip,
                "chain_id": chain_id,
                "span_index": span_idx,
            })
            span_idx += 1

    return out


def _lookup_mark_table_section(
    mark_key: str | None,
    mark_base: str | None,
    mark_table: dict | None,
) -> tuple[float, float] | None:
    """兼容扁平梁表 `{mark_base: (b, h)}` 与结构化表 `{"by_key": ..., "by_base": ...}` 的统一查询。"""
    if not mark_table:
        return None
    if "by_key" in mark_table or "by_base" in mark_table:
        by_key = mark_table.get("by_key") or {}
        by_base = mark_table.get("by_base") or {}
        for key, table in ((mark_key, by_key), (mark_base, by_base)):
            if not key:
                continue
            secs = table.get(key)
            if secs:
                if len(secs) != 1:
                    return None
                b_v, h_v = next(iter(secs))
                return (float(b_v), float(h_v))
        if mark_base:
            pm = re.match(r"^([A-Z]+)", mark_base)
            if pm:
                secs = by_base.get(pm.group(1))
                if secs and len(secs) == 1:
                    b_v, h_v = next(iter(secs))
                    return (float(b_v), float(h_v))
        return None

    # 扁平 dict[str, tuple[float, float]]
    for k in (mark_key, mark_base):
        if k and k in mark_table:
            val = mark_table[k]
            if isinstance(val, (tuple, list)) and len(val) == 2:
                return (float(val[0]), float(val[1]))
    if mark_base:
        pm = re.match(r"^([A-Z]+)", mark_base)
        if pm and pm.group(1) in mark_table:
            val = mark_table[pm.group(1)]
            if isinstance(val, (tuple, list)) and len(val) == 2:
                return (float(val[0]), float(val[1]))
    return None


def match_labels_to_chains_hungarian(
    chains: list[list[int]],
    paired: list[dict],
    ann: dict,
    mark_table: dict[str, tuple[float, float]] | dict[str, dict[str, set]] | None = None,
    leaders: list[dict] | None = None,
) -> dict[int, dict]:
    """
    基于全局二分图匈牙利算法（`scipy.optimize.linear_sum_assignment`）将平法标注全局最优匹配到连续梁链：
    - 候选标注涵盖 `central`（含双行拼合 `paired_two_line`）、经 `mark_table` 解析的 `marks` 与 `bare`；
    - 严格可行域与代价组成：
      1. 梁宽差 `|label_b - chain_w|`（无引线时 `> 45 mm` 严格拒收）；
      2. 标注锚点或引线箭端（支持 `LEADER` 与 2-3 顶点折线 `LWPOLYLINE`）到梁链中心线垂距；
      3. 沿轴投影区间检查（须落在梁链跨度 + 容差内）；
      4. `KL(N)` 跨数差异惩罚 `|N - M|`（在密集平行梁二义区按实际跨数唯一消歧）；
    - 使用哑元阈值列确保不相关梁/标注宁缺毋滥，绝不强行错配。
    返回 `{chain_idx: match_dict}`。
    """
    if not chains or not paired:
        return {}

    eff_leaders = list(leaders) if leaders is not None else list(ann.get("leaders") or [])

    # 1. 收集候选标注
    cand_labels: list[dict] = []
    for lb in ann.get("central") or ():
        if lb.get("b_mm") is None or lb.get("h_mm") is None:
            continue
        b_mm, h_mm = float(lb["b_mm"]), float(lb["h_mm"])
        if not _is_valid_beam_section(b_mm, h_mm):
            continue
        cand_labels.append({
            "x": float(lb["x"]),
            "y": float(lb["y"]),
            "mark_xy": lb.get("mark_xy"),
            "bare_xy": lb.get("bare_xy"),
            "b_mm": b_mm,
            "h_mm": h_mm,
            "mark": lb.get("mark") or lb.get("mark_key") or lb.get("raw_text"),
            "mark_base": lb.get("mark_base"),
            "span_count": lb.get("span_count"),
            "raw_text": lb.get("raw_text") or f"{lb.get('mark', '')} {int(round(b_mm))}x{int(round(h_mm))}".strip(),
            "handles": _clean_handles_list(lb.get("handles"), lb.get("handle")),
            "source": "direct_label",
            "annotation_source_type": lb.get("source_type", "single_line_central"),
            "src_penalty": 0.0,
            "is_bare": False,
        })

    if mark_table:
        for mk in ann.get("marks") or ():
            sec = _lookup_mark_table_section(mk.get("mark_key"), mk.get("mark_base"), mark_table)
            if sec is None:
                continue
            b_mm, h_mm = sec
            if not _is_valid_beam_section(b_mm, h_mm):
                continue
            raw_mk = str(mk.get("raw_text") or mk.get("mark_key") or mk.get("mark_base") or "").strip()
            cand_labels.append({
                "x": float(mk["x"]),
                "y": float(mk["y"]),
                "mark_xy": None,
                "bare_xy": None,
                "b_mm": b_mm,
                "h_mm": h_mm,
                "mark": mk.get("mark") or mk.get("mark_key") or raw_mk,
                "mark_base": mk.get("mark_base"),
                "span_count": mk.get("span_count"),
                "raw_text": f"{raw_mk} {int(round(b_mm))}x{int(round(h_mm))}".strip(),
                "handles": _clean_handles_list(mk.get("handles"), mk.get("handle")),
                "source": "same_mark_lookup",
                "annotation_source_type": "schedule_or_same_mark",
                "src_penalty": 40.0,
                "is_bare": False,
            })

    for br in ann.get("bare") or ():
        if br.get("b_mm") is None or br.get("h_mm") is None:
            continue
        b_mm, h_mm = float(br["b_mm"]), float(br["h_mm"])
        if not _is_valid_beam_section(b_mm, h_mm):
            continue
        cand_labels.append({
            "x": float(br["x"]),
            "y": float(br["y"]),
            "mark_xy": None,
            "bare_xy": None,
            "b_mm": b_mm,
            "h_mm": h_mm,
            "mark": None,
            "mark_base": None,
            "span_count": None,
            "raw_text": br.get("raw_text") or f"{int(round(b_mm))}x{int(round(h_mm))}",
            "handles": _clean_handles_list(br.get("handles"), br.get("handle")),
            "source": "local_span_section",
            "annotation_source_type": "bare_section",
            "src_penalty": 200.0,
            "is_bare": True,
        })

    if not cand_labels:
        return {}

    # 预构建引线 STRtree 索引并一次性解析每条候选标注对应的引线箭端（O(L log M)）
    leader_index = _build_leader_index(eff_leaders)
    arrow_indices: list[int] = []
    arrow_pts: list[Point] = []
    for l_idx, clb in enumerate(cand_labels):
        if leader_index is not None:
            ld_hit = _resolve_leader_for_label(
                clb, eff_leaders, max_text_dist_mm=BEAM_LEADER_TEXT_MAX_MM, leader_index=leader_index
            )
        else:
            ld_hit = None
        if ld_hit is not None:
            clb["leader_arrow_pt"] = ld_hit[0]
            clb["leader_handle"] = ld_hit[1]
            arrow_indices.append(l_idx)
            arrow_pts.append(Point(ld_hit[0]))
        else:
            clb["leader_arrow_pt"] = None
            clb["leader_handle"] = None

    label_pts = [Point(clb["x"], clb["y"]) for clb in cand_labels]
    label_tree = STRtree(label_pts)
    arrow_tree = STRtree(arrow_pts) if arrow_pts else None

    # 2. 计算每条梁链的几何汇总
    chain_infos: list[dict] = []
    for c_idx, chain in enumerate(chains):
        valid_bidxs = [b_idx for b_idx in chain if 0 <= b_idx < len(paired)]
        if not valid_bidxs:
            chain_infos.append({"valid": False})
            continue
        segs: list[tuple[int, tuple[float, float], tuple[float, float], float, float]] = []
        ref_ux, ref_uy = None, None
        sum_ux, sum_uy, sum_ln, sum_w = 0.0, 0.0, 0.0, 0.0
        for b_idx in valid_bidxs:
            res = paired[b_idx]["res"]
            (ax, ay), (bx, by) = res["centerline_mm"]
            ax, ay, bx, by = float(ax), float(ay), float(bx), float(by)
            dx, dy = bx - ax, by - ay
            ln = math.hypot(dx, dy)
            w = float(res["thickness_mm"])
            if ln < 1.0:
                continue
            ux, uy = dx / ln, dy / ln
            if ref_ux is None:
                ref_ux, ref_uy = ux, uy
            sgn = 1.0 if (ux * ref_ux + uy * ref_uy) >= 0.0 else -1.0
            sum_ux += sgn * ux * ln
            sum_uy += sgn * uy * ln
            sum_ln += ln
            sum_w += w * ln
            segs.append((b_idx, (ax, ay), (bx, by), ln, w))
        if not segs or sum_ln < 1.0:
            chain_infos.append({"valid": False})
            continue
        lm = math.hypot(sum_ux, sum_uy)
        ux, uy = (sum_ux / lm, sum_uy / lm) if lm > 1e-6 else (ref_ux, ref_uy)
        nx, ny = -uy, ux
        chain_w = sum_w / sum_ln
        all_ts = []
        all_ds = []
        for _, pa, pb, _, _ in segs:
            all_ts.append(pa[0] * ux + pa[1] * uy)
            all_ts.append(pb[0] * ux + pb[1] * uy)
            all_ds.append(pa[0] * nx + pa[1] * ny)
            all_ds.append(pb[0] * nx + pb[1] * ny)
        t_min, t_max = min(all_ts), max(all_ts)
        d_mid = sum(all_ds) / len(all_ds)
        chain_line = LineString([
            (t_min * ux + d_mid * nx, t_min * uy + d_mid * ny),
            (t_max * ux + d_mid * nx, t_max * uy + d_mid * ny),
        ])
        chain_infos.append({
            "valid": True,
            "c_idx": c_idx,
            "segs": segs,
            "chain_line": chain_line,
            "span_count": len(valid_bidxs),
            "ux": ux,
            "uy": uy,
            "nx": nx,
            "ny": ny,
            "t_min": t_min,
            "t_max": t_max,
            "d_mid": d_mid,
            "w": chain_w,
        })

    # 3. 构造全局匈牙利代价矩阵（n_chains x (n_labels + n_chains)）
    n_chains = len(chains)
    n_labels = len(cand_labels)
    width_tol = 45.0
    max_perp_central = 1500.0
    along_margin_central = 1200.0
    unmatched_threshold = 2600.0
    inf_cost = 1e9
    query_r = max(max_perp_central, along_margin_central) + 200.0

    cost_mat = np.full((n_chains, n_labels + n_chains), inf_cost, dtype=float)
    edge_meta: dict[tuple[int, int], dict] = {}

    for r_i in range(n_chains):
        cost_mat[r_i, n_labels + r_i] = unmatched_threshold
        ci = chain_infos[r_i]
        if not ci.get("valid"):
            continue
        ux, uy = ci["ux"], ci["uy"]
        nx, ny = ci["nx"], ci["ny"]
        t_min, t_max = ci["t_min"], ci["t_max"]
        d_mid = ci["d_mid"]
        chain_w = ci["w"]
        m_spans = ci["span_count"]
        c_segs = ci["segs"]
        c_line = ci["chain_line"]

        # 通过 STRtree 仅召回该梁链附近的候选标注与引线箭端，避免 O(C * L) 全对扫描
        nearby_labels: set[int] = {int(i) for i in label_tree.query(c_line.buffer(query_r))}
        if arrow_tree is not None:
            for ai in arrow_tree.query(c_line.buffer(BEAM_LEADER_ARROW_MAX_MM + 200.0)):
                nearby_labels.add(arrow_indices[int(ai)])

        for l_i in nearby_labels:
            clb = cand_labels[l_i]
            b_mm = clb["b_mm"]
            w_diff = abs(b_mm - chain_w)

            # 1) 优先检查引线箭端（纯标量点到线段距离，零 Shapely 对象分配）
            leader_anchored = False
            best_b_idx = c_segs[0][0]
            arrow_xy = clb["leader_arrow_pt"]
            if arrow_xy is not None and w_diff <= 150.0:
                ax_pt, ay_pt = float(arrow_xy[0]), float(arrow_xy[1])
                best_d = float("inf")
                best_bi_ld = best_b_idx
                for b_idx, pa, pb, ln_s, _ in c_segs:
                    d_seg, _, _ = _point_to_segment_dist_and_proj(
                        ax_pt, ay_pt, pa[0], pa[1], pb[0], pb[1], ln_s
                    )
                    if d_seg < best_d:
                        best_d = d_seg
                        best_bi_ld = b_idx
                if best_d <= BEAM_LEADER_ARROW_MAX_MM:
                    leader_anchored = True
                    perp_cost = best_d * 0.4
                    along_cost = 0.0
                    best_b_idx = best_bi_ld

            if not leader_anchored:
                # 2) 先执行廉价标量宽差、沿轴与垂距裁剪，再计算精确跨内投影
                if w_diff > width_tol:
                    continue
                lx, ly = clb["x"], clb["y"]
                t_c = lx * ux + ly * uy
                perp_c = abs((lx * nx + ly * ny) - d_mid)

                if clb["is_bare"]:
                    max_bare_perp = 0.5 * chain_w + 350.0
                    if t_c < t_min - 50.0 or t_c > t_max + 50.0 or perp_c > max_bare_perp + 150.0:
                        continue
                    best_d = float("inf")
                    best_seg_info = None
                    for b_idx, pa, pb, ln_s, _ in c_segs:
                        d_seg, t_s, p_s = _point_to_segment_dist_and_proj(
                            lx, ly, pa[0], pa[1], pb[0], pb[1], ln_s
                        )
                        if d_seg < best_d:
                            best_d = d_seg
                            best_seg_info = (b_idx, t_s, p_s, ln_s)
                    if best_seg_info is None:
                        continue
                    best_b_idx, t_s, p_s, ln_s = best_seg_info
                    if not (0.0 <= t_s <= ln_s) or p_s > max_bare_perp:
                        continue
                    perp_cost = p_s
                    along_cost = 0.0
                else:
                    if t_c < t_min - along_margin_central or t_c > t_max + along_margin_central:
                        continue
                    if perp_c > max_perp_central:
                        continue
                    best_d = float("inf")
                    for b_idx, pa, pb, ln_s, _ in c_segs:
                        d_seg, _, _ = _point_to_segment_dist_and_proj(
                            lx, ly, pa[0], pa[1], pb[0], pb[1], ln_s
                        )
                        if d_seg < best_d:
                            best_d = d_seg
                            best_b_idx = b_idx
                    perp_cost = perp_c
                    along_outside = max(0.0, t_min - t_c, t_c - t_max)
                    along_cost = 0.8 * along_outside
            else:
                # 引线显式锚定时允许更宽容的宽差，但仍拒绝极端错宽（> 150 mm）
                if w_diff > 150.0:
                    continue

            w_cost = 6.0 * w_diff
            sp_n = clb.get("span_count")
            if sp_n is not None and int(sp_n) > 0:
                span_disc = abs(int(sp_n) - m_spans)
                span_penalty = min(450.0 * span_disc, 1600.0)
            else:
                span_disc = 0
                span_penalty = 0.0

            total_cost = w_cost + perp_cost + along_cost + span_penalty + clb["src_penalty"]
            if total_cost < unmatched_threshold:
                cost_mat[r_i, l_i] = total_cost
                edge_meta[(r_i, l_i)] = {
                    "leader_anchored": leader_anchored,
                    "span_discrepancy": span_disc,
                    "target_beam_idx": best_b_idx,
                    "cost": round(total_cost, 3),
                }

    row_ind, col_ind = linear_sum_assignment(cost_mat)
    matched: dict[int, dict] = {}
    for r_i, c_i in zip(row_ind, col_ind):
        r_idx, c_idx_col = int(r_i), int(c_i)
        if c_idx_col >= n_labels or cost_mat[r_idx, c_idx_col] >= unmatched_threshold:
            continue
        clb = cand_labels[c_idx_col]
        em = edge_meta[(r_idx, c_idx_col)]
        handles = list(clb["handles"])
        matched[r_idx] = {
            "h_mm": clb["h_mm"],
            "b_mm": clb["b_mm"],
            "label": clb["raw_text"],
            "mark": clb["mark"],
            "mark_base": clb["mark_base"],
            "span_count": clb["span_count"],
            "label_handle": handles[0] if handles else None,
            "handles": handles,
            "source": clb["source"],
            "annotation_source_type": clb["annotation_source_type"],
            "leader_anchored": em["leader_anchored"],
            "leader_handle": clb.get("leader_handle") if em["leader_anchored"] else None,
            "cost": em["cost"],
            "chain_idx": r_idx,
            "chain_span_count": chain_infos[r_idx]["span_count"],
            "span_discrepancy": em["span_discrepancy"],
            "target_beam_idx": em["target_beam_idx"],
        }
    return matched


def _apply_hungarian_chain_matches(
    resolved_sections: dict[int, dict],
    hungarian_by_chain: dict[int, dict],
    chains: list[list[int]],
    paired: list[dict],
) -> None:
    """
    将匈牙利全局匹配结果安全合入 `resolved_sections`（严格遵守反幻觉隔离与优先级规则）：
    1. `local_span_section`（原位裸截面）绝不向同链其余兄弟跨传播，仅作用于命中的单一 `target_beam_idx`；
    2. 显式匈牙利匹配（`direct_label` / `same_mark_lookup` / 及其链内传播，或命中单跨的 `local_span_section`）
       优先覆盖低优先级的 `plan_note_default` 兜底条目，但绝不覆盖已有显式/原位标注或冲突链。
    """
    for c_idx, h_match in hungarian_by_chain.items():
        chain = chains[c_idx]
        target_bi = h_match.get("target_beam_idx")
        is_local = h_match.get("source") == "local_span_section"

        if is_local:
            # 反幻觉隔离红线：原位截面只允许写入命中的那一跨，绝不可扩散到同链其余跨
            if target_bi is None or target_bi not in chain:
                continue
            existing = resolved_sections.get(target_bi)
            if existing is not None and existing.get("source") != "plan_note_default":
                continue
            w_mm = float(paired[target_bi]["res"]["thickness_mm"])
            if not h_match.get("leader_anchored") and abs(h_match["b_mm"] - w_mm) > 45.0:
                continue
            resolved_sections[target_bi] = {
                "h_mm": h_match["h_mm"],
                "b_mm": h_match["b_mm"],
                "label": h_match["label"],
                "label_handle": h_match.get("label_handle"),
                "span_count": None,
                "source": "local_span_section",
                "chain_id": c_idx,
            }
            continue

        # 若链上已有多个互相冲突的显式截面，保持反幻觉留空，绝不强制覆盖
        existing_explicit = {
            (round(resolved_sections[bi]["b_mm"]), round(resolved_sections[bi]["h_mm"]))
            for bi in chain
            if bi in resolved_sections
            and resolved_sections[bi]["source"] in ("direct_label", "same_mark_lookup")
        }
        if len(existing_explicit) > 1:
            continue
        for bi in chain:
            existing = resolved_sections.get(bi)
            if existing is not None and existing.get("source") != "plan_note_default":
                continue
            w_mm = float(paired[bi]["res"]["thickness_mm"])
            if not h_match.get("leader_anchored") and abs(h_match["b_mm"] - w_mm) > 45.0:
                continue
            src_tag = (
                h_match["source"]
                if (bi == target_bi or len(chain) == 1)
                else "chain_central_propagation"
            )
            resolved_sections[bi] = {
                "h_mm": h_match["h_mm"],
                "b_mm": h_match["b_mm"],
                "label": h_match["label"],
                "label_handle": h_match.get("label_handle"),
                "span_count": h_match.get("span_count"),
                "source": src_tag,
                "chain_id": c_idx,
            }


def _collect_support_polys_for_targets(
    target_sids: list[str],
    support_polys_by_storey: dict[str, list[Polygon]] | None,
    columns_by_storey: dict[str, list[dict]] | None,
) -> list[Polygon] | None:
    if not support_polys_by_storey and not columns_by_storey:
        return None
    polys: list[Polygon] = []
    for sid in target_sids:
        if support_polys_by_storey:
            for sp in support_polys_by_storey.get(sid) or ():
                if sp is not None and not sp.is_empty and sp.is_valid:
                    polys.append(sp)
        if columns_by_storey:
            for col in columns_by_storey.get(sid) or ():
                prof = col.get("profile_mm")
                if prof and len(prof) >= 3:
                    try:
                        p = Polygon(prof)
                        if p.is_valid and not p.is_empty and p.area > 1.0:
                            polys.append(p)
                    except Exception:
                        continue
    return polys or None


def detect_beams_from_struct(
    doc_struct,
    struct_info: dict,
    storey_elev_map: dict[str, dict],
    *,
    support_polys_by_storey: dict[str, list[Polygon]] | None = None,
    columns_by_storey: dict[str, list[dict]] | None = None,
) -> list[dict]:
    """
    从已对齐的结构梁平面图识别全部 `IfcBeam`。

    标高惯例：
    - 结构“N层梁配筋图”画的是第 N 层楼面标高（`elev["z_bottom_mm"]`）下的梁，`z_top = elev["z_bottom_mm"]`；
    - 顶层/屋面层梁配筋图画的是顶板标高（`RF`/`ATTIC`）下的梁。
    """
    all_beams: list[dict] = []
    accepted_polys_by_z: dict[int, list[Polygon]] = {}
    plans = list(struct_info.get("beam_plans", []))
    if not plans:
        return all_beams
    # 专用梁配筋/结构梁图优先，带平法标注多的优先；一般结构平面图仅做同标高缺漏补位
    def _is_dedicated_beam_plan(p: dict) -> bool:
        t0 = " ".join(p.get("titles", [])[:3])
        return any(k in t0 for k in ("梁配筋", "梁结构", "系梁", "地梁"))

    plans.sort(
        key=lambda p: (
            0 if _is_dedicated_beam_plan(p) else 1,
            -int(p.get("beam_label_count", 0)),
        )
    )
    dedicated_covered_sids: dict[str, int] = {}

    # 一次性按层过滤展开结构图中含梁图层的底图 INSERT 块（仅遍历一遍）
    all_beam_ents = [
        ent for ent in iter_filtered_entities(doc_struct, _is_beam_layer)
        if ent.dxftype() in ("LINE", "LWPOLYLINE")
    ]
    if not all_beam_ents:
        return all_beams
    all_text_ents = _collect_all_beam_label_entities(doc_struct)
    schedule_table = parse_beam_schedule_table(doc_struct, precollected_text_ents=all_text_ents)

    # 预抽取所有已对齐梁图（含仅含标注、缺双线的平法图）的注释，按楼层 / 显式标高池化互补
    def _plan_ann_keys(p: dict) -> list[tuple]:
        ks: list[tuple] = []
        for s in p.get("target_storey_ids") or []:
            if s in storey_elev_map:
                ks.append(("sid", s))
        ez = p.get("explicit_z_top_mm")
        if ez is not None:
            ks.append(("z", int(round(float(ez) / 50.0)) * 50))
        return ks

    def _merge_anns(ann_list: list[dict]) -> dict[str, list[dict]]:
        merged: dict[str, list[dict]] = {"central": [], "marks": [], "bare": [], "leaders": []}
        seen: dict[str, set] = {k: set() for k in merged}
        for a in ann_list:
            for k in ("central", "marks", "bare"):
                for it in a.get(k) or []:
                    sig = (round(it["x"], 1), round(it["y"], 1), it.get("raw_text", ""))
                    if sig not in seen[k]:
                        seen[k].add(sig)
                        merged[k].append(dict(it))
            for ld in a.get("leaders") or []:
                sig = (
                    round(ld["arrow_pt"][0], 1), round(ld["arrow_pt"][1], 1),
                    round(ld["text_pt"][0], 1), round(ld["text_pt"][1], 1),
                )
                if sig not in seen["leaders"]:
                    seen["leaders"].add(sig)
                    merged["leaders"].append(dict(ld))
        return merged

    raw_ann_by_vid: dict[str, dict] = {}
    pooled_anns_by_key: dict[tuple, list[dict]] = {}
    for p in plans:
        p_ann = extract_beam_annotations(
            doc_struct, p["bbox_mm"], p["frame"]["transform_2d"], precollected_text_ents=all_text_ents
        )
        raw_ann_by_vid[p["view_id"]] = p_ann
        for key in _plan_ann_keys(p):
            pooled_anns_by_key.setdefault(key, []).append(p_ann)

    for plan in plans:
        target_sids = [sid for sid in plan.get("target_storey_ids", []) if sid in storey_elev_map]
        explicit_z = plan.get("explicit_z_top_mm")
        if not target_sids and explicit_z is None:
            continue
        is_dedicated = _is_dedicated_beam_plan(plan)
        if not is_dedicated and target_sids:
            # 若目标楼层已被专用梁图充分覆盖（≥8 根梁），跳过通用结构平面图防板图/杂线重复提取
            remaining_sids = [sid for sid in target_sids if dedicated_covered_sids.get(sid, 0) < 8]
            if not remaining_sids:
                continue
            target_sids = remaining_sids

        mat = plan["frame"]["transform_2d"]
        segs = _extract_beam_segments_global(all_beam_ents, plan["bbox_mm"], mat)
        if len(segs) < 2:
            continue
        paired = _pair_beams_in_plan(segs)
        if not paired:
            continue

        # Phase 1 正交交叉愈合 + 可选 Phase 2 支座分跨
        plan_support_polys = _collect_support_polys_for_targets(
            target_sids, support_polys_by_storey, columns_by_storey
        )
        paired = heal_and_split_beams_at_supports(paired, support_polys=plan_support_polys)
        if not paired:
            continue

        pool_list = [raw_ann_by_vid[plan["view_id"]]]
        for key in _plan_ann_keys(plan):
            for other_ann in pooled_anns_by_key.get(key, ()):
                if other_ann is not raw_ann_by_vid[plan["view_id"]]:
                    pool_list.append(other_ann)
        ann = _merge_anns(pool_list) if len(pool_list) > 1 else _merge_anns([pool_list[0]])
        # 若跨图池化引入了互补的 marks 与 bare，再补一次双行配对
        if len(pool_list) > 1 and ann["marks"] and ann["bare"]:
            extra_c, rem_m, rem_b = pair_split_two_line_beam_labels(ann["marks"], ann["bare"])
            if extra_c:
                ann["central"].extend(extra_c)
                ann["marks"] = rem_m
                ann["bare"] = rem_b

        labels = ann["central"]
        mark_table = build_mark_section_table(labels)
        for mk_base, sec in schedule_table.items():
            if mk_base not in mark_table["by_base"]:
                mark_table["by_base"][mk_base] = {sec}

        assign_label_owners(
            ann,
            [c["res"]["centerline_mm"] for c in paired],
            widths=[float(c["res"]["thickness_mm"]) for c in paired],
        )
        paired_idx = {id(c): i for i, c in enumerate(paired)}
        chains = build_collinear_beam_chains(paired)
        plan_note_default = _extract_plan_note_default_beam_section(
            doc_struct, plan["bbox_mm"], precollected_text_ents=all_text_ents
        )
        resolved_sections, chain_id_map = resolve_beam_sections_with_chains(
            paired, ann, mark_table, chains, plan_note_default=None
        )

        # 全局匈牙利匹配补充消歧（优先于 plan_note_default；严禁原位裸截面跨跨传播）
        hungarian_by_chain = match_labels_to_chains_hungarian(
            chains, paired, ann, mark_table=mark_table, leaders=ann.get("leaders")
        )
        _apply_hungarian_chain_matches(resolved_sections, hungarian_by_chain, chains, paired)

        # Pass 3 兜底：视图显式说明默认梁截面仅作用于经单跨+链传播+匈牙利匹配后仍未解析的梁
        if plan_note_default is not None:
            for i, cand in enumerate(paired):
                if i in resolved_sections:
                    continue
                if abs(plan_note_default["b_mm"] - float(cand["res"]["thickness_mm"])) <= BEAM_LABEL_WIDTH_TOL_MM:
                    resolved_sections[i] = dict(plan_note_default)

        default_h = float(Counter(int(lb["h_mm"]) for lb in labels).most_common(1)[0][0]) if labels else 550.0

        beam_drop = float(struct_info.get("beam_struct_drop_mm", 0.0))
        targets: list[tuple[str, str, float, list[str], str | None]] = []
        if target_sids:
            plan_ez_map = plan.get("explicit_z_by_storey") or {}
            for sid in target_sids:
                elev = storey_elev_map[sid]
                t_fb: list[str] = []
                z_src: str | None = None
                if elev.get("struct_top_z_mm") is not None and not elev.get("struct_level_fallback"):
                    z_top = float(elev["struct_top_z_mm"])
                elif elev.get("struct_level_fallback") and sid in plan_ez_map:
                    # 仅对 Codex 双轨标高缺值层启用本图标题显式结构标高（如 "-0.05m 系梁结构平面图"），不污染楼板标高
                    z_top = float(plan_ez_map[sid])
                    z_src = "beam_plan_title"
                else:
                    raw_z = float(elev["z_bottom_mm"])
                    # 若结构图显式声明“结构基准楼面标高”且存在统一 -100 mm 降标高，则在室内标准层扣减
                    z_top = (
                        raw_z - beam_drop
                        if (beam_drop > 0.0 and not sid.startswith("B") and sid not in ("F1", "RF", "ATTIC"))
                        else raw_z
                    )
                    if elev.get("struct_level_fallback"):
                        t_fb.append("level_fallback:struct_from_arch")
                targets.append((sid, elev["storey_name"], z_top, t_fb, z_src))
        elif explicit_z is not None:
            ez_f = float(explicit_z)
            fallback_sid = min(
                storey_elev_map.keys(),
                key=lambda s: abs(float(storey_elev_map[s]["z_bottom_mm"]) - ez_f),
            )
            targets.append((fallback_sid, storey_elev_map[fallback_sid]["storey_name"], ez_f, [], "beam_plan_explicit_z"))

        for sid, sname, z_top, t_fb, z_src in targets:
            z_key = int(round(z_top / 50.0)) * 50
            exist_polys = accepted_polys_by_z.setdefault(z_key, [])
            exist_tree = STRtree(exist_polys) if exist_polys else None
            added_this_target = 0

            for cand in paired:
                poly = cand["poly"]
                dup = False
                if exist_tree is not None:
                    for ei in exist_tree.query(poly):
                        ep = exist_polys[int(ei)]
                        if poly.intersects(ep) and poly.intersection(ep).area / min(poly.area, ep.area) > 0.45:
                            dup = True
                            break
                if dup:
                    continue

                res = cand["res"]
                b_i = paired_idx[id(cand)]
                msec = resolved_sections.get(b_i)
                if msec is not None:
                    h_mm, lbl_text, lbl_source = msec["h_mm"], msec["label"], msec["source"]
                    lbl_handle = msec.get("label_handle")
                else:
                    h_mm, lbl_text, lbl_source, lbl_handle = default_h, None, None, None
                z_bot = z_top - h_mm
                exist_polys.append(poly)
                added_this_target += 1
                beam_fb = list(t_fb)
                if lbl_text is None:
                    beam_fb.append("beam_height_fallback")
                beam_handles = _clean_handles_list(cand.get("handles"))
                prov = {
                    "file": "structure.dxf",
                    "view_id": plan["view_id"],
                    "handles": beam_handles,
                    "label": lbl_text,
                    "label_source": lbl_source,
                    "source_type": "struct_double_line_beam",
                }
                if z_src:
                    prov["z_source"] = z_src
                if lbl_handle:
                    prov["label_handle"] = lbl_handle
                if b_i in chain_id_map:
                    prov["chain_id"] = f"{plan['view_id']}-CH{chain_id_map[b_i]:03d}"
                if cand.get("span_index") is not None:
                    prov["span_index"] = int(cand["span_index"])
                if cand.get("insert_path"):
                    prov["insert_path"] = list(cand["insert_path"])
                if beam_fb:
                    prov["fallback_reasons"] = list(beam_fb)
                if not lbl_text:
                    conf = 0.55
                elif lbl_source == "same_mark_lookup":
                    conf = 0.66
                elif lbl_source == "chain_central_propagation":
                    conf = 0.68
                elif lbl_source == "plan_note_default":
                    conf = 0.62
                else:
                    conf = 0.72
                all_beams.append({
                    "element_id": f"B-{sid}-{len(all_beams) + 1:04d}",
                    "category": "beam",
                    "ifc_class": "IfcBeam",
                    "predefined_type": None,
                    "storey_id": sid,
                    "storey_name": sname,
                    "geometry_type": "vertical_extrusion",
                    "profile_mm": res["profile_mm"],
                    "centerline_mm": res["centerline_mm"],
                    "width_mm": res["thickness_mm"],
                    "height_mm": round(h_mm, 2),
                    "z_bottom_mm": round(z_bot, 2),
                    "z_top_mm": round(z_top, 2),
                    "host_id": None,
                    "parent_id": None,
                    "provenance": prov,
                    "fallback_reasons": beam_fb,
                    "confidence": conf,
                    "warnings": [],
                })
            if is_dedicated and added_this_target > 0:
                dedicated_covered_sids[sid] = dedicated_covered_sids.get(sid, 0) + added_this_target
    return all_beams
