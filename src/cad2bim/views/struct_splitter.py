# -*- coding: utf-8 -*-
"""
结构施工图（structure.dxf）自动分幅、角色分类与对齐模块（v0.3 通用增强版）。

增强点：
1. 使用 `iter_filtered_entities` 统计并识别底图 `INSERT` 块内的梁/柱图元；
2. 对无封闭 `LWPOLYLINE` 外框的散图布局，基于短标题补抓候选图幅窗；
3. 对同一张图的内外双层图框去重，并纯化梁图/柱图/基础图角色分类；
4. 精确解析柱图竖向标高区间（如 `基顶~二层板面`、`标高4.200~标高15.000`）
   与梁图显式标高（`explicit_z_top_mm`）；
5. 兼容结构图省略次要轴号重编号的情况，增加 `span_matched_from_F1` 刚体外跨对齐兜底。
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize

from cad2bim.geo.grid_aligner import (
    ALIGNMENT_MAX_RESIDUAL_MM,
    _extract_axes_in_view,
    _extract_bubble_anchored_axes_in_view,
    align_by_point_centroids_translation,
    align_floor_view,
    apply_transform_2d,
    extract_footing_or_column_centroids_in_view,
    verify_frame_alignment_p07,
)
from cad2bim.views.dxf_utils import (
    decode_dxf_escapes,
    decode_layer_name,
    get_text_anchor_xy,
    get_text_content,
    is_grid_bubble_layer,
    is_grid_line_layer,
    iter_filtered_entities,
    iter_grid_entities,
)
from cad2bim.views.plan_splitter import (
    CN_NUM_MAP,
    FLOOR_TOKEN,
    _FLOOR_TOKEN_EXT,
    _attrib_anchor_xy,
    _collect_candidate_frames,
    _parse_floor_num_ext,
)

BEAM_LABEL_RE = re.compile(
    r"(?:W?K?L|LG|Lg|LL|XL|JZL|DL|JL|TL)\d*[A-Za-z]?(?:\([^)]+\))?\s*(\d{3})\s*[xX×\*]\s*(\d{3,4})"
)
SLAB_THICK_RE = re.compile(r"(?:板厚|[hH]\s*=)\s*(\d{2,3})\b")
RAFT_THICK_RE = re.compile(
    r"(?:筏板|满堂基础)(?:(?:板厚|厚度|厚)\s*(?:均为|为|取|[:：=])?\s*(?:[hH]\s*[=＝]\s*)?|\s*[hH]\s*[=＝]\s*)(\d{3,4})\s*(?:mm|MM)?(?![\d.])"
)
ELEV_NUM_RE = re.compile(r"标高\s*(-?\d+\.\d{2,3})")
ELEV_LIST_RE = re.compile(r"标高\s*(-?\d+\.\d{2,3}(?:\s*[、,，/及和]\s*-?\d+\.\d{2,3})*)")
STANDALONE_TITLE_ELEV_RE = re.compile(r"(?<![~～\d])(-?\d+\.\d{2,3})\s*[mM米]?(?=\s*(?:处|梁|系梁|结构|屋面|楼板|板|[XYxy]向|$))")
GROUND_BEAM_ELEV_RE = re.compile(
    r"(?:地梁|基础梁)(?![^\n]{0,8}?(?:底标高|底面|垫层))[^\n]{0,12}?(-?\d+\.\d{2,3})\s*[mM米]?"
)
SCALE_ONLY_RE = re.compile(r"^1:\d+$")
FOUND_Z_RAFT_TOP_RE = re.compile(
    r"(?:(?:基础)?筏板(?:顶面|板面|顶|面)|基础底板(?:顶面|顶|面)|满堂基础(?:顶面|顶|面))标高"
    r"\s*(?:均为|为|取)?\s*[:：=]?\s*(-?\d+\.\d{1,3})\s*[mM米]?"
)
FOUND_Z_RAFT_BOT_RE = re.compile(
    r"(?:基础)?(?:筏板|基础底板|底板|满堂基础)底(?:面)?标高"
    r"\s*(?:均为|为|取)?\s*[:：=]?\s*(-?\d+\.\d{2,3})\s*[mM米]?"
)
FOUND_Z_INLINE_RE = re.compile(
    r"(?:未注明[^。\n]{0,10}?基顶标高|基顶标高|基础顶(?:面)?标高|筏板顶面标高|独基顶(?:面)?标高|承台顶(?:面)?标高)[^\n]{0,16}?(-?\d+\.\d{1,3})\s*[mM米]?"
)
FOUND_Z_BOARD_RE = re.compile(
    r"(?<!梁)(?:筏板)?(?:板面标高|顶标高)\s*(?:均为|为|取)?\s*[:：=]?\s*(-\d+\.\d{2,3})\s*[mM米]?"
)
FOUND_Z_LABEL_RE = re.compile(
    r"(?:(?:基础)?筏板(?:顶面|板面|顶|面)标高|基础底板(?:顶面|顶|面)标高|基顶标高|基础顶(?:面)?标高|独基顶(?:面)?标高|承台顶(?:面)?标高)"
)
STANDALONE_NEG_M_RE = re.compile(r"^(-?\d+\.\d{1,3})\s*[mM米]?$")

RANGE_STOREY_RE = re.compile(rf"({_FLOOR_TOKEN_EXT})\s*层?\s*[~～至\-—到]\s*({_FLOOR_TOKEN_EXT})\s*层")
SINGLE_STOREY_RE = re.compile(rf"({_FLOOR_TOKEN_EXT})\s*层")
BASEMENT_STOREY_RE = re.compile(r"(?:负|地下)\s*(一|二|三|四|五|[1-5])\s*层|(?<![A-Za-z0-9])B\s*([1-5])\s*[F层]?", re.IGNORECASE)
F_CODE_RANGE_RE = re.compile(r"(?<![A-Za-z0-9])F?\s*([1-9]\d?)\s*[~～至\-—到]\s*F?\s*([1-9]\d?)\s*F(?![A-Za-z0-9])", re.IGNORECASE)
F_CODE_SINGLE_RE = re.compile(r"(?<![A-Za-z0-9])(?:F\s*([1-9]\d?)|([1-9]\d?)\s*F)(?![A-Za-z0-9])", re.IGNORECASE)
LOOSE_TITLE_RE = re.compile(
    r"(?:结构梁配筋图|梁配筋图|梁结构平面图|墙柱结构平面图|柱平面图|柱配筋平面图|基础平面布置图|基础平面图"
    r"|结构平面布置及板配筋图|结构平面布置及板配筋|结构平面布置图|板配筋图|梁平法施工图|柱平面布置图"
    r"|板平法施工图|梁平面图|板平面图|墙[、与和]?柱平法施工图|柱平法施工图|柱定位图|突出屋面平法施工图"
    r"|空心板结构施工图|空心板平面(?:布置)?图|楼板结构平面图|屋面板结构平面图)"
)


def _is_beam_layer(layer_name: str) -> bool:
    dec = decode_layer_name(layer_name)
    u = dec.upper()
    if any(s in u for s in ("TEXT", "DIM", "REIN", "HOOP", "HANGER", "DDET", "LOCAL", "MASS", "LABEL")):
        return False
    if any(s in dec for s in ("标注", "箍筋", "文字", "编号", "引线", "说明")):
        return False
    return ("BEAM" in u) or ("梁" in dec)


def _is_col_layer(layer_name: str) -> bool:
    dec = decode_layer_name(layer_name)
    u = dec.upper()
    if any(s in u for s in ("TEXT", "DIM", "REIN", "HOOP", "MAINBAR", "FOCUS", "LOCAL", "PATT")):
        return False
    if any(s in dec for s in ("标注", "箍筋", "纵筋", "文字", "表", "说明")):
        return False
    if u in ("S_CL", "S-CL", "CL") or u.endswith(("_CL", "-CL")):
        return True
    return ("COL" in u) or ("柱" in dec)


def _is_found_layer(layer_name: str) -> bool:
    dec = decode_layer_name(layer_name)
    u = dec.upper()
    if any(s in u for s in ("TEXT", "DIM", "REIN", "LABEL", "HATCH")):
        return False
    if any(s in dec for s in ("文字", "标注", "说明", "填充")):
        return False
    return any(k in u for k in ("FOUN", "FOOT", "PILE", "CTSLAB", "BASE-JZ", "BASE-DJ", "BASE-CT")) or any(
        k in dec for k in ("基础", "承台", "独基")
    )


def _parse_floor_num(tok: str) -> int | None:
    return _parse_floor_num_ext(tok)


def _match_nearest_storey(
    elev_mm: float,
    arch_storeys: list[dict],
    tol_mm: float = 800.0,
    *,
    strict_unambiguous_above_mm: float | None = None,
) -> str | None:
    """
    匹配最近建筑楼层：
    - 当偏差 <= `strict_unambiguous_above_mm`（若提供）或未设置时沿用常规最近匹配；
    - 当 `strict_unambiguous_above_mm < diff <= tol_mm` 时，额外要求：
      1) 偏差严格小于相邻楼层间距的一半；
      2) 与次近楼层距离至少再远 500 mm（单一无歧义）。
    """
    if not arch_storeys:
        return None
    ranked = sorted(arch_storeys, key=lambda s: abs(float(s["elevation_mm"]) - elev_mm))
    best = ranked[0]
    diff = abs(float(best["elevation_mm"]) - elev_mm)
    if diff > tol_mm:
        return None
    if strict_unambiguous_above_mm is not None and diff > strict_unambiguous_above_mm:
        # 结构板/梁相对建筑完成面通常齐平或下沉（不高于建筑完成面 +100 mm）
        if elev_mm > float(best["elevation_mm"]) + 100.0:
            return None
        sorted_zs = sorted(float(s["elevation_mm"]) for s in arch_storeys)
        best_z = float(best["elevation_mm"])
        adj_gaps = [abs(z - best_z) for z in sorted_zs if abs(z - best_z) > 100.0]
        if adj_gaps and diff >= 0.5 * min(adj_gaps):
            return None
        if len(ranked) >= 2:
            second_diff = abs(float(ranked[1]["elevation_mm"]) - elev_mm)
            if second_diff <= diff + 500.0:
                return None
    return best["storey_id"]


def _token_to_elev_mm(tok: str, arch_storeys: list[dict]) -> float | None:
    """将柱区间端点文字（如 基顶 / 二层板面 / 屋面层板面 / 标高4.200）换算为毫米标高。"""
    t = tok.strip()
    by_id = {s["storey_id"]: float(s["elevation_mm"]) for s in arch_storeys}
    m_ev = re.search(r"(-?\d+\.\d{2,3})", t)
    if m_ev:
        return float(m_ev.group(1)) * 1000.0
    if any(k in t for k in ("基顶", "基础")):
        return by_id.get("B1", by_id.get("F1", 0.0))
    if "闷顶" in t and "ATTIC" in by_id:
        return by_id["ATTIC"]
    if any(k in t for k in ("屋面", "屋顶", "顶层", "柱顶")):
        return by_id.get("RF", by_id.get("ATTIC", max(by_id.values()) if by_id else None))
    m_s = SINGLE_STOREY_RE.search(t)
    if m_s:
        n = _parse_floor_num(m_s.group(1))
        if n is not None and f"F{n}" in by_id:
            return by_id[f"F{n}"]
    if "首层" in t and "F1" in by_id:
        return by_id["F1"]
    return None


_TITLE_STAMP_PREFIX_RE = re.compile(r"^(?:图\s*名|名\s*称|工\s*程)")


def _strip_stamp_prefix_titles(title_texts: list[str]) -> list[str]:
    clean = [t for t in title_texts if not _TITLE_STAMP_PREFIX_RE.match(str(t).strip())]
    return clean or list(title_texts)


def _infer_column_storey_range_and_z(title_texts: list[str], arch_storeys: list[dict]) -> tuple[list[str], float | None]:
    """解析柱平面图标题中的竖向覆盖区间，例如 `基顶~二层板面`、`标高4.200~标高15.000`、`5.05~13.55m`。"""
    sorted_s = sorted(arch_storeys, key=lambda s: float(s["elevation_mm"]))
    if not sorted_s:
        return [], None
    clean_titles = _strip_stamp_prefix_titles(title_texts)
    for txt in clean_titles:
        if (
            ("~" not in txt and "～" not in txt and "至" not in txt and not re.search(r"\d\.\d{2,3}\s*-\s*(?:\d|柱顶|屋面|屋顶)", txt))
            or (not any(k in txt for k in ("柱", "基顶", "板面", "竖向构件", "标高范围")))
        ):
            continue
        # 若整行是 "... 5.05~13.55m 柱结构平面图" 或 "7.150-17.950柱图"，先抽出包含区间符号的片段
        parts = re.split(r"[~～至]|(?<=\d)\s*-\s*(?=\d|柱顶|屋面|屋顶)", txt, maxsplit=1)
        if len(parts) != 2:
            continue
        left_part = parts[0]
        right_part = parts[1]
        # 避免把“基顶~5.05m 柱结构平面图”右侧的非数字干扰带入
        m_left_num = re.search(r"(-?\d+\.\d{2,3})\s*$", left_part.strip())
        if m_left_num:
            z0 = float(m_left_num.group(1)) * 1000.0
        else:
            z0 = _token_to_elev_mm(left_part, sorted_s)
        m_right_num = re.match(r"^\s*(-?\d+\.\d{2,3})", right_part)
        if m_right_num:
            z1 = float(m_right_num.group(1)) * 1000.0
        else:
            z1 = _token_to_elev_mm(right_part, sorted_s)
        if z0 is not None and z1 is not None and z1 > z0 + 1000.0:
            sids: list[str] = []
            top_zt: float | None = None
            for i, s in enumerate(sorted_s):
                if s["storey_id"] == "RF":
                    continue
                s_zb = float(s["elevation_mm"])
                s_zt = float(sorted_s[i + 1]["elevation_mm"]) if (i + 1 < len(sorted_s)) else (s_zb + 3000.0)
                if s_zb >= (z0 - 200.0) and s_zt <= (z1 + 500.0):
                    sids.append(s["storey_id"])
                    top_zt = s_zt
            if sids:
                explicit_z = float(z1) if (top_zt is not None and abs(z1 - top_zt) > 400.0 and z1 > top_zt) else None
                return sids, explicit_z
    return [], None


def _infer_column_storey_range(title_texts: list[str], arch_storeys: list[dict]) -> list[str]:
    """解析柱平面图标题中的竖向覆盖区间，例如 `基顶~二层板面`、`标高4.200~标高15.000`。"""
    sids, _ = _infer_column_storey_range_and_z(title_texts, arch_storeys)
    return sids


def _infer_target_storeys_and_elevs(
    title_texts: list[str],
    arch_storeys: list[dict],
    is_col_only: bool = False,
    frame_texts: list[str] | None = None,
    foundation_top_z_mm: float | None = None,
) -> tuple[list[str], float | None, dict[str, float]]:
    """
    从图框标题推断目标楼层列表、可选显式梁/柱顶标高 `explicit_z_top_mm`，
    以及与建筑层匹配时仍保留的标题显式结构标高 `explicit_z_by_storey`。
    """
    arch_ids = {s["storey_id"] for s in arch_storeys}
    clean_titles = _strip_stamp_prefix_titles(title_texts)
    if is_col_only:
        col_rng, col_ez = _infer_column_storey_range_and_z(clean_titles, arch_storeys)
        if col_rng:
            return col_rng, col_ez, {}

    joined = " | ".join(clean_titles)
    if not joined:
        return [], None, {}

    # 梁图中的地梁/基础梁配筋图：仅主图标题命中时启用，优先提取显式顶标高（排除底标高/垫层），否则回退至基础顶标高
    primary_joined = " | ".join(clean_titles[:2])
    is_gb_title = (
        any(k in primary_joined for k in ("地梁", "基础梁"))
        and not any(ok in primary_joined for ok in ("标准层", "二层", "三层", "四层", "五层", "屋面", "楼板"))
    )
    if is_gb_title:
        scan_list = list(clean_titles) + list(frame_texts or [])
        for st in scan_list:
            if any(bad in st for bad in ("底标高", "梁底", "垫层")):
                continue
            mg = GROUND_BEAM_ELEV_RE.search(st)
            if mg:
                zm = float(mg.group(1)) * 1000.0
                if -5000.0 <= zm <= -50.0:
                    return [], zm, {}
        if foundation_top_z_mm is not None and -5000.0 <= float(foundation_top_z_mm) <= -50.0:
            return [], float(foundation_top_z_mm), {}
        if "F1" in arch_ids:
            return ["F1"], None, {}

    # 柱图竖向区间（优先于通用数字标高提取，避免把 5.05~13.55m 误判为单一楼层）
    if any(k in joined for k in ("柱平面", "柱配筋", "墙柱", "柱结构", "竖向构件")):
        col_rng, col_ez = _infer_column_storey_range_and_z(clean_titles, arch_storeys)
        if col_rng:
            return col_rng, col_ez, {}

    def _collect_elev_matches(hits: list[float]) -> tuple[list[str], dict[str, float]]:
        matched: list[str] = []
        ev_by_sid: dict[str, float] = {}
        conflicts: set[str] = set()
        for ev in hits:
            sid = _match_nearest_storey(
                ev,
                arch_storeys,
                tol_mm=550.0,
                strict_unambiguous_above_mm=400.0,
            )
            if not sid:
                continue
            if sid not in matched:
                matched.append(sid)
            if sid in conflicts:
                continue
            if sid in ev_by_sid:
                if abs(ev_by_sid[sid] - ev) > 10.0:
                    ev_by_sid.pop(sid, None)
                    conflicts.add(sid)
            else:
                ev_by_sid[sid] = float(ev)
        return matched, ev_by_sid

    # 显式标高（如 "标高7.800、11.400处梁结构平面图" 或 "标高20.400处梁结构平面图"）
    elev_hits: list[float] = []
    for ml in ELEV_LIST_RE.finditer(joined):
        for num_s in re.findall(r"-?\d+\.\d{2,3}", ml.group(1)):
            v = float(num_s) * 1000.0
            if v not in elev_hits:
                elev_hits.append(v)
    if not elev_hits:
        elev_hits = [float(m.group(1)) * 1000.0 for m in ELEV_NUM_RE.finditer(joined)]
    if not elev_hits:
        # 兼容无“标高”二字的标题（如 "5.05m 梁结构平面图"、"-0.05m 系梁结构平面图"、"13.55m 梁结构平面图"）
        for t in clean_titles:
            if "~" in t or "～" in t:
                continue
            for m in STANDALONE_TITLE_ELEV_RE.finditer(t):
                v = float(m.group(1)) * 1000.0
                if -10000.0 <= v <= 100000.0 and v not in elev_hits:
                    elev_hits.append(v)
    if elev_hits:
        matched, ev_by_sid = _collect_elev_matches(elev_hits)
        if matched:
            return matched, None, ev_by_sid
        # 显式标高存在但超出常规建筑层容差（例如机房顶 20.400、裙房顶 13.550）：直接保留显式标高！
        return [], elev_hits[0], {}

    # 也检查“梁顶基准标高为H=21.850”：遍历全部 H=...，优先匹配现有建筑层标高（如叠加屋面层+小屋面层）
    h_hits = [float(m.group(1)) * 1000.0 for m in re.finditer(r"H\s*=\s*(-?\d+\.\d{2,3})", joined)]
    if h_hits:
        matched_h, h_by_sid = _collect_elev_matches(h_hits)
        if matched_h:
            return matched_h, None, h_by_sid
        return [], h_hits[0], {}

    if "闷顶" in joined and "ATTIC" in arch_ids:
        return ["ATTIC"], None, {}
    if any(k in joined for k in ("屋面", "屋顶", "顶层", "女儿墙")):
        if "RF" in arch_ids:
            return ["RF"], None, {}
        if "ATTIC" in arch_ids:
            return ["ATTIC"], None, {}

    m_rng = RANGE_STOREY_RE.search(joined)
    if m_rng:
        n1, n2 = _parse_floor_num(m_rng.group(1)), _parse_floor_num(m_rng.group(2))
        if n1 is not None and n2 is not None and n1 < n2:
            cands = [f"F{k}" for k in range(n1, n2 + 1) if f"F{k}" in arch_ids]
            if cands:
                return cands, None, {}

    m_xy_rng = re.search(r"(?<![.\d])([1-9]\d?)\s*[~～至\-—到]\s*([1-9]\d?)\s*[XYxy]向", joined)
    if m_xy_rng:
        n1, n2 = int(m_xy_rng.group(1)), int(m_xy_rng.group(2))
        if 1 <= n1 < n2 <= 99:
            cands = [f"F{k}" for k in range(n1, n2 + 1) if f"F{k}" in arch_ids]
            if cands:
                return cands, None, {}

    m_frng = F_CODE_RANGE_RE.search(joined)
    if m_frng:
        n1, n2 = int(m_frng.group(1)), int(m_frng.group(2))
        if 1 <= n1 < n2 <= 99:
            cands = [f"F{k}" for k in range(n1, n2 + 1) if f"F{k}" in arch_ids]
            if cands:
                return cands, None, {}

    m_base = BASEMENT_STOREY_RE.search(joined)
    if m_base:
        tok = m_base.group(1) or m_base.group(2)
        n_b = _parse_floor_num(tok)
        if n_b is not None and f"B{n_b}" in arch_ids:
            return [f"B{n_b}"], None, {}

    m_s = SINGLE_STOREY_RE.search(joined)
    if m_s:
        n = _parse_floor_num(m_s.group(1))
        if n is not None and f"F{n}" in arch_ids:
            return [f"F{n}"], None, {}

    m_fs = F_CODE_SINGLE_RE.search(joined)
    if m_fs:
        n = int(m_fs.group(1) or m_fs.group(2))
        if 1 <= n <= 99 and f"F{n}" in arch_ids:
            return [f"F{n}"], None, {}

    if "首层" in joined and "F1" in arch_ids:
        return ["F1"], None, {}
    if ("地下" in joined or "负一" in joined) and "B1" in arch_ids:
        return ["B1"], None, {}
    return [], None, {}


def _infer_target_storeys_and_explicit_z(
    title_texts: list[str],
    arch_storeys: list[dict],
    is_col_only: bool = False,
    frame_texts: list[str] | None = None,
    foundation_top_z_mm: float | None = None,
) -> tuple[list[str], float | None]:
    """
    兼容封装：从图框标题推断目标楼层列表及可选显式梁/柱顶标高 `explicit_z_top_mm`。
    """
    sids, ez, _ = _infer_target_storeys_and_elevs(
        title_texts,
        arch_storeys,
        is_col_only=is_col_only,
        frame_texts=frame_texts,
        foundation_top_z_mm=foundation_top_z_mm,
    )
    return sids, ez


def _cluster_1d_tol(values: list[float], tol_mm: float = 10.0) -> list[float]:
    if not values:
        return []
    vals = sorted(values)
    out = [[vals[0]]]
    for v in vals[1:]:
        if v - out[-1][-1] <= tol_mm:
            out[-1].append(v)
        else:
            out.append([v])
    return [sum(c) / len(c) for c in out]


_STAMP_LAYER_KEYS = ("FR-LINE", "TK", "TITLE", "TLBK", "BZTK")
_DIR_OR_STAMP_CN_KEYS = ("图签", "图纸目录", "目录")
_LEFT_JOIN_SUFFIX_RE = re.compile(
    r"^(?:柱|系梁|梁|楼板|屋面板)结构平面图$|^(?:层?(?:梁[、,，和与]?板[、,，和与]?柱|梁|板|墙[、,，和与]?柱|柱)(?:平法施工图|定位图|配筋图))$"
)
_LEFT_JOIN_PREFIX_RE = re.compile(
    r"^(?:[+-]?\d{1,2}\.\d{1,3}\s*[mM米]|基础顶|(?:\d+\.\d+)?\s*[~～]\s*\d+\.\d+\s*[mM米]?|[首一二三四五六七八九十\d]+(?:[~～至\-—到、,，][一二三四五六七八九十\d]+)*层?)$"
)
_MAIN_PLAN_TITLE_RE = re.compile(r"(?:平面图|配筋图|平法施工图|柱定位图|竖向构件|结构施工图|平面布置图)")
_SPLIT_SKIP_TITLE_KW = ("目录", "说明", "详见", "参见", "楼梯", "大样", "节点", "图集", "索引")
_NOTE_PREFIX_RE = re.compile(r"^\s*(?:\d+\s*(?:[.．](?!\d)|[、)）:：])|\(\d+\)|（\d+）|详)")
_NOTE_PROSE_TOKENS = ("。", "，", "；", "：", "见", "本图", "按", "均", "施工", "制图规则", "《")


def _is_stamp_or_directory_layer(layer: str) -> bool:
    """判定是否为图签/图框标题栏/目录图层（自动解码 MIF 转义）。"""
    dec = decode_layer_name(layer)
    ly_u = dec.upper()
    if any(k in dec for k in _DIR_OR_STAMP_CN_KEYS):
        return True
    if any(k in ly_u for k in ("BZTK", "TLBK", "PUB_TITLE")):
        return True
    return False


def _in_title_stamp(tx: float, ty: float, layer: str, bbox: tuple[float, float, float, float]) -> bool:
    """借鉴 P05 `in_stamp`：识别并过滤图纸右下角图签与左下角图框铭牌区文字。"""
    x0, y0, x1, y1 = bbox
    w = max(x1 - x0, 1.0)
    h = max(y1 - y0, 1.0)
    rx, ry = (tx - x0) / w, (ty - y0) / h
    dec = decode_layer_name(layer)
    ly_u = dec.upper()
    if _is_stamp_or_directory_layer(layer):
        return True
    is_stamp_ly = any(k in ly_u for k in _STAMP_LAYER_KEYS) or ("图框" in dec)
    if rx > 0.845 and ry < 0.235:
        return True
    if rx < 0.09 and ry < 0.12 and is_stamp_ly:
        return True
    return False


def _get_text_height_mm(ent) -> float:
    et = ent.dxftype()
    if et == "TEXT":
        return float(ent.dxf.get("height", 0.0) or 0.0)
    if et == "MTEXT":
        return float(ent.dxf.get("char_height", 0.0) or 0.0)
    return 0.0


def _join_baseline_titles(
    frame_items: list[tuple[float, float, str, str, float]],
    bbox: tuple[float, float, float, float],
) -> list[tuple[float, float, str]]:
    """
    借鉴 P05 `joined_title`：
    1. 排除右下角图签文字；
    2. 对 `柱/系梁/梁/楼板/屋面板结构平面图` 向同一基线左侧拼接相邻标高或区间片段；
    3. 同步返回独立非图签主图标题 `(x, y, title)`（过滤编号说明、详注及显著小字号标注）。
    """
    x0, y0, x1, y1 = bbox
    w = max(x1 - x0, 1.0)
    non_stamp = [
        (tx, ty, txt.strip(), ly, h)
        for tx, ty, txt, ly, h in frame_items
        if txt.strip() and not _in_title_stamp(tx, ty, ly, bbox)
    ]
    raw_out: list[tuple[float, float, str, float]] = []
    for tx, ty, s, ly, h in non_stamp:
        compact = re.sub(r"\s+", "", s)
        if _LEFT_JOIN_SUFFIX_RE.match(compact):
            left_parts = [
                (ax, ay, atxt.strip())
                for ax, ay, atxt, _, ah in non_stamp
                if _LEFT_JOIN_PREFIX_RE.match(re.sub(r"\s+", "", atxt))
                and 0.0 < (tx - ax) < 0.12 * w
                and abs(ty - ay) < max(0.65 * h, 250.0)
                and (h <= 0.0 or ah >= 0.55 * h)
            ]
            if left_parts:
                left_parts.sort(key=lambda it: it[0])
                joined = " ".join(p[2] for p in left_parts) + " " + compact
                raw_out.append((left_parts[0][0], ty, joined, h))
                continue
        if (
            4 <= len(s) <= 44
            and _MAIN_PLAN_TITLE_RE.search(s)
            and not any(sk in s for sk in _SPLIT_SKIP_TITLE_KW)
            and not _NOTE_PREFIX_RE.match(s)
            and not any(tok in s for tok in _NOTE_PROSE_TOKENS)
        ):
            raw_out.append((tx, ty, s, h))
    if any(it[3] > 0.0 for it in raw_out):
        max_h = max(it[3] for it in raw_out)
        raw_out = [it for it in raw_out if it[3] <= 0.0 or it[3] >= 0.60 * max_h]
    return [(x, y, title) for x, y, title, _ in raw_out]


def _split_multi_plan_sheet(
    bbox: tuple[float, float, float, float],
    layer: str,
    main_titles: list[tuple[float, float, str]],
    v_grid_xs: list[float],
    h_grid_ys: list[float],
    grid_midpoints: list[tuple[float, float]],
    grid_circles: list[tuple[float, float]],
    v_grid_pts: list[tuple[float, float]] | None = None,
    h_grid_pts: list[tuple[float, float]] | None = None,
) -> list[tuple[float, float, float, float, str]] | None:
    """
    借鉴 P05 `sub_box`：利用相邻主标题间的轴网空隙对非对称双拼/三拼图框精确切分。
    """
    x0, y0, x1, y1 = bbox
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0 or len(main_titles) < 2:
        return None

    # 同一张子图内的近邻标题去重（保留更完整/含标高或区间的标题）
    ordered = sorted(
        main_titles,
        key=lambda it: (
            -(1 if (any(k in it[2] for k in ("~", "～")) or re.search(r"-?\d+\.\d{2,3}", it[2])) else 0),
            -len(it[2]),
        ),
    )
    deduped: list[tuple[float, float, str]] = []
    for tx, ty, title in ordered:
        if any(abs(tx - dx) < 0.18 * w and abs(ty - dy) < 0.18 * h for dx, dy, _ in deduped):
            continue
        deduped.append((tx, ty, title))

    if not (2 <= len(deduped) <= 4):
        return None

    xs = _cluster_1d_tol(v_grid_xs, tol_mm=10.0)
    ys = _cluster_1d_tol(h_grid_ys, tol_mm=10.0)
    sub_frames: list[tuple[float, float, float, float, str]] = []
    for mx, my, _ in deduped:
        sx0, sy0, sx1, sy1 = x0, y0, x1, y1
        for ox, oy, _ in deduped:
            if mx == ox and my == oy:
                continue
            if abs(oy - my) > 0.18 * h:
                lo_y, hi_y = min(my, oy), max(my, oy)
                # 常规底标标题（图名位于各自轴网下方，ys[-1] > hi_y）：沿用 P05 优先定位包裹 hi_y - 2000 的轴网空隙；
                # 仅当图名位于各自轴网上方（顶标，ys[-1] <= hi_y）时，定位包裹 lo_y + 2000 的轴网空隙。
                if not ys or ys[-1] > hi_y:
                    split = hi_y - 2000.0
                    matched_gap = False
                    for low, high in zip(ys, ys[1:]):
                        if lo_y < low < split < high:
                            split = min(hi_y - 500.0, 0.5 * (low + high))
                            matched_gap = True
                            break
                    if not matched_gap:
                        for low, high in zip(ys, ys[1:]):
                            if lo_y < low < hi_y < high:
                                split = min(hi_y - 500.0, max(low + 200.0, 0.5 * (low + high)))
                                break
                else:
                    split = lo_y + 2000.0
                    matched_gap = False
                    for low, high in zip(ys, ys[1:]):
                        if low < split < high < hi_y:
                            split = max(lo_y + 500.0, 0.5 * (low + high))
                            matched_gap = True
                            break
                    if not matched_gap:
                        for low, high in zip(ys, ys[1:]):
                            if low < lo_y < high < hi_y:
                                split = max(lo_y + 500.0, min(high - 200.0, 0.5 * (low + high)))
                                break
                if my > oy:
                    sy0 = max(split, sy0)
                else:
                    sy1 = min(split, sy1)
            elif abs(ox - mx) > 0.18 * w:
                mid = 0.5 * (mx + ox)
                gaps = [
                    (right - left, 0.5 * (left + right))
                    for left, right in zip(xs, xs[1:])
                    if min(mx, ox) < left < right < max(mx, ox)
                    and abs(0.5 * (left + right) - mid) < 0.42 * abs(ox - mx)
                ]
                if gaps:
                    mid = max(gaps, key=lambda p: p[0])[1]
                if mx > ox:
                    sx0 = max(mid, sx0)
                else:
                    sx1 = min(mid, sx1)
        if (sx1 - sx0) < 10000.0 or (sy1 - sy0) < 8000.0:
            return None
        g_cnt = sum(1 for gx, gy in grid_midpoints if sx0 <= gx <= sx1 and sy0 <= gy <= sy1)
        g_cnt += sum(1 for cx, cy in grid_circles if sx0 <= cx <= sx1 and sy0 <= cy <= sy1)
        if g_cnt < 4:
            return None
        # 防止把同一张轴网上的叠加标题（如屋面层 + 小屋面层）切碎成不足 2×2 轴线或跨度不足 4 m 的残片
        if v_grid_pts is not None and h_grid_pts is not None:
            sub_vxs = _cluster_1d_tol([vx for vx, vy in v_grid_pts if sx0 <= vx <= sx1 and sy0 <= vy <= sy1], tol_mm=10.0)
            sub_hys = _cluster_1d_tol([hy for hx, hy in h_grid_pts if sx0 <= hx <= sx1 and sy0 <= hy <= sy1], tol_mm=10.0)
            if (
                len(sub_vxs) < 2
                or len(sub_hys) < 2
                or (sub_vxs[-1] - sub_vxs[0]) < 4000.0
                or (sub_hys[-1] - sub_hys[0]) < 4000.0
            ):
                return None
        sub_frames.append((sx0, sy0, sx1, sy1, f"{layer}#grid_split"))
    return sub_frames if len(sub_frames) >= 2 else None


def _split_frame_by_grid_clusters(
    bbox: tuple[float, float, float, float],
    layer: str,
    v_grid_pts: list[tuple[float, float]],
    h_grid_pts: list[tuple[float, float]],
    grid_midpoints: list[tuple[float, float]],
    grid_circles: list[tuple[float, float]],
    cluster_radius_mm: float = 9000.0,
) -> list[tuple[float, float, float, float, str]] | None:
    """当共框图幅 P07 对齐失败且内部存在 ≥2 组空间分离轴网时，按轴网聚簇切分子框。"""
    from collections import defaultdict, deque

    x0, y0, x1, y1 = bbox
    pts = [p for p in grid_midpoints if x0 <= p[0] <= x1 and y0 <= p[1] <= y1]
    pts.extend(p for p in grid_circles if x0 <= p[0] <= x1 and y0 <= p[1] <= y1)
    if len(pts) < 8:
        return None
    r2 = cluster_radius_mm * cluster_radius_mm
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, (px, py) in enumerate(pts):
        buckets[(int(px // cluster_radius_mm), int(py // cluster_radius_mm))].append(i)
    vis = [False] * len(pts)
    clusters: list[list[tuple[float, float]]] = []
    for s in range(len(pts)):
        if vis[s]:
            continue
        vis[s] = True
        q = deque([s])
        cl: list[tuple[float, float]] = []
        while q:
            cur = q.popleft()
            cx, cy = pts[cur]
            cl.append((cx, cy))
            bx, by = int(cx // cluster_radius_mm), int(cy // cluster_radius_mm)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for nb in buckets.get((bx + dx, by + dy), ()):
                        if not vis[nb]:
                            nx, ny = pts[nb]
                            if (nx - cx) ** 2 + (ny - cy) ** 2 <= r2:
                                vis[nb] = True
                                q.append(nb)
        if len(cl) >= 4:
            clusters.append(cl)
    if not (2 <= len(clusters) <= 4):
        return None
    sub_frames: list[tuple[float, float, float, float, str]] = []
    for cl in clusters:
        cxs = [p[0] for p in cl]
        cys = [p[1] for p in cl]
        sx0 = max(x0, min(cxs) - 5000.0)
        sy0 = max(y0, min(cys) - 8000.0)
        sx1 = min(x1, max(cxs) + 5000.0)
        sy1 = min(y1, max(cys) + 5000.0)
        sub_vxs = _cluster_1d_tol([vx for vx, vy in v_grid_pts if sx0 <= vx <= sx1 and sy0 <= vy <= sy1], tol_mm=10.0)
        sub_hys = _cluster_1d_tol([hy for hx, hy in h_grid_pts if sx0 <= hx <= sx1 and sy0 <= hy <= sy1], tol_mm=10.0)
        if len(sub_vxs) >= 2 and len(sub_hys) >= 2 and (sub_vxs[-1] - sub_vxs[0]) >= 4000.0 and (sub_hys[-1] - sub_hys[0]) >= 4000.0:
            sub_frames.append((sx0, sy0, sx1, sy1, f"{layer}#post_split"))
    return sub_frames if len(sub_frames) >= 2 else None


def _try_grid_shift_alignment(
    view: dict,
    v_grid_xs: list[float],
    h_grid_ys: list[float],
    arch_f1_frame: dict | None,
    tol_mm: float = 10.0,
) -> dict | None:
    """
    借鉴 P05 `align_grid`：无轴号依赖的成对轴距平移直方图对齐兜底。
    要求 X 和 Y 两个正交方向各至少 2 根轴线匹配、总匹配轴数 ≥ 5 且最大残差 ≤ 10 mm。
    """
    if arch_f1_frame is None:
        return None
    ref_gx_map = arch_f1_frame.get("global_x_axes_mm") or {}
    ref_gy_map = arch_f1_frame.get("global_y_axes_mm") or {}
    if len(ref_gx_map) < 2 or len(ref_gy_map) < 2:
        return None

    loc_x = _cluster_1d_tol(v_grid_xs, tol_mm=10.0)
    loc_y = _cluster_1d_tol(h_grid_ys, tol_mm=10.0)
    if len(loc_x) < 2 or len(loc_y) < 2:
        return None

    ref_mat = np.array(arch_f1_frame["transform_2d"], dtype=float)
    sx = 1.0 if float(ref_mat[0, 0]) >= 0 else -1.0
    sy = 1.0 if float(ref_mat[1, 1]) >= 0 else -1.0
    if sx * sy <= 0.0:
        return None

    def _match_1d(loc_vals: list[float], ref_vals: list[float], sign: float) -> tuple[list[tuple[float, float]], float]:
        scaled = sorted(sign * lv for lv in loc_vals)
        refs = sorted(ref_vals)
        shifts = Counter(round(g - u) for u in scaled for g in refs)
        best_pairs: list[tuple[float, float]] = []
        best_err = math.inf
        half_tol = tol_mm * 0.5
        for delta, _ in shifts.most_common(24):
            pairs: list[tuple[float, float]] = []
            j = 0
            for u in scaled:
                pred = u + delta
                while j < len(refs) and refs[j] < pred - half_tol:
                    j += 1
                if j < len(refs) and abs(refs[j] - pred) <= half_tol:
                    pairs.append((u, refs[j]))
                    j += 1
            if len(pairs) < 2:
                continue
            med_t = float(np.median([g - u for u, g in pairs]))
            err = max(abs(u + med_t - g) for u, g in pairs)
            if (len(pairs) > len(best_pairs)) or (len(pairs) == len(best_pairs) and err < best_err):
                best_pairs = pairs
                best_err = err
        return best_pairs, best_err

    bx, ex = _match_1d(loc_x, list(ref_gx_map.values()), sx)
    by, ey = _match_1d(loc_y, list(ref_gy_map.values()), sy)
    if len(bx) < 2 or len(by) < 2 or (len(bx) + len(by)) < 5:
        return None
    max_err = max(ex, ey)
    if max_err > tol_mm:
        return None

    tx = float(np.median([g - u for u, g in bx]))
    ty = float(np.median([g - u for u, g in by]))
    m = np.array([[sx, 0.0, tx], [0.0, sy, ty], [0.0, 0.0, 1.0]], dtype=float)
    return {
        "view_id": view["view_id"],
        "storey_name": view["storey_name"],
        "discipline": "struct",
        "alignment_mode": "grid_shift_from_F1",
        "shared_axis_max_err_mm": round(max_err, 3),
        "matched_axis_counts": {"x": len(bx), "y": len(by)},
        "v_axes_dxf_mm": {},
        "h_axes_dxf_mm": {},
        "origin_dxf_mm": [round(-tx * sx, 3), round(-ty * sy, 3)],
        "transform_2d": m.tolist(),
        "rotation_rad": 0.0,
        "is_mirrored": (sx * sy) < 0,
        "spacing_checks": [],
    }


def _try_span_matched_alignment(
    doc_struct,
    view: dict,
    arch_f1_frame: dict | None,
) -> dict | None:
    """
    兜底刚体对齐：解决结构图省略次要轴（如楼梯轴 2/8）并重编号轴号导致常规对齐失败的问题。

    双条件校验（缺一不可）：
    1. 另一正交向的同名轴与 `arch_f1_frame` 全部对齐且最大残差 ≤ 10 mm；
    2. 重编号方向的总外跨 `max - min` 与 `arch_f1_frame` 同向总外跨误差 ≤ 50 mm。
    """
    if arch_f1_frame is None:
        return None
    ref_gx = arch_f1_frame.get("global_x_axes_mm") or {}
    ref_gy = arch_f1_frame.get("global_y_axes_mm") or {}
    if len(ref_gx) < 2 or len(ref_gy) < 2:
        return None

    v_axes, h_axes = _extract_axes_in_view(doc_struct, view["bbox_mm"])
    if len(v_axes) < 2 or len(h_axes) < 2:
        return None

    ref_x_min, ref_x_max = min(ref_gx.values()), max(ref_gx.values())
    ref_y_min, ref_y_max = min(ref_gy.values()), max(ref_gy.values())
    ref_x_span = ref_x_max - ref_x_min
    ref_y_span = ref_y_max - ref_y_min

    # 情况 1：横轴（Y）同名全匹配，竖轴（X）按外跨匹配
    shared_y = sorted(set(h_axes) & set(ref_gy))
    if len(shared_y) >= 3:
        signs = []
        for i in range(len(shared_y)):
            for j in range(i + 1, len(shared_y)):
                a, b = shared_y[i], shared_y[j]
                dl = h_axes[b] - h_axes[a]
                dg = ref_gy[b] - ref_gy[a]
                if abs(dl) > 10.0 and abs(dg) > 10.0:
                    signs.append(1.0 if dl * dg > 0 else -1.0)
        if signs:
            sy = 1.0 if sum(signs) >= 0 else -1.0
            ty = float(np.median([ref_gy[k] - sy * h_axes[k] for k in shared_y]))
            y_err = max(abs(sy * h_axes[k] + ty - ref_gy[k]) for k in shared_y)
            loc_x_min, loc_x_max = min(v_axes.values()), max(v_axes.values())
            loc_x_span = loc_x_max - loc_x_min
            if y_err <= 10.0 and abs(loc_x_span - ref_x_span) <= 50.0:
                ref_mat = np.array(arch_f1_frame["transform_2d"], dtype=float)
                sx = 1.0 if float(ref_mat[0, 0]) >= 0 else -1.0
                if sx * sy <= 0.0:
                    return None
                # 对齐外跨左边界（若 sx=+1 则 min 对 min；若 sx=-1 则 max 对 min）
                tx = ref_x_min - sx * (loc_x_min if sx > 0 else loc_x_max)
                m = np.array([[sx, 0.0, tx], [0.0, sy, ty], [0.0, 0.0, 1.0]], dtype=float)
                return {
                    "view_id": view["view_id"],
                    "storey_name": view["storey_name"],
                    "discipline": "struct",
                    "alignment_mode": "span_matched_from_F1",
                    "shared_axis_max_err_mm": round(y_err, 3),
                    "v_axes_dxf_mm": v_axes,
                    "h_axes_dxf_mm": h_axes,
                    "origin_dxf_mm": [round(-tx * sx, 3), round(-ty * sy, 3)],
                    "transform_2d": m.tolist(),
                    "rotation_rad": 0.0,
                    "is_mirrored": (sx * sy) < 0,
                    "spacing_checks": [],
                }

    # 情况 2：竖轴（X）同名全匹配，横轴（Y）按外跨匹配
    shared_x = sorted(set(v_axes) & set(ref_gx))
    if len(shared_x) >= 3:
        signs = []
        for i in range(len(shared_x)):
            for j in range(i + 1, len(shared_x)):
                a, b = shared_x[i], shared_x[j]
                dl = v_axes[b] - v_axes[a]
                dg = ref_gx[b] - ref_gx[a]
                if abs(dl) > 10.0 and abs(dg) > 10.0:
                    signs.append(1.0 if dl * dg > 0 else -1.0)
        if signs:
            sx = 1.0 if sum(signs) >= 0 else -1.0
            tx = float(np.median([ref_gx[k] - sx * v_axes[k] for k in shared_x]))
            x_err = max(abs(sx * v_axes[k] + tx - ref_gx[k]) for k in shared_x)
            loc_y_min, loc_y_max = min(h_axes.values()), max(h_axes.values())
            loc_y_span = loc_y_max - loc_y_min
            if x_err <= 10.0 and abs(loc_y_span - ref_y_span) <= 50.0:
                ref_mat = np.array(arch_f1_frame["transform_2d"], dtype=float)
                sy = 1.0 if float(ref_mat[1, 1]) >= 0 else -1.0
                if sx * sy <= 0.0:
                    return None
                ty = ref_y_min - sy * (loc_y_min if sy > 0 else loc_y_max)
                m = np.array([[sx, 0.0, tx], [0.0, sy, ty], [0.0, 0.0, 1.0]], dtype=float)
                return {
                    "view_id": view["view_id"],
                    "storey_name": view["storey_name"],
                    "discipline": "struct",
                    "alignment_mode": "span_matched_from_F1",
                    "shared_axis_max_err_mm": round(x_err, 3),
                    "v_axes_dxf_mm": v_axes,
                    "h_axes_dxf_mm": h_axes,
                    "origin_dxf_mm": [round(-tx * sx, 3), round(-ty * sy, 3)],
                    "transform_2d": m.tolist(),
                    "rotation_rad": 0.0,
                    "is_mirrored": (sx * sy) < 0,
                    "spacing_checks": [],
                }
    return None


def _dedupe_nested_frames(
    frames: list[tuple[float, float, float, float, str]]
) -> list[tuple[float, float, float, float, str]]:
    """去除同一张图的内外双层重复图框（中心距 < 5000 mm 且面积比 > 0.7）。"""
    ordered = sorted(frames, key=lambda f: -((f[2] - f[0]) * (f[3] - f[1])))
    kept: list[tuple[float, float, float, float, str]] = []
    for f in ordered:
        cx, cy = 0.5 * (f[0] + f[2]), 0.5 * (f[1] + f[3])
        area = (f[2] - f[0]) * (f[3] - f[1])
        dup = False
        for k in kept:
            kcx, kcy = 0.5 * (k[0] + k[2]), 0.5 * (k[1] + k[3])
            karea = (k[2] - k[0]) * (k[3] - k[1])
            if math.hypot(cx - kcx, cy - kcy) < 5000.0 and min(area, karea) / max(area, karea) > 0.70:
                dup = True
                break
        if not dup:
            kept.append(f)
    return kept


_BOOK_TITLE_RE = re.compile(r"《[^》]*》")
_RAFT_NEG_RE = re.compile(r"(?:时不设|不设|不采用|除外|无筏|有[^。；;，,\n]{0,10}筏[^。；;，,\n]{0,8}时)")
_RAFT_LIST_RE = re.compile(
    r"(?:独立基础|桩基础|条形基础)[^。；;\n]{0,6}、[^。；;\n]{0,6}筏"
    r"|筏(?:板|[型形])(?:基础)?[^。；;\n]{0,6}、[^。；;\n]{0,6}(?:独立基础|桩基础|条形基础|结构底板)"
)
_RAFT_ADOPT_RE = re.compile(
    r"(?:本工程|地基基础|基础形式)[^，,。；;\n]{0,16}?(?:为|采用)[^，,。；;\n]{0,12}?(?:筏板|筏[型形]|梁板式筏|平板式筏|满堂(?:筏板)?基础)"
    r"|(?:未注明|未特殊注明处|除注明外|本图)[^，,。；;\n]{0,10}?筏板(?:板厚|厚度|厚)"
    r"|(?:平板式|梁板式)筏(?:板|[型形])"
    r"|筏板(?:范围内|基础说明|底部通长钢筋|上部钢筋|底部钢筋|顶部钢筋)"
    r"|筏板(?:顶面|板面|顶|面)标高\s*(?:均为|为|取)?\s*(?:[:：=]|_+|-?\d)"
)
_NON_RAFT_ADOPT_RE = re.compile(
    r"(?:本工程|基础形式|地基基础|项目基础)[^，,。；;\n]{0,16}?(?:为|可?采用)[^，,。；;\n]{0,16}?(?:桩基础|灌注桩|独立基础|条形基础|承台)"
)
_LOCAL_PIT_EXCL_KWS = ("集水坑", "集水井", "电梯坑", "电梯基坑", "基坑", "垫层")


def _clause_adopts_raft(txt: str) -> bool:
    """分句级正向筏板基础判定（排除书名号《...》、多类型并列清单与条件否定句）。"""
    if not txt or ("筏" not in txt and "满堂" not in txt):
        return False
    for raw_cl in re.split(r"[。；;\n]", txt):
        cl = _BOOK_TITLE_RE.sub("", raw_cl).strip()
        if not cl or ("筏" not in cl and "满堂" not in cl):
            continue
        if _RAFT_NEG_RE.search(cl):
            continue
        if _RAFT_LIST_RE.search(cl):
            continue
        if _RAFT_ADOPT_RE.search(cl):
            return True
    return False


def _clause_adopts_non_raft(txt: str) -> bool:
    """分句级显式非筏板基础判定（桩基础/独立基础/条形基础/承台且整句未采用筏板）。"""
    if not txt or "筏" in _BOOK_TITLE_RE.sub("", txt):
        return False
    for raw_cl in re.split(r"[。；;\n]", txt):
        cl = _BOOK_TITLE_RE.sub("", raw_cl).strip()
        if cl and _NON_RAFT_ADOPT_RE.search(cl):
            return True
    return False


def _is_raft_title(txt: str) -> bool:
    """判定短图名是否为专用筏板基础图纸标题（排除书名号、并列清单与否定句）。"""
    s = _BOOK_TITLE_RE.sub("", str(txt or "")).strip()
    if not s or len(s) > 32 or not any(k in s for k in ("筏板", "筏型", "筏形", "满堂基础")):
        return False
    if _NOTE_PREFIX_RE.match(s) or _RAFT_NEG_RE.search(s) or _RAFT_LIST_RE.search(s):
        return False
    return True


def _is_construction_note(txt: str) -> bool:
    """区分编号施工说明/正文句子与正式图纸主标题（保留‘平法施工图/空心板结构施工图’等图名）。"""
    s = str(txt or "").strip()
    if not s:
        return True
    if _NOTE_PREFIX_RE.match(s):
        return True
    if any(ch in s for ch in ("。", "；", "《", "》")):
        return True
    if any(kw in s for kw in ("应结合", "制图规则", "锚入", "重合")):
        return True
    if re.search(r"施工(?!图)", s):
        return True
    return False


def _extract_explicit_raft_thickness_from_text(txt: str) -> float | None:
    """从单条结构说明文本中解析显式筏板厚度（250..2500 mm），无显式值返回 None。"""
    if not txt or ("筏" not in txt and "满堂" not in txt):
        return None
    for raw_cl in re.split(r"[。；;\n]", txt):
        cl = _BOOK_TITLE_RE.sub("", raw_cl).strip()
        if not cl or ("筏" not in cl and "满堂" not in cl):
            continue
        if _RAFT_NEG_RE.search(cl) or _RAFT_LIST_RE.search(cl):
            continue
        for m in RAFT_THICK_RE.finditer(cl):
            v = int(m.group(1))
            if 250 <= v <= 2500:
                return float(v)
    return None


def _extract_explicit_raft_thickness_mm(
    doc_struct,
    all_texts: list[tuple[float, float, str, str]] | None = None,
) -> float | None:
    """从结构说明文字中解析显式筏板厚度（250..2500 mm），绝不使用默认 600 mm 兜底。"""
    if all_texts is None:
        all_texts = []
        if doc_struct is not None:
            for ent in doc_struct.modelspace().query("TEXT MTEXT"):
                txt = get_text_content(ent)
                if txt:
                    tx, ty = get_text_anchor_xy(ent)
                    all_texts.append((tx, ty, txt, ent.dxf.layer))
    cnt: Counter = Counter()
    for _, _, txt, _ in all_texts:
        if not txt or ("筏" not in txt and "满堂" not in txt):
            continue
        for raw_cl in re.split(r"[。；;\n]", txt):
            cl = _BOOK_TITLE_RE.sub("", raw_cl).strip()
            if not cl or ("筏" not in cl and "满堂" not in cl):
                continue
            if _RAFT_NEG_RE.search(cl) or _RAFT_LIST_RE.search(cl):
                continue
            for m in RAFT_THICK_RE.finditer(cl):
                v = int(m.group(1))
                if 250 <= v <= 2500:
                    cnt[v] += 1
    if not cnt:
        return None
    return float(cnt.most_common(1)[0][0])


def extract_foundation_top_info(
    doc_struct,
    lowest_storey_z_mm: float = 0.0,
    all_texts: list[tuple[float, float, str, str]] | None = None,
    raw_frames: list[tuple[float, float, float, float, str]] | None = None,
) -> tuple[float | None, bool]:
    """
    多通道通用提取结构图基础顶（柱脚底）标高与是否筏板基础：
    1. 行内显式顶标高（显式筏板面/基础底板面允许 0..150 mm 建筑面层高差；普通非筏板保持 -150 mm 上限防误抓首层降板）；
    2. CAD 填空下划线模板；
    3. 筏板显式底标高 + 显式筏板厚度（仅采纳显式 250..2500 mm 厚度，绝不用 600 mm 兜底捏造顶标高）；
    4. 基础平面图内独立负标高众数。
    返回 `(z_found_mm, is_raft)`。
    """
    if all_texts is None:
        all_texts = []
        for ent in doc_struct.modelspace().query("TEXT MTEXT"):
            txt = get_text_content(ent)
            if txt:
                tx, ty = get_text_anchor_xy(ent)
                all_texts.append((tx, ty, txt, ent.dxf.layer))

    z_min = float(lowest_storey_z_mm) - 4000.0
    z_max_default = float(lowest_storey_z_mm) - 150.0
    z_max_raft = float(lowest_storey_z_mm) - 20.0
    z_max_explicit_raft = float(lowest_storey_z_mm)

    has_explicit_raft = any(_clause_adopts_raft(txt) for _, _, txt, _ in all_texts)
    has_explicit_non_raft = any(_clause_adopts_non_raft(txt) for _, _, txt, _ in all_texts)
    found_boxes: list[tuple[float, float, float, float]] = []
    has_raft_title = False
    if raw_frames:
        for x0, y0, x1, y1, _ in raw_frames:
            if (x1 - x0) > 180000.0 or (y1 - y0) > 180000.0:
                continue
            for tx, ty, t, _ in all_texts:
                if x0 <= tx <= x1 and y0 <= ty <= y1 and len(t) <= 32:
                    if any(k in t for k in ("基础平面", "基础布置", "承台")) or _is_raft_title(t):
                        found_boxes.append((x0, y0, x1, y1))
                        if _is_raft_title(t):
                            has_raft_title = True
                        break
    doc_is_raft = has_raft_title or (has_explicit_raft and not has_explicit_non_raft)

    # 通道 1：行内显式说明（优先匹配显式筏板面/基础底板面标高，其次普通基顶/板面标高）
    inline_hits: Counter = Counter()
    inline_raft: dict[float, bool] = {}
    for _, _, txt, _ in all_texts:
        if not txt or len(txt) > 240:
            continue
        matched_explicit_raft = False
        for raw_cl in re.split(r"[。；;\n]", txt):
            cl = _BOOK_TITLE_RE.sub("", raw_cl).strip()
            if not cl:
                continue
            if _RAFT_NEG_RE.search(cl) or _RAFT_LIST_RE.search(cl):
                continue
            m_rf = FOUND_Z_RAFT_TOP_RE.search(cl)
            if m_rf:
                zm = float(m_rf.group(1)) * 1000.0
                if z_min <= zm <= z_max_explicit_raft:
                    k = round(zm, 1)
                    inline_hits[k] += 1
                    matched_explicit_raft = True
                    m_span = m_rf.group(0)
                    if ("筏板" in m_span or "满堂" in m_span) or _clause_adopts_raft(cl) or doc_is_raft:
                        inline_raft[k] = True
        if matched_explicit_raft or len(txt) > 120:
            continue
        cl_clean = _BOOK_TITLE_RE.sub("", txt).strip()
        if not cl_clean:
            continue
        m = FOUND_Z_INLINE_RE.search(cl_clean)
        is_board = False
        if not m:
            m = FOUND_Z_BOARD_RE.search(cl_clean)
            is_board = True
        if m:
            zm = float(m.group(1)) * 1000.0
            if z_min <= zm <= z_max_default:
                k = round(zm, 1)
                inline_hits[k] += 1
                if _clause_adopts_raft(txt) or (is_board and doc_is_raft):
                    inline_raft[k] = True
    if inline_hits:
        val = float(inline_hits.most_common(1)[0][0])
        return val, bool(inline_raft.get(val, False))

    # 通道 2：CAD 填空下划线模板（标签文字同行右侧独立数值）
    blank_hits: list[tuple[float, float, bool]] = []
    for lx, ly, txt, _ in all_texts:
        if len(txt) > 100 or not FOUND_Z_LABEL_RE.search(txt):
            continue
        if "_" not in txt and "___" not in txt and " " not in txt:
            continue
        cl_lbl = _BOOK_TITLE_RE.sub("", txt)
        if _RAFT_NEG_RE.search(cl_lbl) or _RAFT_LIST_RE.search(cl_lbl):
            continue
        is_raft_lbl = _clause_adopts_raft(txt) or (
            ("筏板" in cl_lbl or "满堂" in cl_lbl or "基础底板" in cl_lbl) and doc_is_raft
        )
        z_hi_blank = z_max_explicit_raft if is_raft_lbl else z_max_default
        for vx, vy, vtxt, _ in all_texts:
            if abs(vy - ly) > 400.0:
                continue
            dx = vx - lx
            if dx < 0.0 or dx > 12000.0:
                continue
            mv = STANDALONE_NEG_M_RE.match(vtxt.strip())
            if mv:
                zm = float(mv.group(1)) * 1000.0
                if z_min <= zm <= z_hi_blank:
                    blank_hits.append((dx, round(zm, 1), is_raft_lbl))
    if blank_hits:
        blank_hits.sort(key=lambda t: t[0])
        return float(blank_hits[0][1]), bool(blank_hits[0][2])

    # 通道 3：显式筏板底标高 + 显式筏板厚度 -> 推导筏板顶标高（严禁使用 600 mm 兜底厚度捏造）
    doc_explicit_raft_thk = _extract_explicit_raft_thickness_mm(doc_struct, all_texts=all_texts)
    bot_top_hits: Counter = Counter()
    for _, _, txt, _ in all_texts:
        if not txt or len(txt) > 300:
            continue
        local_thk = _extract_explicit_raft_thickness_from_text(txt)
        for raw_cl in re.split(r"[。；;\n]", txt):
            cl = _BOOK_TITLE_RE.sub("", raw_cl).strip()
            if not cl:
                continue
            if _RAFT_NEG_RE.search(cl) or _RAFT_LIST_RE.search(cl):
                continue
            if any(pk in cl for pk in _LOCAL_PIT_EXCL_KWS):
                continue
            m_bot = FOUND_Z_RAFT_BOT_RE.search(cl)
            if not m_bot:
                continue
            clause_is_raft = ("筏板" in cl or "满堂" in cl) and not has_explicit_non_raft
            if not (doc_is_raft or clause_is_raft):
                continue
            thk = local_thk if local_thk is not None else doc_explicit_raft_thk
            if thk is None or not (250.0 <= thk <= 2500.0):
                continue
            z_bot = float(m_bot.group(1)) * 1000.0
            if z_bot >= float(lowest_storey_z_mm):
                continue
            z_top = z_bot + thk
            if z_min <= z_top <= z_max_raft:
                bot_top_hits[round(z_top, 1)] += 1
    if bot_top_hits:
        val = float(bot_top_hits.most_common(1)[0][0])
        return val, True

    # 通道 4：基础平面图内独立负标高众数
    z_max_ch4 = (
        z_max_raft
        if (doc_is_raft and (bool(found_boxes) or float(lowest_storey_z_mm) < -500.0))
        else z_max_default
    )
    neg_cnt: Counter = Counter()
    for tx, ty, txt, _ in all_texts:
        s = txt.strip()
        if not s.startswith("-"):
            continue
        mv = re.match(r"^(-\d+\.\d{2,3})$", s)
        if not mv:
            continue
        zm = float(mv.group(1)) * 1000.0
        if not (z_min <= zm <= z_max_ch4):
            continue
        if found_boxes and not any(x0 <= tx <= x1 and y0 <= ty <= y1 for x0, y0, x1, y1 in found_boxes):
            continue
        neg_cnt[round(zm, 1)] += 1
    if neg_cnt:
        val, cnt = neg_cnt.most_common(1)[0]
        if cnt >= 4:
            if len(val_hits := [
                z for z, c in neg_cnt.items()
                if c >= 2 and (val + 400.0) <= z <= (float(lowest_storey_z_mm) - 200.0)
            ]) and not doc_is_raft:
                return float(max(val_hits)), False
            return float(val), bool(doc_is_raft)
    return None, False


def extract_foundation_top_elevation_mm(
    doc_struct,
    lowest_storey_z_mm: float = 0.0,
    all_texts: list[tuple[float, float, str, str]] | None = None,
    raw_frames: list[tuple[float, float, float, float, str]] | None = None,
) -> float | None:
    """向后兼容封装：仅返回基础顶标高（mm）。"""
    z_mm, _ = extract_foundation_top_info(
        doc_struct, lowest_storey_z_mm=lowest_storey_z_mm, all_texts=all_texts, raw_frames=raw_frames
    )
    return z_mm


def extract_raft_thickness_mm(
    doc_struct,
    all_texts: list[tuple[float, float, str, str]] | None = None,
) -> float:
    """从结构说明文字中解析筏板厚度（250..2500 mm），兜底 600 mm。"""
    val = _extract_explicit_raft_thickness_mm(doc_struct, all_texts=all_texts)
    return float(val) if val is not None else 600.0


def _merge_same_row_titles(
    frame_texts: list[tuple[float, float, str]],
) -> list[str]:
    """将同一水平行（Y 差 ≤ 600 mm）且 X 相邻（≤ 10000 mm）的短标题片段合并为完整图名。"""
    row_cands = [
        (tx, ty, t)
        for tx, ty, t in frame_texts
        if 1 <= len(t) <= 36
        and not SCALE_ONLY_RE.match(t.strip())
        and not any(sk in t for sk in ("说明", "详见", "参见", "按", "示意", "大样", "节点", "图集", "楼梯", "梯板", "滑动支座", "踏步"))
    ]
    if not row_cands:
        return []
    row_cands.sort(key=lambda item: (item[1], item[0]))
    rows: list[list[tuple[float, float, str]]] = []
    for item in row_cands:
        if rows and abs(item[1] - rows[-1][0][1]) <= 600.0:
            rows[-1].append(item)
        else:
            rows.append([item])

    kw_tokens = ("平面", "梁", "柱", "板", "基础", "配筋", "基顶", "~", "～")
    elev_re = re.compile(r"-?\d+\.\d{2,3}\s*[mM米]?")
    merged_titles: list[str] = []
    for row in rows:
        row.sort(key=lambda item: item[0])
        chains: list[list[tuple[float, float, str]]] = []
        for item in row:
            if chains and (item[0] - chains[-1][-1][0]) <= 10000.0:
                chains[-1].append(item)
            else:
                chains.append([item])
        for ch in chains:
            if len(ch) < 2:
                continue
            has_kw = any(any(k in t for k in kw_tokens) or elev_re.search(t) for _, _, t in ch)
            if not has_kw:
                continue
            combined = " ".join(t.strip() for _, _, t in ch if t.strip())
            if _TITLE_STAMP_PREFIX_RE.match(combined):
                continue
            if len(combined) <= 64 and any(k in combined for k in ("平面", "梁", "柱", "板", "基础", "配筋")):
                merged_titles.append(combined)
    return merged_titles


def has_struct_fill_to_arch_note(doc_struct) -> bool:
    """检查结构图总说明是否显式声明‘结构标高与建筑不符’（回填轻质填料至建筑标高）。"""
    if doc_struct is None:
        return False
    for ent in doc_struct.modelspace().query("TEXT MTEXT"):
        txt = get_text_content(ent)
        if txt and "结构标高与建筑不符" in txt:
            return True
    return False


def extract_beam_struct_drop_mm(
    all_texts: list[tuple[float, float, str, str]],
    arch_storeys: list[dict],
) -> float:
    """
    通用检测结构楼面相对于建筑完成面的统一降标高（如 -100 mm）：
    仅当结构说明显式提及“结构基准楼面标高”，且 ≥2 个地上标准层存在 `z - 100 mm`
    的独立标高数值时返回 100.0；否则返回 0.0。
    """
    if not all_texts or not arch_storeys:
        return 0.0
    if any("结构标高与建筑不符" in txt for _, _, txt, _ in all_texts):
        return 0.0
    has_split_note = any(
        ("结构基准楼面标高Hs" in txt) or ("建筑图上未注明的标高均为结构标高" in txt)
        for _, _, txt, _ in all_texts
    )
    if not has_split_note:
        return 0.0
    interior_zs = [
        float(s["elevation_mm"])
        for s in arch_storeys
        if not s["storey_id"].startswith("B") and s["storey_id"] not in ("F1", "RF", "ATTIC")
    ]
    if not interior_zs:
        return 0.0
    num_re = re.compile(r"^(-?\d+\.\d{2,3})$")
    cnt: Counter = Counter()
    for _, _, txt, _ in all_texts:
        s = txt.strip()
        m = num_re.match(s)
        if m:
            cnt[round(float(m.group(1)) * 1000.0, 0)] += 1
    hit_storeys = sum(1 for z in interior_zs if cnt.get(round(z - 100.0, 0), 0) > 0)
    return 100.0 if hit_storeys >= 2 else 0.0


_SLAB_SCOPE_EXCL_KWS = (
    "管道井",
    "管井",
    "风井",
    "垫层",
    "平台板",
    "PTB",
    "PT1",
    "楼梯",
    "踏步",
    "空调板",
    "雨篷",
    "雨棚",
    "挑板",
    "女儿墙",
    "压顶",
    "空心板",
    "肋梁",
    "筏板",
)
_SLAB_SUBCLAUSE_EXCL_KWS = (
    "找平层",
    "保护层",
    "面层",
)
_SLAB_EXCL_CLAUSE_KWS = _SLAB_SCOPE_EXCL_KWS + _SLAB_SUBCLAUSE_EXCL_KWS
_SUBLAYER_THK_STRIP_RE = re.compile(
    r"(?:叠合层|现浇层|预制层|预制厚度|预制板厚|上翼缘(?:现浇层)?|下翼缘(?:现浇层)?|翼缘(?:现浇层)?)"
    r"[^\d,，。；;\n]{0,8}(?:[hH]\s*=\s*|厚(?:度)?(?:均为|为|[:：=])?\s*)\d+(?:\.\d+)?\s*(?:mm|MM)?"
)
_EXPLICIT_DEFAULT_SLAB_RES = (
    re.compile(
        r"未注明(?:的)?(?:楼板|现浇(?:楼)?板|叠合板|板)(?:厚|厚度)?(?:均为(?:叠合板|现浇板)[，,]?)?"
        r"(?:其)?(?:板厚|厚度)?(?:均为|为|[:：=])?\s*(?:[hH]\s*=\s*)?(\d{2,3})\s*(?:mm|MM)?"
    ),
    re.compile(
        r"(?:楼板|现浇(?:楼)?板|叠合板)(?:的)?(?:板厚|厚度)(?:均为|为|[:：=])\s*(?:[hH]\s*=\s*)?(\d{2,3})\s*(?:mm|MM)?"
    ),
    re.compile(
        r"其板厚(?:均为|为|[:：=])\s*(?:[hH]\s*=\s*)?(\d{2,3})\s*(?:mm|MM)?"
    ),
    re.compile(
        r"叠合板(?:板厚|厚度)(?:均为|为|[:：=])?\s*(?:[hH]\s*=\s*)?(\d{2,3})\s*(?:mm|MM)?"
    ),
)
_ROOF_DEFAULT_SLAB_RE = re.compile(
    r"(?:未注明(?:的)?)?屋面板(?:板厚|厚度)(?:均为|为|[:：=])\s*(?:[hH]\s*=\s*)?(\d{2,3})\s*(?:mm|MM)?"
)
_FALLBACK_SLAB_THK_RE = re.compile(
    r"(?<![梁柱墙基台层缘面垫护])(?:板厚(?:均为|为|[:：=])?|[hH]\s*=)\s*(\d{2,3})\s*(?:mm|MM)?\b"
)
_HOLLOW_SHADED_RE = re.compile(
    r"阴影(?:区域|部分)?[^\n。；;]{0,24}?空心板(?:厚|厚度)(?:均为|为|[:：=])?\s*(\d{3,4})\s*(?:mm|MM)?"
)
_HOLLOW_DEFAULT_RE = re.compile(
    r"(?:其余部分|非阴影(?:区域|部分)|除注明外|未注明)[^\n。；;]{0,24}?空心板(?:厚|厚度)(?:均为|为|[:：=])?\s*(\d{3,4})\s*(?:mm|MM)?"
)
_HOLLOW_GENERIC_RE = re.compile(
    r"空心板(?:厚|厚度)(?:均为|为|[:：=])?\s*(\d{3,4})\s*(?:mm|MM)?"
)
_FINISH_DIFF_LOW_RE = re.compile(
    r"(?:结构(?:板顶|楼面|板面|顶)?标高)[^\n。；;]{0,18}?(?:较|比)[^\n。；;]{0,12}?(?:建筑(?:完成面|面层|楼面|标高))[^\n。；;]{0,8}?低\s*(\d+(?:\.\d+)?)\s*(mm|MM|m|M|米|毫米)?"
)
_FINISH_DIFF_EQ_RE = re.compile(
    r"(?:结构(?:板顶|楼面|板面|顶)?标高)\s*[=＝为]\s*(?:建筑(?:完成面|面层|楼面)?标高?)\s*[-－减]\s*(\d+(?:\.\d+)?)\s*(mm|MM|m|M|米|毫米)?"
)
_FINISH_DIFF_DIRECT_RE = re.compile(
    r"建筑(?:装修)?面层(?:厚|厚度)(?:均为|为|按|取)?\s*(\d+(?:\.\d+)?)\s*(mm|MM|m|M|米|毫米)"
)
_NEW_CLAUSE_START_RE = re.compile(r"^\d+\s*[.．、)）]")
_LEGEND_QUOTED_SLAB_RE = re.compile(
    r"图中用\s*[“\"「『]\s*[”\"」』]\s*标出的(?:为)?(?:楼板|屋面板|板)"
)
_SHADED_DROP_MM_RE = re.compile(
    r"阴影(?:区域|部分|范围|处)?(?:的)?(?:楼板|屋面板|板)?(?:板面|板顶)?(?:结构)?(?:标高)?(?:下降|降板|降|低)\s*(\d{2,3})\s*(?:mm|MM)?"
)
_SHADED_DROP_M_RE = re.compile(
    r"阴影(?:区域|部分|范围|处)?(?:的)?(?:楼板|屋面板|板)?(?:板面|板顶)?(?:结构)?(?:标高)?(?:下降|降板|降|低|为\s*[Hh][sS]?\s*[-－])\s*(0\.\d{2,3})\s*(?:m|M|米)?"
)
_LEGEND_HS_DROP_M_RE = re.compile(
    r"(?:板顶|板面|楼板)?(?:结构)?标高(?:均为|为|[:：=])?\s*[Hh][sS]?\s*[-－]\s*(0\.\d{2,3})\s*(?:m|M|米)?"
)
_LEGEND_LOCAL_THK_RE = re.compile(
    r"(?:板厚|厚度)(?:均为|为|[:：=])?\s*(?:[hH]\s*=\s*)?(\d{2,3})\s*(?:mm|MM)?"
)
_STANDALONE_STACK_ELEV_RE = re.compile(r"^\s*([+-]?\d+\.\d{2,3})\s*[mM米]?\s*$")


def _stitch_same_line_texts_with_handles(
    texts_with_xy: list[tuple],
    y_tol_mm: float = 80.0,
    max_dx_mm: float = 6500.0,
) -> list[tuple[str, float, float, list[str]]]:
    """将同一水平基线（|dy| <= y_tol_mm）上从左到右相邻拆分的文字片段拼接为完整句，保留全部原始 DXF 句柄。"""
    items: list[tuple[float, float, str, str | None]] = []
    for entry in texts_with_xy:
        if len(entry) >= 4:
            raw_txt, x, y, handle = entry[0], entry[1], entry[2], entry[3]
        else:
            raw_txt, x, y, handle = entry[0], entry[1], entry[2], None
        s = decode_dxf_escapes(str(raw_txt or "")).replace("\r", " ").replace("\n", " ").strip()
        if not s:
            continue
        h_s = str(handle).strip() if handle else None
        items.append((float(x), float(y), s, h_s))
    if not items:
        return []

    items.sort(key=lambda it: (it[1], it[0]))
    rows: list[list[tuple[float, float, str, str | None]]] = []
    for it in items:
        if rows and abs(it[1] - rows[-1][0][1]) <= y_tol_mm:
            rows[-1].append(it)
        else:
            rows.append([it])

    stitched: list[tuple[str, float, float, list[str]]] = []
    for row in rows:
        row.sort(key=lambda it: it[0])
        cur_x, cur_y, cur_txt, h0 = row[0]
        cur_hs: list[str] = [h0] if h0 else []
        prev_x = cur_x
        for nx, ny, ntxt, nh in row[1:]:
            dx = nx - prev_x
            prev_ends_sent = cur_txt.endswith(("。", ";", "；"))
            if (
                0.0 <= dx <= max_dx_mm
                and len(cur_txt) + len(ntxt) <= 240
                and not (prev_ends_sent and _NEW_CLAUSE_START_RE.match(ntxt))
            ):
                cur_txt = cur_txt + ntxt
                if nh and nh not in cur_hs:
                    cur_hs.append(nh)
                prev_x = nx
            else:
                stitched.append((cur_txt, cur_x, cur_y, cur_hs))
                cur_x, cur_y, cur_txt = nx, ny, ntxt
                cur_hs = [nh] if nh else []
                prev_x = nx
        stitched.append((cur_txt, cur_x, cur_y, cur_hs))
    return stitched


def _stitch_same_line_texts(
    texts_with_xy: list[tuple],
    y_tol_mm: float = 80.0,
    max_dx_mm: float = 6500.0,
) -> list[tuple[str, float, float]]:
    """兼容封装：将同一水平基线上从左到右相邻拆分的文字片段拼接为完整句。"""
    return [
        (txt, x, y)
        for txt, x, y, _ in _stitch_same_line_texts_with_handles(
            texts_with_xy, y_tol_mm=y_tol_mm, max_dx_mm=max_dx_mm
        )
    ]


def _to_finish_diff_mm(val_str: str, unit_str: str | None) -> float | None:
    try:
        v = float(val_str)
    except Exception:
        return None
    u = (unit_str or "").strip()
    if u in ("m", "M", "米"):
        mm = v * 1000.0
    elif u in ("mm", "MM", "毫米"):
        mm = v
    else:
        mm = v * 1000.0 if (0.005 <= v < 1.0) else v
    if 10.0 <= mm <= 300.0:
        return round(mm, 2)
    return None


def parse_slab_thickness_specs(texts_with_xy: list[tuple]) -> dict:
    """
    通用解析结构图楼板厚度与图例/阴影降板规范：
    1. 水平同行碎片拼接（保留全部原始 DXF 句柄，兼容 `注：楼板厚度均为` + `100mm` + `，阴影部分的楼板标高降` + `40mm` + `。`）；
    2. 叠合板总厚优先（排除叠合层/现浇层/翼缘分层厚度，排除管道井/垫层等非楼板条款）；
    3. 严格区分全局主默认板厚 `primary_default_thickness_mm` 与局部 `h=...` 兜底厚，杜绝图例局部加厚（如 `图中用“  ”标出的楼板，板厚200mm`）污染整层默认板厚；
    4. 解析阴影降板规则 `shaded_drop_mm` 与引号内嵌图例规则 `legend_quoted_rules`（降板 / 局部加厚 / 留洞）；
    5. 空心板阴影区厚度与建筑完成面高差 `arch_struct_finish_diff_mm` 独立字段输出。
    """
    stitched_lines = _stitch_same_line_texts_with_handles(texts_with_xy)
    primary_default_cnt: Counter = Counter()
    roof_default_cnt: Counter = Counter()
    fallback_default_cnt: Counter = Counter()
    hollow_default_cnt: Counter = Counter()
    hollow_shaded_cnt: Counter = Counter()
    finish_diff_cnt: Counter = Counter()
    shaded_drop_cnt: Counter = Counter()
    shaded_drop_handles: list[str] = []
    shaded_drop_text: str | None = None
    legend_quoted_rules: list[dict] = []
    evidence: list[dict] = []

    for line_txt, lx, ly, l_handles in stitched_lines:
        clauses = [c.strip() for c in re.split(r"[。；;]", line_txt) if c.strip()]
        if not clauses:
            continue
        for clause in clauses:
            # 0a. 引号内嵌图例规则（如 `图中用“  ”标出的楼板，板顶标高为Hs-0.10` / `板厚200mm` / `永久留洞`）
            if _LEGEND_QUOTED_SLAB_RE.search(clause):
                m_hs_drop = _LEGEND_HS_DROP_M_RE.search(clause)
                m_lthk = _LEGEND_LOCAL_THK_RE.search(clause)
                if m_hs_drop:
                    dv = round(float(m_hs_drop.group(1)) * 1000.0, 2)
                    if 20.0 <= dv <= 1000.0:
                        legend_quoted_rules.append({
                            "kind": "drop_offset",
                            "drop_mm": dv,
                            "surface_role": "STRUCTURAL_TOP",
                            "x": round(lx, 1),
                            "y": round(ly, 1),
                            "text": clause[:140],
                            "handles": list(l_handles),
                        })
                        evidence.append({"kind": "legend_drop_offset", "value_mm": dv, "text": clause[:120], "x": round(lx, 1), "y": round(ly, 1), "handles": list(l_handles)})
                elif m_lthk:
                    tv = round(float(m_lthk.group(1)), 2)
                    if 80.0 <= tv <= 500.0:
                        legend_quoted_rules.append({
                            "kind": "local_thickness",
                            "thickness_mm": tv,
                            "surface_role": "LOCAL_THICKNESS",
                            "x": round(lx, 1),
                            "y": round(ly, 1),
                            "text": clause[:140],
                            "handles": list(l_handles),
                        })
                        evidence.append({"kind": "legend_local_thickness", "value_mm": tv, "text": clause[:120], "x": round(lx, 1), "y": round(ly, 1), "handles": list(l_handles)})
                elif "留洞" in clause:
                    legend_quoted_rules.append({
                        "kind": "void",
                        "surface_role": "VOID",
                        "x": round(lx, 1),
                        "y": round(ly, 1),
                        "text": clause[:140],
                        "handles": list(l_handles),
                    })
                # 局部图例说明绝不参与整层默认板厚统计
                continue

            # 0b. 阴影部分楼板降板规则（如 `阴影部分的楼板标高降40mm`）
            if "阴影" in clause and "空心板" not in clause:
                sd_val: float | None = None
                m_sdm = _SHADED_DROP_M_RE.search(clause)
                if m_sdm:
                    v = round(float(m_sdm.group(1)) * 1000.0, 2)
                    if 15.0 <= v <= 1000.0:
                        sd_val = v
                if sd_val is None:
                    m_sd = _SHADED_DROP_MM_RE.search(clause)
                    if m_sd:
                        v = round(float(m_sd.group(1)), 2)
                        if 15.0 <= v <= 1000.0:
                            sd_val = v
                if sd_val is not None:
                    shaded_drop_cnt[sd_val] += 1
                    for h in l_handles:
                        if h not in shaded_drop_handles:
                            shaded_drop_handles.append(h)
                    if shaded_drop_text is None:
                        shaded_drop_text = clause[:140]
                    evidence.append({"kind": "shaded_drop_offset", "value_mm": sd_val, "text": clause[:120], "x": round(lx, 1), "y": round(ly, 1), "handles": list(l_handles)})

            # 1. 空心板厚度（阴影区 vs 其余/默认区）
            if "空心板" in clause:
                m_hs = _HOLLOW_SHADED_RE.search(clause)
                if m_hs:
                    v = float(m_hs.group(1))
                    if 150.0 <= v <= 1200.0:
                        hollow_shaded_cnt[v] += 1
                        evidence.append({"kind": "hollow_shaded", "value_mm": v, "text": clause[:120], "x": round(lx, 1), "y": round(ly, 1)})
                m_hd = _HOLLOW_DEFAULT_RE.search(clause)
                if m_hd:
                    v = float(m_hd.group(1))
                    if 150.0 <= v <= 1200.0:
                        hollow_default_cnt[v] += 1
                        evidence.append({"kind": "hollow_default", "value_mm": v, "text": clause[:120], "x": round(lx, 1), "y": round(ly, 1)})
                elif not m_hs and "阴影" not in clause:
                    m_hg = _HOLLOW_GENERIC_RE.search(clause)
                    if m_hg:
                        v = float(m_hg.group(1))
                        if 150.0 <= v <= 1200.0:
                            hollow_default_cnt[v] += 1
                            evidence.append({"kind": "hollow_default", "value_mm": v, "text": clause[:120], "x": round(lx, 1), "y": round(ly, 1)})

            # 2. 建筑完成面与结构板顶高差（arch_struct_finish_diff_mm）
            diff_val: float | None = None
            m_d1 = _FINISH_DIFF_LOW_RE.search(clause)
            if m_d1:
                diff_val = _to_finish_diff_mm(m_d1.group(1), m_d1.group(2))
            if diff_val is None:
                m_d2 = _FINISH_DIFF_EQ_RE.search(clause)
                if m_d2:
                    diff_val = _to_finish_diff_mm(m_d2.group(1), m_d2.group(2))
            if diff_val is None and not any(sk in clause for sk in ("以上", "以下", "以内", "回填", "钢丝网", "砂浆", "保护层", "垫层")):
                m_d3 = _FINISH_DIFF_DIRECT_RE.search(clause)
                if m_d3:
                    diff_val = _to_finish_diff_mm(m_d3.group(1), m_d3.group(2))
            if diff_val is not None:
                finish_diff_cnt[diff_val] += 1
                evidence.append({"kind": "arch_struct_finish_diff", "value_mm": diff_val, "text": clause[:120], "x": round(lx, 1), "y": round(ly, 1)})

            # 3. 常规/叠合楼板默认总板厚（整句排除管道井/垫层/楼梯/空心板等作用域条款；
            #    按逗号分句剔除面层/保护层/找平层与阴影局部降板子句，避免误污染整层默认厚）
            if any(ek in clause for ek in _SLAB_SCOPE_EXCL_KWS):
                continue
            kept_subs = [
                sc.strip()
                for sc in re.split(r"[，,]", clause)
                if sc.strip()
                and not any(sk in sc for sk in _SLAB_SUBCLAUSE_EXCL_KWS)
                and "阴影" not in sc
            ]
            if not kept_subs:
                continue
            cleaned = _SUBLAYER_THK_STRIP_RE.sub("", "，".join(kept_subs))
            if not cleaned:
                continue

            m_roof = _ROOF_DEFAULT_SLAB_RE.search(cleaned)
            if m_roof:
                rv = float(m_roof.group(1))
                if 80.0 <= rv <= 250.0:
                    roof_default_cnt[rv] += 1
                    evidence.append({"kind": "roof_default", "value_mm": rv, "text": clause[:120], "x": round(lx, 1), "y": round(ly, 1)})
                    continue

            matched_primary = False
            for pat in _EXPLICIT_DEFAULT_SLAB_RES:
                for m_p in pat.finditer(cleaned):
                    pv = float(m_p.group(1))
                    if 80.0 <= pv <= 250.0:
                        primary_default_cnt[pv] += 1
                        matched_primary = True
                        evidence.append({"kind": "default", "value_mm": pv, "text": clause[:120], "x": round(lx, 1), "y": round(ly, 1)})
                if matched_primary:
                    break
            if not matched_primary:
                for m_fb in _FALLBACK_SLAB_THK_RE.finditer(cleaned):
                    fv = float(m_fb.group(1))
                    if 80.0 <= fv <= 250.0:
                        fallback_default_cnt[fv] += 1
                        evidence.append({"kind": "default_fallback", "value_mm": fv, "text": clause[:120], "x": round(lx, 1), "y": round(ly, 1)})

    primary_default_thk: float | None = (
        float(primary_default_cnt.most_common(1)[0][0]) if primary_default_cnt else None
    )
    roof_default_thk: float | None = (
        float(roof_default_cnt.most_common(1)[0][0]) if roof_default_cnt else None
    )
    default_thk: float | None = None
    if primary_default_thk is not None:
        default_thk = primary_default_thk
    elif roof_default_thk is not None:
        default_thk = roof_default_thk
    elif fallback_default_cnt:
        default_thk = float(fallback_default_cnt.most_common(1)[0][0])

    return {
        "default_thickness_mm": default_thk,
        "primary_default_thickness_mm": primary_default_thk,
        "roof_default_thickness_mm": roof_default_thk,
        "hollow_default_mm": float(hollow_default_cnt.most_common(1)[0][0]) if hollow_default_cnt else None,
        "hollow_shaded_mm": float(hollow_shaded_cnt.most_common(1)[0][0]) if hollow_shaded_cnt else None,
        "arch_struct_finish_diff_mm": float(finish_diff_cnt.most_common(1)[0][0]) if finish_diff_cnt else None,
        "shaded_drop_mm": float(shaded_drop_cnt.most_common(1)[0][0]) if shaded_drop_cnt else None,
        "shaded_drop_handles": shaded_drop_handles,
        "shaded_drop_text": shaded_drop_text,
        "legend_quoted_rules": legend_quoted_rules,
        "evidence": evidence,
    }


def _resolve_stacked_storey_elev_column(
    in_frame_texts: list[tuple[float, float, str]],
    arch_storeys: list[dict],
) -> tuple[list[str], dict[str, float]]:
    """
    针对“标准层楼板结构平面图”等标题不含具体层号、但在图名旁竖排罗列多楼层结构板面标高
    （如 `24.550 / 20.650 / 16.750 / 12.850 / 8.950`）的图纸，自动聚簇竖向标高列并与建筑楼层 1:1 匹配。
    仅当同一竖列（|dx| <= 700 mm）含 >= 2 个单调不同标高、且每个标高唯一落入对应楼层结构合理带
    （`arch_z - 250 <= z <= arch_z + 20 mm`）时返回映射，绝不臆猜。
    """
    if not in_frame_texts or not arch_storeys:
        return [], {}
    cands: list[tuple[float, float, float]] = []
    for tx, ty, txt in in_frame_texts:
        m = _STANDALONE_STACK_ELEV_RE.match(str(txt or ""))
        if not m:
            continue
        z_mm = round(float(m.group(1)) * 1000.0, 2)
        if not (-20000.0 <= z_mm <= 150000.0):
            continue
        cands.append((float(tx), float(ty), z_mm))
    if len(cands) < 2:
        return [], {}

    # 按 X 聚簇竖列（|dx| <= 700 mm）
    cands.sort(key=lambda it: (it[0], it[1]))
    cols: list[list[tuple[float, float, float]]] = []
    for it in cands:
        if cols and abs(it[0] - cols[-1][0][0]) <= 700.0:
            cols[-1].append(it)
        else:
            cols.append([it])

    best_sids: list[str] = []
    best_ev_map: dict[str, float] = {}
    for col in cols:
        if len(col) < 2:
            continue
        col.sort(key=lambda it: it[1])
        # 将连续竖向间距 250..2500 mm 的行切分为独立竖排标高组
        runs: list[list[tuple[float, float, float]]] = [[col[0]]]
        for item in col[1:]:
            dy = item[1] - runs[-1][-1][1]
            if 250.0 <= dy <= 2500.0:
                runs[-1].append(item)
            else:
                runs.append([item])
        for run in runs:
            if len(run) < 2:
                continue
            zs = [it[2] for it in run]
            # 必须严格单调（自下而上递增或递减）
            inc = all(zs[i + 1] > zs[i] + 500.0 for i in range(len(zs) - 1))
            dec = all(zs[i + 1] < zs[i] - 500.0 for i in range(len(zs) - 1))
            if not (inc or dec):
                continue
            matched_sids: list[str] = []
            ev_map: dict[str, float] = {}
            valid_all = True
            for z_mm in sorted(zs):
                sid = _match_nearest_storey(z_mm, arch_storeys, tol_mm=250.0, strict_unambiguous_above_mm=150.0)
                if not sid:
                    valid_all = False
                    break
                st_arch_z = next((float(s["elevation_mm"]) for s in arch_storeys if s["storey_id"] == sid), None)
                if st_arch_z is None or z_mm > st_arch_z + 20.0:
                    valid_all = False
                    break
                if sid in ev_map:
                    valid_all = False
                    break
                matched_sids.append(sid)
                ev_map[sid] = float(z_mm)
            if valid_all and len(matched_sids) > len(best_sids):
                best_sids = matched_sids
                best_ev_map = ev_map
    return best_sids, best_ev_map


def _collect_doc_slab_spec_texts(
    doc_struct,
    all_texts: list[tuple[float, float, str, str]] | None = None,
) -> list[tuple[str, float, float]]:
    """
    收集模型空间与被引用说明块中的文字 `(text, x, y)` 供板厚规范解析。

    每个块定义先在其独立块局部坐标系内执行水平同行拼接（不预先丢弃 `120mm` 等纯数值碎片），
    再将拼接后的有效条款放入隔离坐标槽，严禁与模型空间 `(0, 0)` 坐标混拼。
    """
    out: list[tuple[str, float, float]] = []
    if all_texts is not None:
        out.extend((txt, tx, ty) for tx, ty, txt, _ in all_texts if txt)
    elif doc_struct is not None:
        for ent in doc_struct.modelspace().query("TEXT MTEXT"):
            txt = get_text_content(ent)
            if txt:
                tx, ty = get_text_anchor_xy(ent)
                out.append((txt, tx, ty))
    if doc_struct is None:
        return out

    # 计算隔离 Y 槽起点（远低于全部模型空间文字，避免与模型空间或其它块误拼）
    min_y = min((y for _, _, y in out), default=0.0)
    iso_y = min(min_y - 1_000_000.0, -1_000_000.0)
    slot_idx = 0

    ref_blk_names: set[str] = set()
    for ins in doc_struct.modelspace().query("INSERT"):
        bn = str(ins.dxf.get("name", "") or "")
        if bn and not bn.startswith("*"):
            ref_blk_names.add(bn)
    spec_kws = ("板厚", "楼板", "屋面板", "叠合板", "空心板", "面层", "结构标高", "建筑标高", "未注明")
    for bn in sorted(ref_blk_names):
        try:
            blk = doc_struct.blocks.get(bn)
        except Exception:
            continue
        if blk is None:
            continue
        blk_raw: list[tuple[str, float, float]] = []
        has_kw = False
        for ent in blk:
            if ent.dxftype() not in ("TEXT", "MTEXT"):
                continue
            txt = get_text_content(ent)
            if not txt:
                continue
            tx, ty = get_text_anchor_xy(ent)
            blk_raw.append((txt, tx, ty))
            if not has_kw and any(k in txt for k in spec_kws):
                has_kw = True
        if not has_kw or not blk_raw:
            continue
        for line_txt, _, _ in _stitch_same_line_texts(blk_raw):
            if any(k in line_txt for k in spec_kws):
                slot_idx += 1
                out.append((line_txt, 0.0, iso_y - slot_idx * 1000.0))
    return out


_PARAPET_PEDESTAL_TITLE_RE = re.compile(
    r"(?:女儿墙梁柱|女儿墙框柱|女儿墙构造柱|女儿墙结构平面|女儿墙压顶|空调机组基座|设备基座支撑柱|屋面构架柱)"
)
_MAIN_STOREY_PLAN_TITLE_RE = re.compile(
    r"(?:柱配筋平面图|竖向构件平面布置图|基础平面|基础布置|桩基础|独立基础|承台"
    r"|(?:首|[一二三四五六七八九十\d]+|标准|屋面|小屋面|大屋面|楼梯屋面|机房|闷顶|地下|负[一二三\d]+)层?(?:结构)?(?:梁|柱|板|平面|配筋|平法)"
    r"|-?\d+\.\d{2,3}\s*[mM米]?(?:[~～至\-]-?\d+\.\d{2,3}\s*[mM米]?)?\s*(?:处)?(?:结构)?(?:梁|系梁|柱|楼板|屋面板|板|平面)"
    r"|标高\s*-?\d+\.\d{2,3}[^\n]{0,16}(?:结构平面|梁结构|柱配筋|柱结构|平面图))"
)
_CLAUSE_NUM_PREFIX_RE = re.compile(r"^\s*(?:\(\d+\)|（\d+）|\d+\s*[.．)）]\s*|注\s*[:：]\s*)")
_AXIS_COL_TOP_OVERRIDE_RE = re.compile(
    r"([A-Za-z0-9/]+(?:\s*[、,，~～\-—至到]\s*[A-Za-z0-9/]+)*)"
    r"\s*轴线?\s*(?:上的?|处)?\s*柱顶标高\s*(?:均为|为|至|[:：=])?\s*(-?\d+\.\d{2,3})\s*[mM米]?"
)
_ZONE_BEAM_ELEV_OVERRIDE_RE = re.compile(
    r"([A-Za-z0-9/]+)\s*[~～至\-—到]\s*([A-Za-z0-9/]+)\s*轴(?:线)?范围[^0-9\n。；;]{0,16}?"
    r"梁顶标高\s*(?:均为|为|[:：=])?\s*(-?\d+\.\d{2,3})\s*[mM米]?"
)
_UPPER_ROOF_SUBTITLE_RE = re.compile(
    r"(?:小屋面|楼梯屋面|机房屋面|出屋面|水箱间屋面|电梯机房屋面|塔楼屋面)"
)
_UPPER_ROOF_ELEV_RE = re.compile(
    r"(?:[Hh]\s*[=＝]\s*|标高\s*(?:均为|为|[:：=])?\s*)(-?\d+\.\d{2,3})\s*[mM米]?"
)


def _is_parapet_or_pedestal_only_plan(role_titles: list[str], primary_title: str) -> bool:
    """
    判定图纸是否仅为女儿墙梁柱/框柱/构造柱或屋面空调机组基座支撑柱专用图。
    若图纸同时具备明确主楼层/屋面/基础结构平面图主标题（如“标高18.600结构平面图”附带女儿墙构造柱说明），
    则严禁误排。
    """
    short_titles = [
        str(t).strip()
        for t in (role_titles or [])
        if str(t).strip() and len(str(t).strip()) <= 44 and not _is_construction_note(str(t))
    ]
    if any(
        _MAIN_STOREY_PLAN_TITLE_RE.search(t) and not _PARAPET_PEDESTAL_TITLE_RE.search(t)
        for t in short_titles
    ):
        return False
    p_clean = str(primary_title or "").strip()
    if p_clean and _PARAPET_PEDESTAL_TITLE_RE.search(p_clean):
        return True
    return any(_PARAPET_PEDESTAL_TITLE_RE.search(t) for t in short_titles[:3])


def extract_axis_column_top_overrides(
    texts_with_xy: list[tuple[str, float, float]],
    extra_texts: list[str] | None = None,
) -> list[dict]:
    """
    从柱图说明文字解析按轴线指定的柱顶标高覆写规则（例如 `4.3、4、5、6、7轴线柱顶标高为20.400。`）：
    - 自动剥离句首条款编号（如 `4.`、`(4)`、`注：`），绝不误吞 `3、4、5` 的首轴号 `3`；
    - 支持逗号/顿号离散轴列表及 `~`/`-`/`至` 轴线区间表达。
    """
    candidates: list[str] = [txt for txt, _, _ in _stitch_same_line_texts(texts_with_xy, y_tol_mm=150.0, max_dx_mm=8000.0)]
    candidates.extend(str(txt) for txt, _, _ in texts_with_xy if txt)
    if extra_texts:
        candidates.extend(str(t) for t in extra_texts if t)

    overrides: list[dict] = []
    seen: set[tuple[tuple[str, ...], tuple[tuple[str, str], ...], float]] = set()
    for raw in candidates:
        if "柱顶标高" not in raw or "轴" not in raw:
            continue
        for seg in re.split(r"[。；;\n]+", raw):
            cl = seg.strip()
            if not cl or "柱顶标高" not in cl or "轴" not in cl:
                continue
            # 重复剥离前导条款编号（如 "4." 或 "注："），不剥离顿号避免吃掉首轴号
            stripped = cl
            for _ in range(2):
                nxt = _CLAUSE_NUM_PREFIX_RE.sub("", stripped, count=1).strip()
                if nxt == stripped:
                    break
                stripped = nxt
            for m in _AXIS_COL_TOP_OVERRIDE_RE.finditer(stripped):
                axis_spec = m.group(1).strip()
                z_mm = round(float(m.group(2)) * 1000.0, 2)
                if not (-10000.0 <= z_mm <= 200000.0):
                    continue
                axes: list[str] = []
                axis_ranges: list[list[str]] = []
                for part in re.split(r"[、,，]+", axis_spec):
                    tok = part.strip()
                    if not tok:
                        continue
                    rng_parts = re.split(r"[~～\-—至到]", tok, maxsplit=1)
                    if len(rng_parts) == 2 and rng_parts[0].strip() and rng_parts[1].strip():
                        a0 = rng_parts[0].strip().upper()
                        a1 = rng_parts[1].strip().upper()
                        axis_ranges.append([a0, a1])
                        if a0 not in axes:
                            axes.append(a0)
                        if a1 not in axes:
                            axes.append(a1)
                    else:
                        a = tok.upper()
                        if a not in axes:
                            axes.append(a)
                if not axes and not axis_ranges:
                    continue
                sig = (tuple(axes), tuple((r[0], r[1]) for r in axis_ranges), round(z_mm, 1))
                if sig in seen:
                    continue
                seen.add(sig)
                overrides.append({
                    "axes": axes,
                    "axis_ranges": axis_ranges,
                    "z_top_mm": z_mm,
                    "raw_text": stripped[:120],
                })
    return overrides


def extract_zone_beam_elev_overrides(
    texts_with_xy: list[tuple[str, float, float]],
    extra_texts: list[str] | None = None,
) -> list[dict]:
    """
    从梁图说明文字解析按轴线范围指定的梁顶标高覆写规则（例如 `E ~ G 轴范围的梁顶标高为 9.55m`）。
    自动先做水平同行文字拼接，兼容 CAD 将轴号、波浪号、说明与数值拆成多个独立 TEXT 的情况。
    """
    candidates: list[str] = [txt for txt, _, _ in _stitch_same_line_texts(texts_with_xy, y_tol_mm=150.0, max_dx_mm=8000.0)]
    candidates.extend(str(txt) for txt, _, _ in texts_with_xy if txt)
    if extra_texts:
        candidates.extend(str(t) for t in extra_texts if t)

    overrides: list[dict] = []
    seen: set[tuple[str, str, float]] = set()
    for raw in candidates:
        if "梁顶标高" not in raw or "轴" not in raw:
            continue
        for m in _ZONE_BEAM_ELEV_OVERRIDE_RE.finditer(raw):
            a_start = m.group(1).strip().upper()
            a_end = m.group(2).strip().upper()
            z_mm = round(float(m.group(3)) * 1000.0, 2)
            if not a_start or not a_end or not (-10000.0 <= z_mm <= 200000.0):
                continue
            sig = (a_start, a_end, round(z_mm, 1))
            if sig in seen:
                continue
            seen.add(sig)
            overrides.append({
                "axis_start": a_start,
                "axis_end": a_end,
                "z_top_mm": z_mm,
                "raw_text": m.group(0)[:120],
            })
    return overrides


def _extract_col_centroids_in_bbox(
    col_entities: list,
    bbox_mm: tuple[float, float, float, float] | list[float],
) -> list[tuple[float, float]]:
    """
    在给定局部窗口内提取柱截面形心（支持闭合 LWPOLYLINE、SOLID 与散 LINE 自动闭合 polygonize）。
    用于无轴号气泡的共框小屋面/楼梯屋面子图刚体平移配准。
    """
    x0, y0, x1, y1 = float(bbox_mm[0]), float(bbox_mm[1]), float(bbox_mm[2]), float(bbox_mm[3])
    raw_polys: list[Polygon] = []
    loose_lines: list[LineString] = []

    def _ok_col_poly(pg: Polygon) -> bool:
        if pg is None or pg.is_empty or not pg.is_valid or pg.area < 30000.0 or pg.area > 2500000.0:
            return False
        mrr = pg.minimum_rotated_rectangle
        if mrr is None or not mrr.is_valid or mrr.area <= 0.0:
            return False
        if (pg.area / mrr.area) < 0.65:
            return False
        coords = list(mrr.exterior.coords)
        if len(coords) < 5:
            return False
        e1 = math.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
        e2 = math.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
        short_s, long_s = min(e1, e2), max(e1, e2)
        return short_s >= 180.0 and long_s <= 1800.0 and (long_s / short_s) <= 3.5

    for ent in col_entities:
        et = ent.dxftype()
        if et == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in ent.get_points()]
            if len(pts) < 2:
                continue
            mx = sum(p[0] for p in pts) / len(pts)
            my = sum(p[1] for p in pts) / len(pts)
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            if ent.closed and len(pts) >= 4:
                pg = Polygon(pts)
                if _ok_col_poly(pg):
                    raw_polys.append(pg)
            else:
                for a, b in zip(pts, pts[1:]):
                    if math.hypot(b[0] - a[0], b[1] - a[1]) >= 100.0:
                        loose_lines.append(LineString([a, b]))
        elif et == "LINE":
            s, t = ent.dxf.start, ent.dxf.end
            mx, my = (float(s.x) + float(t.x)) * 0.5, (float(s.y) + float(t.y)) * 0.5
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            if math.hypot(float(t.x) - float(s.x), float(t.y) - float(s.y)) >= 100.0:
                loose_lines.append(LineString([(float(s.x), float(s.y)), (float(t.x), float(t.y))]))
        elif et == "SOLID":
            try:
                pts = [(float(p.x), float(p.y)) for p in (ent.dxf.vtx0, ent.dxf.vtx1, ent.dxf.vtx2, ent.dxf.vtx3)]
                mx = sum(p[0] for p in pts) / 4.0
                my = sum(p[1] for p in pts) / 4.0
                if not (x0 <= mx <= x1 and y0 <= my <= y1):
                    continue
                pg = Polygon(pts)
                if not _ok_col_poly(pg):
                    pg = Polygon([pts[0], pts[1], pts[3], pts[2]])
                if _ok_col_poly(pg):
                    raw_polys.append(pg)
            except Exception:
                continue

    if loose_lines:
        try:
            snapped = [
                LineString([(round(c[0], 0), round(c[1], 0)) for c in ln.coords])
                for ln in loose_lines
            ]
            for pg in polygonize(snapped):
                if _ok_col_poly(pg):
                    raw_polys.append(pg)
        except Exception:
            pass

    centroids: list[tuple[float, float]] = []
    for pg in raw_polys:
        c = pg.centroid
        cx, cy = float(c.x), float(c.y)
        if not any(math.hypot(cx - ox, cy - oy) <= 120.0 for ox, oy in centroids):
            centroids.append((cx, cy))
    return centroids


def _cluster_2d_points(
    pts: list[tuple[float, float]],
    radius_mm: float = 12000.0,
) -> list[list[tuple[float, float]]]:
    """基于连通半径将二维散点划分为独立空间聚簇。"""
    if not pts:
        return []
    r2 = radius_mm * radius_mm
    vis = [False] * len(pts)
    clusters: list[list[tuple[float, float]]] = []
    for i in range(len(pts)):
        if vis[i]:
            continue
        vis[i] = True
        q = [i]
        cl: list[tuple[float, float]] = []
        while q:
            cur = q.pop()
            cx, cy = pts[cur]
            cl.append((cx, cy))
            for nb in range(len(pts)):
                if not vis[nb]:
                    nx, ny = pts[nb]
                    if (nx - cx) ** 2 + (ny - cy) ** 2 <= r2:
                        vis[nb] = True
                        q.append(nb)
        clusters.append(cl)
    return clusters


def extract_default_slab_thickness_mm(doc_struct) -> float:
    """从结构图中解析现浇/叠合楼板常用总厚度（80..250 mm），兜底 120 mm。"""
    if doc_struct is None:
        return 120.0
    specs = parse_slab_thickness_specs(_collect_doc_slab_spec_texts(doc_struct))
    if specs["default_thickness_mm"] is not None:
        return float(specs["default_thickness_mm"])
    cnt: Counter = Counter()
    for ent in doc_struct.modelspace().query("TEXT MTEXT"):
        txt = get_text_content(ent)
        if any(ek in txt for ek in _SLAB_EXCL_CLAUSE_KWS):
            continue
        for m in SLAB_THICK_RE.finditer(txt):
            v = int(m.group(1))
            if 80 <= v <= 250:
                cnt[v] += 1
    if not cnt:
        return 120.0
    return float(cnt.most_common(1)[0][0])


def detect_and_align_struct_views(
    doc_struct,
    arch_f1_frame: dict | None,
    arch_storeys: list[dict],
    spec: dict,
    min_frame_w_mm: float = 15000.0,
    min_frame_h_mm: float = 10000.0,
    exclusion_keywords: list[str] | None = None,
) -> dict:
    """
    识别并对齐 `structure.dxf` 中所有有效的梁、柱、基础、板平面图。
    """
    msp = doc_struct.modelspace()
    unique_frames = _dedupe_nested_frames(_collect_candidate_frames(msp, min_frame_w_mm, min_frame_h_mm))

    # 预收集展开后的轴网特征点与精确轴线坐标（供 P05 式轴网空隙拆幅与无轴号平移对齐）
    grid_midpoints: list[tuple[float, float]] = []
    grid_circles: list[tuple[float, float]] = []
    v_grid_lines: list[tuple[float, float]] = []  # (x_coord, y_mid)
    h_grid_lines: list[tuple[float, float]] = []  # (x_mid, y_coord)
    for ent in iter_grid_entities(doc_struct):
        et = ent.dxftype()
        ly = ent.dxf.layer
        if et == "LINE" and is_grid_line_layer(ly):
            s, t = ent.dxf.start, ent.dxf.end
            ln = math.hypot(t.x - s.x, t.y - s.y)
            if ln >= 2000.0:
                mx, my = (float(s.x) + float(t.x)) * 0.5, (float(s.y) + float(t.y)) * 0.5
                grid_midpoints.append((mx, my))
                if abs(float(t.x) - float(s.x)) < 10.0:
                    v_grid_lines.append((mx, my))
                elif abs(float(t.y) - float(s.y)) < 10.0:
                    h_grid_lines.append((mx, my))
        elif et == "CIRCLE" and is_grid_bubble_layer(ly):
            if 120.0 <= float(ent.dxf.radius) <= 1500.0:
                c = ent.dxf.center
                grid_circles.append((float(c.x), float(c.y)))
        elif et == "INSERT" and getattr(ent, "attribs", None):
            dec_bname = decode_layer_name(str(ent.dxf.get("name", "") or ""))
            bname = dec_bname.upper()
            if is_grid_bubble_layer(ly) or "AXIS" in bname or "GRID" in bname or "轴" in dec_bname:
                p = ent.dxf.insert
                grid_circles.append((float(p.x), float(p.y)))

    # 预收集文字（含字高、句柄与散框标题补抓）
    all_texts: list[tuple[float, float, str, str]] = []
    text_items: list[tuple[float, float, str, str, float]] = []
    text_handles_by_idx: list[str | None] = []
    beam_lbl_pts: list[tuple[float, float]] = []
    loose_title_pts: list[tuple[float, float, str, float]] = []
    def _record_struct_text(tx: float, ty: float, txt: str, ly: str, th: float, handle: str | None = None) -> None:
        all_texts.append((tx, ty, txt, ly))
        text_items.append((tx, ty, txt, ly, th))
        text_handles_by_idx.append(str(handle).strip() if handle else None)
        if BEAM_LABEL_RE.search(txt):
            beam_lbl_pts.append((tx, ty))
        if (
            len(txt) <= 24
            and LOOSE_TITLE_RE.search(txt)
            and not _is_stamp_or_directory_layer(ly)
            and not any(sk in txt for sk in ("目录", "说明", "楼梯", "详图", "见", "大样", "节点"))
        ):
            loose_title_pts.append((tx, ty, txt, th))

    for ent in msp.query("TEXT MTEXT"):
        txt = get_text_content(ent)
        if not txt:
            continue
        tx, ty = get_text_anchor_xy(ent)
        ly = ent.dxf.layer
        th = _get_text_height_mm(ent)
        eh = str(ent.dxf.get("handle", "") or "").strip() or None
        _record_struct_text(tx, ty, txt, ly, th, eh)

    # 同步图签 INSERT.attribs 中的结构图名/标注
    for ins in msp.query("INSERT"):
        try:
            attribs = list(ins.attribs)
        except Exception:
            continue
        for att in attribs:
            raw = decode_dxf_escapes(att.dxf.get("text", "") or "")
            txt = raw.replace("\r", " ").replace("\n", " ").strip()
            if not txt:
                continue
            tx, ty = _attrib_anchor_xy(att)
            ht = float(att.dxf.get("height", 0.0) or 0.0)
            _record_struct_text(tx, ty, txt, att.dxf.layer, ht)

    # 无框裸排版兜底：若图框提取为空且无散框标题命中，按轴网空间聚簇生成候选窗口
    if not unique_frames and (grid_midpoints or grid_circles):
        from collections import defaultdict as _dd, deque as _dq

        _pts = [(x, y) for x, y in grid_midpoints] + [(x, y) for x, y in grid_circles]
        _rad = 12000.0
        _r2 = _rad * _rad
        _buckets: dict[tuple[int, int], list[int]] = _dd(list)
        for _i, (_x, _y) in enumerate(_pts):
            _buckets[(int(_x // _rad), int(_y // _rad))].append(_i)
        _vis = [False] * len(_pts)
        for _s in range(len(_pts)):
            if _vis[_s]:
                continue
            _vis[_s] = True
            _q = _dq([_s])
            _cl: list[int] = []
            while _q:
                _cur = _q.popleft()
                _cl.append(_cur)
                _cx, _cy = _pts[_cur]
                _bx, _by = int(_cx // _rad), int(_cy // _rad)
                for _dx in (-1, 0, 1):
                    for _dy in (-1, 0, 1):
                        for _nb in _buckets.get((_bx + _dx, _by + _dy), ()):
                            if not _vis[_nb]:
                                _nx, _ny = _pts[_nb]
                                if (_nx - _cx) ** 2 + (_ny - _cy) ** 2 <= _r2:
                                    _vis[_nb] = True
                                    _q.append(_nb)
            if len(_cl) >= 4:
                _xs = [_pts[i][0] for i in _cl]
                _ys = [_pts[i][1] for i in _cl]
                unique_frames.append((min(_xs) - 6000.0, min(_ys) - 10000.0, max(_xs) + 6000.0, max(_ys) + 6000.0, "GRID_CLUSTER_FALLBACK"))

    # 散框补抓：按字高降序、靠左优先，避免图签小字主标题抢占窗口裁掉真实主图左侧轴网；
    # 若仅依赖轴网聚类（无封闭图框），将最近外围左上角图号标题一并记录给对应聚簇窗口。
    grid_cluster_titles: dict[int, list[tuple[float, float, str, str, float]]] = {}
    if unique_frames and unique_frames[0][4] == "GRID_CLUSTER_FALLBACK":
        def _dist_to_fbox(px: float, py: float, b: tuple[float, float, float, float, str]) -> float:
            return math.hypot(max(b[0] - px, 0.0, px - b[2]), max(b[1] - py, 0.0, py - b[3]))
        for ci, uf in enumerate(unique_frames):
            if uf[4] != "GRID_CLUSTER_FALLBACK":
                continue
            has_in = any(uf[0] <= tx <= uf[2] and uf[1] <= ty <= uf[3] for tx, ty, _, _ in loose_title_pts)
            if has_in:
                continue
            cands = []
            for tx, ty, ttxt, th in loose_title_pts:
                if not (uf[0] - 18000.0 <= tx <= uf[2] + 10000.0 and uf[1] - 12000.0 <= ty <= uf[3] + 24000.0):
                    continue
                ds = _dist_to_fbox(tx, ty, uf)
                if any(oi != ci and _dist_to_fbox(tx, ty, of) + 1000.0 < ds for oi, of in enumerate(unique_frames)):
                    continue
                cands.append((ds, (tx, ty, ttxt, "GRID_HEADER", th)))
            if cands:
                cands.sort(key=lambda pair: pair[0])
                hdr = cands[0][1]
                # 稍微扩充窗口覆盖该外围标题，以便后续统一文本归属与角色分类
                unique_frames[ci] = (
                    min(uf[0], hdr[0] - 1000.0),
                    min(uf[1], hdr[1] - 1000.0),
                    max(uf[2], hdr[0] + 1000.0),
                    max(uf[3], hdr[1] + 1000.0),
                    uf[4],
                )
    # 过滤右下角图签中与主图标题重名的小字号重复标题（如 h=250 对应 40m 左侧 h=700 主标题）
    filtered_loose_titles: list[tuple[float, float, str, float]] = []
    for tx, ty, ttxt, th in loose_title_pts:
        if th > 0.0 and any(
            otxt == ttxt
            and oth >= 1.5 * th
            and math.hypot(tx - ox, ty - oy) <= 65000.0
            for ox, oy, otxt, oth in loose_title_pts
        ):
            continue
        filtered_loose_titles.append((tx, ty, ttxt, th))
    loose_title_pts = filtered_loose_titles

    loose_title_pts.sort(key=lambda it: (-it[3], it[0]))
    for tx, ty, ttxt, _th in loose_title_pts:
        covered = any(x0 <= tx <= x1 and y0 <= ty <= y1 and (x1 - x0) <= 160000.0 for x0, y0, x1, y1, _ in unique_frames)
        if not covered:
            win_above = (tx - 32000.0, ty - 5000.0, tx + 32000.0, ty + 42000.0, "LOOSE_TITLE_WIN")
            win_below = (tx - 5000.0, ty - 68000.0, tx + 86000.0, ty + 3000.0, "LOOSE_TITLE_WIN")
            g_above = (
                sum(1 for gx, gy in grid_midpoints if win_above[0] <= gx <= win_above[2] and win_above[1] <= gy <= win_above[3])
                + sum(1 for cx, cy in grid_circles if win_above[0] <= cx <= win_above[2] and win_above[1] <= cy <= win_above[3])
            )
            g_below = (
                sum(1 for gx, gy in grid_midpoints if win_below[0] <= gx <= win_below[2] and win_below[1] <= gy <= win_below[3])
                + sum(1 for cx, cy in grid_circles if win_below[0] <= cx <= win_below[2] and win_below[1] <= cy <= win_below[3])
            )
            # 仅当上方窗口轴网不足（<20 点）时才比较面积更大的下方窗口，避免 win_below（91×71m）吞噬邻图并掩盖后续标题
            cand = win_below if (g_above < 20 and g_below > g_above and g_below >= 4) else win_above
            if not any(
                abs(cand[0] - u[0]) < 8000.0 and abs(cand[1] - u[1]) < 8000.0
                for u in unique_frames
            ):
                unique_frames.append(cand)

    # 使用 iter_filtered_entities 展开含梁/柱/基础图层的底图 INSERT 块，统计真实图元分布
    beam_line_pts: list[tuple[float, float]] = []
    for ent in iter_filtered_entities(doc_struct, _is_beam_layer, cache_key="beam"):
        et = ent.dxftype()
        if et == "LINE":
            beam_line_pts.append(((ent.dxf.start.x + ent.dxf.end.x) * 0.5, (ent.dxf.start.y + ent.dxf.end.y) * 0.5))
        elif et == "LWPOLYLINE":
            pts = list(ent.get_points())
            if pts:
                beam_line_pts.append((float(pts[0][0]), float(pts[0][1])))

    all_col_ents = list(iter_filtered_entities(doc_struct, _is_col_layer))
    col_pts: list[tuple[float, float]] = []
    for ent in iter_filtered_entities(doc_struct, _is_col_layer, cache_key="col_probe"):
        et = ent.dxftype()
        if et == "LINE":
            col_pts.append(((ent.dxf.start.x + ent.dxf.end.x) * 0.5, (ent.dxf.start.y + ent.dxf.end.y) * 0.5))
        elif et == "LWPOLYLINE":
            pts = list(ent.get_points())
            if pts:
                col_pts.append((float(pts[0][0]), float(pts[0][1])))

    found_pts: list[tuple[float, float]] = []
    for ent in iter_filtered_entities(doc_struct, _is_found_layer, cache_key="found_probe"):
        et = ent.dxftype()
        if et == "LWPOLYLINE":
            pts = list(ent.get_points())
            if pts:
                found_pts.append((float(pts[0][0]), float(pts[0][1])))
        elif et == "LINE":
            found_pts.append(((ent.dxf.start.x + ent.dxf.end.x) * 0.5, (ent.dxf.start.y + ent.dxf.end.y) * 0.5))
        elif et == "INSERT":
            p = ent.dxf.insert
            found_pts.append((float(p.x), float(p.y)))

    # 提前计算基础顶标高、筏板信息及全局楼板厚度规范
    lowest_z_mm = min((float(s["elevation_mm"]) for s in arch_storeys), default=0.0)
    foundation_top_z_mm, is_raft_foundation = extract_foundation_top_info(
        doc_struct,
        lowest_storey_z_mm=lowest_z_mm,
        all_texts=all_texts,
        raw_frames=unique_frames,
    )
    raft_thickness_mm = extract_raft_thickness_mm(doc_struct, all_texts=all_texts)
    global_slab_specs = parse_slab_thickness_specs(_collect_doc_slab_spec_texts(doc_struct, all_texts=all_texts))

    # 优先用 P05 式轴网空隙 sub_box 对双拼/三拼/四拼共框图拆分（含含多标题的 LOOSE_TITLE_WIN），失败再走中点二分兜底
    expanded_frames: list[tuple[float, float, float, float, str]] = []
    for x0, y0, x1, y1, layer in unique_frames:
        w, h = x1 - x0, y1 - y0
        if w <= 180000.0 and h <= 180000.0 and h > 0:
            frame_items = [
                it for it in text_items if x0 <= it[0] <= x1 and y0 <= it[1] <= y1
            ]
            joined_titles = _join_baseline_titles(frame_items, (x0, y0, x1, y1))
            f_vpts = [(vx, vy) for vx, vy in v_grid_lines if x0 <= vx <= x1 and y0 <= vy <= y1]
            f_hpts = [(hx, hy) for hx, hy in h_grid_lines if x0 <= hx <= x1 and y0 <= hy <= y1]
            f_vxs = [vx for vx, _ in f_vpts]
            f_hys = [hy for _, hy in f_hpts]
            grid_split = _split_multi_plan_sheet(
                (x0, y0, x1, y1), layer, joined_titles, f_vxs, f_hys, grid_midpoints, grid_circles,
                v_grid_pts=f_vpts, h_grid_pts=f_hpts,
            )
            if grid_split:
                expanded_frames.extend(grid_split)
                continue
        if w <= 180000.0 and h <= 180000.0 and h > 0 and w >= 1.5 * h:
            xm = 0.5 * (x0 + x1)
            v_left, _ = _extract_axes_in_view(doc_struct, [x0, y0, xm, y1])
            v_right, _ = _extract_axes_in_view(doc_struct, [xm, y0, x1, y1])
            if len(set(v_left) & set(v_right)) >= 3:
                expanded_frames.append((x0, y0, xm, y1, layer))
                expanded_frames.append((xm, y0, x1, y1, layer))
                continue
        if w <= 180000.0 and h <= 180000.0 and h > 0 and w > 0 and h >= 1.2 * w:
            ym = 0.5 * (y0 + y1)
            v_bot, _ = _extract_axes_in_view(doc_struct, [x0, y0, x1, ym])
            v_top, _ = _extract_axes_in_view(doc_struct, [x0, ym, x1, y1])
            if len(set(v_bot) & set(v_top)) >= 3:
                expanded_frames.append((x0, y0, x1, ym, layer))
                expanded_frames.append((x0, ym, x1, y1, layer))
                continue
        expanded_frames.append((x0, y0, x1, y1, layer))

    # 筛选与角色纯化（抽为内部函数以便对齐失败后的共框二次拆分复用）
    valid_raw: list[dict] = []
    held_views: list[dict] = []
    excl_kws = [str(k).strip() for k in (exclusion_keywords or []) if str(k).strip()]

    def _build_struct_view_record(
        vid: str,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        layer: str,
        *,
        record_excluded: bool = True,
        excluded_sink: list[dict] | None = None,
    ) -> dict | None:
        w, h = x1 - x0, y1 - y0
        if w > 180000.0 or h > 180000.0 or w <= 0 or h <= 0:
            return None
        g_cnt = sum(1 for gx, gy in grid_midpoints if x0 <= gx <= x1 and y0 <= gy <= y1)
        g_cnt += sum(1 for cx, cy in grid_circles if x0 <= cx <= x1 and y0 <= cy <= y1)
        if g_cnt < 4:
            # 自定义数字图层轴网兜底（如气泡与轴线均绘在数字图层上，零图层名硬编码）
            bv_c, bh_c, bv_r, bh_r = _extract_bubble_anchored_axes_in_view(doc_struct, [x0, y0, x1, y1])
            alt_g_cnt = len(bv_r) + len(bh_r) + sum(len(v) for v in bv_c.values()) + sum(len(v) for v in bh_c.values())
            if alt_g_cnt < 4:
                return None
            g_cnt = alt_g_cnt

        b_lbls = sum(1 for px, py in beam_lbl_pts if x0 <= px <= x1 and y0 <= py <= y1)
        b_lines = sum(1 for px, py in beam_line_pts if x0 <= px <= x1 and y0 <= py <= y1)
        c_cnt = sum(1 for px, py in col_pts if x0 <= px <= x1 and y0 <= py <= y1)
        f_cnt = sum(1 for px, py in found_pts if x0 <= px <= x1 and y0 <= py <= y1)

        in_frame_indexed = [
            (it, text_handles_by_idx[i])
            for i, it in enumerate(text_items)
            if x0 <= it[0] <= x1 and y0 <= it[1] <= y1 and it[2]
        ]
        in_frame_items = [it for it, _ in in_frame_indexed]
        # 过滤右下角图签文字（原始整框全面过滤；切分子框也剔除最右侧显式图签图层文字，防止图签另一层图名污染）
        is_split_sub = ("#grid_split" in layer) or ("#post_split" in layer)

        def _is_right_stamp_layer_text(tx: float, ly: str) -> bool:
            if w <= 0 or ((tx - x0) / w) <= 0.85:
                return False
            dec_l = decode_layer_name(ly)
            lu = dec_l.upper()
            return any(k in lu for k in _STAMP_LAYER_KEYS) or ("图框" in dec_l)

        # 过滤包含“图名/图 名”的图签残留行（防止图签中的另一层图名误导主标题标高）
        in_frame_texts_with_h = [
            (tx, ty, txt, eh)
            for (tx, ty, txt, ly, _), eh in in_frame_indexed
            if (not _is_right_stamp_layer_text(tx, ly) if is_split_sub else not _in_title_stamp(tx, ty, ly, (x0, y0, x1, y1)))
            and not _is_stamp_or_directory_layer(ly)
            and not _TITLE_STAMP_PREFIX_RE.match(txt.strip())
        ]
        in_frame_texts = [(tx, ty, txt) for tx, ty, txt, _ in in_frame_texts_with_h]
        baseline_titles = [t for _, _, t in _join_baseline_titles(in_frame_items, (x0, y0, x1, y1))]
        merged_row_titles = _merge_same_row_titles(in_frame_texts)
        base_titles = [
            txt
            for _, _, txt in in_frame_texts
            if 2 <= len(txt) <= 32
            and not _is_construction_note(txt)
            and any(k in txt for k in ("平面", "平法", "柱定位", "梁", "柱", "板", "基础", "配筋", "空心板", "竖向构件"))
            and not any(sk in txt for sk in ("说明", "详见", "参见", "按", "示意", "大样", "节点"))
            and ("楼梯" not in txt or "楼梯屋面" in txt)
        ]
        titles: list[str] = []
        seen_t: set[str] = set()
        for cand_t in baseline_titles + merged_row_titles + base_titles:
            if cand_t not in seen_t:
                seen_t.add(cand_t)
                titles.append(cand_t)
        # 当正文未检出明确主图名（如标题仅写在右下角图签‘图 名:’栏中）时，从图签区提取兜底图名
        has_body_plan_title = any(
            not _is_construction_note(t)
            and any(k in t for k in ("平面图", "布置图", "配筋图", "平法施工图", "柱定位图", "空心板结构施工图"))
            for t in titles
        )
        if not has_body_plan_title and not is_split_sub:
            for tx, ty, txt, ly, _ in in_frame_items:
                s = txt.strip()
                if not (4 <= len(s) <= 32):
                    continue
                if not (_in_title_stamp(tx, ty, ly, (x0, y0, x1, y1)) or _is_stamp_or_directory_layer(ly)):
                    continue
                if _is_construction_note(s) or re.match(r"^(?:图\s*名|名\s*称|工\s*程)", s):
                    continue
                if any(sk in s for sk in ("目录", "说明", "详图", "大样", "节点", "审批", "审查", "签字", "盖章")):
                    continue
                if any(k in s for k in ("平面图", "布置图", "配筋图", "平法施工图", "柱定位图")) and s not in seen_t:
                    seen_t.add(s)
                    titles.insert(0, s)

        # 把主图标题优先排在前面（含“平面图/平法施工图/柱定位图/配筋图/墙柱/柱结构/梁结构/系梁/基础/空心板/竖向构件”）
        titles.sort(
            key=lambda s: (
                1 if _is_construction_note(s) else 0,
                0 if any(k in s for k in ("平面图", "平法施工图", "柱定位图", "配筋图", "墙柱", "柱结构", "梁结构", "系梁", "基础", "空心板结构施工图", "结构平面及板配筋图", "竖向构件", "布置图")) else 1,
                0 if any(k in s for k in ("~", "～")) or re.search(r"-?\d+\.\d{2,3}", s) else 1,
                len(s),
            )
        )
        t_joined = " | ".join(titles[:10])
        role_titles = [t for t in titles[:10] if not _is_construction_note(t)] or titles[:1]
        role_joined = " | ".join(role_titles)
        has_explicit_slab_title = any(
            k in role_joined
            for k in ("空心板结构施工图", "空心板", "板配筋图", "板平法施工图", "楼板结构平面图", "屋面板结构平面图")
        )
        primary_title = role_titles[0] if role_titles else (titles[0] if titles else "")
        has_explicit_found_title = (
            any(k in role_joined for k in ("基础平面", "基础布置", "桩基础", "独立基础", "承台"))
            and not any(sk in primary_title for sk in ("基础大样", "基础详图", "说明"))
        )
        if (b_lbls + b_lines + c_cnt + f_cnt) < 4 and not has_explicit_slab_title and not has_explicit_found_title:
            return None
        if excl_kws:
            matched_kw = next((kw for kw in excl_kws if kw in t_joined), None)
            if matched_kw is not None:
                excl_rec = {
                    "element_id": None,
                    "category": "struct_view",
                    "storey_id": vid,
                    "reason_code": "excluded_by_spec",
                    "evidence_summary": {
                        "view_id": vid,
                        "titles": titles[:3],
                        "matched_keyword": matched_kw,
                    },
                }
                if record_excluded:
                    held_views.append(excl_rec)
                elif excluded_sink is not None:
                    excluded_sink.append(excl_rec)
                return None
        if "图纸目录" in role_joined or "设计总说明" in role_joined:
            return None
        if "楼梯" in role_joined and "楼梯屋面" not in role_joined and not any(
            k in role_joined
            for k in ("结构平面", "梁配筋", "梁结构", "柱平面", "柱配筋", "墙柱", "柱结构", "竖向构件")
        ):
            return None

        is_pure_slab_primary = (
            any(k in primary_title for k in ("楼板结构平面图", "屋面板结构平面图", "板配筋图", "板平法施工图", "空心板结构施工图"))
            and "梁" not in primary_title
            and "结构平面布置图" not in primary_title
            and "结构平面布置及板配筋" not in primary_title
        )
        has_beam_title = any(
            k in role_joined
            for k in (
                "梁配筋", "梁结构", "梁平法", "梁平面", "梁、板、柱平法",
                "地梁", "基础梁", "系梁", "结构平面布置图", "结构平面布置及板配筋",
            )
        )
        has_col_title = any(
            k in role_joined
            for k in ("柱平面", "柱配筋", "柱平法", "柱定位", "墙柱", "墙、柱平法", "柱结构", "竖向构件平面", "竖向构件布置", "竖向构件图")
        )
        has_found_title = any(k in role_joined for k in ("基础平面", "基础布置", "桩基础", "承台", "独立基础", "筏板"))
        primary_is_found = (
            any(k in primary_title for k in ("基础平面", "基础布置", "桩基础", "承台", "独立基础"))
            and not any(sk in primary_title for sk in ("基础大样", "基础详图", "说明"))
        )

        is_beam = (
            (b_lbls >= 2 and b_lines >= 10)
            or has_beam_title
            or (b_lines >= 40 and "结构平面图" in role_joined and not has_col_title and not has_found_title)
        )
        if is_pure_slab_primary:
            is_beam = False
        if not role_titles and b_lbls < 5:
            is_beam = False
        if (has_found_title or primary_is_found) and not has_beam_title and b_lbls < 5:
            is_beam = False
        if has_col_title and not has_beam_title and b_lbls < 3:
            is_beam = False

        # 允许含 ≥10 根柱的梁图作为非专用柱图兜底（兼容裙房等专用柱图被 2:1 放大跳过的情况）
        is_dedicated_col_plan = has_col_title or any(k in role_joined for k in ("竖向构件平面", "竖向构件布置", "竖向构件图", "基顶~", "基础~"))
        is_col = (
            (has_col_title and not primary_is_found)
            or (
                c_cnt >= 10
                and any(k in role_joined for k in ("结构平面", "梁配筋", "梁结构", "梁平法"))
                and not any(sk in role_joined for sk in ("板配筋", "板平法", "空心板", "基础"))
            )
        )

        # 纯化基础图：必须具备基础标题且非普通楼层结构图；若主图名明确为基础图，不被次要文字或说明误压制
        is_found = (
            has_found_title
            and (primary_is_found or not has_col_title)
            and ("结构平面图" not in role_joined or "基础" in role_joined)
            and (f_cnt >= 4 or any(k in role_joined for k in ("基础平面", "基础布置", "独立基础", "承台")))
        )
        is_slab = (
            ("板配筋" in role_joined)
            or ("板平法" in role_joined)
            or ("空心板结构施工图" in role_joined)
            or ("空心板" in role_joined)
            or ("结构平面及板配筋图" in role_joined)
            or ("楼梯屋面" in role_joined)
            or ("结构平面" in role_joined and not has_col_title)
        )

        if _is_parapet_or_pedestal_only_plan(role_titles, primary_title):
            is_col = False
            is_dedicated_col_plan = False
            is_beam = False
            is_slab = False

        if not (is_beam or is_col or is_found or is_slab):
            return None

        frame_raw_txts = [txt for _, _, txt in in_frame_texts]
        frame_txts_xy = [(txt, tx, ty) for tx, ty, txt in in_frame_texts]
        axis_col_top_overrides = extract_axis_column_top_overrides(frame_txts_xy, extra_texts=titles)
        zone_beam_elev_overrides = extract_zone_beam_elev_overrides(frame_txts_xy, extra_texts=titles)
        target_sids, explicit_z, explicit_z_by_storey = _infer_target_storeys_and_elevs(
            role_titles[:10],
            arch_storeys,
            is_col_only=(is_col and not is_beam),
            frame_texts=frame_raw_txts,
            foundation_top_z_mm=foundation_top_z_mm,
        )
        # 标准层楼板图等未在主标题写明层号时，从视图内竖排多标高列自动匹配全部对应楼层
        if not target_sids and explicit_z is None and (is_slab or "标准层" in role_joined):
            stack_sids, stack_ev_map = _resolve_stacked_storey_elev_column(in_frame_texts, arch_storeys)
            if stack_sids:
                target_sids = stack_sids
                explicit_z_by_storey = stack_ev_map
        arch_ids = {s["storey_id"] for s in arch_storeys}
        sloped_title_cleaned = [
            re.sub(r"(?:配筋)?详闷顶[^，,。；;\s]*|同位置[^，,。；;\s]*", "", t).strip()
            for t in role_titles
            if len(t) <= 32
            and not any(n in t for n in ("构造柱", "女儿墙", "说明", "节点", "详图"))
        ]
        sloped_kw_hit = any(
            kw in t for t in sloped_title_cleaned for kw in ("折梁", "斜梁", "高度随坡", "随坡", "坡屋")
        )
        sloped_ref_joined = " ".join(
            t for t in sloped_title_cleaned
            if any(h in t for h in ("平面", "配筋图", "梁图", "布置图"))
        )
        is_sloped_roof_beam_plan = bool(
            is_beam
            and (
                (
                    "ATTIC" in arch_ids
                    and "RF" not in arch_ids
                    and "屋面" in sloped_ref_joined
                    and "闷顶" not in sloped_ref_joined
                )
                or sloped_kw_hit
            )
        )
        view_slab_specs = parse_slab_thickness_specs(
            [(txt, tx, ty, eh) for tx, ty, txt, eh in in_frame_texts_with_h]
        )

        return {
            "view_id": vid,
            "storey_name": t_joined[:28] or f"结构图{vid}",
            "discipline": "struct",
            "frame_layer": layer,
            "bbox_mm": [round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)],
            "width_mm": round(w, 1),
            "height_mm": round(h, 1),
            "grid_count": g_cnt,
            "beam_label_count": b_lbls,
            "beam_line_count": b_lines,
            "col_count": c_cnt,
            "found_count": f_cnt,
            "titles": titles[:8],
            "target_storey_ids": target_sids,
            "explicit_z_top_mm": explicit_z,
            "explicit_z_by_storey": explicit_z_by_storey,
            "axis_col_top_overrides": axis_col_top_overrides,
            "zone_beam_elev_overrides": zone_beam_elev_overrides,
            "slab_thickness_specs": view_slab_specs,
            "is_beam": is_beam,
            "is_col": is_col,
            "is_dedicated_col_plan": is_dedicated_col_plan,
            "is_found": is_found,
            "is_slab": is_slab,
            "is_sloped_roof_beam_plan": is_sloped_roof_beam_plan,
        }

    for idx, (x0, y0, x1, y1, layer) in enumerate(expanded_frames):
        rec = _build_struct_view_record(f"ST-{idx + 1:02d}", x0, y0, x1, y1, layer)
        if rec is not None:
            valid_raw.append(rec)

    # 对齐各结构视图（失败时尝试省略次轴外跨兜底、无轴号平移兜底，以及共框混合轴网二次拆分）
    beam_plans: list[dict] = []
    column_plans: list[dict] = []
    foundation_plans: list[dict] = []
    slab_plans: list[dict] = []
    warnings: list[str] = []

    def _try_align_struct_view(sv: dict) -> tuple[dict | None, list[str]]:
        fr = None
        reasons: list[str] = []
        try:
            cand_fr = align_floor_view(doc_struct, sv, spec, reference_frame=arch_f1_frame)
            qc = cand_fr.get("p07_qc") or verify_frame_alignment_p07(
                cand_fr, reference_frame=arch_f1_frame, max_residual_mm=ALIGNMENT_MAX_RESIDUAL_MM
            )
            cand_fr["p07_qc"] = qc
            if qc["passed"]:
                fr = cand_fr
            else:
                reasons.extend(qc["reasons"])
        except Exception as exc:
            reasons.append(f"align_floor_view:{exc}")

        if fr is None:
            cand_span = _try_span_matched_alignment(doc_struct, sv, arch_f1_frame)
            if cand_span is not None:
                qc = verify_frame_alignment_p07(
                    cand_span, reference_frame=arch_f1_frame, max_residual_mm=ALIGNMENT_MAX_RESIDUAL_MM
                )
                cand_span["p07_qc"] = qc
                if qc["passed"]:
                    fr = cand_span
                else:
                    reasons.extend(qc["reasons"])

        if fr is None:
            bx0, by0, bx1, by1 = sv["bbox_mm"]
            f_vxs = [vx for vx, vy in v_grid_lines if bx0 <= vx <= bx1 and by0 <= vy <= by1]
            f_hys = [hy for hx, hy in h_grid_lines if bx0 <= hx <= bx1 and by0 <= hy <= by1]
            cand_shift = _try_grid_shift_alignment(sv, f_vxs, f_hys, arch_f1_frame)
            if cand_shift is not None:
                qc = verify_frame_alignment_p07(
                    cand_shift, reference_frame=arch_f1_frame, max_residual_mm=ALIGNMENT_MAX_RESIDUAL_MM
                )
                cand_shift["p07_qc"] = qc
                if qc["passed"]:
                    fr = cand_shift
                else:
                    reasons.extend(qc["reasons"])

        if fr is None and arch_f1_frame is not None:
            ref_cols_raw = arch_f1_frame.get("column_centroids_mm") or []
            ref_cols = [(float(p[0]), float(p[1])) for p in ref_cols_raw if len(p) >= 2]
            if len(ref_cols) >= 4:
                loc_pts = extract_footing_or_column_centroids_in_view(doc_struct, sv["bbox_mm"])
                cand_pt = align_by_point_centroids_translation(
                    sv,
                    loc_pts,
                    ref_cols,
                    tol_mm=15.0,
                    min_inliers=4,
                    reference_frame=arch_f1_frame,
                )
                if cand_pt is not None and (cand_pt.get("p07_qc") or {}).get("passed"):
                    fr = cand_pt
                elif cand_pt is None:
                    reasons.append("point_centroid_translation:no_consensus")
        return fr, reasons

    def _append_aligned_view(sv: dict, fr: dict) -> None:
        item = {**sv, "frame": fr}
        if sv["is_beam"]:
            beam_plans.append(item)
        if sv["is_col"]:
            column_plans.append(item)
        if sv["is_found"]:
            foundation_plans.append(item)
        if sv["is_slab"]:
            slab_plans.append(item)

    for sv in valid_raw:
        fr, last_reasons = _try_align_struct_view(sv)
        if fr is not None:
            _append_aligned_view(sv, fr)
            continue

        # 整框 P07 失败时检查是否因多平面共框混入两套轴网：尝试按标题/空间轴网聚簇二次拆幅重对齐
        recovered_subs: list[tuple[dict, dict]] = []
        sub_failed: list[tuple[dict, list[str]]] = []
        sub_excluded: list[dict] = []
        flayer = str(sv.get("frame_layer") or "")
        if "#grid_split" not in flayer and "#post_split" not in flayer:
            bx0, by0, bx1, by1 = sv["bbox_mm"]
            f_items = [it for it in text_items if bx0 <= it[0] <= bx1 and by0 <= it[1] <= by1]
            f_vpts = [(vx, vy) for vx, vy in v_grid_lines if bx0 <= vx <= bx1 and by0 <= vy <= by1]
            f_hpts = [(hx, hy) for hx, hy in h_grid_lines if bx0 <= hx <= bx1 and by0 <= hy <= by1]
            cand_titles = _join_baseline_titles(f_items, (bx0, by0, bx1, by1))
            if len(cand_titles) < 2:
                cand_titles = [
                    (tx, ty, txt.strip())
                    for tx, ty, txt, ly, _ in f_items
                    if 4 <= len(txt.strip()) <= 36
                    and LOOSE_TITLE_RE.search(txt.strip())
                    and not _is_stamp_or_directory_layer(ly)
                    and not any(sk in txt for sk in _SPLIT_SKIP_TITLE_KW)
                ]
            sub_boxes = _split_multi_plan_sheet(
                (bx0, by0, bx1, by1),
                flayer,
                cand_titles,
                [vx for vx, _ in f_vpts],
                [hy for _, hy in f_hpts],
                grid_midpoints,
                grid_circles,
                v_grid_pts=f_vpts,
                h_grid_pts=f_hpts,
            )
            if not sub_boxes:
                sub_boxes = _split_frame_by_grid_clusters(
                    (bx0, by0, bx1, by1), flayer, f_vpts, f_hpts, grid_midpoints, grid_circles
                )
            if sub_boxes:
                for sub_i, (sx0, sy0, sx1, sy1, slay) in enumerate(sub_boxes, start=1):
                    sub_sv = _build_struct_view_record(
                        f"{sv['view_id']}-{sub_i}",
                        sx0,
                        sy0,
                        sx1,
                        sy1,
                        slay,
                        record_excluded=False,
                        excluded_sink=sub_excluded,
                    )
                    if sub_sv is None:
                        continue
                    sub_fr, sub_reasons = _try_align_struct_view(sub_sv)
                    if sub_fr is not None:
                        recovered_subs.append((sub_sv, sub_fr))
                    else:
                        sub_failed.append((sub_sv, sub_reasons))

        if recovered_subs:
            for sub_sv, sub_fr in recovered_subs:
                _append_aligned_view(sub_sv, sub_fr)
            held_views.extend(sub_excluded)
            for fail_sv, fail_reasons in sub_failed:
                warnings.append(f"{fail_sv['view_id']}({fail_sv['storey_name']}) 对齐未通过 P07 门禁，已暂缓")
                held_views.append({
                    "element_id": None,
                    "category": "struct_view",
                    "storey_id": ",".join(fail_sv["target_storey_ids"]) or fail_sv["view_id"],
                    "reason_code": "alignment_gate_failed",
                    "evidence_summary": {
                        "view_id": fail_sv["view_id"],
                        "parent_view_id": sv["view_id"],
                        "titles": fail_sv["titles"][:3],
                        "qc_reasons": fail_reasons,
                    },
                })
            continue

        warnings.append(f"{sv['view_id']}({sv['storey_name']}) 对齐未通过 P07 门禁，已暂缓")
        held_views.append({
            "element_id": None,
            "category": "struct_view",
            "storey_id": ",".join(sv["target_storey_ids"]) or sv["view_id"],
            "reason_code": "alignment_gate_failed",
            "evidence_summary": {
                "view_id": sv["view_id"],
                "titles": sv["titles"][:3],
                "qc_reasons": last_reasons,
            },
        })

    # 共框/伴生及独立小图幅出屋面子图（小屋面/楼梯屋面/机房屋面/H>top_arch+300mm）自动发现（残差 >10mm 严格 fail-closed）
    top_arch_storey_z = max((float(s["elevation_mm"]) for s in arch_storeys), default=None)
    if top_arch_storey_z is not None and arch_f1_frame is not None:
        all_aligned_by_vid: dict[str, dict] = {}
        for lst in (beam_plans, column_plans, slab_plans):
            for p in lst:
                all_aligned_by_vid.setdefault(p["view_id"], p)

        def _main_grid_bbox_of_view(v: dict) -> tuple[float, float, float, float] | None:
            fr = v.get("frame") or {}
            va = fr.get("v_axes_dxf_mm") or {}
            ha = fr.get("h_axes_dxf_mm") or {}
            if len(va) >= 2 and len(ha) >= 2:
                xs = [float(x) for x in va.values()]
                ys = [float(y) for y in ha.values()]
            else:
                bx0, by0, bx1, by1 = v["bbox_mm"]
                xs = [vx for vx, vy in v_grid_lines if bx0 <= vx <= bx1 and by0 <= vy <= by1]
                ys = [hy for hx, hy in h_grid_lines if bx0 <= hx <= bx1 and by0 <= hy <= by1]
            if len(xs) < 2 or len(ys) < 2:
                return None
            gx0, gx1 = min(xs), max(xs)
            gy0, gy1 = min(ys), max(ys)
            if (gx1 - gx0) < 3500.0 or (gy1 - gy0) < 3500.0:
                return None
            return (gx0, gy0, gx1, gy1)

        # 汇总全局参考柱形心（建筑 F1 + 已对齐结构视图主轴网内柱）
        global_ref_cols: list[tuple[float, float]] = []
        for pt in (arch_f1_frame.get("column_centroids_mm") or []):
            if len(pt) >= 2:
                gx_p, gy_p = float(pt[0]), float(pt[1])
                if not any(math.hypot(gx_p - rx, gy_p - ry) <= 50.0 for rx, ry in global_ref_cols):
                    global_ref_cols.append((gx_p, gy_p))

        parent_global_cols: dict[str, list[tuple[float, float]]] = {}
        parent_grid_bboxes: dict[str, tuple[float, float, float, float]] = {}
        for vid, pv in all_aligned_by_vid.items():
            gbox = _main_grid_bbox_of_view(pv)
            if gbox is None:
                continue
            parent_grid_bboxes[vid] = gbox
            gx0, gy0, gx1, gy1 = gbox
            in_grid_cols = _extract_col_centroids_in_bbox(
                all_col_ents, [gx0 - 1500.0, gy0 - 1500.0, gx1 + 1500.0, gy1 + 1500.0]
            )
            if in_grid_cols:
                mat_p = pv["frame"]["transform_2d"]
                gpts = [apply_transform_2d(p, mat_p) for p in in_grid_cols]
                parent_global_cols[vid] = gpts
                for gx_p, gy_p in gpts:
                    if not any(math.hypot(gx_p - rx, gy_p - ry) <= 50.0 for rx, ry in global_ref_cols):
                        global_ref_cols.append((gx_p, gy_p))

        highest_non_rf_sid = None
        non_rf_sorted = [
            s["storey_id"]
            for s in sorted(arch_storeys, key=lambda s: float(s["elevation_mm"]))
            if s["storey_id"] != "RF"
        ]
        if non_rf_sorted:
            highest_non_rf_sid = non_rf_sorted[-1]

        def _is_upper_roof_parent_candidate(pv: dict) -> bool:
            sids = set(pv.get("target_storey_ids") or [])
            if "RF" in sids or "ATTIC" in sids or (highest_non_rf_sid and highest_non_rf_sid in sids):
                return True
            tj = " ".join(pv.get("titles") or [])
            return any(k in tj for k in ("屋面", "小屋面", "竖向构件", "机房", "楼梯屋面"))

        def _extract_high_elevs_in_texts(txts: list[str]) -> list[float]:
            vals: list[float] = []
            for t in txts:
                for m in _UPPER_ROOF_ELEV_RE.finditer(t):
                    z_mm = round(float(m.group(1)) * 1000.0, 2)
                    if (top_arch_storey_z + 300.0) < z_mm <= (top_arch_storey_z + 10000.0):
                        if not any(abs(z_mm - v) <= 5.0 for v in vals):
                            vals.append(z_mm)
            return vals

        coframed_cands: list[dict] = []
        for vid, pv in all_aligned_by_vid.items():
            if not _is_upper_roof_parent_candidate(pv):
                continue
            gbox = parent_grid_bboxes.get(vid)
            if gbox is None:
                continue
            gx0, gy0, gx1, gy1 = gbox
            bx0, by0, bx1, by1 = pv["bbox_mm"]
            all_v_cols = _extract_col_centroids_in_bbox(all_col_ents, [bx0, by0, bx1, by1])
            off_grid_cols = [
                (cx, cy)
                for cx, cy in all_v_cols
                if not ((gx0 - 2000.0) <= cx <= (gx1 + 2000.0) and (gy0 - 2000.0) <= cy <= (gy1 + 2000.0))
            ]
            if len(off_grid_cols) < 4:
                continue
            for cl in _cluster_2d_points(off_grid_cols, radius_mm=12000.0):
                if len(cl) < 4:
                    continue
                cx0 = min(p[0] for p in cl)
                cy0 = min(p[1] for p in cl)
                cx1 = max(p[0] for p in cl)
                cy1 = max(p[1] for p in cl)
                ix0 = max(bx0, cx0 - 3500.0)
                iy0 = max(by0, cy0 - 4500.0)
                ix1 = min(bx1, cx1 + 3500.0)
                iy1 = min(by1, cy1 + 3000.0)
                # 严格截断不得侵入父图主轴网区域
                if cx0 > gx1 + 1000.0:
                    ix0 = max(ix0, 0.5 * (gx1 + cx0), gx1 + 500.0)
                elif cx1 < gx0 - 1000.0:
                    ix1 = min(ix1, 0.5 * (cx1 + gx0), gx0 - 500.0)
                if cy0 > gy1 + 1000.0:
                    iy0 = max(iy0, 0.5 * (gy1 + cy0), gy1 + 500.0)
                elif cy1 < gy0 - 1000.0:
                    iy1 = min(iy1, 0.5 * (cy1 + gy0), gy0 - 500.0)
                if ix1 <= ix0 + 1000.0 or iy1 <= iy0 + 1000.0:
                    continue

                # 优先以父视图主轴网柱心作平移配准，否则用全图参考柱心；残差 > 10mm 严格 fail-closed
                sub_view_stub = {
                    "view_id": f"{vid}-UR-CAND",
                    "storey_name": "upper_roof_subplan",
                    "discipline": "struct",
                    "bbox_mm": [ix0, iy0, ix1, iy1],
                }
                sub_fr = None
                for ref_pts in (parent_global_cols.get(vid) or [], global_ref_cols):
                    if len(ref_pts) < 4:
                        continue
                    cand_fr = align_by_point_centroids_translation(
                        sub_view_stub,
                        cl,
                        ref_pts,
                        tol_mm=ALIGNMENT_MAX_RESIDUAL_MM,
                        min_inliers=4,
                        min_inlier_ratio=0.75,
                        reference_frame=arch_f1_frame,
                        alignment_mode="upper_roof_col_centroid_translation",
                    )
                    if (
                        cand_fr is not None
                        and (cand_fr.get("p07_qc") or {}).get("passed")
                        and float(cand_fr.get("shared_axis_max_err_mm", 999.0)) <= ALIGNMENT_MAX_RESIDUAL_MM
                    ):
                        sub_fr = cand_fr
                        break
                if sub_fr is None:
                    continue

                local_items = [
                    it for it in text_items
                    if (ix0 - 1000.0) <= it[0] <= (ix1 + 1500.0)
                    and (iy0 - 1500.0) <= it[1] <= (iy1 + 1000.0)
                    and it[2]
                    and not _is_stamp_or_directory_layer(it[3])
                    and not ((gx0 - 500.0) <= it[0] <= (gx1 + 500.0) and (gy0 - 500.0) <= it[1] <= (gy1 + 500.0))
                ]
                local_txts = [it[2] for it in local_items]
                sub_titles = [
                    it[2].strip()
                    for it in local_items
                    if 3 <= len(it[2].strip()) <= 44
                    and not _is_construction_note(it[2])
                    and _UPPER_ROOF_SUBTITLE_RE.search(it[2])
                ]
                high_elevs = _extract_high_elevs_in_texts(local_txts)
                has_named_range = any(
                    _UPPER_ROOF_SUBTITLE_RE.search(t) and ("~" in t or "～" in t or "至" in t)
                    for t in local_txts
                )
                g_cols = [apply_transform_2d(p, sub_fr["transform_2d"]) for p in cl]
                coframed_cands.append({
                    "parent_vid": vid,
                    "parent_sv": pv,
                    "bbox_mm": [round(ix0, 3), round(iy0, 3), round(ix1, 3), round(iy1, 3)],
                    "cluster_pts": cl,
                    "global_cols": g_cols,
                    "frame": sub_fr,
                    "local_items": local_items,
                    "sub_titles": list(dict.fromkeys(sub_titles)),
                    "high_elevs": high_elevs,
                    "has_named_range": has_named_range,
                })

        # Pass 1：解析自带高标高或带命名屋面范围的共框子图
        named_ur_elevs: list[float] = []
        confirmed_ur_cands: list[dict] = []
        pending_cands: list[dict] = []
        for cand in coframed_cands:
            he = cand["high_elevs"]
            if len(he) == 1:
                cand["resolved_z_top_mm"] = he[0]
                confirmed_ur_cands.append(cand)
                if cand["sub_titles"]:
                    named_ur_elevs.append(he[0])
            elif len(he) > 1 and (max(he) - min(he)) <= 50.0:
                z_avg = round(sum(he) / len(he), 2)
                cand["resolved_z_top_mm"] = z_avg
                confirmed_ur_cands.append(cand)
                if cand["sub_titles"]:
                    named_ur_elevs.append(z_avg)
            else:
                pending_cands.append(cand)

        # Pass 1b：对带命名区间（如“大屋面板面~小屋面板面”）的小屋面柱子图，仅在全图小屋面标高无歧义一致时复用
        unambiguous_named_z: float | None = None
        if named_ur_elevs and (max(named_ur_elevs) - min(named_ur_elevs)) <= 50.0:
            unambiguous_named_z = round(sum(named_ur_elevs) / len(named_ur_elevs), 2)

        still_pending: list[dict] = []
        for cand in pending_cands:
            if unambiguous_named_z is not None and cand["sub_titles"] and cand["has_named_range"]:
                cand["resolved_z_top_mm"] = unambiguous_named_z
                confirmed_ur_cands.append(cand)
            else:
                still_pending.append(cand)

        # Pass 2：同项目兄弟屋面梁/柱图的脱网伴生子图，若与 Pass 1 确认的高标高子图全局柱位完全重合（>=4 柱且 <=50mm），继承其标高
        for cand in still_pending:
            pv = cand["parent_sv"]
            p_titles_j = " ".join(pv.get("titles") or [])
            if not ("屋面" in p_titles_j or "RF" in (pv.get("target_storey_ids") or [])):
                continue
            matched_zs: list[float] = []
            for ref_c in confirmed_ur_cands:
                if ref_c["parent_vid"] == cand["parent_vid"]:
                    continue
                ref_g = ref_c["global_cols"]
                c_g = cand["global_cols"]
                if len(c_g) < 4 or len(ref_g) < 4:
                    continue
                hits = sum(
                    1 for gx_c, gy_c in c_g
                    if any(math.hypot(gx_c - rx, gy_c - ry) <= 50.0 for rx, ry in ref_g)
                )
                if hits >= 4 and hits == len(c_g):
                    matched_zs.append(float(ref_c["resolved_z_top_mm"]))
            if matched_zs and (max(matched_zs) - min(matched_zs)) <= 50.0:
                cand["resolved_z_top_mm"] = round(sum(matched_zs) / len(matched_zs), 2)
                confirmed_ur_cands.append(cand)

        # 注册已确认的共框出屋面子图，并把其局部窗口记入父图 excluded_sub_bboxes_mm 防止父图错位重提
        ur_seq_by_parent: Counter = Counter()
        confirmed_ur_bboxes: list[list[float]] = []
        for cand in confirmed_ur_cands:
            pvid = cand["parent_vid"]
            pv = cand["parent_sv"]
            ur_seq_by_parent[pvid] += 1
            sub_vid = f"{pvid}-UR{ur_seq_by_parent[pvid]}"
            ix0, iy0, ix1, iy1 = cand["bbox_mm"]
            confirmed_ur_bboxes.append([ix0, iy0, ix1, iy1])

            for lst in (beam_plans, column_plans, slab_plans):
                for item in lst:
                    if item.get("view_id") == pvid:
                        item.setdefault("excluded_sub_bboxes_mm", []).append([ix0, iy0, ix1, iy1])

            b_lbls_u = sum(1 for px, py in beam_lbl_pts if ix0 <= px <= ix1 and iy0 <= py <= iy1)
            b_lines_u = sum(1 for px, py in beam_line_pts if ix0 <= px <= ix1 and iy0 <= py <= iy1)
            c_cnt_u = len(cand["cluster_pts"])
            st_joined = " | ".join(cand["sub_titles"])

            is_sub_col_only_title = bool(
                any(k in st_joined for k in ("竖向构件", "柱平面", "柱配筋", "柱结构", "柱定位"))
                and "梁" not in st_joined
            )
            is_sub_slab_only_title = bool(
                any(k in st_joined for k in ("板配筋", "板平法", "楼板", "屋面板"))
                and "梁" not in st_joined
            )
            is_sub_beam_title = any(k in st_joined for k in ("梁配筋", "梁结构", "梁平法", "梁平面"))

            if is_sub_col_only_title:
                u_is_beam, u_is_col, u_is_ded_col, u_is_slab = False, True, True, False
            elif is_sub_slab_only_title:
                u_is_beam, u_is_col, u_is_ded_col, u_is_slab = False, False, False, True
            elif is_sub_beam_title:
                u_is_beam, u_is_col, u_is_ded_col, u_is_slab = True, (c_cnt_u >= 4), False, False
            else:
                u_is_beam = (b_lines_u >= 4 or b_lbls_u >= 1)
                u_is_col = (c_cnt_u >= 4)
                u_is_ded_col = bool(pv.get("is_dedicated_col_plan")) and not u_is_beam
                u_is_slab = bool(pv.get("is_slab"))

            if not (u_is_beam or u_is_col or u_is_slab):
                continue

            ez_u = float(cand["resolved_z_top_mm"])
            u_titles = list(cand["sub_titles"]) or [f"出屋面伴生图(H={ez_u / 1000.0:.3f})"]
            u_fr = dict(cand["frame"])
            u_fr["view_id"] = sub_vid
            u_fr["storey_name"] = u_titles[0][:28]
            u_fr["discipline"] = "struct"
            u_txts_xy = [(it[2], it[0], it[1]) for it in cand["local_items"]]
            sub_rec = {
                "view_id": sub_vid,
                "storey_name": u_titles[0][:28],
                "discipline": "struct",
                "frame_layer": f"{pv.get('frame_layer', '')}#upper_roof_inset",
                "bbox_mm": [ix0, iy0, ix1, iy1],
                "width_mm": round(ix1 - ix0, 1),
                "height_mm": round(iy1 - iy0, 1),
                "grid_count": 0,
                "beam_label_count": b_lbls_u,
                "beam_line_count": b_lines_u,
                "col_count": c_cnt_u,
                "found_count": 0,
                "titles": u_titles[:8],
                "target_storey_ids": [],
                "explicit_z_top_mm": ez_u,
                "explicit_z_by_storey": {},
                "axis_col_top_overrides": extract_axis_column_top_overrides(u_txts_xy, extra_texts=u_titles),
                "zone_beam_elev_overrides": extract_zone_beam_elev_overrides(u_txts_xy, extra_texts=u_titles),
                "slab_thickness_specs": parse_slab_thickness_specs(u_txts_xy),
                "is_beam": u_is_beam,
                "is_col": u_is_col,
                "is_dedicated_col_plan": u_is_ded_col,
                "is_found": False,
                "is_slab": u_is_slab,
                "is_sloped_roof_beam_plan": False,
                "upper_roof_subplan": True,
                "parent_view_id": pvid,
                "frame": u_fr,
            }
            if u_is_beam:
                beam_plans.append(dict(sub_rec))
            if u_is_col:
                column_plans.append(dict(sub_rec))
            if u_is_slab:
                slab_plans.append(dict(sub_rec))

        # Pattern III：独立小图幅（< 15m×10m 或未被常规图框捕获）的命名出屋面平面图（自带高标高且残差 <=10mm）
        small_frames = _collect_candidate_frames(msp, 4000.0, 4000.0)
        ur_standalone_seq = 0
        for tx, ty, txt, ly, _th in text_items:
            s = txt.strip()
            if not (4 <= len(s) <= 44) or _is_stamp_or_directory_layer(ly) or _is_construction_note(s):
                continue
            if not _UPPER_ROOF_SUBTITLE_RE.search(s) or not _MAIN_PLAN_TITLE_RE.search(s):
                continue
            if any(
                (bb[0] - 1500.0) <= tx <= (bb[2] + 1500.0) and (bb[1] - 1500.0) <= ty <= (bb[3] + 1500.0)
                for bb in confirmed_ur_bboxes
            ):
                continue
            if any(
                p["bbox_mm"][0] <= tx <= p["bbox_mm"][2]
                and p["bbox_mm"][1] <= ty <= p["bbox_mm"][3]
                and p.get("explicit_z_top_mm") is not None
                and float(p["explicit_z_top_mm"]) > (top_arch_storey_z + 300.0)
                for p in (beam_plans + column_plans + slab_plans)
            ):
                continue
            near_txts = [
                it[2] for it in text_items
                if (tx - 3000.0) <= it[0] <= (tx + 15000.0)
                and (ty - 3000.0) <= it[1] <= (ty + 3000.0)
                and it[2]
            ]
            he = _extract_high_elevs_in_texts([s] + near_txts)
            if not he or (max(he) - min(he)) > 50.0:
                continue
            ez_s = round(sum(he) / len(he), 2)
            # 查找包裹该标题的紧凑小图框，否则构造紧邻局部窗口
            encl_small = [
                sf for sf in small_frames
                if sf[0] <= tx <= sf[2] and sf[1] <= ty <= sf[3]
                and (sf[2] - sf[0]) <= 30000.0 and (sf[3] - sf[1]) <= 25000.0
            ]
            if encl_small:
                encl_small.sort(key=lambda sf: (sf[2] - sf[0]) * (sf[3] - sf[1]))
                sx0, sy0, sx1, sy1, slay = encl_small[0]
            else:
                sx0, sy0, sx1, sy1, slay = tx - 12000.0, ty - 3000.0, tx + 15000.0, ty + 18000.0, "UPPER_ROOF_WIN"
            ur_standalone_seq += 1
            sv_vid = f"ST-UR-{ur_standalone_seq:02d}"
            cand_stub = {
                "view_id": sv_vid,
                "storey_name": s[:28],
                "discipline": "struct",
                "bbox_mm": [round(sx0, 3), round(sy0, 3), round(sx1, 3), round(sy1, 3)],
            }
            sub_fr = None
            try:
                cand_a = align_floor_view(doc_struct, cand_stub, spec, reference_frame=arch_f1_frame)
                qc = cand_a.get("p07_qc") or verify_frame_alignment_p07(
                    cand_a, reference_frame=arch_f1_frame, max_residual_mm=ALIGNMENT_MAX_RESIDUAL_MM
                )
                cand_a["p07_qc"] = qc
                if qc["passed"] and float(cand_a.get("shared_axis_max_err_mm", 999.0)) <= ALIGNMENT_MAX_RESIDUAL_MM:
                    sub_fr = cand_a
            except Exception:
                pass
            if sub_fr is None and len(global_ref_cols) >= 4:
                loc_c = _extract_col_centroids_in_bbox(all_col_ents, [sx0, sy0, sx1, sy1])
                if len(loc_c) >= 4:
                    cand_pt = align_by_point_centroids_translation(
                        cand_stub,
                        loc_c,
                        global_ref_cols,
                        tol_mm=ALIGNMENT_MAX_RESIDUAL_MM,
                        min_inliers=4,
                        min_inlier_ratio=0.75,
                        reference_frame=arch_f1_frame,
                        alignment_mode="upper_roof_col_centroid_translation",
                    )
                    if (
                        cand_pt is not None
                        and (cand_pt.get("p07_qc") or {}).get("passed")
                        and float(cand_pt.get("shared_axis_max_err_mm", 999.0)) <= ALIGNMENT_MAX_RESIDUAL_MM
                    ):
                        sub_fr = cand_pt
            if sub_fr is None:
                continue
            b_lbls_s = sum(1 for px, py in beam_lbl_pts if sx0 <= px <= sx1 and sy0 <= py <= sy1)
            b_lines_s = sum(1 for px, py in beam_line_pts if sx0 <= px <= sx1 and sy0 <= py <= sy1)
            c_cnt_s = sum(1 for px, py in col_pts if sx0 <= px <= sx1 and sy0 <= py <= sy1)
            u_is_col_only = any(k in s for k in ("竖向构件", "柱平面", "柱配筋", "柱结构", "柱定位")) and "梁" not in s
            u_is_beam = (not u_is_col_only) and (any(k in s for k in ("梁配筋", "梁结构", "梁平法", "梁平面")) or b_lines_s >= 4)
            u_is_col = u_is_col_only or (c_cnt_s >= 4)
            u_is_slab = any(k in s for k in ("板配筋", "板平法", "楼板", "屋面板", "结构平面")) and not u_is_col_only
            if not (u_is_beam or u_is_col or u_is_slab):
                continue
            loc_it = [(it[2], it[0], it[1]) for it in text_items if sx0 <= it[0] <= sx1 and sy0 <= it[1] <= sy1 and it[2]]
            confirmed_ur_bboxes.append([sx0, sy0, sx1, sy1])
            sub_rec = {
                "view_id": sv_vid,
                "storey_name": s[:28],
                "discipline": "struct",
                "frame_layer": slay,
                "bbox_mm": [round(sx0, 3), round(sy0, 3), round(sx1, 3), round(sy1, 3)],
                "width_mm": round(sx1 - sx0, 1),
                "height_mm": round(sy1 - sy0, 1),
                "grid_count": 0,
                "beam_label_count": b_lbls_s,
                "beam_line_count": b_lines_s,
                "col_count": c_cnt_s,
                "found_count": 0,
                "titles": [s],
                "target_storey_ids": [],
                "explicit_z_top_mm": ez_s,
                "explicit_z_by_storey": {},
                "axis_col_top_overrides": extract_axis_column_top_overrides(loc_it, extra_texts=[s]),
                "zone_beam_elev_overrides": extract_zone_beam_elev_overrides(loc_it, extra_texts=[s]),
                "slab_thickness_specs": parse_slab_thickness_specs(loc_it),
                "is_beam": u_is_beam,
                "is_col": u_is_col,
                "is_dedicated_col_plan": u_is_col_only,
                "is_found": False,
                "is_slab": u_is_slab,
                "is_sloped_roof_beam_plan": False,
                "upper_roof_subplan": True,
                "frame": sub_fr,
            }
            if u_is_beam:
                beam_plans.append(dict(sub_rec))
            if u_is_col:
                column_plans.append(dict(sub_rec))
            if u_is_slab:
                slab_plans.append(dict(sub_rec))

    # 仅对“既无楼层映射、也无显式标高”的无标题梁图（如 004），按 Y 顺序挂接未覆盖楼层
    above_sids = [
        s["storey_id"]
        for s in sorted(arch_storeys, key=lambda s: float(s["elevation_mm"]))
        if not s["storey_id"].startswith("B") and s["storey_id"] != "F1"
    ]
    covered_beam_sids = {sid for p in beam_plans for sid in p["target_storey_ids"]}
    unlabeled_beams = [p for p in beam_plans if not p["target_storey_ids"] and p.get("explicit_z_top_mm") is None]
    if unlabeled_beams and above_sids:
        unlabeled_beams.sort(key=lambda p: p["bbox_mm"][1])
        remaining = [sid for sid in above_sids if sid not in covered_beam_sids]
        for p, sid in zip(unlabeled_beams, remaining):
            p["target_storey_ids"] = [sid]

    # 汇总已通过 P07 对齐的梁/板图标题显式结构标高（遵循 Codex resolve() 原则：一致才写入，冲突不猜）
    # 注意：纯“系梁/地梁/基础梁”视图仅代表梁标高，不得回填到楼层楼板 struct_top_z_mm（各梁图仍保留自身 explicit_z_by_storey）。
    elev_cands: dict[str, list[tuple[float, str]]] = {}
    for p in beam_plans + slab_plans:
        t_head = " ".join((p.get("titles") or [])[:3])
        is_tie_or_ground_beam_only = (
            any(k in t_head for k in ("系梁", "地梁", "基础梁"))
            and not any(k in t_head for k in ("楼板", "板配筋"))
        )
        if is_tie_or_ground_beam_only:
            continue
        ez_map = p.get("explicit_z_by_storey") or {}
        for sid, z_val in ez_map.items():
            elev_cands.setdefault(sid, []).append((float(z_val), str(p.get("view_id") or "")))
    struct_plan_elevs_mm: dict[str, float] = {}
    for sid, items in sorted(elev_cands.items()):
        zs = [z for z, _ in items]
        if max(zs) - min(zs) <= 10.0:
            struct_plan_elevs_mm[sid] = round(sum(zs) / len(zs), 2)
        else:
            vids = sorted({v for _, v in items if v})
            vals = sorted({round(z, 1) for z in zs})
            warnings.append(f"楼层 {sid} 结构图标题显式标高冲突 {vals} mm（视图 {vids}），已暂缓不覆盖")

    default_slab_thk = (
        float(global_slab_specs["default_thickness_mm"])
        if global_slab_specs["default_thickness_mm"] is not None
        else extract_default_slab_thickness_mm(doc_struct)
    )

    return {
        "beam_plans": beam_plans,
        "column_plans": column_plans,
        "foundation_plans": foundation_plans,
        "slab_plans": slab_plans,
        "global_x_axes_mm": dict((arch_f1_frame or {}).get("global_x_axes_mm") or {}),
        "global_y_axes_mm": dict((arch_f1_frame or {}).get("global_y_axes_mm") or {}),
        "struct_plan_elevs_mm": struct_plan_elevs_mm,
        "foundation_top_z_mm": foundation_top_z_mm,
        "is_raft_foundation": is_raft_foundation,
        "raft_thickness_mm": raft_thickness_mm,
        "beam_struct_drop_mm": extract_beam_struct_drop_mm(all_texts, arch_storeys),
        "default_slab_thickness_mm": default_slab_thk,
        "hollow_default_thickness_mm": global_slab_specs["hollow_default_mm"],
        "hollow_shaded_thickness_mm": global_slab_specs["hollow_shaded_mm"],
        "arch_struct_finish_diff_mm": global_slab_specs["arch_struct_finish_diff_mm"],
        "slab_thickness_specs": global_slab_specs,
        "held_views": held_views,
        "warnings": warnings,
    }
