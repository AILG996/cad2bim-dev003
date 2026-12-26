# -*- coding: utf-8 -*-
"""
楼梯（梯段 + 休息平台）与栏杆识别模块（通用版，零题号硬编码）。

核心原理：
1. 楼梯识别：
   - 提取楼梯图层（STRS / STAIR / 楼梯，排除 RAIL）的踏步线段并转换至全局坐标；
   - 将长度 700..2800 mm 的平行线段按方向聚类，寻找连续 ≥ 5 条、相邻间距 200..380 mm
     且沿线投影重叠 ≥ 70% 的等距踏步组，形成梯段；
   - 将空间邻近（≤ 2500 mm）的梯段聚为楼梯间，生成：
     * 离散阶梯闭合体 `IfcStairFlight`（严格闭合 Body，双跑分别从 z_bottom→z_mid 与 z_mid→z_top）；
     * 中间休息平台 `IfcSlab(PredefinedType="LANDING")`（在 z_mid 处）；
     * 楼梯井洞口多边形 `stairwell_polygons`（供上一层楼板扣洞）。
2. 栏杆识别：
   - 通道 A：直接提取栏杆图层（RAIL / BALU / 栏杆 / 栏板 / 扶手）的线段，按 80 mm 厚、1100 mm 高生成 `IfcRailing`；
   - 通道 B：在检出的每跑梯段内侧边自动补建随阶梯上升的护栏（厚 60 mm，高 950 mm）。
"""

from __future__ import annotations

import math
import re
from collections import defaultdict

from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree

from cad2bim.geo.grid_aligner import apply_transform_2d
from cad2bim.views.dxf_utils import (
    decode_dxf_escapes,
    decode_layer_name,
    get_effective_handle,
    get_text_anchor_xy,
    get_text_content,
    iter_filtered_entities,
    resolve_entity_handle_and_path,
)

_WIN_RAIL_H_RE = re.compile(r"护窗栏杆[^。；\n]{0,12}(?:高|H\s*=)\s*(\d+(?:\.\d+)?)")
_STAIR_RAIL_H_RE = re.compile(r"楼梯(?:斜段)?(?:栏杆|扶手)[^。；\n]{0,16}(?:高|H\s*=|起高|≥)\s*(\d+(?:\.\d+)?)")
_LAND_RAIL_H_RE = re.compile(r"(?:水平(?:栏杆|扶手)|平台(?:栏杆|扶手))[^。；\n]{0,18}(?:高|H\s*=|为|不低于)\s*(\d+(?:\.\d+)?)")
_INVALID_HANDLE_TOKENS = {"", "none", "null", "polygonized"}

_STAIR_BLOCK_TOKENS_EN = ("FSTR", "STAIR", "STRS")
_STAIR_BLOCK_LT_RE = re.compile(r"(?:^|[^A-Z0-9])LT(?:\d|[_\-$]|$)")
_STAIR_BLOCK_TOKENS_CN = ("楼梯", "楼、电梯", "楼电梯")

_RAILING_BLOCK_TOKENS_EN = ("RAIL", "RAILING", "HANDRAIL", "BALU", "HDRL", "GUARD")
_RAILING_BLOCK_TOKENS_CN = ("栏杆", "栏板", "扶手", "护栏", "护窗")

_SEC_ELEV_MARK_RE = re.compile(
    r"^(?:%%[pP]|±|\+)?(-?\d+\.\d{1,3})(?:\s*[\(（]([^\)）]{1,18})[\)）])?$"
)
_INLINE_LANDING_ELEV_RE = re.compile(
    r"(?:休息平台|楼梯平台|中间平台|半平台|平台标高|梯段平台)[^0-9\-+±]{0,12}(?:%%[pP]|±|\+)?(-?\d+\.\d{1,3})"
)
_NON_STAIR_ELEV_KWS = (
    "窗", "门", "过梁", "女儿墙", "屋顶", "屋面", "室外", "地坪", "檐口", "顶标高", "梁底", "底标高",
)
_LANDING_ELEV_KWS = ("平台", "休息", "梯", "LANDING", "STAIR")


def _merge_handles(*handle_lists) -> list[str]:
    """合并并去重真实 DXF 句柄列表（保序、剔除 None/空串/伪句柄）。"""
    merged: list[str] = []
    seen: set[str] = set()
    for hlist in handle_lists:
        if not hlist:
            continue
        for h in hlist:
            if h is None:
                continue
            s = str(h).strip()
            if s.lower() in _INVALID_HANDLE_TOKENS:
                continue
            if s not in seen:
                seen.add(s)
                merged.append(s)
    return merged


def _is_stair_block_name(block_name: str) -> bool:
    """判定图块名是否属于楼梯/梯段块（支持 MIF 解码，涵盖 fstr/stair/LT01/楼梯）。"""
    if not block_name:
        return False
    dec = decode_layer_name(block_name)
    u = dec.upper()
    if any(skip in u for skip in ("RAIL", "BALU", "HDRL", "HANDRAIL", "GUARD", "TEXT", "DIM", "IDEN", "SYMB", "TAB", "TITLE")):
        return False
    if any(skip_cn in dec for skip_cn in ("栏杆", "栏板", "扶手", "护栏", "文字", "标注", "图签", "会签")):
        return False
    return (
        any(k in u for k in _STAIR_BLOCK_TOKENS_EN)
        or bool(_STAIR_BLOCK_LT_RE.search(u))
        or any(k in dec for k in _STAIR_BLOCK_TOKENS_CN)
    )


def _is_railing_block_name(block_name: str) -> bool:
    """判定图块名是否属于栏杆/扶手块（支持 MIF 解码，排除会签栏/图签等非栏杆块）。"""
    if not block_name:
        return False
    dec = decode_layer_name(block_name)
    u = dec.upper()
    if any(skip in u for skip in ("TEXT", "DIM", "IDEN", "SYMB", "HATCH", "NOTE", "TAB", "TITLE")):
        return False
    if any(skip_cn in dec for skip_cn in ("文字", "标注", "尺寸", "填充", "图签", "会签")):
        return False
    return any(k in u for k in _RAILING_BLOCK_TOKENS_EN) or any(
        k in dec for k in _RAILING_BLOCK_TOKENS_CN
    )


def _is_stair_layer(layer_name: str) -> bool:
    dec = decode_layer_name(layer_name)
    u = dec.upper()
    if any(skip in u for skip in ("RAIL", "TEXT", "DIM", "IDEN", "SYMB", "TAB")):
        return False
    if any(skip_cn in dec for skip_cn in ("栏杆", "栏板", "扶手", "文字", "标注")):
        return False
    return any(k in u for k in ("STRS", "STAIR")) or any(
        k in dec for k in ("楼梯", "楼、电梯", "楼电梯")
    )


def _is_railing_layer(layer_name: str) -> bool:
    dec = decode_layer_name(layer_name)
    u = dec.upper()
    if any(skip in u for skip in ("TEXT", "DIM", "IDEN", "SYMB", "HATCH", "NOTE", "TAB")):
        return False
    if any(skip_cn in dec for skip_cn in ("文字", "标注", "尺寸", "填充")):
        return False
    return any(k in u for k in ("RAIL", "BALU", "HDRL", "HANDRAIL", "GUARD")) or any(
        k in dec for k in ("栏杆", "栏板", "扶手", "护栏", "护窗")
    )


def _iter_nested_line_records(
    doc,
    layer_pred,
    block_name_pred,
    *,
    cache_tag: str,
    max_depth: int = 3,
    min_hits: int = 1,
) -> list[tuple[tuple[float, float], tuple[float, float], str, str | None, list[str]]]:
    """
    递归展开模型空间及嵌套 INSERT 块（max_depth=3，带循环保护与块级缓存），提取匹配的线段：
    支持 `layer == '0'` 且块名匹配（如 `fstr` / `LT01` / `stair` / `railing`）的嵌套图块，
    并通过 `resolve_entity_handle_and_path` / `get_effective_handle` 为每条虚拟线段解析真实 DXF 句柄与父级 INSERT 路径。

    返回列表每项为 `(pa_xy, pb_xy, eff_layer_decoded, effective_handle, insert_path)`。
    """
    msp = doc.modelspace()
    sig = (cache_tag, max_depth, min_hits, len(msp), len(doc.blocks))
    cache_map = getattr(doc, "_cad2bim_stair_rail_line_cache", None)
    if isinstance(cache_map, dict) and sig in cache_map:
        return cache_map[sig]

    blk_cache: dict[tuple[str, bool], bool] = {}

    def _block_has_target(block_name: str, inherited_match: bool, depth: int, active: set[str]) -> bool:
        key = (block_name, inherited_match)
        if key in blk_cache:
            return blk_cache[key]
        if depth > max_depth or block_name in active:
            return False
        try:
            blk = doc.blocks.get(block_name)
        except Exception:
            blk_cache[key] = False
            return False
        if blk is None:
            blk_cache[key] = False
            return False
        active.add(block_name)
        hits = 0
        found = False
        try:
            for ent in blk:
                et = ent.dxftype()
                ly = str(ent.dxf.get("layer", "0") or "0")
                if et in ("LINE", "LWPOLYLINE"):
                    if layer_pred(ly) or (ly == "0" and inherited_match):
                        hits += 1
                        if hits >= min_hits:
                            found = True
                            break
                elif et == "INSERT" and depth < max_depth:
                    sub_name = str(ent.dxf.get("name", "") or "")
                    if not sub_name or sub_name in active:
                        continue
                    sub_inh = bool(
                        layer_pred(ly) or block_name_pred(sub_name) or (ly == "0" and inherited_match)
                    )
                    if _block_has_target(sub_name, sub_inh, depth + 1, active):
                        found = True
                        break
        finally:
            active.discard(block_name)
        blk_cache[key] = found
        return found

    records: list[tuple[tuple[float, float], tuple[float, float], str, str | None, list[str]]] = []

    def _walk(
        entities,
        depth: int,
        inherited_layer: str | None,
        inherited_match: bool,
        insert_path: tuple[str, ...],
        active_blocks: frozenset[str],
    ) -> None:
        for ent in entities:
            et = ent.dxftype()
            raw_ly = str(ent.dxf.get("layer", "0") or "0")
            eff_ly = inherited_layer if (inherited_layer and raw_ly == "0") else raw_ly
            if et == "INSERT":
                if depth >= max_depth:
                    continue
                blk_name = str(ent.dxf.get("name", "") or "")
                if not blk_name or blk_name in active_blocks:
                    continue
                ins_match = bool(
                    layer_pred(eff_ly) or block_name_pred(blk_name) or (raw_ly == "0" and inherited_match)
                )
                if not _block_has_target(blk_name, ins_match, depth + 1, set(active_blocks)):
                    continue
                ins_h, _ = resolve_entity_handle_and_path(ent, insert_path)
                ins_h = ins_h or get_effective_handle(ent, fallback_handles=insert_path)
                next_path = (
                    (*insert_path, ins_h)
                    if (ins_h and (not insert_path or insert_path[-1] != ins_h))
                    else insert_path
                )
                child_inh_layer = (
                    eff_ly
                    if layer_pred(eff_ly)
                    else (decode_layer_name(blk_name) if block_name_pred(blk_name) else inherited_layer)
                )
                try:
                    children = list(ent.virtual_entities())
                except Exception:
                    continue
                _walk(children, depth + 1, child_inh_layer, ins_match, next_path, active_blocks | {blk_name})
            elif et in ("LINE", "LWPOLYLINE"):
                if not (layer_pred(eff_ly) or (raw_ly == "0" and inherited_match)):
                    continue
                eff_h, eff_path = resolve_entity_handle_and_path(ent, insert_path)
                eff_h = eff_h or get_effective_handle(ent, fallback_handles=insert_path)
                dec_ly = decode_layer_name(eff_ly)
                if et == "LINE":
                    s, t = ent.dxf.start, ent.dxf.end
                    records.append(((float(s.x), float(s.y)), (float(t.x), float(t.y)), dec_ly, eff_h, eff_path))
                else:
                    pts = [(float(p[0]), float(p[1])) for p in ent.get_points()]
                    for pa, pb in zip(pts, pts[1:]):
                        records.append((pa, pb, dec_ly, eff_h, eff_path))
                    if ent.closed and len(pts) >= 3:
                        records.append((pts[-1], pts[0], dec_ly, eff_h, eff_path))

    _walk(msp, 0, None, False, (), frozenset())
    try:
        cmap = getattr(doc, "_cad2bim_stair_rail_line_cache", None)
        if not isinstance(cmap, dict):
            cmap = {}
            setattr(doc, "_cad2bim_stair_rail_line_cache", cmap)
        cmap[sig] = records
    except Exception:
        pass
    return records


def _classify_stair_dir_token(raw_txt: str) -> str | None:
    """判定是否为独立的楼梯上下行指向文字（支持 上/下/UP/DN，排除干扰词）。"""
    txt = decode_dxf_escapes(raw_txt or "").strip()
    if not txt or len(txt) > 4:
        return None
    if any(sk in txt for sk in ("地", "以", "人", "阶", "步", "层", "间", "口")):
        return None
    tu = txt.upper().replace(" ", "")
    if txt in ("上", "上↑", "上行") or tu in ("UP", "UP↑", "↑UP"):
        return "up"
    if txt in ("下", "下↓", "下行") or tu in ("DN", "DOWN", "DN↓", "↓DN"):
        return "down"
    return None


def _iter_nested_dir_markers_raw(
    doc_arch,
    *,
    max_depth: int = 3,
) -> list[tuple[str, float, float, str, str | None, list[str]]]:
    """递归提取模型空间、块 ATTRIB 及嵌套块内的独立楼梯方向文字（支持 '0' 层与楼梯块）。"""
    msp = doc_arch.modelspace()
    sig = ("dir_markers", max_depth, len(msp), len(doc_arch.blocks))
    cache_map = getattr(doc_arch, "_cad2bim_stair_dir_cache", None)
    if isinstance(cache_map, dict) and sig in cache_map:
        return cache_map[sig]

    blk_cache: dict[str, bool] = {}

    def _block_has_dir_text(blk_name: str, depth: int, active: set[str]) -> bool:
        if blk_name in blk_cache:
            return blk_cache[blk_name]
        if depth > max_depth or blk_name in active:
            return False
        try:
            blk = doc_arch.blocks.get(blk_name)
        except Exception:
            blk_cache[blk_name] = False
            return False
        if blk is None:
            blk_cache[blk_name] = False
            return False
        active.add(blk_name)
        found = False
        try:
            for ent in blk:
                et = ent.dxftype()
                if et in ("TEXT", "MTEXT"):
                    if _classify_stair_dir_token(get_text_content(ent)) is not None:
                        found = True
                        break
                elif et == "INSERT":
                    for att in getattr(ent, "attribs", ()):
                        raw = str(att.dxf.get("text", "") or "")
                        if _classify_stair_dir_token(raw) is not None:
                            found = True
                            break
                    if found:
                        break
                    if depth < max_depth:
                        sub = str(ent.dxf.get("name", "") or "")
                        if sub and sub not in active and _block_has_dir_text(sub, depth + 1, active):
                            found = True
                            break
        finally:
            active.discard(blk_name)
        blk_cache[blk_name] = found
        return found

    out: list[tuple[str, float, float, str, str | None, list[str]]] = []

    def _walk(
        entities,
        depth: int,
        insert_path: tuple[str, ...],
        active_blocks: frozenset[str],
    ) -> None:
        for ent in entities:
            et = ent.dxftype()
            if et in ("TEXT", "MTEXT"):
                txt = get_text_content(ent).strip()
                kind = _classify_stair_dir_token(txt)
                if kind is not None:
                    tx, ty = get_text_anchor_xy(ent)
                    eff_h, eff_path = resolve_entity_handle_and_path(ent, insert_path)
                    eff_h = eff_h or get_effective_handle(ent, fallback_handles=insert_path)
                    out.append((kind, float(tx), float(ty), txt, eff_h, eff_path))
            elif et == "INSERT":
                ins_h, _ = resolve_entity_handle_and_path(ent, insert_path)
                ins_h = ins_h or get_effective_handle(ent, fallback_handles=insert_path)
                next_path = (
                    (*insert_path, ins_h)
                    if (ins_h and (not insert_path or insert_path[-1] != ins_h))
                    else insert_path
                )
                for att in getattr(ent, "attribs", ()):
                    raw = decode_dxf_escapes(str(att.dxf.get("text", "") or "")).strip()
                    kind = _classify_stair_dir_token(raw)
                    if kind is not None:
                        ax, ay = get_text_anchor_xy(att)
                        ah, ap = resolve_entity_handle_and_path(att, next_path)
                        ah = ah or get_effective_handle(att, fallback_handles=next_path)
                        out.append((kind, float(ax), float(ay), raw, ah, ap))
                if depth < max_depth:
                    blk_name = str(ent.dxf.get("name", "") or "")
                    if blk_name and blk_name not in active_blocks and _block_has_dir_text(blk_name, depth + 1, set(active_blocks)):
                        try:
                            children = list(ent.virtual_entities())
                        except Exception:
                            continue
                        _walk(children, depth + 1, next_path, active_blocks | {blk_name})

    _walk(msp, 0, (), frozenset())
    try:
        cmap = getattr(doc_arch, "_cad2bim_stair_dir_cache", None)
        if not isinstance(cmap, dict):
            cmap = {}
            setattr(doc_arch, "_cad2bim_stair_dir_cache", cmap)
        cmap[sig] = out
    except Exception:
        pass
    return out


def _extract_stair_dir_markers(doc_arch, bbox_mm: list[float], mat: list[list[float]]) -> list[dict]:
    """提取平面内独立的 `上` / `下` / `UP` / `DN` 楼梯指向文字（支持嵌套 '0' 层图块与 MIF 解码）。"""
    x0, y0, x1, y1 = bbox_mm
    markers: list[dict] = []
    seen: set[tuple[str, int, int]] = set()
    for kind, tx, ty, txt, eff_h, eff_path in _iter_nested_dir_markers_raw(doc_arch, max_depth=3):
        if not (x0 <= tx <= x1 and y0 <= ty <= y1):
            continue
        gx, gy = apply_transform_2d((tx, ty), mat)
        key = (kind, int(round(gx / 20.0)), int(round(gy / 20.0)))
        if key in seen:
            continue
        seen.add(key)
        markers.append({
            "kind": kind,
            "x": float(gx),
            "y": float(gy),
            "text": txt,
            "handle": eff_h,
            "insert_path": list(eff_path),
        })
    return markers


def _iter_section_and_note_texts(doc_arch, *, max_depth: int = 3) -> list[tuple[float, float, str, str]]:
    """收集模型空间、ATTRIB 及含剖面/标高/楼梯/栏杆注释的嵌套块内文字（循环保护 + 缓存）。"""
    msp = doc_arch.modelspace()
    sig = ("sec_note_texts", max_depth, len(msp), len(doc_arch.blocks))
    cache_map = getattr(doc_arch, "_cad2bim_stair_sec_text_cache", None)
    if isinstance(cache_map, dict) and sig in cache_map:
        return cache_map[sig]

    blk_cache: dict[str, bool] = {}

    def _is_interesting_text(txt: str, layer: str) -> bool:
        if not txt:
            return False
        if any(k in txt for k in ("剖面", "楼梯", "平台", "梯段", "护窗", "栏杆", "扶手", "护栏")):
            return True
        if _SEC_ELEV_MARK_RE.match(txt) or _INLINE_LANDING_ELEV_RE.search(txt):
            return True
        lu = decode_layer_name(layer).upper()
        return any(k in lu for k in ("ELEV", "LEVL", "STAIR", "STRS", "RAIL"))

    def _blk_has_interesting(blk_name: str, depth: int, active: set[str]) -> bool:
        if blk_name in blk_cache:
            return blk_cache[blk_name]
        if depth > max_depth or blk_name in active:
            return False
        try:
            blk = doc_arch.blocks.get(blk_name)
        except Exception:
            blk_cache[blk_name] = False
            return False
        if blk is None:
            blk_cache[blk_name] = False
            return False
        active.add(blk_name)
        found = False
        try:
            for ent in blk:
                et = ent.dxftype()
                if et in ("TEXT", "MTEXT"):
                    if _is_interesting_text(get_text_content(ent), str(ent.dxf.get("layer", "") or "")):
                        found = True
                        break
                elif et == "INSERT":
                    for att in getattr(ent, "attribs", ()):
                        atxt = decode_dxf_escapes(str(att.dxf.get("text", "") or "")).strip()
                        if _is_interesting_text(atxt, str(att.dxf.get("layer", "") or "")):
                            found = True
                            break
                    if found:
                        break
                    if depth < max_depth:
                        sub = str(ent.dxf.get("name", "") or "")
                        if sub and sub not in active and _blk_has_interesting(sub, depth + 1, active):
                            found = True
                            break
        finally:
            active.discard(blk_name)
        blk_cache[blk_name] = found
        return found

    out: list[tuple[float, float, str, str]] = []
    seen: set[tuple[int, int, str]] = set()

    def _add(px: float, py: float, txt: str, ly: str) -> None:
        if not txt:
            return
        k = (int(round(px)), int(round(py)), txt)
        if k in seen:
            return
        seen.add(k)
        out.append((float(px), float(py), txt, decode_layer_name(ly)))

    def _walk(entities, depth: int, active_blocks: frozenset[str]) -> None:
        for ent in entities:
            et = ent.dxftype()
            if et in ("TEXT", "MTEXT"):
                txt = get_text_content(ent)
                if txt:
                    px, py = get_text_anchor_xy(ent)
                    _add(px, py, txt, str(ent.dxf.get("layer", "") or ""))
            elif et == "INSERT":
                for att in getattr(ent, "attribs", ()):
                    atxt = decode_dxf_escapes(str(att.dxf.get("text", "") or "")).replace("\r", " ").replace("\n", " ").strip()
                    if atxt:
                        ax, ay = get_text_anchor_xy(att)
                        _add(ax, ay, atxt, str(att.dxf.get("layer", "") or ""))
                if depth < max_depth:
                    blk_name = str(ent.dxf.get("name", "") or "")
                    if blk_name and blk_name not in active_blocks and _blk_has_interesting(blk_name, depth + 1, set(active_blocks)):
                        try:
                            children = list(ent.virtual_entities())
                        except Exception:
                            continue
                        _walk(children, depth + 1, active_blocks | {blk_name})

    _walk(msp, 0, frozenset())
    try:
        cmap = getattr(doc_arch, "_cad2bim_stair_sec_text_cache", None)
        if not isinstance(cmap, dict):
            cmap = {}
            setattr(doc_arch, "_cad2bim_stair_sec_text_cache", cmap)
        cmap[sig] = out
    except Exception:
        pass
    return out


def extract_stair_landing_elevations_from_sections(
    doc_arch,
    storeys: list[dict],
) -> dict[str, list[float]]:
    """
    从建筑图剖面视图（`剖面图`）及楼梯间标高标注中提取相邻楼层之间的中间休息平台标高（mm）。

    规则：
    - 仅接受严格落在相邻楼层区间 `(z_lo + 400.0 < z_cand < z_hi - 400.0)` 内的候选值；
    - 剔除主楼层标高（±150 mm）及窗台/门/女儿墙/室外地坪等非楼梯标高；
    - 通过剖面图锚点 + 相邻楼层标高同列/同区校验、楼梯关键词邻近性或半层高区间（0.25..0.75）过滤噪声；
    - 返回 `{storey_id: [landing_z_mm, ...]}`（升序去重）。
    """
    if doc_arch is None or not storeys:
        return {}

    # 1. 归一化楼层区间 [(storey_id, z_lo, z_hi)]
    parsed_storeys: list[dict] = []
    for st in storeys:
        sid = str(st.get("storey_id") or "").strip()
        if not sid:
            continue
        if st.get("z_bottom_mm") is not None:
            z_lo = float(st["z_bottom_mm"])
        elif st.get("elevation_mm") is not None:
            z_lo = float(st["elevation_mm"])
        else:
            continue
        z_hi = float(st["z_top_mm"]) if st.get("z_top_mm") is not None else None
        parsed_storeys.append({"storey_id": sid, "z_lo": z_lo, "z_hi": z_hi})

    if not parsed_storeys:
        return {}

    # 合并同 storey_id（保留最小 z_lo 与显式 z_hi）并按标高升序排列
    by_sid: dict[str, dict] = {}
    for item in parsed_storeys:
        sid = item["storey_id"]
        if sid not in by_sid:
            by_sid[sid] = dict(item)
        else:
            if item["z_lo"] < by_sid[sid]["z_lo"]:
                by_sid[sid]["z_lo"] = item["z_lo"]
            if by_sid[sid]["z_hi"] is None and item["z_hi"] is not None:
                by_sid[sid]["z_hi"] = item["z_hi"]

    ordered = sorted(by_sid.values(), key=lambda s: s["z_lo"])
    intervals: list[tuple[str, float, float]] = []
    main_elevs_mm: list[float] = []
    for idx, st in enumerate(ordered):
        z_lo = st["z_lo"]
        main_elevs_mm.append(z_lo)
        z_hi = st["z_hi"]
        if z_hi is None and idx + 1 < len(ordered):
            z_hi = ordered[idx + 1]["z_lo"]
        if z_hi is not None:
            main_elevs_mm.append(z_hi)
            if z_hi - z_lo >= 1500.0:
                intervals.append((st["storey_id"], z_lo, z_hi))

    if not intervals:
        return {}

    # 2. 收集文字、剖面锚点、楼梯锚点与标高候选
    all_texts = _iter_section_and_note_texts(doc_arch, max_depth=3)
    section_anchors: list[tuple[float, float, str]] = []
    stair_anchors: list[tuple[float, float, str]] = []
    elev_marks: list[dict] = []

    for px, py, txt, ly in all_texts:
        t_clean = txt.strip()
        tu = t_clean.upper()
        if len(t_clean) <= 30 and ("剖面" in t_clean or "SECTION" in tu) and not any(
            sk in t_clean for sk in ("见", "详参", "详见", "施工图")
        ):
            section_anchors.append((px, py, t_clean))
        if len(t_clean) <= 40 and (
            any(k in t_clean for k in ("楼梯", "休息平台", "中间平台", "梯段"))
            or any(k in tu for k in ("STAIR", "LANDING"))
        ):
            stair_anchors.append((px, py, t_clean))

        # 解析行内平台标高（如 `休息平台 +1.800`）
        m_in = _INLINE_LANDING_ELEV_RE.search(t_clean)
        if m_in:
            try:
                val_m = float(m_in.group(1))
            except ValueError:
                val_m = 9999.0
            if -30.0 <= val_m <= 200.0:
                elev_marks.append({
                    "x": px, "y": py, "z_mm": round(val_m * 1000.0, 1),
                    "tag": "平台", "txt": t_clean, "layer": ly,
                    "is_explicit_landing": True, "has_sign_or_3dec": True,
                })
                continue

        # 解析独立标高标注（如 `+1.800`, `±0.000`, `4.200`, `1.800(平台)`）
        m_el = _SEC_ELEV_MARK_RE.match(t_clean)
        if not m_el:
            continue
        num_str = m_el.group(1)
        tag = (m_el.group(2) or "").strip()
        try:
            val_m = float(num_str)
        except ValueError:
            continue
        if not (-30.0 <= val_m <= 200.0):
            continue
        dec_part = num_str.split(".")[1] if "." in num_str else ""
        ly_u = ly.upper()
        is_elev_layer = ("ELEV" in ly_u) or ("LEVL" in ly_u) or ("标高" in ly)
        has_sign = t_clean.startswith(("+", "-", "±", "%%p", "%%P"))
        if len(dec_part) < 2 and not (is_elev_layer or has_sign):
            continue
        is_explicit_landing = any(k in tag.upper() or k in tag for k in _LANDING_ELEV_KWS)
        # 剔除显式非楼梯标高（如窗台/门/女儿墙/室外地坪），除非明确带平台/楼梯字样
        if not is_explicit_landing and any(nk in tag or nk in t_clean for nk in _NON_STAIR_ELEV_KWS):
            continue
        elev_marks.append({
            "x": px, "y": py, "z_mm": round(val_m * 1000.0, 1),
            "tag": tag, "txt": t_clean, "layer": ly,
            "is_explicit_landing": is_explicit_landing,
            "has_sign_or_3dec": bool(has_sign or len(dec_part) == 3 or is_elev_layer),
        })

    if not elev_marks:
        return {}

    # 3. 逐楼层筛选中间平台标高
    result: dict[str, list[float]] = {}
    for sid, z_lo, z_hi in intervals:
        h = z_hi - z_lo
        cand_scores: list[tuple[float, int]] = []  # (z_mm, priority_weight)

        # 预收集各个剖面图区域内的主楼层标高 Y 坐标（用于验证剖面标高列有效性及 Y 单调性）
        sec_regions: list[tuple[float, float, list[float], list[float], bool]] = []
        for sx, sy, stxt in section_anchors:
            lo_ys = [
                m["y"] for m in elev_marks
                if abs(m["x"] - sx) <= 40000.0 and -15000.0 <= (m["y"] - sy) <= 50000.0
                and abs(m["z_mm"] - z_lo) <= 100.0
            ]
            hi_ys = [
                m["y"] for m in elev_marks
                if abs(m["x"] - sx) <= 40000.0 and -15000.0 <= (m["y"] - sy) <= 50000.0
                and abs(m["z_mm"] - z_hi) <= 100.0
            ]
            has_stair_kw = ("楼梯" in stxt) or any(
                abs(ax - sx) <= 25000.0 and -10000.0 <= (ay - sy) <= 45000.0
                for ax, ay, _ in stair_anchors
            )
            sec_regions.append((sx, sy, lo_ys, hi_ys, has_stair_kw))

        for m in elev_marks:
            zc = m["z_mm"]
            if not (z_lo + 400.0 < zc < z_hi - 400.0):
                continue
            # 排除与任意主楼层标高重合（±150 mm）的值
            if any(abs(zc - mz) <= 150.0 for mz in main_elevs_mm):
                continue
            frac = (zc - z_lo) / h
            weight = 0

            # 条件 1：显式平台/休息平台标高文字
            if m["is_explicit_landing"] and 0.15 <= frac <= 0.85:
                weight = max(weight, 5)

            # 条件 2：位于剖面图区域且处于半层高带 (0.25..0.75)
            if 0.25 <= frac <= 0.75:
                for sx, sy, lo_ys, hi_ys, has_stair_kw in sec_regions:
                    if not (abs(m["x"] - sx) <= 40000.0 and -15000.0 <= (m["y"] - sy) <= 50000.0):
                        continue
                    if not (lo_ys or hi_ys or has_stair_kw):
                        continue
                    # 若上下主楼层标高均在同剖面内，核验候选 Y 位于两层之间（允许 350 mm 标注避让）
                    if lo_ys and hi_ys:
                        y_lo_min = min(lo_ys)
                        y_hi_max = max(hi_ys)
                        if y_hi_max > y_lo_min + 200.0:
                            if not (y_lo_min - 350.0 <= m["y"] <= y_hi_max + 350.0):
                                continue
                            weight = max(weight, 4 if has_stair_kw else 3)
                        else:
                            weight = max(weight, 2)
                    elif has_stair_kw or m["has_sign_or_3dec"]:
                        weight = max(weight, 3 if has_stair_kw else 2)

            # 条件 3：楼梯大样/平面楼梯关键词近邻（<= 5000 mm）+ 半层高带
            if weight == 0 and 0.25 <= frac <= 0.75 and m["has_sign_or_3dec"]:
                if any(math.hypot(m["x"] - ax, m["y"] - ay) <= 5000.0 for ax, ay, _ in stair_anchors):
                    weight = 2

            if weight > 0:
                cand_scores.append((zc, weight))

        if not cand_scores:
            continue

        # 按 ±20 mm 容差聚类投票，优先保留高权重/高频的真实平台标高
        cand_scores.sort(key=lambda t: t[0])
        clusters: list[list[tuple[float, int]]] = []
        for zc, w in cand_scores:
            if not clusters or abs(zc - clusters[-1][-1][0]) > 20.0:
                clusters.append([(zc, w)])
            else:
                clusters[-1].append((zc, w))

        # 汇总每簇加权均值与总权重
        ranked: list[tuple[int, float]] = []
        for cl in clusters:
            tot_w = sum(w for _, w in cl)
            mean_z = round(sum(z * w for z, w in cl) / tot_w, 1)
            ranked.append((tot_w, mean_z))
        ranked.sort(key=lambda t: (-t[0], abs(t[1] - (z_lo + 0.5 * h))))
        # 最多保留前 4 个互异候选并按标高升序输出
        top_zs = sorted(z for _, z in ranked[:4])
        if top_zs:
            result[sid] = top_zs

    return result


def _parse_valid_rail_height_mm(raw_val: str, lo_mm: float, hi_mm: float) -> float | None:
    try:
        v = float(raw_val)
    except Exception:
        return None
    if 0.85 <= v <= 1.25:
        v *= 1000.0
    elif not (850.0 <= v <= 1250.0):
        return None
    return max(lo_mm, min(hi_mm, v))


def _extract_railing_heights_from_doc(doc_arch) -> dict[str, float]:
    """从建筑图文字注释中自动解析护窗/楼梯斜段/水平平台栏杆高度（毫米）。"""
    heights = {
        "window_rail_h_mm": 900.0,
        "stair_rail_h_mm": 950.0,
        "landing_rail_h_mm": 1050.0,
    }
    found = {"window_rail_h_mm": False, "stair_rail_h_mm": False, "landing_rail_h_mm": False}
    for _px, _py, txt, _ly in _iter_section_and_note_texts(doc_arch, max_depth=3):
        if not txt:
            continue
        if not found["window_rail_h_mm"] and "护窗栏杆" in txt:
            m = _WIN_RAIL_H_RE.search(txt)
            if m:
                h = _parse_valid_rail_height_mm(m.group(1), 850.0, 1200.0)
                if h is not None:
                    heights["window_rail_h_mm"] = h
                    found["window_rail_h_mm"] = True
        if not found["stair_rail_h_mm"] and "楼梯" in txt:
            m = _STAIR_RAIL_H_RE.search(txt)
            if m:
                h = _parse_valid_rail_height_mm(m.group(1), 900.0, 1150.0)
                if h is not None:
                    heights["stair_rail_h_mm"] = h
                    found["stair_rail_h_mm"] = True
        if not found["landing_rail_h_mm"] and ("水平" in txt or "平台" in txt):
            m = _LAND_RAIL_H_RE.search(txt)
            if m:
                h = _parse_valid_rail_height_mm(m.group(1), 950.0, 1200.0)
                if h is not None:
                    heights["landing_rail_h_mm"] = h
                    found["landing_rail_h_mm"] = True
        if all(found.values()):
            break
    return heights


def _make_sloped_prism_railing(
    element_id: str,
    storey_id: str,
    storey_name: str,
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
    z_start_mm: float,
    z_end_mm: float,
    rail_h_mm: float,
    thick_mm: float,
    handles: list[str],
    source_type: str,
    confidence: float = 0.72,
    insert_path: list[str] | None = None,
) -> dict | None:
    """构造严格朝外 CCW、闭合水密的 8 顶点 12 三角面斜棱柱护栏（附带 2D 投影 profile_mm 供包络过滤）。"""
    sx, sy = float(start_xy[0]), float(start_xy[1])
    ex, ey = float(end_xy[0]), float(end_xy[1])
    dx, dy = ex - sx, ey - sy
    ln = math.hypot(dx, dy)
    if ln < 80.0 or float(rail_h_mm) < 100.0:
        return None
    dux, duy = dx / ln, dy / ln
    dnx, dny = -duy, dux
    ht = float(thick_mm) * 0.5
    zs = float(z_start_mm)
    ze = float(z_end_mm)
    rh = float(rail_h_mm)

    verts = [
        [round(sx - dnx * ht, 2), round(sy - dny * ht, 2), round(zs, 2)],
        [round(ex - dnx * ht, 2), round(ey - dny * ht, 2), round(ze, 2)],
        [round(ex + dnx * ht, 2), round(ey + dny * ht, 2), round(ze, 2)],
        [round(sx + dnx * ht, 2), round(sy + dny * ht, 2), round(zs, 2)],
        [round(sx - dnx * ht, 2), round(sy - dny * ht, 2), round(zs + rh, 2)],
        [round(ex - dnx * ht, 2), round(ey - dny * ht, 2), round(ze + rh, 2)],
        [round(ex + dnx * ht, 2), round(ey + dny * ht, 2), round(ze + rh, 2)],
        [round(sx + dnx * ht, 2), round(sy + dny * ht, 2), round(zs + rh, 2)],
    ]
    faces = [
        [0, 3, 2], [0, 2, 1],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [3, 7, 6], [3, 6, 2],
        [0, 4, 7], [0, 7, 3],
        [1, 2, 6], [1, 6, 5],
    ]
    profile_2d = [[verts[i][0], verts[i][1]] for i in range(4)]
    return {
        "element_id": element_id,
        "category": "railing",
        "ifc_class": "IfcRailing",
        "predefined_type": None,
        "storey_id": storey_id,
        "storey_name": storey_name,
        "geometry_type": "triangulated_mesh",
        "vertices_mm": verts,
        "faces": faces,
        "profile_mm": profile_2d,
        "z_bottom_mm": round(min(zs, ze), 2),
        "z_top_mm": round(max(zs, ze) + rh, 2),
        "host_id": None,
        "parent_id": None,
        "provenance": {
            "file": "architecture.dxf",
            "view_id": storey_id,
            "handles": _merge_handles(handles),
            "insert_path": list(insert_path or []),
            "source_type": source_type,
            "rail_height_mm": round(rh, 1),
        },
        "confidence": confidence,
        "warnings": [],
    }


def _make_stepped_flight_mesh(
    element_id: str,
    storey_id: str,
    storey_name: str,
    ux: float,
    uy: float,
    nx: float,
    ny: float,
    u0: float,
    u1: float,
    n0: float,
    n1: float,
    direction: int,
    z_bottom_mm: float,
    z_top_mm: float,
    n_steps: int,
    handles: list[str],
    confidence: float = 0.72,
    waist_mm: float = 150.0,
    insert_path: list[str] | None = None,
) -> dict | None:
    """
    构造严格闭合水密、带连续斜底板（waist_mm=150 mm）的锯齿踏步梯段 IfcStairFlight 三角网格。
    无 T 型接缝、统一朝外 CCW 法向，附带 2D 投影 profile_mm 供包络过滤。
    """
    L = float(n1) - float(n0)
    if L < 200.0 or n_steps < 2 or z_top_mm <= z_bottom_mm + 100.0 or u1 <= u0 + 50.0:
        return None
    tread = L / n_steps
    step_h = (z_top_mm - z_bottom_mm) / (n_steps + 1)
    slope = (n_steps * step_h) / L
    v_waist = waist_mm * math.hypot(1.0, slope)
    s_vals = [i * tread for i in range(n_steps + 1)]
    b_vals = [max(z_bottom_mm, z_bottom_mm + i * step_h - v_waist) for i in range(n_steps + 1)]
    for i in range(n_steps):
        t_i = z_bottom_mm + (i + 1) * step_h
        b_vals[i] = min(b_vals[i], t_i - 40.0)
        b_vals[i + 1] = min(b_vals[i + 1], t_i - 40.0)

    def _to_xyz(u: float, s: float, z: float) -> list[float]:
        n_pos = (n0 + s) if direction == 1 else (n1 - s)
        return [round(ux * u + nx * n_pos, 2), round(uy * u + ny * n_pos, 2), round(z, 2)]

    vmap: dict[tuple[float, float, float], int] = {}
    verts: list[list[float]] = []

    def _vid(u: float, s: float, z: float) -> int:
        key = (round(u, 3), round(s, 3), round(z, 3))
        if key not in vmap:
            vmap[key] = len(verts)
            verts.append(_to_xyz(u, s, z))
        return vmap[key]

    faces: list[list[int]] = []
    snx, sny = (nx, ny) if direction == 1 else (-nx, -ny)
    flip = (snx * uy - sny * ux) >= 0.0

    def _tri(a: int, b: int, c: int) -> None:
        faces.append([a, c, b] if flip else [a, b, c])

    def _quad(a: int, b: int, c: int, d: int) -> None:
        _tri(a, b, c)
        _tri(a, c, d)

    for i in range(n_steps):
        s_a, s_b = s_vals[i], s_vals[i + 1]
        b_a, b_b = b_vals[i], b_vals[i + 1]
        t_i = z_bottom_mm + (i + 1) * step_h
        prev_t = b_a if i == 0 else (z_bottom_mm + i * step_h)

        bl0, br0, tr0, tl0 = _vid(u0, s_a, b_a), _vid(u0, s_b, b_b), _vid(u0, s_b, t_i), _vid(u0, s_a, t_i)
        bl1, br1, tr1, tl1 = _vid(u1, s_a, b_a), _vid(u1, s_b, b_b), _vid(u1, s_b, t_i), _vid(u1, s_a, t_i)
        pt0, pt1 = _vid(u0, s_a, prev_t), _vid(u1, s_a, prev_t)

        if i == 0:
            _quad(bl0, tl0, tr0, br0)
            _quad(bl1, br1, tr1, tl1)
        else:
            _tri(bl0, pt0, br0)
            _tri(pt0, tl0, tr0)
            _tri(pt0, tr0, br0)
            _tri(bl1, br1, pt1)
            _tri(pt1, tr1, tl1)
            _tri(pt1, br1, tr1)

        _quad(tl0, tl1, tr1, tr0)
        _quad(bl0, br0, br1, bl1)
        _quad(pt0, pt1, tl1, tl0)
        if i == n_steps - 1:
            _quad(br0, tr0, tr1, br1)

    profile_2d = _rect_from_center(
        ux * 0.5 * (u0 + u1) + nx * 0.5 * (n0 + n1),
        uy * 0.5 * (u0 + u1) + ny * 0.5 * (n0 + n1),
        ux, uy, u1 - u0, L,
    )
    return {
        "element_id": element_id,
        "category": "stair",
        "ifc_class": "IfcStairFlight",
        "predefined_type": "STRAIGHT",
        "storey_id": storey_id,
        "storey_name": storey_name,
        "geometry_type": "triangulated_mesh",
        "vertices_mm": verts,
        "faces": faces,
        "profile_mm": profile_2d,
        "z_bottom_mm": round(float(z_bottom_mm), 2),
        "z_top_mm": round(float(z_bottom_mm + n_steps * step_h), 2),
        "host_id": None,
        "parent_id": None,
        "provenance": {
            "file": "architecture.dxf",
            "view_id": storey_id,
            "handles": _merge_handles(handles),
            "insert_path": list(insert_path or []),
            "source_type": "stair_stepped_waist_flight",
        },
        "confidence": confidence,
        "warnings": [],
    }


def _rect_from_center(
    cx: float, cy: float, ux: float, uy: float, len_u: float, len_n: float
) -> list[list[float]]:
    nx, ny = -uy, ux
    hu, hn = len_u * 0.5, len_n * 0.5
    pts = [
        (cx - ux * hu - nx * hn, cy - uy * hu - ny * hn),
        (cx + ux * hu - nx * hn, cy + uy * hu - ny * hn),
        (cx + ux * hu + nx * hn, cy + uy * hu + ny * hn),
        (cx - ux * hu + nx * hn, cy - uy * hu + ny * hn),
    ]
    return [[round(px, 2), round(py, 2)] for px, py in pts]


def _extract_step_segments(doc, bbox_mm: list[float], mat: list[list[float]]) -> list[dict]:
    x0, y0, x1, y1 = bbox_mm
    segs: list[dict] = []
    for pa, pb, _dec_ly, eff_h, eff_path in _iter_nested_line_records(
        doc, _is_stair_layer, _is_stair_block_name, cache_tag="stair_steps", max_depth=3, min_hits=2
    ):
        mx, my = (pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5
        if not (x0 <= mx <= x1 and y0 <= my <= y1):
            continue
        ga, gb = apply_transform_2d(pa, mat), apply_transform_2d(pb, mat)
        ln = math.hypot(gb[0] - ga[0], gb[1] - ga[1])
        if not (700.0 <= ln <= 2800.0):
            continue
        ang = math.atan2(gb[1] - ga[1], gb[0] - ga[0])
        # 规范化方向到 [0, pi)
        if ang < 0:
            ang += math.pi
        if ang >= math.pi - 1e-4:
            ang -= math.pi
        ux, uy = math.cos(ang), math.sin(ang)
        nx, ny = -uy, ux
        u0 = ga[0] * ux + ga[1] * uy
        u1 = gb[0] * ux + gb[1] * uy
        if u0 > u1:
            u0, u1 = u1, u0
        n_val = ((ga[0] + gb[0]) * 0.5) * nx + ((ga[1] + gb[1]) * 0.5) * ny
        segs.append({
            "ang_deg": round(math.degrees(ang), 1),
            "ux": ux, "uy": uy, "nx": nx, "ny": ny,
            "u0": u0, "u1": u1, "n": n_val, "len": ln,
            "handle": eff_h,
            "insert_path": list(eff_path),
        })
    return segs


def _detect_flights_from_steps(segs: list[dict]) -> list[dict]:
    """按角度分桶，寻找等距平行踏步组形成梯段。"""
    if len(segs) < 5:
        return []
    # 按 2° 分桶
    by_ang: dict[int, list[dict]] = defaultdict(list)
    for s in segs:
        bucket = int(round(s["ang_deg"] / 2.0)) % 90
        by_ang[bucket].append(s)

    flights: list[dict] = []
    for bucket_segs in by_ang.values():
        if len(bucket_segs) < 5:
            continue
        # 按沿线区间 [u0, u1] 聚类（重叠 ≥ 70%）
        used = [False] * len(bucket_segs)
        for i in range(len(bucket_segs)):
            if used[i]:
                continue
            ref = bucket_segs[i]
            group = [ref]
            used[i] = True
            for j in range(i + 1, len(bucket_segs)):
                if used[j]:
                    continue
                cand = bucket_segs[j]
                ov = min(ref["u1"], cand["u1"]) - max(ref["u0"], cand["u0"])
                min_l = min(ref["len"], cand["len"])
                if min_l > 0 and (ov / min_l) >= 0.70 and abs(cand["len"] - ref["len"]) <= 350.0:
                    group.append(cand)
                    used[j] = True
            if len(group) < 5:
                continue

            # 按法向 n 排序并去重过近线（< 80 mm）
            group.sort(key=lambda g: g["n"])
            dedup_g: list[dict] = [group[0]]
            for g in group[1:]:
                if abs(g["n"] - dedup_g[-1]["n"]) >= 80.0:
                    dedup_g.append(g)

            # 切分连续等距踏步子序列（间距 180..380 mm）
            runs: list[list[dict]] = [[dedup_g[0]]]
            for g in dedup_g[1:]:
                gap = g["n"] - runs[-1][-1]["n"]
                if 180.0 <= gap <= 380.0:
                    runs[-1].append(g)
                else:
                    runs.append([g])

            for run in runs:
                if len(run) < 5:
                    continue
                ux = sum(g["ux"] for g in run) / len(run)
                uy = sum(g["uy"] for g in run) / len(run)
                ulen = math.hypot(ux, uy)
                ux, uy = ux / ulen, uy / ulen
                nx, ny = -uy, ux

                u0 = float(sorted(g["u0"] for g in run)[len(run) // 2])
                u1 = float(sorted(g["u1"] for g in run)[len(run) // 2])
                n0 = run[0]["n"]
                n1 = run[-1]["n"]
                gaps = [run[k + 1]["n"] - run[k]["n"] for k in range(len(run) - 1)]
                tread_mm = float(sorted(gaps)[len(gaps) // 2])
                flight_w = u1 - u0
                flight_len = n1 - n0
                if not (700.0 <= flight_w <= 2800.0 and 1000.0 <= flight_len <= 7000.0):
                    continue

                uc = 0.5 * (u0 + u1)
                nc = 0.5 * (n0 + n1)
                cx = ux * uc + nx * nc
                cy = uy * uc + ny * nc
                poly_pts = _rect_from_center(cx, cy, ux, uy, flight_w, flight_len)
                poly = Polygon(poly_pts)
                if not poly.is_valid or poly.area < 500000.0:
                    continue
                run_handles = _merge_handles([g.get("handle") for g in run])[:12]
                run_insert_path: list[str] = []
                for g in run:
                    if g.get("insert_path"):
                        run_insert_path = list(g["insert_path"])
                        break
                flights.append({
                    "ux": ux, "uy": uy, "nx": nx, "ny": ny,
                    "u0": u0, "u1": u1, "n0": n0, "n1": n1,
                    "uc": uc, "nc": nc,
                    "width_mm": flight_w,
                    "length_mm": flight_len,
                    "tread_mm": tread_mm,
                    "step_count": len(run) - 1,
                    "profile_mm": poly_pts,
                    "poly": poly,
                    "handles": run_handles,
                    "insert_path": run_insert_path,
                })

    # 对重叠梯段去重（优先保留踏步更多的梯段）
    flights.sort(key=lambda f: (-f["step_count"], -f["poly"].area))
    kept: list[dict] = []
    for fl in flights:
        dup = False
        for kf in kept:
            if fl["poly"].intersects(kf["poly"]):
                inter = fl["poly"].intersection(kf["poly"]).area
                if inter / min(fl["poly"].area, kf["poly"].area) > 0.45:
                    dup = True
                    break
        if not dup:
            kept.append(fl)
    return kept


def _dedupe_group_flights(grp: list[dict]) -> list[dict]:
    """剔除同组内面积高度重叠的重复梯段，完整保留 2 跑、3 跑及剪刀梯全部有效梯段。"""
    ordered = sorted(grp, key=lambda f: (-f["step_count"], -f["poly"].area))
    kept: list[dict] = []
    for fl in ordered:
        dup = False
        for kf in kept:
            if fl["poly"].intersects(kf["poly"]):
                inter = fl["poly"].intersection(kf["poly"]).area
                min_a = min(fl["poly"].area, kf["poly"].area)
                if min_a > 0 and (inter / min_a) > 0.35:
                    dup = True
                    break
        if not dup:
            kept.append(fl)
    return kept


def _flight_end_point(fl: dict, end_which: int) -> tuple[float, float]:
    """返回梯段在 n0 (end_which=0) 或 n1 (end_which=1) 端的中点坐标。"""
    n_val = float(fl["n0"]) if end_which == 0 else float(fl["n1"])
    return (
        float(fl["ux"]) * float(fl["uc"]) + float(fl["nx"]) * n_val,
        float(fl["uy"]) * float(fl["uc"]) + float(fl["ny"]) * n_val,
    )


def _order_multi_flights(
    flights: list[dict],
    up_markers: list[dict] | None = None,
) -> list[tuple[dict, int]]:
    """
    为 ≥3 跑（三跑/U 形转折/剪刀梯）确定空间连贯的上行顺序与每跑方向 (+1: n0->n1, -1: n1->n0)。
    """
    if not flights:
        return []
    remaining = list(flights)
    # 选取起始第一跑：优先靠近 '上' 标注的梯段，否则取几何排序最前梯段
    if up_markers:
        um = up_markers[0]
        um_pt = Point(um["x"], um["y"])
        start_idx = min(range(len(remaining)), key=lambda i: remaining[i]["poly"].distance(um_pt))
        first = remaining.pop(start_idx)
        proj_n = um["x"] * first["nx"] + um["y"] * first["ny"]
        first_dir = 1 if abs(proj_n - first["n0"]) <= abs(proj_n - first["n1"]) else -1
    else:
        remaining.sort(key=lambda f: (round(f["poly"].centroid.x, 1), round(f["poly"].centroid.y, 1)))
        first = remaining.pop(0)
        first_dir = 1

    chain: list[tuple[dict, int]] = [(first, first_dir)]
    while remaining:
        prev_fl, prev_dir = chain[-1]
        exit_end = 1 if prev_dir == 1 else 0
        ex_pt = _flight_end_point(prev_fl, exit_end)

        best_choice = None
        for idx, cand in enumerate(remaining):
            p0 = _flight_end_point(cand, 0)
            p1 = _flight_end_point(cand, 1)
            d0 = math.hypot(p0[0] - ex_pt[0], p0[1] - ex_pt[1])
            d1 = math.hypot(p1[0] - ex_pt[0], p1[1] - ex_pt[1])
            # 若入口端在 n0，则该跑方向为 +1 (n0->n1)；若入口端在 n1，则方向为 -1 (n1->n0)
            if d0 <= d1:
                cand_key = (d0, idx, 1)
            else:
                cand_key = (d1, idx, -1)
            if best_choice is None or cand_key[0] < best_choice[0]:
                best_choice = cand_key

        assert best_choice is not None
        _, pick_idx, pick_dir = best_choice
        chain.append((remaining.pop(pick_idx), pick_dir))

    return chain


def _resolve_landing_elevations(
    n_runs: int,
    z_bottom_mm: float,
    z_top_mm: float,
    section_landing_zs: list[float] | None = None,
    step_counts: list[int] | None = None,
) -> list[float]:
    """
    解析 n_runs 跑楼梯所需的 n_runs - 1 个中间休息平台标高：
    - 优先采纳剖面图实测标高 `section_landing_zs`（严格位于 (z_lo+400, z_hi-400)）；
    - 无剖面实测证据时按等分或踏步数比例平滑回退。
    """
    if n_runs <= 1:
        return []
    zb = float(z_bottom_mm)
    zt = float(z_top_mm)
    total_h = zt - zb
    valid_sec = sorted({
        round(float(z), 1)
        for z in (section_landing_zs or [])
        if zb + 400.0 < float(z) < zt - 400.0
    })

    if n_runs == 2:
        if valid_sec:
            mid_default = zb + total_h * 0.5
            return [min(valid_sec, key=lambda z: abs(z - mid_default))]
        return [round(zb + total_h * 0.5, 2)]

    # >= 3 跑：先按踏步数（若合理）或等分构造理想目标标高
    n_land = n_runs - 1
    if step_counts and len(step_counts) == n_runs and all(c > 0 for c in step_counts):
        tot_s = float(sum(step_counts))
        cum = 0.0
        targets = []
        for k in range(n_land):
            cum += float(step_counts[k])
            targets.append(zb + total_h * (cum / tot_s))
    else:
        targets = [zb + total_h * ((k + 1) / float(n_runs)) for k in range(n_land)]

    chosen: list[float] = []
    used_sec: set[int] = set()
    for tgt in targets:
        prev_z = chosen[-1] if chosen else zb
        best_s = None
        for si, sz in enumerate(valid_sec):
            if si in used_sec:
                continue
            if sz <= prev_z + 350.0 or sz >= zt - 350.0:
                continue
            err = abs(sz - tgt)
            if err <= max(450.0, total_h * 0.18):
                if best_s is None or err < best_s[0]:
                    best_s = (err, si, sz)
        if best_s is not None:
            used_sec.add(best_s[1])
            chosen.append(round(best_s[2], 2))
        else:
            chosen.append(round(tgt, 2))
    return chosen


def _build_transition_landing_profile(
    fl_a: dict,
    dir_a: int,
    fl_b: dict,
    dir_b: int,
) -> list[list[float]]:
    """为多跑楼梯相邻两跑（fl_a 出口 -> fl_b 入口）构造水密连接休息平台轮廓。"""
    def _edge_pts(fl: dict, end_which: int) -> list[tuple[float, float]]:
        n_v = float(fl["n0"]) if end_which == 0 else float(fl["n1"])
        return [
            (fl["ux"] * fl["u0"] + fl["nx"] * n_v, fl["uy"] * fl["u0"] + fl["ny"] * n_v),
            (fl["ux"] * fl["u1"] + fl["nx"] * n_v, fl["uy"] * fl["u1"] + fl["ny"] * n_v),
        ]

    exit_a = 1 if dir_a == 1 else 0
    entry_b = 0 if dir_b == 1 else 1
    pts = _edge_pts(fl_a, exit_a) + _edge_pts(fl_b, entry_b)
    # 沿 fl_a 出口外扩一个平台深度，确保相邻两跑平行或正交转折都能形成面积 >= 900x900 的平台
    out_sign = 1.0 if dir_a == 1 else -1.0
    depth_min = min(1300.0, max(900.0, float(fl_a["width_mm"]) * 0.9))
    for px, py in _edge_pts(fl_a, exit_a):
        pts.append((px + fl_a["nx"] * out_sign * depth_min, py + fl_a["ny"] * out_sign * depth_min))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)
    if (maxx - minx) < 900.0:
        cx = 0.5 * (minx + maxx)
        minx, maxx = cx - 450.0, cx + 450.0
    if (maxy - miny) < 900.0:
        cy = 0.5 * (miny + maxy)
        miny, maxy = cy - 450.0, cy + 450.0
    return [
        [round(minx, 2), round(miny, 2)],
        [round(maxx, 2), round(miny, 2)],
        [round(maxx, 2), round(maxy, 2)],
        [round(minx, 2), round(maxy, 2)],
    ]


def detect_stairs_in_view(
    doc_arch,
    view: dict,
    frame: dict,
    z_bottom_mm: float,
    z_top_mm: float,
) -> tuple[list[dict], list[Polygon], list[dict]]:
    """
    识别单个楼层视图中的楼梯（支持单跑、双跑及 ≥3 跑/剪刀梯 + 中间休息平台）与楼梯井扣洞多边形。
    返回 `(stair_elements, stairwell_polygons, flight_infos)`。
    """
    segs = _extract_step_segments(doc_arch, view["bbox_mm"], frame["transform_2d"])
    flights = _detect_flights_from_steps(segs)
    if not flights:
        return [], [], []

    storey_id = view["view_id"]
    storey_name = view["storey_name"]
    total_h = float(z_top_mm) - float(z_bottom_mm)
    if total_h < 1500.0:
        return [], [], []

    markers = _extract_stair_dir_markers(doc_arch, view["bbox_mm"], frame["transform_2d"])
    sec_landings_map = extract_stair_landing_elevations_from_sections(
        doc_arch,
        [{"storey_id": storey_id, "z_bottom_mm": z_bottom_mm, "z_top_mm": z_top_mm}],
    )
    sec_landing_zs = sec_landings_map.get(storey_id, [])

    # 并查集按 2500 mm 邻近度将梯段聚成楼梯间
    parent = list(range(len(flights)))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(flights)):
        for j in range(i + 1, len(flights)):
            if flights[i]["poly"].distance(flights[j]["poly"]) <= 2500.0:
                ri, rj = _find(i), _find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: dict[int, list[dict]] = defaultdict(list)
    for i, fl in enumerate(flights):
        groups[_find(i)].append(fl)

    elements: list[dict] = []
    stairwells: list[Polygon] = []
    flight_infos: list[dict] = []
    step_seq = 0
    land_seq = 0

    for g_idx, raw_grp in enumerate(groups.values(), start=1):
        grp = _dedupe_group_flights(raw_grp)
        if not grp:
            continue
        # 楼梯井洞口：各梯段外包框适度沿两端外扩（保留真实尺寸）
        u_poly = unary_union([f["poly"] for f in grp])
        minx, miny, maxx, maxy = u_poly.bounds
        stairwells.append(box(minx - 100.0, miny - 100.0, maxx + 100.0, maxy + 100.0))

        cx_grp, cy_grp = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
        up_markers = [
            m for m in markers
            if m["kind"] == "up" and math.hypot(m["x"] - cx_grp, m["y"] - cy_grp) <= 4500.0
        ]

        n_runs = len(grp)
        if n_runs == 1:
            ordered_runs = [(grp[0], 1)]
        elif n_runs == 2:
            pair = sorted(grp, key=lambda f: f["nc"])
            ordered_runs = [(pair[0], 1), (pair[1], -1)]
        else:
            ordered_runs = _order_multi_flights(grp, up_markers=up_markers)

        landing_zs = _resolve_landing_elevations(
            n_runs,
            z_bottom_mm,
            z_top_mm,
            section_landing_zs=sec_landing_zs,
            step_counts=[int(fl["step_count"]) for fl, _ in ordered_runs],
        )
        z_levels = [float(z_bottom_mm)] + landing_zs + [float(z_top_mm)]

        for r_idx, (fl, direction) in enumerate(ordered_runs):
            f_zb = z_levels[r_idx]
            f_zt = z_levels[r_idx + 1]

            n_steps = max(4, min(int(fl["step_count"]), 16))
            step_h = (f_zt - f_zb) / n_steps
            tread = fl["length_mm"] / n_steps
            slab_thick = max(140.0, step_h + 20.0)

            for s_i in range(n_steps):
                frac = s_i if direction == 1 else (n_steps - 1 - s_i)
                sn_c = fl["n0"] + (frac + 0.5) * tread
                scx = fl["ux"] * fl["uc"] + fl["nx"] * sn_c
                scy = fl["uy"] * fl["uc"] + fl["ny"] * sn_c
                step_prof = _rect_from_center(scx, scy, fl["ux"], fl["uy"], fl["width_mm"], tread + 10.0)
                st_top = f_zb + (s_i + 1) * step_h
                st_bot = max(f_zb, st_top - slab_thick)
                if st_top <= st_bot + 10.0:
                    continue
                step_seq += 1
                elements.append({
                    "element_id": f"ST-{storey_id}-{g_idx}-{r_idx + 1}-{step_seq:03d}",
                    "category": "stair",
                    "ifc_class": "IfcStairFlight",
                    "predefined_type": "STRAIGHT",
                    "storey_id": storey_id,
                    "storey_name": storey_name,
                    "geometry_type": "vertical_extrusion",
                    "profile_mm": step_prof,
                    "z_bottom_mm": round(st_bot, 2),
                    "z_top_mm": round(st_top, 2),
                    "host_id": None,
                    "parent_id": None,
                    "provenance": {
                        "file": "architecture.dxf",
                        "view_id": storey_id,
                        "handles": _merge_handles(fl["handles"]),
                        "insert_path": list(fl.get("insert_path") or []),
                        "source_type": "stair_step_flight",
                    },
                    "confidence": 0.65,
                    "warnings": [],
                })

            flight_infos.append({
                "ux": fl["ux"], "uy": fl["uy"], "nx": fl["nx"], "ny": fl["ny"],
                "u0": fl["u0"], "u1": fl["u1"], "n0": fl["n0"], "n1": fl["n1"],
                "width_mm": fl["width_mm"], "length_mm": fl["length_mm"],
                "z_bottom_mm": f_zb, "z_top_mm": f_zt,
                "handles": _merge_handles(fl["handles"]),
                "insert_path": list(fl.get("insert_path") or []),
            })

        # 生成全部中间休息平台 IfcSlab(LANDING)
        if n_runs == 2:
            run_list = [fl for fl, _ in ordered_runs]
            f0 = run_list[0]
            z_mid = landing_zs[0]
            l_w = max(f0["width_mm"], max(f["u1"] for f in run_list) - min(f["u0"] for f in run_list))
            l_u_c = 0.5 * (min(f["u0"] for f in run_list) + max(f["u1"] for f in run_list))
            l_depth = min(1300.0, max(900.0, f0["width_mm"] * 0.9))
            l_n_c = max(f["n1"] for f in run_list) + l_depth * 0.5
            lcx = f0["ux"] * l_u_c + f0["nx"] * l_n_c
            lcy = f0["uy"] * l_u_c + f0["ny"] * l_n_c
            land_prof = _rect_from_center(lcx, lcy, f0["ux"], f0["uy"], l_w, l_depth)
            land_seq += 1
            elements.append({
                "element_id": f"LD-{storey_id}-{land_seq:02d}",
                "category": "stair",
                "ifc_class": "IfcSlab",
                "predefined_type": "LANDING",
                "storey_id": storey_id,
                "storey_name": storey_name,
                "geometry_type": "vertical_extrusion",
                "profile_mm": land_prof,
                "z_bottom_mm": round(z_mid - 150.0, 2),
                "z_top_mm": round(z_mid, 2),
                "host_id": None,
                "parent_id": None,
                "provenance": {
                    "file": "architecture.dxf",
                    "view_id": storey_id,
                    "handles": _merge_handles(f0["handles"], run_list[1]["handles"]),
                    "insert_path": list(f0.get("insert_path") or run_list[1].get("insert_path") or []),
                    "source_type": "stair_mid_landing",
                },
                "confidence": 0.6,
                "warnings": [],
            })
        elif n_runs >= 3:
            for k in range(n_runs - 1):
                fl_a, dir_a = ordered_runs[k]
                fl_b, dir_b = ordered_runs[k + 1]
                z_lk = landing_zs[k]
                land_prof = _build_transition_landing_profile(fl_a, dir_a, fl_b, dir_b)
                land_seq += 1
                elements.append({
                    "element_id": f"LD-{storey_id}-{land_seq:02d}",
                    "category": "stair",
                    "ifc_class": "IfcSlab",
                    "predefined_type": "LANDING",
                    "storey_id": storey_id,
                    "storey_name": storey_name,
                    "geometry_type": "vertical_extrusion",
                    "profile_mm": land_prof,
                    "z_bottom_mm": round(z_lk - 150.0, 2),
                    "z_top_mm": round(z_lk, 2),
                    "host_id": None,
                    "parent_id": None,
                    "provenance": {
                        "file": "architecture.dxf",
                        "view_id": storey_id,
                        "handles": _merge_handles(fl_a["handles"], fl_b["handles"]),
                        "insert_path": list(fl_a.get("insert_path") or fl_b.get("insert_path") or []),
                        "source_type": "stair_mid_landing",
                    },
                    "confidence": 0.62,
                    "warnings": [],
                })

    return elements, stairwells, flight_infos


def detect_railings_in_view(
    doc_arch,
    view: dict,
    frame: dict,
    z_bottom_mm: float,
    z_top_mm: float,
    flight_infos: list[dict] | None = None,
) -> list[dict]:
    """
    识别栏杆（`IfcRailing`）：
    - 通道 A：直接提取栏杆图层及嵌套块线段（厚 80 mm，高 1100 mm）；
    - 通道 B：在楼梯梯段内侧边生成楼梯护栏（厚 60 mm，高 950 mm）。
    """
    x0, y0, x1, y1 = view["bbox_mm"]
    mat = frame["transform_2d"]
    storey_id = view["view_id"]
    storey_name = view["storey_name"]
    rail_h = min(1100.0, max(800.0, float(z_top_mm) - float(z_bottom_mm) - 100.0))

    raw_segs: list[tuple[tuple[float, float], tuple[float, float], str | None, list[str]]] = []
    for pa, pb, _dec_ly, eff_h, eff_path in _iter_nested_line_records(
        doc_arch, _is_railing_layer, _is_railing_block_name, cache_tag="railing_lines", max_depth=3, min_hits=1
    ):
        mx, my = (pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5
        if not (x0 <= mx <= x1 and y0 <= my <= y1):
            continue
        ga, gb = apply_transform_2d(pa, mat), apply_transform_2d(pb, mat)
        if math.hypot(gb[0] - ga[0], gb[1] - ga[1]) >= 300.0:
            raw_segs.append((ga, gb, eff_h, eff_path))

    # 去重极近的平行栏杆双线（只留一条中线拉伸 80 mm）
    raw_segs.sort(key=lambda s: -math.hypot(s[1][0] - s[0][0], s[1][1] - s[0][1]))
    kept_polys: list[Polygon] = []
    railings: list[dict] = []

    for ga, gb, hdl, ipath in raw_segs:
        ln = math.hypot(gb[0] - ga[0], gb[1] - ga[1])
        ux, uy = (gb[0] - ga[0]) / ln, (gb[1] - ga[1]) / ln
        cx, cy = (ga[0] + gb[0]) * 0.5, (ga[1] + gb[1]) * 0.5
        prof = _rect_from_center(cx, cy, ux, uy, ln, 80.0)
        p = Polygon(prof)
        if not p.is_valid or p.area < 5000.0:
            continue
        p_buf = p.buffer(60.0)
        if any(kp.intersects(p_buf) and kp.intersection(p_buf).area / p.area > 0.55 for kp in kept_polys):
            continue
        kept_polys.append(p_buf)
        railings.append({
            "element_id": f"RL-{storey_id}-{len(railings) + 1:03d}",
            "category": "railing",
            "ifc_class": "IfcRailing",
            "predefined_type": None,
            "storey_id": storey_id,
            "storey_name": storey_name,
            "geometry_type": "vertical_extrusion",
            "profile_mm": prof,
            "z_bottom_mm": round(float(z_bottom_mm), 2),
            "z_top_mm": round(float(z_bottom_mm) + rail_h, 2),
            "host_id": None,
            "parent_id": None,
            "provenance": {
                "file": "architecture.dxf",
                "view_id": storey_id,
                "handles": _merge_handles([hdl]),
                "insert_path": list(ipath),
                "source_type": "railing_layer_line",
            },
            "confidence": 0.65,
            "warnings": [],
        })

    # 通道 B：为检出的梯段补建楼梯护栏（若该梯段两侧尚未被图层栏杆覆盖）
    for f_i, fl in enumerate(flight_infos or [], start=1):
        nc = 0.5 * (fl["n0"] + fl["n1"])
        rcx = fl["ux"] * fl["u0"] + fl["nx"] * nc
        rcy = fl["uy"] * fl["u0"] + fl["ny"] * nc
        prof = _rect_from_center(rcx, rcy, fl["nx"], fl["ny"], fl["length_mm"], 60.0)
        p = Polygon(prof)
        if not p.is_valid or p.area < 5000.0:
            continue
        if any(kp.intersects(p.buffer(80.0)) and kp.intersection(p.buffer(80.0)).area / p.area > 0.5 for kp in kept_polys):
            continue
        f_zm = 0.5 * (fl["z_bottom_mm"] + fl["z_top_mm"])
        railings.append({
            "element_id": f"RL-{storey_id}-ST{f_i:02d}",
            "category": "railing",
            "ifc_class": "IfcRailing",
            "predefined_type": None,
            "storey_id": storey_id,
            "storey_name": storey_name,
            "geometry_type": "vertical_extrusion",
            "profile_mm": prof,
            "z_bottom_mm": round(f_zm, 2),
            "z_top_mm": round(f_zm + 950.0, 2),
            "host_id": None,
            "parent_id": None,
            "provenance": {
                "file": "architecture.dxf",
                "view_id": storey_id,
                "handles": _merge_handles(fl["handles"]),
                "insert_path": list(fl.get("insert_path") or []),
                "source_type": "stair_auto_railing",
            },
            "confidence": 0.55,
            "warnings": [],
        })

    return railings


def _orient_and_build_shaft_floor(
    grp: list[dict],
    markers: list[dict],
    storey_id: str,
    storey_name: str,
    z_bottom_mm: float,
    z_top_mm: float,
    g_idx: int,
    step_seq_start: int,
    land_seq_start: int,
    walls: list[dict] | None = None,
    section_landing_zs: list[float] | None = None,
) -> tuple[list[dict], Polygon, list[dict], int, int]:
    """
    依据 `上`/`下` 指向标注判定单跑/双跑/多跑（三跑、剪刀梯）的先后次序、上行方向与休息平台标高，
    生成 `IfcStairFlight` 梯段与 `IfcSlab(LANDING)` 中间休息平台。
    """
    dedup_grp = _dedupe_group_flights(grp)
    if not dedup_grp:
        return [], Polygon(), [], step_seq_start, land_seq_start

    u_poly = unary_union([f["poly"] for f in dedup_grp])
    minx, miny, maxx, maxy = u_poly.bounds

    # 若附近只有 `下` 没有 `上`：说明楼梯在本层终止（顶层），仅保留楼梯井洞口供楼板扣洞
    cx_grp, cy_grp = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
    near_markers = [m for m in markers if math.hypot(m["x"] - cx_grp, m["y"] - cy_grp) <= 4500.0]
    has_up = any(m["kind"] == "up" for m in near_markers)
    has_down = any(m["kind"] == "down" for m in near_markers)
    if has_down and not has_up:
        return [], box(minx - 100.0, miny - 100.0, maxx + 100.0, maxy + 100.0), [], step_seq_start, land_seq_start

    up_markers = [m for m in near_markers if m["kind"] == "up"]
    n_runs = len(dedup_grp)
    is_double = (n_runs == 2)
    is_multi = (n_runs >= 3)

    f1_asc = True  # 双跑/单跑：True: n0 -> n1，休息平台在 n1 端；False: n1 -> n0，平台在 n0 端
    if is_multi:
        ordered_runs = _order_multi_flights(dedup_grp, up_markers=up_markers)
        run_list = [fl for fl, _ in ordered_runs]
        run_dirs = [d for _, d in ordered_runs]
    else:
        run_list = sorted(dedup_grp, key=lambda f: f["nc"])
        # 对因折断线被截短的一跑，按同组平行完整跑补齐起止区间（避免 `上` 标注误判最近跑）
        if is_double:
            f_a, f_b = run_list[0], run_list[1]
            if abs(f_a["ux"] * f_b["ux"] + f_a["uy"] * f_b["uy"]) >= 0.96:
                if f_a["nx"] * f_b["nx"] + f_a["ny"] * f_b["ny"] > 0.96:
                    full_n0 = min(f_a["n0"], f_b["n0"])
                    full_n1 = max(f_a["n1"], f_b["n1"])
                    full_len = full_n1 - full_n0
                    full_steps = max(f_a["step_count"], f_b["step_count"])
                    for idx_r in (0, 1):
                        rf = dict(run_list[idx_r])
                        if rf["length_mm"] < 0.80 * full_len:
                            rf["n0"] = full_n0
                            rf["n1"] = full_n1
                            rf["nc"] = 0.5 * (full_n0 + full_n1)
                            rf["length_mm"] = full_len
                            rf["step_count"] = full_steps
                            rcx = rf["ux"] * rf["uc"] + rf["nx"] * rf["nc"]
                            rcy = rf["uy"] * rf["uc"] + rf["ny"] * rf["nc"]
                            rf["profile_mm"] = _rect_from_center(rcx, rcy, rf["ux"], rf["uy"], rf["width_mm"], full_len)
                            rf["poly"] = Polygon(rf["profile_mm"])
                            run_list[idx_r] = rf

        if up_markers:
            um = up_markers[0]
            if is_double:
                um_box = Polygon([(um["x"] - 10, um["y"] - 10), (um["x"] + 10, um["y"] - 10), (um["x"] + 10, um["y"] + 10)])
                d0 = run_list[0]["poly"].distance(um_box)
                d1 = run_list[1]["poly"].distance(um_box)
                if d1 < d0:
                    run_list = [run_list[1], run_list[0]]
            f_first = run_list[0]
            proj_n = um["x"] * f_first["nx"] + um["y"] * f_first["ny"]
            f1_asc = abs(proj_n - f_first["n0"]) <= abs(proj_n - f_first["n1"])

        if is_double:
            run_dirs = [1 if f1_asc else -1, -1 if f1_asc else 1]
        else:
            run_dirs = [1 if f1_asc else -1]

    landing_zs = _resolve_landing_elevations(
        n_runs,
        z_bottom_mm,
        z_top_mm,
        section_landing_zs=section_landing_zs,
        step_counts=[int(fl["step_count"]) for fl in run_list],
    )
    z_levels = [float(z_bottom_mm)] + landing_zs + [float(z_top_mm)]
    z_mid = landing_zs[0] if landing_zs else (0.5 * (float(z_bottom_mm) + float(z_top_mm)))

    elements: list[dict] = []
    flight_infos: list[dict] = []
    step_seq = step_seq_start
    land_seq = land_seq_start
    well_parts = [f["poly"] for f in run_list]

    for r_idx, (fl, direction) in enumerate(zip(run_list, run_dirs)):
        f_zb = z_levels[r_idx]
        f_zt = z_levels[r_idx + 1]

        n_steps = max(4, min(int(fl["step_count"]), 18))
        # N 个踏面对应 N+1 个踢面（顶层踏面比平台/楼面低一个踢步高）
        step_h = (f_zt - f_zb) / (n_steps + 1)
        step_seq += 1
        fl_handles = _merge_handles(fl["handles"])
        fl_ipath = list(fl.get("insert_path") or [])
        flight_mesh = _make_stepped_flight_mesh(
            element_id=f"ST-{storey_id}-{g_idx}-{r_idx + 1}-{step_seq:03d}",
            storey_id=storey_id,
            storey_name=storey_name,
            ux=float(fl["ux"]),
            uy=float(fl["uy"]),
            nx=float(fl["nx"]),
            ny=float(fl["ny"]),
            u0=float(fl["u0"]),
            u1=float(fl["u1"]),
            n0=float(fl["n0"]),
            n1=float(fl["n1"]),
            direction=direction,
            z_bottom_mm=f_zb,
            z_top_mm=f_zt,
            n_steps=n_steps,
            handles=fl_handles,
            confidence=0.75 if up_markers else 0.68,
            waist_mm=150.0,
            insert_path=fl_ipath,
        )
        if flight_mesh is not None:
            elements.append(flight_mesh)

        # 计算朝向梯井内侧（双跑指向另一跑中心，多跑指向楼梯间质心）的内侧井口边
        inner_u = fl["u0"]
        if is_double:
            other = run_list[1 - r_idx]
            target_cx = other["ux"] * other["uc"] + other["nx"] * other["nc"]
            target_cy = other["uy"] * other["uc"] + other["ny"] * other["nc"]
        elif is_multi:
            target_cx, target_cy = cx_grp, cy_grp
        else:
            target_cx, target_cy = None, None
        if target_cx is not None and target_cy is not None:
            p_u0 = (fl["ux"] * fl["u0"] + fl["nx"] * fl["nc"], fl["uy"] * fl["u0"] + fl["ny"] * fl["nc"])
            p_u1 = (fl["ux"] * fl["u1"] + fl["nx"] * fl["nc"], fl["uy"] * fl["u1"] + fl["ny"] * fl["nc"])
            if math.hypot(p_u1[0] - target_cx, p_u1[1] - target_cy) < math.hypot(p_u0[0] - target_cx, p_u0[1] - target_cy):
                inner_u = fl["u1"]

        flight_infos.append({
            "ux": fl["ux"], "uy": fl["uy"], "nx": fl["nx"], "ny": fl["ny"],
            "u0": fl["u0"], "u1": fl["u1"], "uc": fl["uc"],
            "inner_u": inner_u,
            "outer_u": fl["u1"] if inner_u == fl["u0"] else fl["u0"],
            "n0": fl["n0"], "n1": fl["n1"], "direction": direction,
            "width_mm": fl["width_mm"], "length_mm": fl["length_mm"],
            "step_h_mm": step_h,
            "z_bottom_mm": f_zb, "z_top_mm": f_zt,
            "z_mid_mm": z_mid,
            "handles": fl_handles,
            "insert_path": fl_ipath,
            "is_double": is_double,
            "is_multi": is_multi,
            "f1_asc": f1_asc,
            "run_idx": r_idx,
            "shaft_group_idx": g_idx,
        })

    if is_double:
        f0 = run_list[0]
        l_u_lo = min(f["u0"] for f in run_list)
        l_u_hi = max(f["u1"] for f in run_list)
        l_w = max(f0["width_mm"], l_u_hi - l_u_lo)
        l_u_c = 0.5 * (l_u_lo + l_u_hi)
        l_depth = min(1300.0, max(900.0, f0["width_mm"] * 0.9))
        # f1_asc=True 则平台在 n1 端，否则在 n0 端
        n_end = max(f["n1"] for f in run_list) if f1_asc else min(f["n0"] for f in run_list)
        dir_sign = 1.0 if f1_asc else -1.0
        # 优先将中间休息平台延伸至楼梯井真实封堵后墙内表面（避免固定 1300 mm 截短留缝）
        if walls:
            ux_l, uy_l, nx_l, ny_l = float(f0["ux"]), float(f0["uy"]), float(f0["nx"]), float(f0["ny"])
            span_u = max(1.0, l_u_hi - l_u_lo)
            best_wall = None
            for w in walls:
                ai = _wall_axis_info(w)
                if ai is None:
                    continue
                wx1, wy1, wx2, wy2, wthick = ai
                wdx, wdy = wx2 - wx1, wy2 - wy1
                wl = math.hypot(wdx, wdy)
                if wl < 400.0:
                    continue
                if abs((wdx / wl) * ux_l + (wdy / wl) * uy_l) < 0.95:
                    continue
                wu1 = wx1 * ux_l + wy1 * uy_l
                wu2 = wx2 * ux_l + wy2 * uy_l
                w_u0, w_u1 = (wu1, wu2) if wu1 <= wu2 else (wu2, wu1)
                ov_u = min(l_u_hi, w_u1) - max(l_u_lo, w_u0)
                if ov_u / span_u < 0.40:
                    continue
                w_cn = 0.5 * ((wx1 + wx2) * nx_l + (wy1 + wy2) * ny_l)
                inner_dist = dir_sign * (w_cn - n_end) - wthick * 0.5
                if 900.0 <= inner_dist <= 2400.0:
                    if best_wall is None or inner_dist < best_wall:
                        best_wall = inner_dist
            if best_wall is not None:
                l_depth = best_wall
        l_n_c = n_end + dir_sign * l_depth * 0.5
        lcx = f0["ux"] * l_u_c + f0["nx"] * l_n_c
        lcy = f0["uy"] * l_u_c + f0["ny"] * l_n_c
        land_prof = _rect_from_center(lcx, lcy, f0["ux"], f0["uy"], l_w, l_depth)
        well_parts.append(Polygon(land_prof))
        land_seq += 1
        elements.append({
            "element_id": f"LD-{storey_id}-{land_seq:02d}",
            "category": "stair",
            "ifc_class": "IfcSlab",
            "predefined_type": "LANDING",
            "storey_id": storey_id,
            "storey_name": storey_name,
            "geometry_type": "vertical_extrusion",
            "profile_mm": land_prof,
            "z_bottom_mm": round(z_mid - 150.0, 2),
            "z_top_mm": round(z_mid, 2),
            "host_id": None,
            "parent_id": None,
            "provenance": {
                "file": "architecture.dxf",
                "view_id": storey_id,
                "handles": _merge_handles(f0["handles"], run_list[1]["handles"]),
                "insert_path": list(f0.get("insert_path") or run_list[1].get("insert_path") or []),
                "source_type": "stair_mid_landing",
                "z_mid_from_section": bool(section_landing_zs),
            },
            "confidence": 0.65,
            "warnings": [],
        })
    elif is_multi:
        for k in range(n_runs - 1):
            fl_a, dir_a = run_list[k], run_dirs[k]
            fl_b, dir_b = run_list[k + 1], run_dirs[k + 1]
            z_lk = landing_zs[k]
            land_prof = _build_transition_landing_profile(fl_a, dir_a, fl_b, dir_b)
            well_parts.append(Polygon(land_prof))
            land_seq += 1
            elements.append({
                "element_id": f"LD-{storey_id}-{land_seq:02d}",
                "category": "stair",
                "ifc_class": "IfcSlab",
                "predefined_type": "LANDING",
                "storey_id": storey_id,
                "storey_name": storey_name,
                "geometry_type": "vertical_extrusion",
                "profile_mm": land_prof,
                "z_bottom_mm": round(z_lk - 150.0, 2),
                "z_top_mm": round(z_lk, 2),
                "host_id": None,
                "parent_id": None,
                "provenance": {
                    "file": "architecture.dxf",
                    "view_id": storey_id,
                    "handles": _merge_handles(fl_a["handles"], fl_b["handles"]),
                    "insert_path": list(fl_a.get("insert_path") or fl_b.get("insert_path") or []),
                    "source_type": "stair_mid_landing",
                    "z_mid_from_section": bool(section_landing_zs),
                },
                "confidence": 0.65,
                "warnings": [],
            })

    w_union = unary_union([p for p in well_parts if p.is_valid and p.area > 0])
    wminx, wminy, wmaxx, wmaxy = w_union.bounds
    well_poly = box(wminx - 100.0, wminy - 100.0, wmaxx + 100.0, wmaxy + 100.0)
    return elements, well_poly, flight_infos, step_seq, land_seq


def _opening_polygon(op: dict) -> Polygon | None:
    prof = op.get("profile_mm")
    if prof and len(prof) >= 3:
        p = Polygon(prof)
        if p.is_valid and p.area > 0:
            return p
    c = op.get("center_mm")
    w = op.get("width_mm")
    if c and len(c) == 2 and w and float(w) > 0:
        ang = float(op.get("angle_rad", 0.0) or 0.0)
        ux, uy = math.cos(ang), math.sin(ang)
        thick = float(op.get("thickness_mm", 200.0) or 200.0)
        p = Polygon(_rect_from_center(float(c[0]), float(c[1]), ux, uy, float(w), max(thick, 60.0)))
        if p.is_valid and p.area > 0:
            return p
    return None


def _wall_axis_info(w: dict) -> tuple[float, float, float, float, float] | None:
    """提取墙体中心线 (x1, y1, x2, y2, thickness_mm)，兼容无 centerline_mm 的合成轮廓。"""
    cl = w.get("centerline_mm")
    if cl and len(cl) == 2:
        (x1, y1), (x2, y2) = cl
        if math.hypot(x2 - x1, y2 - y1) >= 100.0:
            return (float(x1), float(y1), float(x2), float(y2), float(w.get("thickness_mm", 200.0) or 200.0))
    prof = w.get("profile_mm")
    if not prof or len(prof) < 4:
        return None
    p = Polygon(prof)
    if not p.is_valid or p.area <= 0:
        return None
    mr = p.minimum_rotated_rectangle
    coords = list(mr.exterior.coords)
    if len(coords) < 4:
        return None
    e0 = (coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
    e1 = (coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
    l0 = math.hypot(*e0)
    l1 = math.hypot(*e1)
    if max(l0, l1) < 100.0:
        return None
    if l0 >= l1:
        ux, uy, half_l, thick = e0[0] / l0, e0[1] / l0, l0 * 0.5, l1
    else:
        ux, uy, half_l, thick = e1[0] / l1, e1[1] / l1, l1 * 0.5, l0
    cx, cy = p.centroid.x, p.centroid.y
    return (cx - ux * half_l, cy - uy * half_l, cx + ux * half_l, cy + uy * half_l, float(thick))


def _seg_angle_and_frame(ga: tuple[float, float], gb: tuple[float, float]) -> tuple[float, float, float, float, float, float, float, float]:
    ln = math.hypot(gb[0] - ga[0], gb[1] - ga[1])
    ux, uy = (gb[0] - ga[0]) / ln, (gb[1] - ga[1]) / ln
    if ux < -1e-6 or (abs(ux) <= 1e-6 and uy < 0):
        ux, uy = -ux, -uy
    nx, ny = -uy, ux
    u0 = ga[0] * ux + ga[1] * uy
    u1 = gb[0] * ux + gb[1] * uy
    if u0 > u1:
        u0, u1 = u1, u0
    n_val = 0.5 * ((ga[0] + gb[0]) * nx + (ga[1] + gb[1]) * ny)
    return ux, uy, nx, ny, u0, u1, n_val, ln


def _merge_double_line_railing_segs(
    raw_segs: list[tuple[tuple[float, float], tuple[float, float], str | None, str, list[str]]],
) -> list[dict]:
    """
    同图层平行双线预处理：
    - 间距 15..110 mm 且沿线重叠 ≥60% -> 合并为中线单段（双线扶手居中去重）；
    - 间距 200..400 mm 且沿线重叠 ≥60% -> 标记为 `is_parapet_pair=True`（实体栏板边线）。
    """
    items = []
    for entry in raw_segs:
        ga, gb, hdl, lay = entry[0], entry[1], entry[2], entry[3]
        ipath = list(entry[4]) if len(entry) >= 5 and entry[4] else []
        ux, uy, nx, ny, u0, u1, n_val, ln = _seg_angle_and_frame(ga, gb)
        items.append({
            "ga": ga, "gb": gb, "handle": hdl, "layer": lay,
            "ux": ux, "uy": uy, "nx": nx, "ny": ny,
            "u0": u0, "u1": u1, "n": n_val, "len": ln,
            "is_double": False, "is_parapet_pair": False,
            "handles": _merge_handles([hdl]),
            "insert_path": ipath,
        })

    # 先标记 200..400 mm 实体栏板边线对
    for i in range(len(items)):
        a = items[i]
        for j in range(i + 1, len(items)):
            b = items[j]
            if a["layer"] != b["layer"]:
                continue
            if abs(a["ux"] * b["ux"] + a["uy"] * b["uy"]) < math.cos(math.radians(3.0)):
                continue
            nd = abs(a["n"] - b["n"])
            if 200.0 <= nd <= 400.0:
                ov = min(a["u1"], b["u1"]) - max(a["u0"], b["u0"])
                min_l = min(a["len"], b["len"])
                if min_l > 0 and (ov / min_l) >= 0.60:
                    a["is_parapet_pair"] = True
                    b["is_parapet_pair"] = True

    # 再按长度降序合并 15..110 mm 平行双线
    items.sort(key=lambda s: -s["len"])
    used = [False] * len(items)
    merged: list[dict] = []
    for i, a in enumerate(items):
        if used[i]:
            continue
        used[i] = True
        group = [a]
        for j in range(i + 1, len(items)):
            if used[j]:
                continue
            b = items[j]
            if a["layer"] != b["layer"]:
                continue
            if abs(a["ux"] * b["ux"] + a["uy"] * b["uy"]) < math.cos(math.radians(3.0)):
                continue
            nd = abs(a["n"] - b["n"])
            if 15.0 <= nd <= 110.0:
                ov = min(a["u1"], b["u1"]) - max(a["u0"], b["u0"])
                min_l = min(a["len"], b["len"])
                if min_l > 0 and (ov / min_l) >= 0.60:
                    used[j] = True
                    group.append(b)
        if len(group) == 1:
            merged.append(a)
        else:
            ux, uy, nx, ny = a["ux"], a["uy"], a["nx"], a["ny"]
            avg_n = sum(g["n"] * g["len"] for g in group) / max(1e-6, sum(g["len"] for g in group))
            u0 = min(g["u0"] for g in group)
            u1 = max(g["u1"] for g in group)
            p_a = (ux * u0 + nx * avg_n, uy * u0 + ny * avg_n)
            p_b = (ux * u1 + nx * avg_n, uy * u1 + ny * avg_n)
            grp_ipath: list[str] = []
            for g in group:
                if g.get("insert_path"):
                    grp_ipath = list(g["insert_path"])
                    break
            merged.append({
                "ga": p_a, "gb": p_b, "handle": a["handle"], "layer": a["layer"],
                "ux": ux, "uy": uy, "nx": nx, "ny": ny,
                "u0": u0, "u1": u1, "n": avg_n, "len": u1 - u0,
                "is_double": True,
                "is_parapet_pair": any(g["is_parapet_pair"] for g in group),
                "handles": _merge_handles([g.get("handle") for g in group]),
                "insert_path": grp_ipath,
            })
    return merged


def _build_railings_for_storey(
    doc_arch,
    view: dict,
    frame: dict,
    storey_id: str,
    storey_name: str,
    z_bottom_mm: float,
    z_top_mm: float,
    flight_infos: list[dict],
    openings: list[dict],
    wall_env: Polygon | None = None,
    walls: list[dict] | None = None,
    stairwell_polys: list[Polygon] | None = None,
    rail_heights: dict[str, float] | None = None,
) -> list[dict]:
    """
    双通道高精度栏杆生成：
    - 通道 A：显式栏杆/扶手图层（含 HDRL 及块内 0 层继承展开），平行双线居中、窗洞豁免、楼梯井平面投影去重；
    - 通道 B：楼梯内侧水密真斜护栏（向梯井间隙方向贴边）+ 外侧靠墙顶部斜扶手条 + 中间休息平台内侧及墙体锚定外圈 U 形水平扶手。
    """
    x0, y0, x1, y1 = view["bbox_mm"]
    mat = frame["transform_2d"]
    heights = rail_heights or _extract_railing_heights_from_doc(doc_arch)
    win_rail_h = float(heights.get("window_rail_h_mm", 900.0))
    stair_rail_h = float(heights.get("stair_rail_h_mm", 950.0))
    default_rail_h = min(1100.0, max(800.0, float(z_top_mm) - float(z_bottom_mm) - 100.0))

    wall_bufs: list[Polygon] = []
    wall_env_bufs: list[Polygon] = []
    if walls:
        for w in walls:
            prof = w.get("profile_mm")
            if prof and len(prof) >= 3:
                wp = Polygon(prof)
                if wp.is_valid and wp.area > 0:
                    wall_bufs.append(wp.buffer(60.0))
                    wall_env_bufs.append(wp.buffer(300.0, join_style=2))
    wall_union = unary_union(wall_bufs) if wall_bufs else None
    tight_wall_env = None
    if wall_env_bufs:
        wu = unary_union(wall_env_bufs)
        if not wu.is_empty:
            main_w = max(wu.geoms, key=lambda g: g.area) if wu.geom_type == "MultiPolygon" else wu
            tight_wall_env = Polygon(main_w.exterior)
    elif wall_env is not None:
        tight_wall_env = wall_env

    # 门窗缓冲（用于紧贴外窗的护窗栏杆豁免墙体重叠过滤与包络边界保留）
    win_bufs: list[Polygon] = []
    op_bufs: list[Polygon] = []
    for o in openings or []:
        op_p = _opening_polygon(o)
        if op_p is None:
            continue
        op_bufs.append(op_p.buffer(400.0))
        if o.get("category") == "window" and o.get("ifc_class") != "IfcCurtainWall":
            win_bufs.append(op_p.buffer(300.0))
    win_union_buf = unary_union(win_bufs) if win_bufs else None
    op_union_buf = unary_union(op_bufs) if op_bufs else None

    stair_mask = None
    if flight_infos and stairwell_polys:
        valid_sw = [p.buffer(300.0) for p in stairwell_polys if p is not None and p.is_valid and p.area > 0]
        if valid_sw:
            stair_mask = unary_union(valid_sw)

    raw_segs: list[tuple[tuple[float, float], tuple[float, float], str | None, str, list[str]]] = []
    for pa, pb, lay, eff_h, eff_path in _iter_nested_line_records(
        doc_arch, _is_railing_layer, _is_railing_block_name, cache_tag="railing_lines", max_depth=3, min_hits=1
    ):
        min_len = 1000.0 if ("无障碍" in lay) else 300.0
        mx, my = (pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5
        if not (x0 <= mx <= x1 and y0 <= my <= y1):
            continue
        ga, gb = apply_transform_2d(pa, mat), apply_transform_2d(pb, mat)
        ln = math.hypot(gb[0] - ga[0], gb[1] - ga[1])
        if ln < min_len or ln > 10000.0:
            continue
        mid_pt = LineString([(ga[0], ga[1]), (gb[0], gb[1])]).centroid
        near_op = (op_union_buf is not None and op_union_buf.contains(mid_pt))
        if tight_wall_env is not None and (not tight_wall_env.contains(mid_pt)) and (not near_op):
            continue
        near_win = (win_union_buf is not None and win_union_buf.contains(mid_pt))
        if "无障碍" not in lay and (not near_win) and ln < 500.0:
            continue
        if stair_mask is not None and stair_mask.contains(mid_pt) and (not near_win):
            continue
        raw_segs.append((ga, gb, eff_h, lay, eff_path))

    merged_segs = _merge_double_line_railing_segs(raw_segs)
    kept_polys: list[Polygon] = []
    railings: list[dict] = []

    for seg in merged_segs:
        ga, gb = seg["ga"], seg["gb"]
        ln = seg["len"]
        if ln < 300.0:
            continue
        ux, uy = seg["ux"], seg["uy"]
        cx, cy = (ga[0] + gb[0]) * 0.5, (ga[1] + gb[1]) * 0.5
        near_win = (win_union_buf is not None and win_union_buf.intersects(LineString([ga, gb])))
        if "无障碍" not in seg["layer"] and (not near_win) and ln < 500.0:
            continue
        seg_thick = 50.0 if (seg["is_double"] or near_win) else 80.0
        prof = _rect_from_center(cx, cy, ux, uy, ln, seg_thick)
        p = Polygon(prof)
        if not p.is_valid or p.area < 5000.0:
            continue
        if wall_union is not None and wall_union.intersects(p) and (not near_win):
            ov_ratio = wall_union.intersection(p).area / p.area
            if ov_ratio > 0.50 or (seg["is_parapet_pair"] and ov_ratio > 0.30):
                continue
        p_buf = p.buffer(60.0)
        if any(kp.intersects(p_buf) and kp.intersection(p_buf).area / p.area > 0.55 for kp in kept_polys):
            continue
        kept_polys.append(p_buf)
        seg_h = win_rail_h if near_win else default_rail_h
        railings.append({
            "element_id": f"RL-{storey_id}-{len(railings) + 1:03d}",
            "category": "railing",
            "ifc_class": "IfcRailing",
            "predefined_type": None,
            "storey_id": storey_id,
            "storey_name": storey_name,
            "geometry_type": "vertical_extrusion",
            "profile_mm": prof,
            "z_bottom_mm": round(float(z_bottom_mm), 2),
            "z_top_mm": round(float(z_bottom_mm) + seg_h, 2),
            "host_id": None,
            "parent_id": None,
            "provenance": {
                "file": "architecture.dxf",
                "view_id": storey_id,
                "handles": _merge_handles(seg["handles"]),
                "insert_path": list(seg.get("insert_path") or []),
                "source_type": "railing_layer_line",
                "layer": seg["layer"],
                "double_line_merged": bool(seg["is_double"]),
            },
            "confidence": 0.72 if (seg["is_double"] or near_win) else 0.65,
            "warnings": [],
        })

    # 通道 B：楼梯内侧水密真斜护栏（向梯井间隙方向贴边）+ 外侧靠墙顶部斜扶手条 + 休息平台内侧及墙体锚定外圈 U 形水平扶手
    flights_by_group: dict[int, list[dict]] = defaultdict(list)
    for fl in flight_infos:
        if fl.get("shaft_group_idx") is not None:
            flights_by_group[int(fl["shaft_group_idx"])].append(fl)

    wall_axes = [ai for ai in (_wall_axis_info(w) for w in (walls or [])) if ai is not None]
    # 外侧梯段栏杆同样采用完整扶手高度（避免顶部 200mm 浮条造成 700mm 底部高程偏差）
    outer_bar_h = stair_rail_h

    def _compute_inner_u_toward_gap(fl_cur: dict) -> float:
        iu_cur = float(fl_cur.get("inner_u", fl_cur["u0"]))
        g_idx = fl_cur.get("shaft_group_idx")
        if g_idx is None:
            return iu_cur
        peers = [
            p for p in flights_by_group.get(int(g_idx), [])
            if p is not fl_cur and abs(p["ux"] * fl_cur["ux"] + p["uy"] * fl_cur["uy"]) >= 0.90
        ]
        if not peers:
            return iu_cur
        other = peers[0]
        o_iu = float(other.get("inner_u", other["u0"]))
        o_nc = 0.5 * (float(other["n0"]) + float(other["n1"]))
        ox = other["ux"] * o_iu + other["nx"] * o_nc
        oy = other["uy"] * o_iu + other["ny"] * o_nc
        iu_other_proj = ox * fl_cur["ux"] + oy * fl_cur["uy"]
        gap_w = abs(iu_other_proj - iu_cur)
        gap_sign = 1.0 if iu_other_proj > iu_cur else -1.0
        return iu_cur + gap_sign * min(20.0, max(0.0, gap_w * 0.25))

    for f_i, fl in enumerate(flight_infos, start=1):
        iu = float(fl.get("inner_u", fl["u0"]))
        ou = float(fl.get("outer_u", fl["u1"] if iu == fl["u0"] else fl["u0"]))
        iu_use = _compute_inner_u_toward_gap(fl)
        ou_use = ou
        n0, n1 = float(fl["n0"]), float(fl["n1"])
        f_zb, f_zt = float(fl["z_bottom_mm"]), float(fl["z_top_mm"])
        direction = int(fl.get("direction", 1))
        step_h = float(fl.get("step_h_mm", 150.0))

        n_low, n_high = (n0, n1) if direction == 1 else (n1, n0)
        z_low = min(f_zt - 50.0, f_zb + step_h)
        z_high = f_zt

        # 内侧临空斜护栏（单个水密斜棱柱）
        fl_ipath = list(fl.get("insert_path") or [])
        in_s = (fl["ux"] * iu_use + fl["nx"] * n_low, fl["uy"] * iu_use + fl["ny"] * n_low)
        in_e = (fl["ux"] * iu_use + fl["nx"] * n_high, fl["uy"] * iu_use + fl["ny"] * n_high)
        in_el = _make_sloped_prism_railing(
            element_id=f"RL-{storey_id}-ST{f_i:02d}-IN",
            storey_id=storey_id,
            storey_name=storey_name,
            start_xy=in_s,
            end_xy=in_e,
            z_start_mm=z_low,
            z_end_mm=z_high,
            rail_h_mm=stair_rail_h,
            thick_mm=40.0,
            handles=fl["handles"],
            source_type="stair_inner_sloped_balustrade",
            confidence=0.75,
            insert_path=fl_ipath,
        )
        if in_el is not None:
            railings.append(in_el)

        # 外侧靠墙斜扶手（顶部纤细连续斜扶手条）
        out_s = (fl["ux"] * ou_use + fl["nx"] * n_low, fl["uy"] * ou_use + fl["ny"] * n_low)
        out_e = (fl["ux"] * ou_use + fl["nx"] * n_high, fl["uy"] * ou_use + fl["ny"] * n_high)
        out_el = _make_sloped_prism_railing(
            element_id=f"RL-{storey_id}-ST{f_i:02d}-OUT",
            storey_id=storey_id,
            storey_name=storey_name,
            start_xy=out_s,
            end_xy=out_e,
            z_start_mm=z_low + stair_rail_h - outer_bar_h,
            z_end_mm=z_high + stair_rail_h - outer_bar_h,
            rail_h_mm=outer_bar_h,
            thick_mm=40.0,
            handles=fl["handles"],
            source_type="stair_outer_sloped_handrail",
            confidence=0.72,
            insert_path=fl_ipath,
        )
        if out_el is not None:
            railings.append(out_el)

    # 通道 B 补充：双跑楼梯休息平台内侧井口水平扶手 + 墙体锚定外圈 U 形水平扶手
    for g_idx, g_flights in flights_by_group.items():
        if len(g_flights) < 2:
            continue
        f0, f1 = g_flights[0], g_flights[1]
        if not f0.get("is_double"):
            continue
        ux, uy, nx, ny = f0["ux"], f0["uy"], f0["nx"], f0["ny"]
        iu0 = float(f0.get("inner_u", f0["u0"]))
        iu1 = float(f1.get("inner_u", f1["u0"]))
        iu0_use = _compute_inner_u_toward_gap(f0)
        iu1_use = _compute_inner_u_toward_gap(f1)
        ou0 = float(f0.get("outer_u", f0["u1"] if iu0 == f0["u0"] else f0["u0"]))
        ou1 = float(f1.get("outer_u", f1["u1"] if iu1 == f1["u0"] else f1["u0"]))
        ou0_use = ou0
        ou1_use = ou1

        f1_asc = bool(f0.get("f1_asc", True))
        dir_sign = 1.0 if f1_asc else -1.0
        n_end = max(float(f0["n1"]), float(f1["n1"])) if f1_asc else min(float(f0["n0"]), float(f1["n0"]))
        z_mid = float(f0.get("z_mid_mm", 0.5 * (float(z_bottom_mm) + float(z_top_mm))))
        f0_handles = _merge_handles(f0["handles"], f1["handles"])
        f0_ipath = list(f0.get("insert_path") or f1.get("insert_path") or [])

        gap_w = abs(iu1_use - iu0_use)
        if gap_w >= 80.0:
            mid_u = 0.5 * (iu0_use + iu1_use)
            rcx = ux * mid_u + nx * n_end
            rcy = uy * mid_u + ny * n_end
            land_rail_prof = _rect_from_center(rcx, rcy, ux, uy, gap_w + 40.0, 40.0)
            railings.append({
                "element_id": f"RL-{storey_id}-LD{g_idx:02d}",
                "category": "railing",
                "ifc_class": "IfcRailing",
                "predefined_type": None,
                "storey_id": storey_id,
                "storey_name": storey_name,
                "geometry_type": "vertical_extrusion",
                "profile_mm": land_rail_prof,
                "z_bottom_mm": round(z_mid, 2),
                "z_top_mm": round(z_mid + stair_rail_h, 2),
                "host_id": None,
                "parent_id": None,
                "provenance": {
                    "file": "architecture.dxf",
                    "view_id": storey_id,
                    "handles": list(f0_handles),
                    "insert_path": list(f0_ipath),
                    "source_type": "stair_landing_balustrade",
                },
                "confidence": 0.72,
                "warnings": [],
            })

        # 搜索休息平台外侧真实封堵后墙（距离 850..1950 mm，平行 ux,uy，u 向重叠 ≥40%）
        u_lo, u_hi = min(ou0_use, ou1_use), max(ou0_use, ou1_use)
        span_u = max(1.0, u_hi - u_lo)
        best_wall = None
        for wx1, wy1, wx2, wy2, wthick in wall_axes:
            wdx, wdy = wx2 - wx1, wy2 - wy1
            wl = math.hypot(wdx, wdy)
            if wl < 400.0:
                continue
            wux, wuy = wdx / wl, wdy / wl
            if abs(wux * ux + wuy * uy) < 0.95:
                continue
            wu1 = wx1 * ux + wy1 * uy
            wu2 = wx2 * ux + wy2 * uy
            w_u0, w_u1 = (wu1, wu2) if wu1 <= wu2 else (wu2, wu1)
            ov_u = min(u_hi, w_u1) - max(u_lo, w_u0)
            if ov_u / span_u < 0.40:
                continue
            w_cn = 0.5 * ((wx1 + wx2) * nx + (wy1 + wy2) * ny)
            dist = dir_sign * (w_cn - n_end)
            if 850.0 <= dist <= 1950.0:
                if best_wall is None or dist < best_wall[0]:
                    best_wall = (dist, w_cn, wthick)

        if best_wall is not None:
            _, w_cn, wthick = best_wall
            n_back = w_cn - dir_sign * (wthick * 0.5 + 25.0)
            side_len = dir_sign * (n_back - n_end)
            if 750.0 <= side_len <= 1850.0:
                n_mid = 0.5 * (n_end + n_back)
                for s_idx, ou_val in enumerate((ou0_use, ou1_use), start=1):
                    scx = ux * ou_val + nx * n_mid
                    scy = uy * ou_val + ny * n_mid
                    s_prof = _rect_from_center(scx, scy, nx, ny, side_len + 40.0, 40.0)
                    railings.append({
                        "element_id": f"RL-{storey_id}-LD{g_idx:02d}-S{s_idx}",
                        "category": "railing",
                        "ifc_class": "IfcRailing",
                        "predefined_type": None,
                        "storey_id": storey_id,
                        "storey_name": storey_name,
                        "geometry_type": "vertical_extrusion",
                        "profile_mm": s_prof,
                        "z_bottom_mm": round(z_mid, 2),
                        "z_top_mm": round(z_mid + stair_rail_h, 2),
                        "host_id": None,
                        "parent_id": None,
                        "provenance": {
                            "file": "architecture.dxf",
                            "view_id": storey_id,
                            "handles": list(f0_handles),
                            "insert_path": list(f0_ipath),
                            "source_type": "stair_outer_landing_side",
                        },
                        "confidence": 0.68,
                        "warnings": [],
                    })
                bcx = ux * (0.5 * (u_lo + u_hi)) + nx * n_back
                bcy = uy * (0.5 * (u_lo + u_hi)) + ny * n_back
                b_prof = _rect_from_center(bcx, bcy, ux, uy, (u_hi - u_lo) + 40.0, 40.0)
                railings.append({
                    "element_id": f"RL-{storey_id}-LD{g_idx:02d}-B",
                    "category": "railing",
                    "ifc_class": "IfcRailing",
                    "predefined_type": None,
                    "storey_id": storey_id,
                    "storey_name": storey_name,
                    "geometry_type": "vertical_extrusion",
                    "profile_mm": b_prof,
                    "z_bottom_mm": round(z_mid, 2),
                    "z_top_mm": round(z_mid + stair_rail_h, 2),
                    "host_id": None,
                    "parent_id": None,
                    "provenance": {
                        "file": "architecture.dxf",
                        "view_id": storey_id,
                        "handles": list(f0_handles),
                        "insert_path": list(f0_ipath),
                        "source_type": "stair_outer_landing_back",
                    },
                    "confidence": 0.68,
                    "warnings": [],
                })

    # 通道 C：当本视图内存在护窗/护栏短注释（排除长篇设计总说明）时，为低窗台窗补建护窗栏杆
    _guard_kws = ("护窗栏杆", "护窗", "不锈钢护栏", "窗台不足900", "窗台净高低于900", "临空护栏")
    has_short_guard_note = False
    sill_limit_mm = 600.0
    for tx, ty, raw_txt, _ly in _iter_section_and_note_texts(doc_arch, max_depth=3):
        if not (x0 <= tx <= x1 and y0 <= ty <= y1):
            continue
        txt = raw_txt.strip()
        if txt and len(txt) <= 40 and any(kw in txt for kw in _guard_kws) and "、" not in txt[:4]:
            has_short_guard_note = True
            if "900" in txt:
                sill_limit_mm = 890.0
            break

    if has_short_guard_note and openings:
        c_seq = 0
        for op in openings:
            if op.get("category") != "window" or op.get("ifc_class") == "IfcCurtainWall":
                continue
            if op.get("z_bottom_mm") is not None:
                sill = float(op["z_bottom_mm"]) - float(z_bottom_mm)
            else:
                sill = float(op.get("sill_mm", 9999.0))
            if sill >= sill_limit_mm if sill_limit_mm > 600.0 else sill > sill_limit_mm:
                continue
            c_xy = op.get("center_mm")
            w_mm = float(op.get("width_mm", 0.0) or 0.0)
            if not c_xy or len(c_xy) != 2 or w_mm < 350.0:
                continue
            ang = float(op.get("angle_rad", 0.0) or 0.0)
            prof = _rect_from_center(float(c_xy[0]), float(c_xy[1]), math.cos(ang), math.sin(ang), w_mm, 50.0)
            p = Polygon(prof)
            if not p.is_valid or p.area < 5000.0:
                continue
            if any(kp.intersects(p) and kp.intersection(p).area / p.area > 0.45 for kp in kept_polys):
                continue
            kept_polys.append(p.buffer(60.0))
            c_seq += 1
            railings.append({
                "element_id": f"RL-{storey_id}-WG{c_seq:03d}",
                "category": "railing",
                "ifc_class": "IfcRailing",
                "predefined_type": None,
                "storey_id": storey_id,
                "storey_name": storey_name,
                "geometry_type": "vertical_extrusion",
                "profile_mm": prof,
                "z_bottom_mm": round(float(z_bottom_mm), 2),
                "z_top_mm": round(float(z_bottom_mm) + win_rail_h, 2),
                "host_id": op.get("element_id"),
                "parent_id": None,
                "provenance": {
                    "file": "architecture.dxf",
                    "view_id": storey_id,
                    "handles": op.get("provenance", {}).get("handles", []),
                    "source_type": "text_anchored_window_guardrail",
                },
                "confidence": 0.66,
                "warnings": [],
            })

    return railings


def _extract_collinear_ring_segments(ring_coords: list[tuple[float, float]]) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """将多边形环坐标合并共线相邻边并拆分为直线段列表。"""
    pts = [(float(p[0]), float(p[1])) for p in ring_coords]
    if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-3:
        pts = pts[:-1]
    if len(pts) < 3:
        return []
    raw_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    n = len(pts)
    for i in range(n):
        pa = pts[i]
        pb = pts[(i + 1) % n]
        if math.hypot(pb[0] - pa[0], pb[1] - pa[1]) >= 10.0:
            raw_segs.append((pa, pb))
    if not raw_segs:
        return []
    # 合并首尾相接且共线（夹角 <= 2°）的相邻边
    merged: list[tuple[tuple[float, float], tuple[float, float]]] = [raw_segs[0]]
    cos_tol = math.cos(math.radians(2.0))
    for pa, pb in raw_segs[1:]:
        la_s, la_e = merged[-1]
        v1x, v1y = la_e[0] - la_s[0], la_e[1] - la_s[1]
        v2x, v2y = pb[0] - pa[0], pb[1] - pa[1]
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        if (
            l1 > 1e-3
            and l2 > 1e-3
            and math.hypot(la_e[0] - pa[0], la_e[1] - pa[1]) <= 1.0
            and ((v1x * v2x + v1y * v2y) / (l1 * l2)) >= cos_tol
        ):
            merged[-1] = (la_s, pb)
        else:
            merged.append((pa, pb))
    if len(merged) >= 2:
        f_s, f_e = merged[0]
        l_s, l_e = merged[-1]
        v1x, v1y = l_e[0] - l_s[0], l_e[1] - l_s[1]
        v2x, v2y = f_e[0] - f_s[0], f_e[1] - f_s[1]
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        if (
            l1 > 1e-3
            and l2 > 1e-3
            and math.hypot(l_e[0] - f_s[0], l_e[1] - f_s[1]) <= 1.0
            and ((v1x * v2x + v1y * v2y) / (l1 * l2)) >= cos_tol
        ):
            merged[0] = (l_s, f_e)
            merged.pop()
    return merged


def _geom_to_lines(geom) -> list[LineString]:
    if geom is None or geom.is_empty:
        return []
    gt = geom.geom_type
    if gt == "LineString":
        return [geom] if geom.length > 0 else []
    if gt in ("MultiLineString", "GeometryCollection"):
        out: list[LineString] = []
        for g in geom.geoms:
            out.extend(_geom_to_lines(g))
        return out
    return []


def _merge_intervals_1d(
    intervals: list[tuple[float, float]],
    lo: float,
    hi: float,
    eps: float = 1e-3,
) -> list[tuple[float, float]]:
    """将 1D 区间列表裁剪至 [lo, hi] 并按并集合并。"""
    clipped: list[tuple[float, float]] = []
    for a, b in intervals:
        s0 = max(lo, min(a, b))
        s1 = min(hi, max(a, b))
        if s1 - s0 > eps:
            clipped.append((s0, s1))
    if not clipped:
        return []
    clipped.sort(key=lambda iv: (iv[0], iv[1]))
    merged: list[tuple[float, float]] = [clipped[0]]
    for s0, s1 in clipped[1:]:
        cur0, cur1 = merged[-1]
        if s0 <= cur1 + eps:
            merged[-1] = (cur0, max(cur1, s1))
        else:
            merged.append((s0, s1))
    return merged


def _subtract_intervals_1d(
    base: tuple[float, float],
    blockers: list[tuple[float, float]],
    eps: float = 1e-3,
) -> list[tuple[float, float]]:
    """从区间 base=[lo, hi] 中扣除 blockers 并集，返回剩余连续自由子区间。"""
    lo, hi = float(base[0]), float(base[1])
    if hi - lo <= eps:
        return []
    merged_b = _merge_intervals_1d(blockers, lo, hi, eps=eps)
    if not merged_b:
        return [(lo, hi)]
    free: list[tuple[float, float]] = []
    cursor = lo
    for b0, b1 in merged_b:
        if b0 - cursor > eps:
            free.append((cursor, b0))
        cursor = max(cursor, b1)
    if hi - cursor > eps:
        free.append((cursor, hi))
    return free


def _intervals_total_length_1d(intervals: list[tuple[float, float]]) -> float:
    return float(sum(max(0.0, b - a) for a, b in intervals))


def _competitor_polygon(elem: dict, default_thick_mm: float = 120.0) -> Polygon | None:
    """提取竞争构件（墙/幕墙/门洞/已有栏杆）的 2D 闭合多边形，兼容 profile_mm / centerline_mm / center_mm。"""
    p = _opening_polygon(elem)
    if p is not None and p.is_valid and p.area > 0:
        return p
    prof = elem.get("profile_mm")
    if prof and len(prof) >= 3:
        raw = Polygon(prof)
        if not raw.is_valid:
            raw = raw.buffer(0)
        if raw.geom_type == "Polygon" and raw.is_valid and raw.area > 0:
            return raw
        if raw.geom_type == "MultiPolygon" and not raw.is_empty:
            best = max((g for g in raw.geoms if g.is_valid and g.area > 0), key=lambda g: g.area, default=None)
            if best is not None:
                return best
    cl = elem.get("centerline_mm")
    if cl and len(cl) == 2:
        (x1, y1), (x2, y2) = cl
        ln = math.hypot(float(x2) - float(x1), float(y2) - float(y1))
        if ln >= 50.0:
            ux = (float(x2) - float(x1)) / ln
            uy = (float(y2) - float(y1)) / ln
            thick = float(elem.get("thickness_mm") or default_thick_mm)
            raw = Polygon(_rect_from_center(0.5 * (float(x1) + float(x2)), 0.5 * (float(y1) + float(y2)), ux, uy, ln, max(thick, 40.0)))
            if raw.is_valid and raw.area > 0:
                return raw
    return None


def _competitor_wall_thickness_mm(elem: dict, poly: Polygon) -> float:
    th = float(elem.get("thickness_mm") or 0.0)
    if th > 0.0:
        return th
    try:
        mr = poly.minimum_rotated_rectangle
        coords = list(mr.exterior.coords)
        if len(coords) >= 4:
            l0 = math.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
            l1 = math.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
            minor = min(l0, l1)
            if 40.0 <= minor <= 1500.0:
                return float(minor)
    except Exception:
        pass
    return 200.0


def _wall_covers_floor_zone(wall: dict, z_floor: float) -> bool:
    """墙体（含女儿墙/实心栏板）Z 范围是否覆盖本层楼面保护带 [z_floor, z_floor + 600]。"""
    zb = float(wall["z_bottom_mm"]) if wall.get("z_bottom_mm") is not None else z_floor
    zt = float(wall["z_top_mm"]) if wall.get("z_top_mm") is not None else (zb + 3000.0)
    return (min(zt, z_floor + 600.0) - max(zb, z_floor)) > 50.0


def _curtain_covers_floor_zone(curtain: dict, z_floor: float) -> bool:
    """幕墙是否覆盖本层楼面以上区间。"""
    zb = float(curtain["z_bottom_mm"]) if curtain.get("z_bottom_mm") is not None else z_floor
    zt = float(curtain["z_top_mm"]) if curtain.get("z_top_mm") is not None else (zb + 3000.0)
    return (zt > z_floor + 150.0) and (zb <= z_floor + 900.0)


def _is_floor_level_passage(op: dict, z_floor: float) -> bool:
    """判断洞口是否为底标高贴近楼面（z_bottom <= z_floor + 200 mm）的门洞/通行口（排除高窗台普通窗）。"""
    if op.get("ifc_class") == "IfcCurtainWall":
        return False
    if op.get("z_bottom_mm") is not None:
        zb = float(op["z_bottom_mm"])
    elif op.get("sill_mm") is not None:
        zb = z_floor + float(op["sill_mm"])
    else:
        if op.get("ifc_class") == "IfcDoor" or op.get("category") == "door":
            zb = z_floor
        else:
            zb = z_floor + 900.0
    if op.get("z_top_mm") is not None:
        zt = float(op["z_top_mm"])
    else:
        zt = zb + float(op.get("height_mm") or 2100.0)
    return (zb <= z_floor + 200.0) and (zt > z_floor + 200.0)


def _railing_covers_floor_zone(rl: dict, z_floor: float, rh: float) -> bool:
    zb = float(rl["z_bottom_mm"]) if rl.get("z_bottom_mm") is not None else z_floor
    zt = float(rl["z_top_mm"]) if rl.get("z_top_mm") is not None else (zb + rh)
    return (zb <= z_floor + max(rh, 900.0)) and (zt >= z_floor + 200.0)


def _project_poly_to_edge_1d(
    poly: Polygon,
    ea: tuple[float, float],
    eux: float,
    euy: float,
    enx: float,
    eny: float,
    elen: float,
    tol_n: float,
) -> list[tuple[float, float]]:
    """在边局部 (s, n) 坐标系中将多边形与法向走廊 [0, L] x [-tol_n, +tol_n] 求交，
    按独立连通片段返回精确 1D 占用区间列表（防 L/U 形凹墙跨空隙吞噬合法阳台临空边）。"""
    x0, y0 = ea
    local_pts = [
        ((float(px) - x0) * eux + (float(py) - y0) * euy, (float(px) - x0) * enx + (float(py) - y0) * eny)
        for px, py in poly.exterior.coords
    ]
    if len(local_pts) < 3:
        return []
    min_s = min(p[0] for p in local_pts)
    max_s = max(p[0] for p in local_pts)
    min_n = min(p[1] for p in local_pts)
    max_n = max(p[1] for p in local_pts)
    if max_s <= 0.0 or min_s >= elen or max_n < -tol_n or min_n > tol_n:
        return []
    local_poly = Polygon(local_pts)
    if not local_poly.is_valid:
        local_poly = local_poly.buffer(0)
    if local_poly.is_empty:
        return []
    corridor = box(0.0, -tol_n, elen, tol_n)
    inter = local_poly.intersection(corridor)
    if inter.is_empty:
        return []

    parts = list(inter.geoms) if hasattr(inter, "geoms") else [inter]
    ivs: list[tuple[float, float]] = []
    for g in parts:
        if g.is_empty:
            continue
        s0, _, s1, _ = g.bounds
        s0 = max(0.0, float(s0))
        s1 = min(elen, float(s1))
        if s1 - s0 > 1.0:
            ivs.append((s0, s1))
    return ivs


def _prepare_cad_railing_items(
    railing_lines_global: list[tuple[tuple[float, float], tuple[float, float], str]] | None,
) -> list[dict]:
    """
    预处理全局 CAD 栏杆线：
    - 校验真实非空 DXF 句柄；
    - 识别并剔除 180..400 mm 宽的实体栏板/实心矮墙矩形框（同句柄平行双线或带 160..420 mm 封端短边），
      保留单线与 15..110 mm 细扶手双线。
    """
    raw_items: list[dict] = []
    for item in railing_lines_global or []:
        if not item or len(item) < 3:
            continue
        pa, pb, hdl = item[0], item[1], item[2]
        valid_h = _merge_handles([hdl])
        if not valid_h:
            continue
        x1, y1 = float(pa[0]), float(pa[1])
        x2, y2 = float(pb[0]), float(pb[1])
        ln = math.hypot(x2 - x1, y2 - y1)
        if ln < 100.0:
            continue
        ux, uy, nx, ny, u0, u1, n_val, ln = _seg_angle_and_frame((x1, y1), (x2, y2))
        raw_items.append({
            "pa": (x1, y1),
            "pb": (x2, y2),
            "geom": LineString([(x1, y1), (x2, y2)]),
            "ux": ux,
            "uy": uy,
            "nx": nx,
            "ny": ny,
            "u0": u0,
            "u1": u1,
            "n": n_val,
            "len": ln,
            "handle": valid_h[0],
            "is_solid_parapet_strip": False,
        })

    if not raw_items:
        return []

    cos_3 = math.cos(math.radians(3.0))
    sin_10 = math.sin(math.radians(10.0))
    raw_tree = STRtree([it["geom"] for it in raw_items])

    for i, a in enumerate(raw_items):
        if a["len"] < 400.0:
            continue
        a_neighbors = [int(idx) for idx in raw_tree.query(a["geom"].buffer(420.0))]
        for ji in a_neighbors:
            if ji <= i:
                continue
            b = raw_items[ji]
            if b["len"] < 400.0:
                continue
            if abs(a["ux"] * b["ux"] + a["uy"] * b["uy"]) < cos_3:
                continue
            # 将 b 端点统一投影到 a 的局部标架，避免 89.5°/90.5° 法向反号或大坐标微小倾角导致漏滤
            b_ua = b["pa"][0] * a["ux"] + b["pa"][1] * a["uy"]
            b_ub = b["pb"][0] * a["ux"] + b["pb"][1] * a["uy"]
            b_u0, b_u1 = (b_ua, b_ub) if b_ua <= b_ub else (b_ub, b_ua)
            b_na = b["pa"][0] * a["nx"] + b["pa"][1] * a["ny"]
            b_nb = b["pb"][0] * a["nx"] + b["pb"][1] * a["ny"]
            b_n = 0.5 * (b_na + b_nb)
            nd = abs(a["n"] - b_n)
            if not (180.0 <= nd <= 400.0):
                continue
            ov = min(a["u1"], b_u1) - max(a["u0"], b_u0)
            if ov < 0.60 * min(a["len"], b["len"]):
                continue
            is_strip = (a["handle"] == b["handle"])
            if not is_strip:
                # 检查是否存在 160..420 mm 垂直封端短边连接两条平行长边（实体栏板矩形框）
                u_lo = min(a["u0"], b_u0) - 35.0
                u_hi = max(a["u1"], b_u1) + 35.0
                n_lo = min(a["n"], b_n) - 35.0
                n_hi = max(a["n"], b_n) + 35.0
                for ki in a_neighbors:
                    if ki == i or ki == ji:
                        continue
                    cap = raw_items[ki]
                    if not (160.0 <= cap["len"] <= 420.0):
                        continue
                    if abs(cap["ux"] * a["ux"] + cap["uy"] * a["uy"]) > sin_10:
                        continue
                    ca_u = cap["pa"][0] * a["ux"] + cap["pa"][1] * a["uy"]
                    cb_u = cap["pb"][0] * a["ux"] + cap["pb"][1] * a["uy"]
                    ca_n = cap["pa"][0] * a["nx"] + cap["pa"][1] * a["ny"]
                    cb_n = cap["pb"][0] * a["nx"] + cap["pb"][1] * a["ny"]
                    if not (u_lo <= ca_u <= u_hi and u_lo <= cb_u <= u_hi):
                        continue
                    if min(ca_n, cb_n) >= n_lo and max(ca_n, cb_n) <= n_hi:
                        if (
                            (abs(ca_n - a["n"]) <= 35.0 and abs(cb_n - b_n) <= 35.0)
                            or (abs(cb_n - a["n"]) <= 35.0 and abs(ca_n - b_n) <= 35.0)
                        ):
                            is_strip = True
                            break
            if is_strip:
                a["is_solid_parapet_strip"] = True
                b["is_solid_parapet_strip"] = True

    return [it for it in raw_items if (not it["is_solid_parapet_strip"]) and it["len"] >= 200.0]


def detect_free_slab_edge_railings(
    slab_polys: list[Polygon],
    walls: list[dict],
    openings: list[dict],
    curtains: list[dict],
    storey_info: dict,
    rail_h_mm: float = 1100.0,
    *,
    railing_lines_global: list[tuple[tuple[float, float], tuple[float, float], str]] | None = None,
    existing_railings: list[dict] | None = None,
    allow_slab_fallback: bool = False,
    slab_handles: list[str] | None = None,
    min_seg_len_mm: float = 450.0,
) -> list[dict]:
    """
    基于多候选边界区间竞争（Boundary Interval Competition）的楼板临空边栏杆识别。

    核心规则：
    1. 1D 区间扣除：沿每段楼板边界 [0, L] 分别扣除墙体（含女儿墙/实心栏板，法向
       <= max(280, 0.5*thick+140) 且 Z 覆盖 [z_floor, z_floor+600]）、幕墙（法向 <= 320）、
       贴地门洞通行口（z_bottom <= z_floor+200，法向 <= 320，高窗台普通窗不扣除）、
       已有栏杆（法向 <= 350）的精确投影区间，仅保留长度 >= min_seg_len_mm 的自由子区间；
    2. 真实临空与非投影线核验：
       - 首层/地下室外轮廓不视为高空临空边（仅检查 >=500,000 mm² 室内中庭/井口内孔）；
       - 自由子区间两侧（法向 ±350 mm）均落于楼板内部（板内接缝）或均无 walkable 楼板（窄边条）时剔除；
       - 仅匹配近似平行（<=15°）、法向 <=220 mm、沿自由子区间总重叠 >= max(400, 0.5*sub_len)
         的真实有句柄 CAD 栏杆线，并严格裁剪到 CAD 栏杆线与自由子区间的交集起终点；
    3. 每个产出栏杆在 provenance.boundary_competition 中写入透明可追溯的区间竞争审计摘要；
    4. 默认 allow_slab_fallback=False，无真实 CAD 栏杆线证据时零幻觉输出。
    """
    valid_slabs = [p for p in (slab_polys or []) if p is not None and p.is_valid and p.area > 0]
    if not valid_slabs:
        return []

    storey_id = str(storey_info.get("storey_id") or "F1").strip() or "F1"
    storey_name = str(storey_info.get("storey_name") or storey_id).strip() or storey_id
    if storey_info.get("z_bottom_mm") is not None:
        slab_top = float(storey_info["z_bottom_mm"])
    elif storey_info.get("elevation_mm") is not None:
        slab_top = float(storey_info["elevation_mm"])
    else:
        slab_top = 0.0

    rh = float(rail_h_mm)
    if rh < 100.0:
        return []
    min_seg_len = max(300.0, float(min_seg_len_mm))

    # 首层/地下室外轮廓直接坐落地面不构成高空临空跌落，仅检查明确 >=500,000 mm² 的中庭/洞口内环
    sid_u = storey_id.upper()
    is_ground_or_basement = (
        (abs(slab_top) <= 150.0)
        or (slab_top <= 300.0)
        or sid_u.startswith("B")
        or sid_u == "F1"
    )

    slab_union = unary_union(valid_slabs)
    if slab_union.is_empty:
        return []
    poly_parts = (
        [g for g in slab_union.geoms if g.geom_type == "Polygon" and g.is_valid and g.area > 0]
        if slab_union.geom_type in ("MultiPolygon", "GeometryCollection")
        else ([slab_union] if slab_union.geom_type == "Polygon" else [])
    )
    if not poly_parts:
        return []

    candidate_edges: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for sp in poly_parts:
        if not is_ground_or_basement:
            candidate_edges.extend(_extract_collinear_ring_segments(list(sp.exterior.coords)))
        for interior in sp.interiors:
            ip = Polygon(interior)
            if ip.is_valid and ip.area >= 500_000.0:
                candidate_edges.extend(_extract_collinear_ring_segments(list(interior.coords)))

    if not candidate_edges:
        return []

    # 分类收集边界竞争者（带 Z 过滤与各自法向容差）
    competitors: list[dict] = []
    max_comp_tol = 350.0

    for w in walls or []:
        if not _wall_covers_floor_zone(w, slab_top):
            continue
        wp = _competitor_polygon(w, default_thick_mm=200.0)
        if wp is None:
            continue
        w_thick = _competitor_wall_thickness_mm(w, wp)
        tol_n = max(280.0, 0.5 * w_thick + 140.0)
        max_comp_tol = max(max_comp_tol, tol_n)
        competitors.append({"kind": "wall", "poly": wp, "tol_n": tol_n})

    all_curtains = list(curtains or [])
    for op in openings or []:
        if op.get("ifc_class") == "IfcCurtainWall":
            all_curtains.append(op)
            continue
        if not _is_floor_level_passage(op, slab_top):
            continue
        op_poly = _competitor_polygon(op, default_thick_mm=160.0)
        if op_poly is not None:
            competitors.append({"kind": "opening", "poly": op_poly, "tol_n": 320.0})

    for cw in all_curtains:
        if not _curtain_covers_floor_zone(cw, slab_top):
            continue
        cw_poly = _competitor_polygon(cw, default_thick_mm=150.0)
        if cw_poly is not None:
            competitors.append({"kind": "curtain", "poly": cw_poly, "tol_n": 320.0})

    for rl in existing_railings or []:
        if not _railing_covers_floor_zone(rl, slab_top, rh):
            continue
        rl_poly = _competitor_polygon(rl, default_thick_mm=80.0)
        if rl_poly is not None:
            competitors.append({"kind": "existing_railing", "poly": rl_poly, "tol_n": 350.0})

    comp_tree = STRtree([c["poly"] for c in competitors]) if competitors else None

    # 预处理有效 CAD 栏杆线（带真实 DXF 句柄、剔除 180..400 mm 实体栏板矩形框）
    cad_items = _prepare_cad_railing_items(railing_lines_global)
    cad_tree = STRtree([c["geom"] for c in cad_items]) if cad_items else None
    valid_slab_handles = _merge_handles(slab_handles) if allow_slab_fallback else []

    if cad_tree is None and not (allow_slab_fallback and valid_slab_handles):
        return []

    cos_15 = math.cos(math.radians(15.0))
    railings: list[dict] = []
    kept_polys: list[Polygon] = []

    for ea, eb in candidate_edges:
        edx, edy = eb[0] - ea[0], eb[1] - ea[1]
        elen = math.hypot(edx, edy)
        if elen < min_seg_len:
            continue
        eux, euy = edx / elen, edy / elen
        enx, eny = -euy, eux
        edge_geom = LineString([ea, eb])

        # 1. 沿 [0, elen] 计算各类竞争者的精确 1D 占用区间
        wall_ivs: list[tuple[float, float]] = []
        curtain_ivs: list[tuple[float, float]] = []
        opening_ivs: list[tuple[float, float]] = []
        existing_rl_ivs: list[tuple[float, float]] = []

        if comp_tree is not None:
            for ci in comp_tree.query(edge_geom.buffer(max_comp_tol + 10.0)):
                comp = competitors[int(ci)]
                ivs = _project_poly_to_edge_1d(
                    comp["poly"], ea, eux, euy, enx, eny, elen, comp["tol_n"]
                )
                if not ivs:
                    continue
                kind = comp["kind"]
                if kind == "wall":
                    wall_ivs.extend(ivs)
                elif kind == "curtain":
                    curtain_ivs.extend(ivs)
                elif kind == "opening":
                    opening_ivs.extend(ivs)
                elif kind == "existing_railing":
                    existing_rl_ivs.extend(ivs)

        deducted_by_wall_mm = _intervals_total_length_1d(_merge_intervals_1d(wall_ivs, 0.0, elen))
        deducted_by_curtain_mm = _intervals_total_length_1d(_merge_intervals_1d(curtain_ivs, 0.0, elen))
        deducted_by_opening_mm = _intervals_total_length_1d(_merge_intervals_1d(opening_ivs, 0.0, elen))
        deducted_by_existing_rl_mm = _intervals_total_length_1d(_merge_intervals_1d(existing_rl_ivs, 0.0, elen))

        all_blocker_ivs = wall_ivs + curtain_ivs + opening_ivs + existing_rl_ivs
        deducted_total_mm = _intervals_total_length_1d(_merge_intervals_1d(all_blocker_ivs, 0.0, elen))
        free_sub_intervals = _subtract_intervals_1d((0.0, elen), all_blocker_ivs)

        for sub_s0, sub_s1 in free_sub_intervals:
            sub_len = sub_s1 - sub_s0
            if sub_len < min_seg_len:
                continue

            # 2. 真实临空核验：检查法向 ±350 mm 两侧是否均在楼板内（板内接缝）或均不在楼板内（窄边条）
            both_in_votes = 0
            any_in_votes = 0
            mid_both_in = False
            for frac in (0.25, 0.5, 0.75):
                sm = sub_s0 + sub_len * frac
                mx = ea[0] + eux * sm
                my = ea[1] + euy * sm
                in_plus = bool(slab_union.covers(Point(mx + enx * 350.0, my + eny * 350.0)))
                in_minus = bool(slab_union.covers(Point(mx - enx * 350.0, my - eny * 350.0)))
                if in_plus and in_minus:
                    both_in_votes += 1
                    if frac == 0.5:
                        mid_both_in = True
                if in_plus or in_minus:
                    any_in_votes += 1
            if mid_both_in or both_in_votes >= 2 or any_in_votes == 0:
                continue

            sub_pa = (ea[0] + eux * sub_s0, ea[1] + euy * sub_s0)
            sub_pb = (ea[0] + eux * sub_s1, ea[1] + euy * sub_s1)
            sub_geom = LineString([sub_pa, sub_pb])

            # 3. 匹配平行（<=15°）、法向 <=220 mm 的 CAD 栏杆线，并严格裁剪到自由子区间交集
            backed_spans: list[tuple[float, float, float, str]] = []  # (ov0, ov1, perp_mid, handle)
            if cad_tree is not None:
                for ci in cad_tree.query(sub_geom.buffer(240.0)):
                    c = cad_items[int(ci)]
                    if abs(c["ux"] * eux + c["uy"] * euy) < cos_15:
                        continue
                    p_a = (c["pa"][0] - ea[0]) * enx + (c["pa"][1] - ea[1]) * eny
                    p_b = (c["pb"][0] - ea[0]) * enx + (c["pb"][1] - ea[1]) * eny
                    perp_mid = 0.5 * (p_a + p_b)
                    if abs(perp_mid) > 220.0 or max(abs(p_a), abs(p_b)) > 260.0:
                        continue
                    t_a = (c["pa"][0] - ea[0]) * eux + (c["pa"][1] - ea[1]) * euy
                    t_b = (c["pb"][0] - ea[0]) * eux + (c["pb"][1] - ea[1]) * euy
                    ct0, ct1 = (t_a, t_b) if t_a <= t_b else (t_b, t_a)
                    ov0, ov1 = max(sub_s0, ct0), min(sub_s1, ct1)
                    ov_len = ov1 - ov0
                    if ov_len >= min(300.0, 0.5 * c["len"]) and ov_len >= 150.0:
                        backed_spans.append((ov0, ov1, perp_mid, c["handle"]))

            if backed_spans:
                cad_union_ivs = _merge_intervals_1d([(a, b) for a, b, _, _ in backed_spans], sub_s0, sub_s1)
                total_cad_ov_mm = _intervals_total_length_1d(cad_union_ivs)
                if total_cad_ov_mm + 1e-3 < max(400.0, 0.5 * sub_len):
                    continue

                backed_spans.sort(key=lambda s: (s[0], s[1]))
                merged_spans: list[dict] = []
                for t0, t1, poff, hdl in backed_spans:
                    if not merged_spans or t0 > merged_spans[-1]["t1"] + 80.0:
                        merged_spans.append({
                            "t0": t0,
                            "t1": t1,
                            "poff_sum": poff * (t1 - t0),
                            "w_sum": (t1 - t0),
                            "handles": [hdl],
                        })
                    else:
                        cur = merged_spans[-1]
                        cur["t1"] = max(cur["t1"], t1)
                        cur["poff_sum"] += poff * (t1 - t0)
                        cur["w_sum"] += (t1 - t0)
                        if hdl not in cur["handles"]:
                            cur["handles"].append(hdl)

                for sp_item in merged_spans:
                    seg_len = sp_item["t1"] - sp_item["t0"]
                    if seg_len < 400.0:
                        continue
                    tm = 0.5 * (sp_item["t0"] + sp_item["t1"])
                    avg_off = sp_item["poff_sum"] / max(1e-6, sp_item["w_sum"])
                    cx = ea[0] + eux * tm + enx * avg_off
                    cy = ea[1] + euy * tm + eny * avg_off
                    prof = _rect_from_center(cx, cy, eux, euy, seg_len, 80.0)
                    poly = Polygon(prof)
                    if not poly.is_valid or poly.area < 5000.0:
                        continue
                    p_buf = poly.buffer(120.0)
                    if any(
                        kp.intersects(p_buf) and kp.intersection(p_buf).area / poly.area > 0.55
                        for kp in kept_polys
                    ):
                        continue
                    kept_polys.append(p_buf)
                    railings.append({
                        "element_id": f"RL-{storey_id}-FE{len(railings) + 1:03d}",
                        "category": "railing",
                        "ifc_class": "IfcRailing",
                        "predefined_type": None,
                        "storey_id": storey_id,
                        "storey_name": storey_name,
                        "geometry_type": "vertical_extrusion",
                        "profile_mm": prof,
                        "z_bottom_mm": round(slab_top, 2),
                        "z_top_mm": round(slab_top + rh, 2),
                        "host_id": None,
                        "parent_id": None,
                        "evidence_tier": "T2_CONSTRAINED",
                        "provenance": {
                            "file": "architecture.dxf",
                            "view_id": storey_id,
                            "handles": _merge_handles(sp_item["handles"]),
                            "insert_path": [],
                            "source_type": "free_slab_edge_railing",
                            "rail_height_mm": round(rh, 1),
                            "boundary_competition": {
                                "raw_edge_len_mm": round(elen, 1),
                                "deducted_by_wall_mm": round(deducted_by_wall_mm, 1),
                                "deducted_by_curtain_mm": round(deducted_by_curtain_mm, 1),
                                "deducted_by_opening_mm": round(deducted_by_opening_mm, 1),
                                "deducted_by_existing_railing_mm": round(deducted_by_existing_rl_mm, 1),
                                "deducted_total_mm": round(deducted_total_mm, 1),
                                "free_sub_interval_len_mm": round(sub_len, 1),
                                "cad_line_overlap_mm": round(total_cad_ov_mm, 1),
                                "clipped_railing_len_mm": round(seg_len, 1),
                            },
                        },
                        "confidence": 0.78,
                        "warnings": [],
                    })
            elif allow_slab_fallback and valid_slab_handles:
                tm = 0.5 * (sub_s0 + sub_s1)
                cx = ea[0] + eux * tm
                cy = ea[1] + euy * tm
                prof = _rect_from_center(cx, cy, eux, euy, sub_len, 80.0)
                poly = Polygon(prof)
                if not poly.is_valid or poly.area < 5000.0:
                    continue
                p_buf = poly.buffer(120.0)
                if any(
                    kp.intersects(p_buf) and kp.intersection(p_buf).area / poly.area > 0.55
                    for kp in kept_polys
                ):
                    continue
                kept_polys.append(p_buf)
                railings.append({
                    "element_id": f"RL-{storey_id}-FE{len(railings) + 1:03d}",
                    "category": "railing",
                    "ifc_class": "IfcRailing",
                    "predefined_type": None,
                    "storey_id": storey_id,
                    "storey_name": storey_name,
                    "geometry_type": "vertical_extrusion",
                    "profile_mm": prof,
                    "z_bottom_mm": round(slab_top, 2),
                    "z_top_mm": round(slab_top + rh, 2),
                    "host_id": None,
                    "parent_id": None,
                    "evidence_tier": "T2_CONSTRAINED",
                    "provenance": {
                        "file": "architecture.dxf",
                        "view_id": storey_id,
                        "handles": list(valid_slab_handles),
                        "insert_path": [],
                        "source_type": "free_slab_edge_railing",
                        "rail_height_mm": round(rh, 1),
                        "boundary_competition": {
                            "raw_edge_len_mm": round(elen, 1),
                            "deducted_by_wall_mm": round(deducted_by_wall_mm, 1),
                            "deducted_by_curtain_mm": round(deducted_by_curtain_mm, 1),
                            "deducted_by_opening_mm": round(deducted_by_opening_mm, 1),
                            "deducted_by_existing_railing_mm": round(deducted_by_existing_rl_mm, 1),
                            "deducted_total_mm": round(deducted_total_mm, 1),
                            "free_sub_interval_len_mm": round(sub_len, 1),
                            "cad_line_overlap_mm": 0.0,
                            "clipped_railing_len_mm": round(sub_len, 1),
                        },
                    },
                    "confidence": 0.65,
                    "warnings": [],
                })

    return railings


def build_stairs_and_railings_across_storeys(
    doc_arch,
    floor_entries: list[dict],
) -> tuple[dict[str, list[dict]], dict[str, list[Polygon]], dict[str, list[dict]]]:
    """
    跨楼层竖向楼梯井筒对齐 + 首层折断线双跑/多跑补全 + 顶层停跑过滤 + 剖面平台标高 + 双通道栏杆生成。

    每个 floor_entry 需含：
        `view`, `frame`, `storey_id`, `storey_name`, `z_bottom_mm`, `z_top_mm`, `openings`, `walls`
    返回 `(stairs_by_storey, stairwells_by_storey, railings_by_storey)`。
    """
    # 1. 抽取剖面楼梯休息平台标高与每层原始梯段组、`上`/`下` 标注
    rail_heights = _extract_railing_heights_from_doc(doc_arch)
    storey_intervals = [
        {
            "storey_id": ent["storey_id"],
            "storey_name": ent.get("storey_name", ent["storey_id"]),
            "z_bottom_mm": float(ent["z_bottom_mm"]),
            "z_top_mm": float(ent["z_top_mm"]),
            "elevation_mm": float(ent["z_bottom_mm"]),
        }
        for ent in floor_entries
    ]
    landing_elevs_by_storey = extract_stair_landing_elevations_from_sections(doc_arch, storey_intervals)
    per_floor_data: list[dict] = []
    all_groups_flat: list[tuple[int, list[dict], Polygon]] = []

    for f_idx, ent in enumerate(floor_entries):
        view, frame = ent["view"], ent["frame"]
        segs = _extract_step_segments(doc_arch, view["bbox_mm"], frame["transform_2d"])
        flights = _detect_flights_from_steps(segs)
        markers = _extract_stair_dir_markers(doc_arch, view["bbox_mm"], frame["transform_2d"])

        groups: list[list[dict]] = []
        if flights:
            parent = list(range(len(flights)))

            def _find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for i in range(len(flights)):
                for j in range(i + 1, len(flights)):
                    if flights[i]["poly"].distance(flights[j]["poly"]) <= 2500.0:
                        ri, rj = _find(i), _find(j)
                        if ri != rj:
                            parent[rj] = ri

            gmap: dict[int, list[dict]] = defaultdict(list)
            for i, fl in enumerate(flights):
                gmap[_find(i)].append(fl)
            groups = [_dedupe_group_flights(g) for g in gmap.values()]
            groups = [g for g in groups if g]
            for grp in groups:
                gp = unary_union([fl["poly"] for fl in grp])
                all_groups_flat.append((f_idx, grp, gp))

        # 计算本层墙体有效外包框（用于过滤室外散水/围栏线）
        wall_env = None
        w_polys = [Polygon(w["profile_mm"]) for w in ent.get("walls", []) if len(w.get("profile_mm", [])) >= 3]
        w_polys = [p for p in w_polys if p.is_valid and p.area > 0]
        if w_polys:
            wu = unary_union([p.buffer(800.0, join_style=2) for p in w_polys])
            if not wu.is_empty:
                main_w = max(wu.geoms, key=lambda g: g.area) if wu.geom_type == "MultiPolygon" else wu
                wall_env = Polygon(main_w.exterior)

        per_floor_data.append({
            "entry": ent,
            "groups": groups,
            "markers": markers,
            "wall_env": wall_env,
        })

    # 2. 将各层楼梯组按 2D 空间距离 ≤ 2500 mm 聚成跨层竖向楼梯井筒（Shaft）
    shaft_parent = list(range(len(all_groups_flat)))

    def _sfind(x: int) -> int:
        while shaft_parent[x] != x:
            shaft_parent[x] = shaft_parent[shaft_parent[x]]
            x = shaft_parent[x]
        return x

    for i in range(len(all_groups_flat)):
        for j in range(i + 1, len(all_groups_flat)):
            if all_groups_flat[i][2].distance(all_groups_flat[j][2]) <= 2500.0:
                ri, rj = _sfind(i), _sfind(j)
                if ri != rj:
                    shaft_parent[rj] = ri

    shaft_best_multi: dict[int, list[dict]] = {}
    shaft_union_poly: dict[int, Polygon] = {}
    for idx, (_, grp, gp) in enumerate(all_groups_flat):
        sid = _sfind(idx)
        shaft_union_poly[sid] = unary_union([shaft_union_poly[sid], gp]) if sid in shaft_union_poly else gp
        if len(grp) >= 2:
            cur = shaft_best_multi.get(sid)
            if cur is None or (len(grp), sum(f["step_count"] for f in grp)) > (len(cur), sum(f["step_count"] for f in cur)):
                shaft_best_multi[sid] = grp

    # 3. 逐层生成对齐后的双跑/多跑楼梯、休息平台与栏杆
    stairs_by_storey: dict[str, list[dict]] = {}
    stairwells_by_storey: dict[str, list[Polygon]] = {}
    railings_by_storey: dict[str, list[dict]] = {}

    floor_groups_with_shaft: dict[int, list[tuple[int, list[dict]]]] = defaultdict(list)
    for idx, (f_idx, grp, _) in enumerate(all_groups_flat):
        floor_groups_with_shaft[f_idx].append((_sfind(idx), grp))

    # 若某楼层（如首层）因折断线漏检某楼梯井筒的全部梯段，但该井筒附近确有 `上` 标注，则从同井筒相邻层继承多跑模板
    for f_idx, fdata in enumerate(per_floor_data):
        covered_sh = {sh_id for sh_id, _ in floor_groups_with_shaft.get(f_idx, [])}
        up_mks = [m for m in fdata["markers"] if m["kind"] == "up"]
        if not up_mks:
            continue
        for sh_id, tmpl_grp in shaft_best_multi.items():
            if sh_id in covered_sh:
                continue
            sp = shaft_union_poly[sh_id]
            if any(sp.distance(Polygon([(m["x"] - 10, m["y"] - 10), (m["x"] + 10, m["y"] - 10), (m["x"] + 10, m["y"] + 10)])) <= 2500.0 for m in up_mks):
                floor_groups_with_shaft[f_idx].append((sh_id, tmpl_grp))

    for f_idx, fdata in enumerate(per_floor_data):
        ent = fdata["entry"]
        sid = ent["storey_id"]
        sname = ent["storey_name"]
        zb = float(ent["z_bottom_mm"])
        zt = float(ent["z_top_mm"])
        if zt - zb < 1500.0:
            continue

        step_seq = 0
        land_seq = 0
        f_stairs: list[dict] = []
        f_wells: list[Polygon] = []
        f_finfos: list[dict] = []
        sec_zs = landing_elevs_by_storey.get(sid, [])

        for g_idx, (sh_id, grp) in enumerate(floor_groups_with_shaft.get(f_idx, []), start=1):
            use_grp = grp
            # F1 折断线补全：仅检出 1 跑但同井筒其它楼层有完整双跑/多跑时，继承缺失梯段
            if len(grp) == 1 and sh_id in shaft_best_multi:
                tmpl = sorted(shaft_best_multi[sh_id], key=lambda f: f["nc"])
                g0 = grp[0]
                matched_idx = min(range(len(tmpl)), key=lambda k: tmpl[k]["poly"].distance(g0["poly"]))
                others = [tmpl[k] for k in range(len(tmpl)) if k != matched_idx]
                use_grp = [g0, *others]

            els, wpoly, finfos, step_seq, land_seq = _orient_and_build_shaft_floor(
                use_grp, fdata["markers"], sid, sname, zb, zt, g_idx, step_seq, land_seq,
                walls=ent.get("walls", []),
                section_landing_zs=sec_zs,
            )
            f_stairs.extend(els)
            if not wpoly.is_empty:
                f_wells.append(wpoly)
            f_finfos.extend(finfos)

        stairs_by_storey[sid] = f_stairs
        if f_wells:
            stairwells_by_storey[sid] = f_wells
        railings_by_storey[sid] = _build_railings_for_storey(
            doc_arch, ent["view"], ent["frame"], sid, sname, zb, zt,
            f_finfos, ent.get("openings", []), wall_env=fdata["wall_env"],
            walls=ent.get("walls", []),
            stairwell_polys=f_wells,
            rail_heights=rail_heights,
        )

    return stairs_by_storey, stairwells_by_storey, railings_by_storey
