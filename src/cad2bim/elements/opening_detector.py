# -*- coding: utf-8 -*-
"""
门、窗、幕墙识别与墙体留洞模块（通用版）。

能力：
1. 从建筑图 `门窗表` / `门表` / `窗表` 自动解析门窗编号 -> 宽高与类别；
2. 按国标 4 位编号、带 `.XX` 窗台后缀或门窗表推断门窗洞口尺寸与上下口标高（防穿板钳制）；
3. 双通道识别门窗：
   - 通道 A：门窗 `INSERT` 图块（如 $WINLIB2D$ / $DorLib2D$ / $TCHSYS$WIN2D / $TCHSYS$DOOR2D）；
   - 通道 B：矢量门窗线 + `ARC` 开启弧 + 门窗编号文字簇（如 A-Wind / WINDOW + WINDOW_TEXT）；
4. 通道 C：幕墙（`IfcCurtainWall`）识别（CURT / CURTWALL / 幕墙）；
5. 墙体留洞切分与断开洞口处窗台墙/过梁墙自动补建。
"""

from __future__ import annotations

import math
import re
from collections import defaultdict

from ezdxf import bbox as ezbbox
import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.strtree import STRtree

from cad2bim.elements.wall_detector import pair_wall_edges
from cad2bim.geo.grid_aligner import apply_transform_2d
from cad2bim.views.dxf_utils import (
    decode_dxf_escapes,
    decode_layer_name,
    get_effective_handle,
    get_text_anchor_xy,
    get_text_content,
    resolve_entity_handle_and_path,
)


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
            if not s or s.lower() in {"none", "null"}:
                continue
            if s not in seen:
                seen.add(s)
                merged.append(s)
    return merged

OPENING_CODE_RE = re.compile(
    r"^(?:[甲乙丙丁]?(?:FM|GFM|FDM)|ZDM|DTM|PKM|JLM|FHM|BYM|HM|TLM|LM|TM|YM|MLC|MQ|JYC|BYC|BLC|TLC|PKC|GDC|LC|TC|PC|GC|M|C)([甲乙丙丁0-9][0-9A-Za-z'\-]{0,7}(?:\.\d{2})?)$"
)
SIZE_PAIR_RE = re.compile(r"(\d{3,5})\s*[xX×\*]\s*(\d{3,5})")
GB_4DIGIT_RE = re.compile(
    r"^(?:[甲乙丙丁]?(?:FM|GFM|FDM)|ZDM|DTM|PKM|JLM|FHM|BYM|HM|TLM|LM|TM|YM|MLC|JYC|BYC|BLC|TLC|PKC|GDC|LC|TC|PC|GC|M|C)[甲乙丙丁]?(\d{2})(\d{2})[A-Za-z]?(\.\d{2})?$"
)


def _classify_code(code: str) -> str:
    u = re.sub(r"^[甲乙丙丁]", "", code.upper())
    if u.startswith(("MLC", "MQ", "JYC", "BYC", "BLC", "TLC", "PKC", "GDC", "LC", "TC", "PC", "GC", "C")):
        return "window"
    if u.startswith(("FM", "GFM", "FDM", "ZDM", "DTM", "PKM", "JLM", "FHM", "BYM", "HM", "TLM", "LM", "TM", "YM", "M")):
        return "door"
    return "window"


def _normalize_code(raw: str) -> str:
    return raw.replace(" ", "").replace("\u3000", "").strip().upper()


def _is_opening_vector_layer(layer_name: str) -> bool:
    dec = decode_layer_name(layer_name)
    u = dec.upper()
    if any(skip in u for skip in ("TEXT", "IDEN", "SYMB", "DIM", "TAB", "HATCH", "CURT")):
        return False
    if any(skip_cn in dec for skip_cn in ("立面", "文字", "表", "幕墙", "详图", "索引")):
        return False
    return any(k in u for k in ("WIND", "DOOR", "WIN", "DOR", "D&W")) or any(
        k in dec for k in ("窗", "门")
    )


def _is_curtain_layer(layer_name: str) -> bool:
    dec = decode_layer_name(layer_name)
    u = dec.upper()
    if any(skip in u for skip in ("TEXT", "DIM", "IDEN", "TAB", "SYMB", "HATCH")):
        return False
    if any(skip_cn in dec for skip_cn in ("文字", "标注", "表", "详图", "索引", "填充")):
        return False
    return ("CURT" in u) or ("幕墙" in dec)


def _is_curtain_block_name(block_name: str) -> bool:
    if not block_name:
        return False
    dec = decode_layer_name(block_name)
    u = dec.upper()
    if any(skip in u for skip in ("TEXT", "DIM", "IDEN", "TAB", "SYMB", "TITLE")):
        return False
    if any(skip_cn in dec for skip_cn in ("文字", "标注", "表", "图签", "会签")):
        return False
    return any(k in u for k in ("CURT", "CURTWALL")) or ("幕墙" in dec)


def _transform_angle(angle_rad: float, mat: list[list[float]]) -> float:
    dx, dy = math.cos(angle_rad), math.sin(angle_rad)
    gx = mat[0][0] * dx + mat[0][1] * dy
    gy = mat[1][0] * dx + mat[1][1] * dy
    return math.atan2(gy, gx)


def _rect_profile(
    cx: float, cy: float, angle_rad: float, length_mm: float, thick_mm: float
) -> list[list[float]]:
    ux, uy = math.cos(angle_rad), math.sin(angle_rad)
    nx, ny = -uy, ux
    hl, ht = length_mm * 0.5, thick_mm * 0.5
    pts = [
        (cx - ux * hl - nx * ht, cy - uy * hl - ny * ht),
        (cx + ux * hl - nx * ht, cy + uy * hl - ny * ht),
        (cx + ux * hl + nx * ht, cy + uy * hl + ny * ht),
        (cx - ux * hl + nx * ht, cy - uy * hl + ny * ht),
    ]
    return [[round(px, 2), round(py, 2)] for px, py in pts]


_SCHED_BLOCK_KW = (
    "门窗表", "门表", "窗表", "门窗明细", "门窗统计", "设计编号", "门窗编号", "洞口尺寸", "洞口宽", "窗台高", "窗台",
)
_SCHED_W_HEADERS = {"宽", "洞口宽", "门窗宽", "宽度", "洞口宽度", "洞宽"}
_SCHED_H_HEADERS = {"高", "洞口高", "门窗高", "高度", "洞口高度", "洞高"}
_SCHED_SILL_HEADERS = {"窗台", "窗台高", "窗台高度", "台高", "离地高", "离地高度", "窗台标高", "底标高", "洞底标高"}
_SILL_NUM_RE = re.compile(r"^(?:0|[1-9]\d{0,3}|\d+\.\d{1,3})$")


def _iter_schedule_texts(doc, max_depth: int = 3) -> list[tuple[float, float, str]]:
    """收集模型空间及含门窗表关键词的嵌套 INSERT 块内文字（按缓存过滤无关图块）。"""
    out: list[tuple[float, float, str]] = []
    cache: dict[str, bool] = {}

    def _blk_has_sched(blk_name: str, depth: int) -> bool:
        if blk_name in cache:
            return cache[blk_name]
        try:
            blk = doc.blocks.get(blk_name)
        except Exception:
            cache[blk_name] = False
            return False
        if blk is None:
            cache[blk_name] = False
            return False
        for ent in blk:
            et = ent.dxftype()
            if et in ("TEXT", "MTEXT"):
                t = get_text_content(ent)
                if t and (any(k in t for k in _SCHED_BLOCK_KW) or SIZE_PAIR_RE.search(t)):
                    cache[blk_name] = True
                    return True
            elif et == "INSERT" and depth < max_depth:
                sub_name = ent.dxf.get("name", "")
                if sub_name and sub_name != blk_name and _blk_has_sched(sub_name, depth + 1):
                    cache[blk_name] = True
                    return True
        cache[blk_name] = False
        return False

    def _walk(entities, depth: int) -> None:
        for ent in entities:
            et = ent.dxftype()
            if et in ("TEXT", "MTEXT"):
                txt = get_text_content(ent)
                if txt:
                    tx, ty = get_text_anchor_xy(ent)
                    out.append((tx, ty, txt))
            elif et == "INSERT":
                for attr in getattr(ent, "attribs", ()):
                    atxt = get_text_content(attr)
                    if atxt:
                        ax, ay = get_text_anchor_xy(attr)
                        out.append((ax, ay, atxt))
                if depth < max_depth:
                    blk_name = ent.dxf.get("name", "")
                    if blk_name and _blk_has_sched(blk_name, depth + 1):
                        try:
                            children = list(ent.virtual_entities())
                        except Exception:
                            continue
                        _walk(children, depth + 1)

    _walk(doc.modelspace(), 0)
    return out


def _upsert_schedule_entry(schedule: dict[str, dict], code: str, entry: dict) -> None:
    """写入门窗表条目；同编号冲突时优先保留与国标 4 位编号尺寸更一致的行。"""
    prev = schedule.get(code)
    if prev is None:
        schedule[code] = entry
        return
    m4 = GB_4DIGIT_RE.match(code)
    if not m4:
        return
    gb_w = int(m4.group(1)) * 100.0
    gb_h = int(m4.group(2)) * 100.0
    old_err = abs(float(prev["width_mm"]) - gb_w) + abs(float(prev["height_mm"]) - gb_h)
    new_err = abs(float(entry["width_mm"]) - gb_w) + abs(float(entry["height_mm"]) - gb_h)
    if new_err < old_err:
        schedule[code] = entry


def parse_opening_schedule(doc) -> dict[str, dict]:
    """
    自动解析建筑图中的门窗表/门表/窗表（支持块内展开、多行表头、分列宽高与窗台高列）。
    返回 {code_upper: {"code": ..., "kind": "door"|"window", "width_mm": float, "height_mm": float, "sill_mm": float|None}}。
    """
    all_texts = _iter_schedule_texts(doc, max_depth=3)
    anchors: list[tuple[float, float]] = []

    for tx, ty, txt in all_texts:
        if (
            len(txt) <= 18
            and (
                "门窗表" in txt
                or txt in ("门表", "窗表", "门窗明细", "门窗统计", "设计编号", "门窗编号")
                or "门窗明细表" in txt
                or "门窗统计表" in txt
            )
            and "见" not in txt
            and "备注" not in txt
            and "说明" not in txt
        ):
            anchors.append((tx, ty))

    schedule: dict[str, dict] = {}
    for ax, ay in anchors:
        # 收集锚点下方表格区域的文字并按 Y 容差 220 mm 聚类成行
        region = [
            (tx, ty, txt)
            for tx, ty, txt in all_texts
            if (ax - 25000.0 <= tx <= ax + 45000.0) and (ay - 35000.0 <= ty <= ay + 3000.0)
        ]
        region.sort(key=lambda t: (-t[1], t[0]))
        rows: list[list[tuple[float, float, str]]] = []
        for item in region:
            if not rows or abs(item[1] - rows[-1][0][1]) > 220.0:
                rows.append([item])
            else:
                rows[-1].append(item)

        # 多行表头扫描（前 6 行兼容两行复合表头：如上行“洞口尺寸(mm)”，下行“宽|高|窗台高”）
        col_w_x: float | None = None
        col_h_x: float | None = None
        col_sill_x: float | None = None
        for row in rows[:6]:
            for tx, _ty, txt in row:
                t_s = txt.replace(" ", "").replace("\u3000", "").split("(")[0].split("（")[0]
                if col_w_x is None and t_s in _SCHED_W_HEADERS:
                    col_w_x = tx
                if col_h_x is None and t_s in _SCHED_H_HEADERS:
                    col_h_x = tx
                if col_sill_x is None and t_s in _SCHED_SILL_HEADERS:
                    col_sill_x = tx

        for row in rows:
            row.sort(key=lambda t: t[0])
            codes = []
            sizes = []
            nums = []
            sill_nums = []
            for tx, ty, txt in row:
                tok = _normalize_code(txt)
                if OPENING_CODE_RE.match(tok):
                    codes.append((tx, tok))
                ms = SIZE_PAIR_RE.search(txt)
                if ms:
                    w, h = float(ms.group(1)), float(ms.group(2))
                    if 300.0 <= w <= 15000.0 and 300.0 <= h <= 10000.0:
                        sizes.append((tx, w, h))
                elif re.fullmatch(r"\d{3,5}", tok):
                    val = float(tok)
                    nums.append((tx, val))
                    if 0.0 <= val <= 3500.0:
                        sill_nums.append((tx, val))
                elif _SILL_NUM_RE.fullmatch(tok):
                    val = float(tok)
                    val_mm = val * 1000.0 if ("." in tok or (0 < val < 10.0)) else val
                    if 0.0 <= val_mm <= 3500.0:
                        sill_nums.append((tx, val_mm))
            for cx, code in codes:
                right_sizes = [s for s in sizes if s[0] > cx - 200.0 and (s[0] - cx) <= 12000.0]
                if right_sizes:
                    _, w, h = min(right_sizes, key=lambda s: abs(s[0] - cx))
                elif col_w_x is not None and col_h_x is not None and nums:
                    cw_cands = [n for n in nums if abs(n[0] - col_w_x) <= 1200.0 and 300.0 <= n[1] <= 15000.0]
                    ch_cands = [n for n in nums if abs(n[0] - col_h_x) <= 1200.0 and 300.0 <= n[1] <= 10000.0]
                    if not cw_cands or not ch_cands:
                        continue
                    w = min(cw_cands, key=lambda n: abs(n[0] - col_w_x))[1]
                    h = min(ch_cands, key=lambda n: abs(n[0] - col_h_x))[1]
                else:
                    continue
                sill_mm: float | None = None
                if col_sill_x is not None and sill_nums:
                    cs_cands = [n for n in sill_nums if abs(n[0] - col_sill_x) <= 1200.0]
                    if cs_cands:
                        sill_mm = round(min(cs_cands, key=lambda n: abs(n[0] - col_sill_x))[1], 2)
                base_code = code.split(".")[0]
                entry = {
                    "code": code,
                    "kind": _classify_code(code),
                    "width_mm": w,
                    "height_mm": h,
                }
                if sill_mm is not None:
                    entry["sill_mm"] = sill_mm
                _upsert_schedule_entry(schedule, code, entry)
                _upsert_schedule_entry(schedule, base_code, entry)

    # 兜底解析门窗大样图中的竖排标注（如 `M0818` 与下方 `800X1800`，Y 差 150..900 mm）
    if not schedule:
        code_pts = []
        size_pts = []
        for tx, ty, txt in all_texts:
            tok = _normalize_code(txt)
            if OPENING_CODE_RE.match(tok):
                code_pts.append((tx, ty, tok))
            ms = SIZE_PAIR_RE.search(txt)
            if ms:
                w, h = float(ms.group(1)), float(ms.group(2))
                if 300.0 <= w <= 15000.0 and 300.0 <= h <= 10000.0:
                    size_pts.append((tx, ty, w, h))
        for cx, cy, code in code_pts:
            cands = [
                (abs(sx - cx) + abs(cy - sy), w, h)
                for sx, sy, w, h in size_pts
                if abs(sx - cx) <= 1200.0 and 150.0 <= (cy - sy) <= 900.0
            ]
            if not cands:
                continue
            _, w, h = min(cands, key=lambda t: t[0])
            base_code = code.split(".")[0]
            entry = {
                "code": code,
                "kind": _classify_code(code),
                "width_mm": w,
                "height_mm": h,
            }
            _upsert_schedule_entry(schedule, code, entry)
            _upsert_schedule_entry(schedule, base_code, entry)
    return schedule


def infer_opening_dims(
    code: str,
    schedule: dict[str, dict],
    fallback_kind: str,
    fallback_width_mm: float,
    storey_height_mm: float,
) -> dict:
    """
    结合门窗表、国标编号与层高防穿板规则推断门窗宽/高/窗台高与类别。
    """
    clean = _normalize_code(code) if code else ""
    base = clean.split(".")[0] if clean else ""
    sill_from_suffix: float | None = None
    if "." in clean:
        suf = clean.split(".")[-1]
        if suf.isdigit() and len(suf) == 2:
            sill_from_suffix = int(suf) * 100.0

    kind = fallback_kind
    width_mm = fallback_width_mm
    height_mm = 2100.0 if fallback_kind == "door" else 1800.0
    sched_sill: float | None = None
    source = "fallback"

    if clean and clean in schedule:
        it = schedule[clean]
        kind = it["kind"]
        width_mm = it["width_mm"]
        height_mm = it["height_mm"]
        sched_sill = it.get("sill_mm")
        source = "schedule"
    elif base and base in schedule:
        it = schedule[base]
        kind = it["kind"]
        width_mm = it["width_mm"]
        height_mm = it["height_mm"]
        sched_sill = it.get("sill_mm")
        source = "schedule"
    elif clean:
        m4 = GB_4DIGIT_RE.match(clean)
        if m4:
            kind = _classify_code(clean)
            width_mm = int(m4.group(1)) * 100.0
            height_mm = int(m4.group(2)) * 100.0
            source = "code_gb4"
        else:
            kind = _classify_code(clean)

    # 若图纸实测宽度明显合理且与门窗表差距过大（如 MLC6330 实测 5200 mm），保留实测宽避免越界
    if 350.0 <= fallback_width_mm <= 15000.0 and source == "fallback":
        width_mm = fallback_width_mm

    fallback_reasons: list[str] = []
    if source == "fallback":
        fallback_reasons.append("opening_dim_fallback")

    if kind == "door":
        sill_mm = 0.0
        sill_source = "door_ground_zero"
        sill_tier = "T1"
        sill_status = "verified"
    elif sill_from_suffix is not None:
        sill_mm = sill_from_suffix
        sill_source = "plan_annotation"
        sill_tier = "T1"
        sill_status = "verified"
    elif sched_sill is not None:
        sill_mm = float(sched_sill)
        sill_source = "opening_schedule"
        sill_tier = "T1"
        sill_status = "verified"
    elif clean.startswith("GC"):
        sill_mm = max(1500.0, storey_height_mm - height_mm - 400.0)
        sill_source = "code_high_window_rule"
        sill_tier = "T2"
        sill_status = "inferred"
    elif clean.startswith("MLC") or height_mm >= 2400.0:
        sill_mm = 0.0
        sill_source = "code_full_height_rule"
        sill_tier = "T2"
        sill_status = "inferred"
    else:
        sill_mm = 900.0
        sill_source = "default_900"
        sill_tier = "T3"
        sill_status = "unknown_default"
        fallback_reasons.append("opening_sill_default_900")

    # 防穿板钳制：sill + height <= storey_height - 150
    max_head = max(400.0, storey_height_mm - 150.0)
    if sill_mm + height_mm > max_head:
        sill_mm = max(0.0, max_head - height_mm)
    if sill_mm + height_mm > max_head:
        height_mm = max(300.0, max_head - sill_mm)

    return {
        "kind": kind,
        "width_mm": round(float(width_mm), 2),
        "height_mm": round(float(height_mm), 2),
        "sill_mm": round(float(sill_mm), 2),
        "dim_source": source,
        "sill_source": sill_source,
        "sill_tier": sill_tier,
        "sill_status": sill_status,
        "fallback_reasons": fallback_reasons,
    }


def build_opening_field_evidence(
    *,
    center_mm: list[float],
    width_mm: float,
    height_mm: float,
    sill_mm: float,
    host_id: str | None,
    handles: list[str],
    source_type: str,
    dim_source: str,
    sill_source: str | None = None,
    sill_tier: str | None = None,
    sill_status: str | None = None,
    fallback_reasons: list[str] | None = None,
    width_measured_override: bool = False,
) -> dict[str, dict]:
    """
    构造标准化字段级证据（field_evidence），将位置、宽、高、窗台高、宿主墙分别定级，
    严禁因宽/高查自门窗表而把默认 900 mm 窗台混标为 T1 实测。
    """
    clean_h = _merge_handles(handles)
    reasons = set(fallback_reasons or [])

    # Width evidence
    if width_measured_override:
        w_src, w_tier, w_status, w_handles = "geometry_measured", "T1", "verified", list(clean_h)
    elif dim_source == "schedule":
        w_src, w_tier, w_status, w_handles = "opening_schedule", "T1", "verified", list(clean_h)
    elif dim_source == "code_gb4":
        w_src, w_tier, w_status, w_handles = "plan_annotation", "T1", "verified", list(clean_h)
    elif clean_h:
        w_src, w_tier, w_status, w_handles = "geometry_measured", "T1", "verified", list(clean_h)
    else:
        w_src, w_tier, w_status, w_handles = "default_fallback", "T3", "unknown_default", []

    # Height evidence
    if dim_source == "schedule":
        h_src, h_tier, h_status, h_handles = "opening_schedule", "T1", "verified", list(clean_h)
    elif dim_source == "code_gb4":
        h_src, h_tier, h_status, h_handles = "plan_annotation", "T1", "verified", list(clean_h)
    else:
        h_src, h_tier, h_status, h_handles = "default_fallback", "T3", "unknown_default", []

    # Sill height evidence (hard invariant: opening_sill_default_900 is ALWAYS T3/unknown_default)
    eff_sill_src = sill_source or ("default_900" if "opening_sill_default_900" in reasons else "unknown")
    if "opening_sill_default_900" in reasons or eff_sill_src == "default_900":
        eff_sill_src = "default_900"
        eff_sill_tier = "T3"
        eff_sill_status = "unknown_default"
        eff_sill_handles: list[str] = []
    else:
        eff_sill_tier = sill_tier or (
            "T1" if eff_sill_src in {"opening_schedule", "plan_annotation", "door_ground_zero"} else "T3"
        )
        eff_sill_status = sill_status or ("verified" if eff_sill_tier == "T1" else "inferred")
        eff_sill_handles = list(clean_h) if eff_sill_tier == "T1" else []

    return {
        "position": {
            "value": [round(float(center_mm[0]), 2), round(float(center_mm[1]), 2)],
            "source": str(source_type or "geometry"),
            "tier": "T1" if clean_h else "T3",
            "status": "verified" if clean_h else "unknown_default",
            "handles": list(clean_h),
        },
        "width_mm": {
            "value": round(float(width_mm), 2),
            "source": w_src,
            "tier": w_tier,
            "status": w_status,
            "handles": w_handles,
        },
        "height_mm": {
            "value": round(float(height_mm), 2),
            "source": h_src,
            "tier": h_tier,
            "status": h_status,
            "handles": h_handles,
        },
        "sill_height_mm": {
            "value": round(float(sill_mm), 2),
            "source": eff_sill_src,
            "tier": eff_sill_tier,
            "status": eff_sill_status,
            "handles": eff_sill_handles,
        },
        "host_wall": {
            "value": host_id,
            "source": "wall_geometry_overlap" if host_id else "unhosted",
            "tier": "T1" if host_id else "T3",
            "status": "verified" if host_id else "unknown_default",
        },
    }


def _snap_to_host_wall(
    cx: float,
    cy: float,
    angle_rad: float,
    width_mm: float,
    default_thick_mm: float,
    walls: list[dict],
    wall_tree: STRtree | None,
    max_dist_mm: float = 800.0,
) -> tuple[float, float, float, float, str | None]:
    """将门窗中心与方向吸附到最近的平行宿主墙中线上。"""
    if not walls or wall_tree is None:
        return cx, cy, angle_rad, default_thick_mm, None

    ux, uy = math.cos(angle_rad), math.sin(angle_rad)
    half_span = max(width_mm * 0.65, 600.0)
    pt_geom = LineString([
        (cx - ux * half_span, cy - uy * half_span),
        (cx + ux * half_span, cy + uy * half_span),
    ]).buffer(max_dist_mm)
    best = None
    for idx in wall_tree.query(pt_geom):
        w = walls[int(idx)]
        cl = w.get("centerline_mm")
        if not cl or len(cl) != 2:
            continue
        (wx1, wy1), (wx2, wy2) = cl
        dx, dy = wx2 - wx1, wy2 - wy1
        wl = math.hypot(dx, dy)
        if wl < 1e-3:
            continue
        wux, wuy = dx / wl, dy / wl
        sin_t = abs(ux * wuy - uy * wux)
        if sin_t > math.sin(math.radians(15.0)):
            continue
        # 投影到墙中心线：优先吸附宿主正对区间 (±width*0.65)，再兜底外扩至 max(width*1.35, 1800)
        t = (cx - wx1) * wux + (cy - wy1) * wuy
        ext_allow = max(width_mm * 1.35, 1800.0)
        if t < -ext_allow or t > wl + ext_allow:
            continue
        in_primary = (-width_mm * 0.65 <= t <= wl + width_mm * 0.65)
        along_gap = abs(t - min(max(t, 0.0), wl))
        perp = abs(-(cx - wx1) * wuy + (cy - wy1) * wux)
        perp_limit = max_dist_mm if along_gap <= max_dist_mm else 220.0
        if perp <= perp_limit:
            score = (0 if in_primary else 1, perp, along_gap)
            if best is None or score < best[0]:
                snapped_x = wx1 + wux * t
                snapped_y = wy1 + wuy * t
                w_ang = math.atan2(wuy, wux)
                best = (score, snapped_x, snapped_y, w_ang, float(w["thickness_mm"]), w["element_id"])

    if best is None:
        return cx, cy, angle_rad, default_thick_mm, None
    return best[1], best[2], best[3], best[4], best[5]


def _dedupe_openings(cands: list[dict]) -> list[dict]:
    if len(cands) <= 1:
        return cands
    cands.sort(key=lambda c: (-c["width_mm"], -c["height_mm"]))
    kept: list[dict] = []
    kept_polys: list[Polygon] = []
    for c in cands:
        p = Polygon(c.get("void_profile_mm", c["profile_mm"]))
        if not p.is_valid or p.area < 1000.0:
            continue
        dup = False
        for kp in kept_polys:
            if p.intersects(kp):
                inter = p.intersection(kp).area
                if inter / min(p.area, kp.area) > 0.45:
                    dup = True
                    break
        if not dup:
            kept.append(c)
            kept_polys.append(p)
    return kept


def _collect_opening_codes_global(msp, bbox_mm: list[float], mat: list[list[float]]) -> list[tuple[str, float, float]]:
    x0, y0, x1, y1 = bbox_mm
    codes: list[tuple[str, float, float]] = []
    for ent in msp.query("TEXT MTEXT"):
        tx, ty = get_text_anchor_xy(ent)
        if not (x0 <= tx <= x1 and y0 <= ty <= y1):
            continue
        txt = _normalize_code(get_text_content(ent))
        if not txt or len(txt) > 12:
            continue
        if OPENING_CODE_RE.match(txt):
            gx, gy = apply_transform_2d((tx, ty), mat)
            codes.append((txt, gx, gy))
    return codes


def _insert_geom_bbox(ent):
    """仅对 INSERT 内部的几何实体计算外接框，彻底排除 TEXT/MTEXT/ATTRIB 编号文字引起的偏移。"""
    geom_ents = []
    try:
        for ve in ent.virtual_entities():
            if ve.dxftype() in ("LINE", "LWPOLYLINE", "POLYLINE", "ARC", "CIRCLE", "SOLID"):
                geom_ents.append(ve)
    except Exception:
        pass
    target = geom_ents if geom_ents else [ent]
    try:
        ext = ezbbox.extents(target, fast=True)
        return ext if ext.has_data else None
    except Exception:
        return None


def _arc_midpoint_xy(arc_ent) -> tuple[float, float]:
    """计算 DXF ARC 实体在局部/当前坐标系下的弧中点 (x, y)。"""
    ac = arc_ent.dxf.center
    r = float(arc_ent.dxf.radius)
    sa = math.radians(float(arc_ent.dxf.get("start_angle", 0.0)))
    ea = math.radians(float(arc_ent.dxf.get("end_angle", 90.0)))
    da = (ea - sa) % (2.0 * math.pi)
    mid_a = sa + 0.5 * da
    return (float(ac.x) + r * math.cos(mid_a), float(ac.y) + r * math.sin(mid_a))


def _insert_swing_sign(
    ent,
    mat: list[list[float]],
    scx: float,
    scy: float,
    sang: float,
    ext,
) -> tuple[bool, float]:
    """基于纯 DXF 图块几何判定平开门开启侧符号 (+1 / -1 沿墙法向 nx, ny)。"""
    nx, ny = -math.sin(sang), math.cos(sang)
    arc_projs: list[float] = []

    def _walk_arcs(entity, depth: int) -> None:
        if depth > 2:
            return
        try:
            children = list(entity.virtual_entities())
        except Exception:
            return
        for ve in children:
            vt = ve.dxftype()
            if vt == "ARC":
                r = float(ve.dxf.radius)
                if 300.0 <= r <= 1800.0:
                    gx, gy = apply_transform_2d(_arc_midpoint_xy(ve), mat)
                    arc_projs.append((gx - scx) * nx + (gy - scy) * ny)
            elif vt == "INSERT" and depth < 2:
                _walk_arcs(ve, depth + 1)

    _walk_arcs(ent, 0)
    if arc_projs:
        mean_proj = sum(arc_projs) / len(arc_projs)
        if abs(mean_proj) >= 60.0:
            return True, (1.0 if mean_proj > 0.0 else -1.0)

    # 兜底：无 ARC（例如折线化开启弧）时使用外接框中心相对宿主墙中线的法向偏移
    if ext is not None:
        bx_c = 0.5 * (float(ext.extmin.x) + float(ext.extmax.x))
        by_c = 0.5 * (float(ext.extmin.y) + float(ext.extmax.y))
        gx_b, gy_b = apply_transform_2d((bx_c, by_c), mat)
        proj = (gx_b - scx) * nx + (gy_b - scy) * ny
        if abs(proj) >= 80.0:
            return True, (1.0 if proj > 0.0 else -1.0)
    return False, 0.0


def _code_expected_width_mm(code: str, schedule: dict[str, dict]) -> float:
    base = code.split(".")[0]
    if code in schedule:
        return float(schedule[code]["width_mm"])
    if base in schedule:
        return float(schedule[base]["width_mm"])
    m4 = GB_4DIGIT_RE.match(code)
    if m4:
        return float(int(m4.group(1)) * 100.0)
    return 0.0


def _detect_channel_a_inserts(
    msp,
    bbox_mm: list[float],
    mat: list[list[float]],
    walls: list[dict],
    wall_tree: STRtree | None,
    codes: list[tuple[str, float, float]],
    schedule: dict[str, dict],
    storey_id: str,
    storey_name: str,
    z_bottom_mm: float,
    storey_height_mm: float,
) -> list[dict]:
    x0, y0, x1, y1 = bbox_mm
    results: list[dict] = []
    wall_by_id = {w["element_id"]: w for w in walls if w.get("element_id")}

    for ent in msp.query("INSERT"):
        pt = ent.dxf.insert
        if not (x0 <= pt.x <= x1 and y0 <= pt.y <= y1):
            continue
        nm = decode_layer_name(ent.dxf.get("name", ""))
        ly = decode_layer_name(ent.dxf.layer)
        nm_u, ly_u = nm.upper(), ly.upper()
        if not (
            any(k in nm_u for k in ("WIN", "DOR", "DOOR"))
            or any(k in ly_u for k in ("D&W", "DOOR", "WIND"))
            or any(k in ly for k in ("门", "窗"))
        ):
            continue
        if _is_curtain_layer(ly) or _is_curtain_block_name(nm):
            continue
        # 排除纯救援窗标志、洁具/厕位隔断小门等非建筑门窗块
        if "标志" in nm or "救援" in nm or "SYMB" in ly_u:
            continue
        if any(k in ly_u for k in ("LATRINE", "TOILET", "SANITARY", "FURN", "EQUIP")) or any(
            k in ly for k in ("洁具", "厕位", "隔断", "家具", "设备")
        ):
            continue
        if any(k in nm_u for k in ("APDOOR", "TOILET", "LATRINE")):
            continue

        is_door_blk = any(k in nm_u for k in ("DOR", "DOOR")) or (
            not any(k in nm_u for k in ("WIN", "WINDOW"))
            and (any(k in ly_u for k in ("DOR", "DOOR")) or ("门" in ly and "窗" not in ly))
        )
        fallback_kind = "door" if is_door_blk else "window"

        # 尝试从块属性提取编号
        code = ""
        for a in ent.attribs:
            cand = _normalize_code(a.dxf.text or "")
            if OPENING_CODE_RE.match(cand):
                code = cand
                break

        xs = float(ent.dxf.get("xscale", 1.0) or 1.0)
        ys = float(ent.dxf.get("yscale", 1.0) or 1.0)
        rot_deg = float(ent.dxf.get("rotation", 0.0) or 0.0)
        g_ang = _transform_angle(math.radians(rot_deg), mat)

        # 仅用几何子图元外接框精确定位中心（彻底排除文字标注导致的 100–350 mm 外偏）
        ext = _insert_geom_bbox(ent)

        if 300.0 <= abs(xs) <= 12000.0:
            raw_w = abs(xs)
        elif ext is not None:
            bw, bh = float(ext.extmax.x - ext.extmin.x), float(ext.extmax.y - ext.extmin.y)
            raw_w = max(bw, bh)
        else:
            raw_w = 1000.0 if is_door_blk else 1500.0

        if is_door_blk and abs(abs(ys) - abs(xs)) <= 100.0:
            raw_t = 200.0
        elif 100.0 <= abs(ys) <= 450.0:
            raw_t = abs(ys)
        else:
            raw_t = 200.0

        ix, iy = float(pt.x), float(pt.y)
        if ext is not None:
            bx_c = 0.5 * (float(ext.extmin.x) + float(ext.extmax.x))
            by_c = 0.5 * (float(ext.extmin.y) + float(ext.extmax.y))
            if not is_door_blk:
                cx_loc, cy_loc = bx_c, by_c
            else:
                ang_loc = math.radians(rot_deg)
                ux, uy = math.cos(ang_loc), math.sin(ang_loc)
                dx_c, dy_c = bx_c - ix, by_c - iy
                along = dx_c * ux + dy_c * uy
                cx_loc = ix + ux * along
                cy_loc = iy + uy * along
        else:
            cx_loc, cy_loc = ix, iy

        gcx, gcy = apply_transform_2d((cx_loc, cy_loc), mat)

        if not code and codes:
            near_codes = []
            for c, tx, ty in codes:
                dist = math.hypot(tx - gcx, ty - gcy)
                if dist > 1400.0:
                    continue
                if _classify_code(c) != fallback_kind:
                    continue
                cw = _code_expected_width_mm(c, schedule)
                if raw_w >= 400.0 and cw > 0.0 and not (0.65 <= (raw_w / cw) <= 1.50):
                    continue
                tier = 0 if (cw <= 0.0 or 0.85 <= (raw_w / cw) <= 1.18) else 1
                near_codes.append((tier, dist, c))
            near_codes.sort(key=lambda t: (t[0], t[1]))
            if near_codes:
                code = near_codes[0][2]

        dims = infer_opening_dims(code, schedule, fallback_kind, raw_w, storey_height_mm)
        width_measured_override = bool(350.0 <= raw_w <= 12000.0 and abs(raw_w - dims["width_mm"]) > 400.0)
        width_use = raw_w if width_measured_override else dims["width_mm"]
        if width_use < 350.0 or width_use > 15000.0:
            continue

        scx, scy, sang, sthick, host_id = _snap_to_host_wall(
            gcx, gcy, g_ang, width_use, raw_t, walls, wall_tree, max_dist_mm=750.0 if is_door_blk else 500.0
        )
        # 过滤无宿主、无编号且宽度 < 700 mm 的小隔断门误检（保留常规建筑单扇门）
        if dims["kind"] == "door" and host_id is None and not code and width_use < 700.0:
            continue
        # 实体厚与满墙厚留洞解耦：平开门用 60 mm 薄扇贴合开启侧墙面（立樘与开启方向墙平），窗保持 ≤60 mm 居中
        body_off = 0.0
        if dims["kind"] == "window":
            body_thick = min(60.0, sthick)
        else:
            has_swing, swing_sign = _insert_swing_sign(ent, mat, scx, scy, sang, ext)
            if has_swing and swing_sign != 0.0:
                body_thick = min(60.0, sthick)
                body_off = swing_sign * max(0.0, sthick * 0.5 - body_thick * 0.5)
            else:
                drawn_t = (
                    min(float(ext.extmax.x - ext.extmin.x), float(ext.extmax.y - ext.extmin.y))
                    if ext is not None
                    else 200.0
                )
                body_thick = min(60.0, sthick) if drawn_t <= 90.0 else min(150.0, sthick)
        nx, ny = -math.sin(sang), math.cos(sang)
        prof = _rect_profile(scx + nx * body_off, scy + ny * body_off, sang, width_use, body_thick)
        void_prof = _rect_profile(scx, scy, sang, width_use, sthick)
        z_b = z_bottom_mm + dims["sill_mm"]
        z_t = z_b + dims["height_mm"]
        eff_h, eff_path = resolve_entity_handle_and_path(ent)
        op_handles = _merge_handles([eff_h or get_effective_handle(ent)])
        handle_fallback = None
        if not op_handles and host_id and host_id in wall_by_id:
            host_h = _merge_handles((wall_by_id[host_id].get("provenance") or {}).get("handles"))
            if host_h:
                op_handles = host_h
                handle_fallback = "host_wall_fallback"
        rec = {
            "kind": dims["kind"],
            "code": code,
            "width_mm": round(width_use, 2),
            "height_mm": dims["height_mm"],
            "sill_mm": dims["sill_mm"],
            "thickness_mm": round(body_thick, 2),
            "host_thickness_mm": round(sthick, 2),
            "center_mm": [round(scx, 2), round(scy, 2)],
            "angle_rad": round(sang, 6),
            "profile_mm": prof,
            "void_profile_mm": void_prof,
            "z_bottom_mm": round(z_b, 2),
            "z_top_mm": round(z_t, 2),
            "host_id": host_id,
            "handles": op_handles,
            "insert_path": eff_path,
            "source_type": "insert_block",
            "dim_source": dims.get("dim_source", "fallback"),
            "sill_source": dims.get("sill_source"),
            "sill_tier": dims.get("sill_tier"),
            "sill_status": dims.get("sill_status"),
            "width_measured_override": width_measured_override,
            "fallback_reasons": list(dims.get("fallback_reasons") or []),
            "storey_id": storey_id,
            "storey_name": storey_name,
        }
        if handle_fallback:
            rec["handle_fallback"] = handle_fallback
        results.append(rec)
    return results


def _detect_channel_b_vectors(
    msp,
    bbox_mm: list[float],
    mat: list[list[float]],
    walls: list[dict],
    wall_tree: STRtree | None,
    codes: list[tuple[str, float, float]],
    schedule: dict[str, dict],
    storey_id: str,
    storey_name: str,
    z_bottom_mm: float,
    storey_height_mm: float,
) -> list[dict]:
    x0, y0, x1, y1 = bbox_mm
    items: list[dict] = []
    wall_by_id = {w["element_id"]: w for w in walls if w.get("element_id")}

    for ent in msp:
        et = ent.dxftype()
        if et not in ("LINE", "LWPOLYLINE", "ARC"):
            continue
        if not _is_opening_vector_layer(ent.dxf.layer):
            continue
        eff_h, eff_path = resolve_entity_handle_and_path(ent)
        eff_h = eff_h or get_effective_handle(ent)
        if et == "LINE":
            s, t = ent.dxf.start, ent.dxf.end
            mx, my = (s.x + t.x) * 0.5, (s.y + t.y) * 0.5
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            ga = apply_transform_2d((float(s.x), float(s.y)), mat)
            gb = apply_transform_2d((float(t.x), float(t.y)), mat)
            if math.hypot(gb[0] - ga[0], gb[1] - ga[1]) < 30.0:
                continue
            items.append({
                "geom": LineString([ga, gb]),
                "is_arc": False,
                "radius": 0.0,
                "handle": eff_h,
                "insert_path": eff_path,
            })
        elif et == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in ent.get_points()]
            if len(pts) < 2:
                continue
            mx = sum(p[0] for p in pts) / len(pts)
            my = sum(p[1] for p in pts) / len(pts)
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            gpts = [apply_transform_2d(p, mat) for p in pts]
            if ent.closed and len(gpts) >= 3:
                gpts.append(gpts[0])
            items.append({
                "geom": LineString(gpts),
                "is_arc": False,
                "radius": 0.0,
                "handle": eff_h,
                "insert_path": eff_path,
            })
        elif et == "ARC":
            c = ent.dxf.center
            if not (x0 <= c.x <= x1 and y0 <= c.y <= y1):
                continue
            r = float(ent.dxf.radius)
            if not (350.0 <= r <= 2000.0):
                continue
            sa_deg = float(ent.dxf.get("start_angle", 0.0))
            ea_deg = float(ent.dxf.get("end_angle", 90.0))
            if ea_deg < sa_deg:
                ea_deg += 360.0
            cx_l, cy_l = float(c.x), float(c.y)
            gc = apply_transform_2d((cx_l, cy_l), mat)
            arc_pts_g = []
            for k_pt in range(9):
                ang_l = math.radians(sa_deg + (ea_deg - sa_deg) * (k_pt / 8.0))
                px_l = cx_l + r * math.cos(ang_l)
                py_l = cy_l + r * math.sin(ang_l)
                arc_pts_g.append(apply_transform_2d((px_l, py_l), mat))
            # 采样 9 点真实弧线 + 两条半径边，使双开门两扇圆弧在中点自然汇合聚簇
            geom_pts = [gc, arc_pts_g[0], *arc_pts_g[1:], gc]
            sa_g = _transform_angle(math.radians(sa_deg), mat)
            ea_g = _transform_angle(math.radians(ea_deg), mat)
            items.append({
                "geom": LineString(geom_pts),
                "is_arc": True,
                "radius": r,
                "center": gc,
                "start_rad": sa_g,
                "end_rad": ea_g,
                "arc_mid_xy": apply_transform_2d(_arc_midpoint_xy(ent), mat),
                "handle": eff_h,
                "insert_path": eff_path,
            })

    if not items:
        return []

    # 并查集按 180 mm 距离聚类门窗符号线
    geoms = [it["geom"] for it in items]
    tree = STRtree(geoms)
    parent = list(range(len(items)))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for i, it in enumerate(items):
        buf_d = 80.0 if it["is_arc"] else 180.0
        for j in tree.query(it["geom"].buffer(buf_d)):
            j = int(j)
            if j > i:
                if it["is_arc"] and items[j]["is_arc"]:
                    if it["geom"].distance(items[j]["geom"]) > 80.0:
                        continue
                _union(i, j)

    clusters: dict[int, list[dict]] = defaultdict(list)
    for i, it in enumerate(items):
        clusters[_find(i)].append(it)

    # 先记录所有带圆弧门簇的中心，避免同位置无圆弧窗/百叶线簇抢占已归属门弧的门编号（如 M0818）
    raw_clusters: list[dict] = []
    for cl in clusters.values():
        if len(cl) < 2:
            continue
        arc_items = [it for it in cl if it["is_arc"] and 450.0 <= it["radius"] <= 1600.0]
        has_arc = bool(arc_items)
        pts_xy: list[tuple[float, float]] = []
        best_seg = None
        best_len = 0.0
        for it in cl:
            if it["is_arc"]:
                continue
            coords = list(it["geom"].coords)
            pts_xy.extend(coords)
            for a, b in zip(coords, coords[1:]):
                ln = math.hypot(b[0] - a[0], b[1] - a[1])
                if ln > best_len:
                    best_len = ln
                    best_seg = (a, b)
        if not pts_xy or best_seg is None:
            continue
        arr = np.array(pts_xy, dtype=float)
        xs_c, ys_c = arr[:, 0], arr[:, 1]
        bw = float(xs_c.max() - xs_c.min())
        bh = float(ys_c.max() - ys_c.min())
        if max(bw, bh) < 450.0 or max(bw, bh) > 12000.0:
            continue
        gcx = float(0.5 * (xs_c.min() + xs_c.max()))
        gcy = float(0.5 * (ys_c.min() + ys_c.max()))
        (ax, ay), (bx, by) = best_seg
        ang = math.atan2(by - ay, bx - ax)
        raw_w = max(bw, bh) if not has_arc else min(max(bw, bh), max(it["radius"] for it in arc_items) * 2.1)
        double_door_exact = False
        if len(arc_items) == 2:
            a1, a2 = arc_items
            c1, c2 = a1["center"], a2["center"]
            cd = math.hypot(c2[0] - c1[0], c2[1] - c1[1])
            r_sum = a1["radius"] + a2["radius"]
            if 0.80 * r_sum <= cd <= 1.20 * r_sum:
                gcx = 0.5 * (c1[0] + c2[0])
                gcy = 0.5 * (c1[1] + c2[1])
                ang = math.atan2(c2[1] - c1[1], c2[0] - c1[0])
                raw_w = cd
                double_door_exact = True
        raw_clusters.append({
            "cl": cl, "arc_items": arc_items, "has_arc": has_arc,
            "pts_xy": pts_xy, "gcx": gcx, "gcy": gcy, "ang": ang,
            "raw_w": raw_w, "double_door_exact": double_door_exact,
        })

    # 计算每个门编号文字最近的可信带圆弧门簇距离
    door_arc_centers = [(rc["gcx"], rc["gcy"]) for rc in raw_clusters if rc["has_arc"]]

    results: list[dict] = []
    for rc in raw_clusters:
        cl = rc["cl"]
        arc_items = rc["arc_items"]
        has_arc = rc["has_arc"]
        pts_xy = rc["pts_xy"]
        gcx, gcy, ang, raw_w = rc["gcx"], rc["gcy"], rc["ang"], rc["raw_w"]
        double_door_exact = rc["double_door_exact"]
        fallback_kind = "door" if has_arc else "window"

        # 单开门候选射线：门洞位于圆弧圆心沿起角或终角方向 r/2 处，优选更贴合宿主墙的一侧
        single_door_cands: list[tuple[float, float, float]] = []
        if len(arc_items) == 1:
            a1 = arc_items[0]
            ccx, ccy = a1["center"]
            rr = a1["radius"]
            raw_w = rr
            for theta in (a1["start_rad"], a1["end_rad"]):
                mx = ccx + 0.5 * rr * math.cos(theta)
                my = ccy + 0.5 * rr * math.sin(theta)
                single_door_cands.append((mx, my, theta))

        code = ""
        if codes:
            near = [(math.hypot(tx - gcx, ty - gcy), c, tx, ty) for c, tx, ty in codes]
            near.sort(key=lambda t: t[0])
            cand_dist, cand_code, ctx, cty = near[0] if near else (99999.0, "", 0.0, 0.0)
            if cand_dist <= 2200.0 and cand_code:
                cand_kind = _classify_code(cand_code)
                # 防止远处无关门编号劫持非圆弧矢量簇的类别与宽度（例如把普通窗/幕墙线标成 4.3m 巨门）
                m_gb = GB_4DIGIT_RE.match(cand_code)
                cand_w = float(int(m_gb.group(1)) * 100) if m_gb else float(schedule.get(cand_code, {}).get("width_mm", 0.0) or 0.0)
                if has_arc:
                    if cand_kind == "door":
                        code = cand_code
                else:
                    if cand_kind == "window":
                        if cand_w <= 0.0 or (0.55 <= raw_w / cand_w <= 1.65):
                            code = cand_code
                    elif cand_w > 0.0 and (0.55 <= raw_w / cand_w <= 1.65):
                        # 若该门编号附近存在更近的带圆弧门簇，禁止无圆弧簇抢占该门编号
                        arc_claims_it = any(
                            math.hypot(ax - ctx, ay - cty) < cand_dist * 0.85
                            for ax, ay in door_arc_centers
                        )
                        if not arc_claims_it:
                            code = cand_code

        dims = infer_opening_dims(code, schedule, fallback_kind, raw_w, storey_height_mm)
        width_use = raw_w if (double_door_exact or (not has_arc and dims["dim_source"] == "fallback")) else dims["width_mm"]
        if width_use < 400.0 or width_use > 15000.0:
            continue

        if single_door_cands:
            # 识别同簇内的开启门扇直线方向（一端靠近圆心且长度 ≥ 0.5*r），避免误吸附到开启扇法向
            a1 = arc_items[0]
            ccx, ccy = a1["center"]
            rr = a1["radius"]
            open_leaf_dirs: list[float] = []
            for it in cl:
                if it["is_arc"]:
                    continue
                coords = list(it["geom"].coords)
                for p_a, p_b in zip(coords, coords[1:]):
                    ln_seg = math.hypot(p_b[0] - p_a[0], p_b[1] - p_a[1])
                    if ln_seg < 0.5 * rr:
                        continue
                    da = math.hypot(p_a[0] - ccx, p_a[1] - ccy)
                    db = math.hypot(p_b[0] - ccx, p_b[1] - ccy)
                    if da <= 150.0 or db <= 150.0:
                        open_leaf_dirs.append(math.atan2(p_b[1] - p_a[1], p_b[0] - p_a[0]))

            best_snap = None
            for mx, my, theta in single_door_cands:
                is_open_leaf = any(
                    abs(math.sin(theta - ld)) <= math.sin(math.radians(15.0))
                    for ld in open_leaf_dirs
                )
                open_leaf_penalty = 1 if is_open_leaf else 0
                sx, sy, sa, st, hid = _snap_to_host_wall(
                    mx, my, theta, width_use, 200.0, walls, wall_tree, max_dist_mm=750.0
                )
                d_perp = math.hypot(sx - mx, sy - my)
                cand_key = (open_leaf_penalty, 0 if hid is not None else 1, d_perp)
                if best_snap is None or cand_key < best_snap[0]:
                    best_snap = (cand_key, sx, sy, sa, st, hid)
            _, scx, scy, sang, sthick, host_id = best_snap
        else:
            scx, scy, sang, sthick, host_id = _snap_to_host_wall(
                gcx, gcy, ang, width_use, 200.0, walls, wall_tree, max_dist_mm=750.0 if has_arc else 650.0
            )
            # 对矢量窗簇：锁死宿主墙中心线法向 nc_wall，仅沿墙方向更新中点与宽度
            if not has_arc and host_id is not None:
                ux, uy = math.cos(sang), math.sin(sang)
                nc_wall = -scx * uy + scy * ux
                ts = [px * ux + py * uy for px, py in pts_xy]
                t_min, t_max = min(ts), max(ts)
                proj_w = t_max - t_min
                if 400.0 <= proj_w <= 12000.0:
                    tc = 0.5 * (t_min + t_max)
                    scx = ux * tc - uy * nc_wall
                    scy = uy * tc + ux * nc_wall
                    if dims["dim_source"] == "fallback":
                        width_use = proj_w
        if host_id is None and not code:
            continue
        # 无宿主门门禁：若无圆弧但具备经过几何宽度校验的门编号（如宽推拉门 M4321/M5521），
        # 允许在 ≤8000 mm 且邻近 500 mm 内存在墙体夹持时保留；仅拦截浮空或未校验噪声门簇。
        if dims["kind"] == "door" and host_id is None:
            has_valid_code_size = (
                bool(code)
                and dims["dim_source"] in ("schedule", "code_gb4")
                and dims["width_mm"] > 0.0
                and 0.55 <= (raw_w / dims["width_mm"]) <= 1.65
            )
            if width_use > 8000.0:
                continue
            if (not has_arc) and (not has_valid_code_size):
                continue
            if wall_tree is None:
                continue
            near_buf = 500.0 if has_valid_code_size else 250.0
            op_chk = Polygon(_rect_profile(scx, scy, sang, width_use, 220.0)).buffer(near_buf)
            if len(wall_tree.query(op_chk, predicate="intersects")) == 0:
                continue

        # 实体厚与满墙厚留洞解耦：平开门/移门均采用 ≤60 mm 薄扇厚；平开门（含开启弧）沿开启侧与墙面齐平
        nx, ny = -math.sin(sang), math.cos(sang)
        body_thick = min(60.0, sthick)
        body_off = 0.0
        if dims["kind"] == "door" and has_arc:
            projs = [
                (mx - scx) * nx + (my - scy) * ny
                for mx, my in (it["arc_mid_xy"] for it in arc_items)
            ]
            p_mean = sum(projs) / len(projs)
            if abs(p_mean) >= 60.0:
                swing_sign = 1.0 if p_mean > 0.0 else -1.0
                body_off = swing_sign * max(0.0, sthick * 0.5 - body_thick * 0.5)
        prof = _rect_profile(scx + nx * body_off, scy + ny * body_off, sang, width_use, body_thick)
        void_prof = _rect_profile(scx, scy, sang, width_use, sthick)
        z_b = z_bottom_mm + dims["sill_mm"]
        z_t = z_b + dims["height_mm"]
        cl_handles = _merge_handles([it.get("handle") for it in cl])[:8]
        cl_insert_path: list[str] = []
        for it in cl:
            if it.get("insert_path"):
                cl_insert_path = list(it["insert_path"])
                break
        handle_fallback = None
        if not cl_handles and host_id and host_id in wall_by_id:
            host_h = _merge_handles((wall_by_id[host_id].get("provenance") or {}).get("handles"))
            if host_h:
                cl_handles = host_h
                handle_fallback = "host_wall_fallback"
        rec = {
            "kind": dims["kind"],
            "code": code,
            "width_mm": round(width_use, 2),
            "height_mm": dims["height_mm"],
            "sill_mm": dims["sill_mm"],
            "thickness_mm": round(body_thick, 2),
            "host_thickness_mm": round(sthick, 2),
            "center_mm": [round(scx, 2), round(scy, 2)],
            "angle_rad": round(sang, 6),
            "profile_mm": prof,
            "void_profile_mm": void_prof,
            "z_bottom_mm": round(z_b, 2),
            "z_top_mm": round(z_t, 2),
            "host_id": host_id,
            "handles": cl_handles,
            "insert_path": cl_insert_path,
            "source_type": "vector_cluster",
            "dim_source": dims.get("dim_source", "fallback"),
            "sill_source": dims.get("sill_source"),
            "sill_tier": dims.get("sill_tier"),
            "sill_status": dims.get("sill_status"),
            "width_measured_override": bool(double_door_exact or (not has_arc and dims["dim_source"] == "fallback")),
            "fallback_reasons": list(dims.get("fallback_reasons") or []),
            "storey_id": storey_id,
            "storey_name": storey_name,
        }
        if handle_fallback:
            rec["handle_fallback"] = handle_fallback
        results.append(rec)
    return results


def _detect_channel_c_curtain_walls(
    msp,
    bbox_mm: list[float],
    mat: list[list[float]],
    storey_id: str,
    storey_name: str,
    z_bottom_mm: float,
    z_top_mm: float,
    doc=None,
) -> list[dict]:
    x0, y0, x1, y1 = bbox_mm
    segs: list[dict] = []
    blk_curt_cache: dict[tuple[str, bool], bool] = {}

    def _blk_has_curtain(blk_name: str, inherited_match: bool, depth: int, active: set[str]) -> bool:
        if doc is None:
            return inherited_match or _is_curtain_block_name(blk_name)
        key = (blk_name, inherited_match)
        if key in blk_curt_cache:
            return blk_curt_cache[key]
        if depth > 3 or blk_name in active:
            return False
        try:
            blk = doc.blocks.get(blk_name)
        except Exception:
            blk_curt_cache[key] = False
            return False
        if blk is None:
            blk_curt_cache[key] = False
            return False
        active.add(blk_name)
        found = False
        try:
            for bent in blk:
                bt = bent.dxftype()
                bly = str(bent.dxf.get("layer", "0") or "0")
                if bt in ("LINE", "LWPOLYLINE"):
                    if _is_curtain_layer(bly) or (bly == "0" and inherited_match):
                        found = True
                        break
                elif bt == "INSERT" and depth < 3:
                    sub = str(bent.dxf.get("name", "") or "")
                    if not sub or sub in active:
                        continue
                    sub_inh = bool(_is_curtain_layer(bly) or _is_curtain_block_name(sub) or (bly == "0" and inherited_match))
                    if _blk_has_curtain(sub, sub_inh, depth + 1, active):
                        found = True
                        break
        finally:
            active.discard(blk_name)
        blk_curt_cache[key] = found
        return found

    def _collect_curt_entities(
        entities,
        depth: int,
        inherited_match: bool,
        insert_path: tuple[str, ...],
        active_blocks: frozenset[str],
    ) -> None:
        for ent in entities:
            et = ent.dxftype()
            raw_ly = str(ent.dxf.get("layer", "0") or "0")
            if et == "INSERT":
                if depth >= 3:
                    continue
                blk_name = str(ent.dxf.get("name", "") or "")
                if not blk_name or blk_name in active_blocks:
                    continue
                ins_match = bool(
                    _is_curtain_layer(raw_ly)
                    or _is_curtain_block_name(blk_name)
                    or (raw_ly == "0" and inherited_match)
                )
                if not _blk_has_curtain(blk_name, ins_match, depth + 1, set(active_blocks)):
                    continue
                ins_h, cur_path = resolve_entity_handle_and_path(ent, insert_path)
                ins_h = ins_h or get_effective_handle(ent, fallback_handles=cur_path or insert_path)
                base_path = tuple(cur_path) if cur_path else insert_path
                next_path = (
                    (*base_path, ins_h)
                    if (ins_h and (not base_path or base_path[-1] != ins_h))
                    else base_path
                )
                try:
                    children = list(ent.virtual_entities())
                except Exception:
                    continue
                _collect_curt_entities(children, depth + 1, ins_match, next_path, active_blocks | {blk_name})
                continue

            if et not in ("LINE", "LWPOLYLINE"):
                continue
            if not (_is_curtain_layer(raw_ly) or (raw_ly == "0" and inherited_match)):
                continue
            raw_pairs = []
            if et == "LINE":
                s, t = ent.dxf.start, ent.dxf.end
                raw_pairs.append(((float(s.x), float(s.y)), (float(t.x), float(t.y))))
            elif et == "LWPOLYLINE":
                pts = [(float(p[0]), float(p[1])) for p in ent.get_points()]
                raw_pairs.extend(zip(pts, pts[1:]))
                if ent.closed and len(pts) >= 3:
                    raw_pairs.append((pts[-1], pts[0]))
            eff_h, eff_path = resolve_entity_handle_and_path(ent, insert_path)
            eff_h = eff_h or get_effective_handle(ent, fallback_handles=insert_path)
            for pa, pb in raw_pairs:
                mx, my = (pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5
                if not (x0 <= mx <= x1 and y0 <= my <= y1):
                    continue
                ga, gb = apply_transform_2d(pa, mat), apply_transform_2d(pb, mat)
                ln = math.hypot(gb[0] - ga[0], gb[1] - ga[1])
                if ln < 250.0:
                    continue
                segs.append({
                    "seg": (ga, gb),
                    "geom": LineString([ga, gb]),
                    "len": ln,
                    "handle": eff_h,
                    "insert_path": list(eff_path),
                    "used": False,
                })

    _collect_curt_entities(msp, 0, False, (), frozenset())

    if not segs:
        return []

    tree = STRtree([s["geom"] for s in segs])
    curtains: list[dict] = []
    # 先双线配对
    for i, sa in enumerate(segs):
        if sa["used"]:
            continue
        for j in tree.query(sa["geom"].buffer(360.0)):
            j = int(j)
            if j <= i or segs[j]["used"]:
                continue
            res = pair_wall_edges(sa["seg"], segs[j]["seg"], angle_tol_deg=1.5, min_thick_mm=50.0, max_thick_mm=350.0, min_overlap_mm=300.0)
            if res is None:
                continue
            sa["used"] = True
            segs[j]["used"] = True
            cw_handles = _merge_handles([sa.get("handle"), segs[j].get("handle")])
            cw_prof = res["profile_mm"]
            cw_xs = [p[0] for p in cw_prof]
            cw_ys = [p[1] for p in cw_prof]
            cw_cx = 0.5 * (min(cw_xs) + max(cw_xs))
            cw_cy = 0.5 * (min(cw_ys) + max(cw_ys))
            cw_len = float(res.get("length_mm") or max(sa["len"], segs[j]["len"]))
            cw_h = round(float(z_top_mm) - float(z_bottom_mm), 2)
            curtains.append({
                "element_id": f"CW-{storey_id}-{len(curtains) + 1:03d}",
                "category": "window",
                "ifc_class": "IfcCurtainWall",
                "predefined_type": None,
                "storey_id": storey_id,
                "storey_name": storey_name,
                "geometry_type": "vertical_extrusion",
                "profile_mm": cw_prof,
                "z_bottom_mm": round(float(z_bottom_mm), 2),
                "z_top_mm": round(float(z_top_mm), 2),
                "host_id": None,
                "parent_id": None,
                "provenance": {
                    "file": "architecture.dxf",
                    "view_id": storey_id,
                    "handles": cw_handles,
                    "insert_path": list(sa.get("insert_path") or segs[j].get("insert_path") or []),
                    "source_type": "curtain_double_line",
                    "field_evidence": {
                        "position": {"value": [round(cw_cx, 2), round(cw_cy, 2)], "source": "curtain_double_line", "tier": "T1" if cw_handles else "T3", "status": "verified" if cw_handles else "unknown_default", "handles": list(cw_handles)},
                        "width_mm": {"value": round(cw_len, 2), "source": "geometry_measured", "tier": "T1" if cw_handles else "T3", "status": "verified" if cw_handles else "unknown_default", "handles": list(cw_handles)},
                        "height_mm": {"value": cw_h, "source": "storey_elevation_span", "tier": "T2", "status": "inferred", "handles": []},
                        "sill_height_mm": {"value": 0.0, "source": "curtain_full_storey", "tier": "T2", "status": "inferred", "handles": []},
                        "host_wall": {"value": None, "source": "curtain_self_standing", "tier": "T1", "status": "verified"},
                    },
                },
                "confidence": 0.65,
                "warnings": [],
            })
            break

    # 未配对长幕墙单线按 150 mm 厚拉伸
    for s in segs:
        if s["used"] or s["len"] < 600.0:
            continue
        (ax, ay), (bx, by) = s["seg"]
        cx, cy = (ax + bx) * 0.5, (ay + by) * 0.5
        ang = math.atan2(by - ay, bx - ax)
        prof = _rect_profile(cx, cy, ang, s["len"], 150.0)
        cw_handles = _merge_handles([s.get("handle")])
        cw_h = round(float(z_top_mm) - float(z_bottom_mm), 2)
        curtains.append({
            "element_id": f"CW-{storey_id}-{len(curtains) + 1:03d}",
            "category": "window",
            "ifc_class": "IfcCurtainWall",
            "predefined_type": None,
            "storey_id": storey_id,
            "storey_name": storey_name,
            "geometry_type": "vertical_extrusion",
            "profile_mm": prof,
            "z_bottom_mm": round(float(z_bottom_mm), 2),
            "z_top_mm": round(float(z_top_mm), 2),
            "host_id": None,
            "parent_id": None,
            "provenance": {
                "file": "architecture.dxf",
                "view_id": storey_id,
                "handles": cw_handles,
                "insert_path": list(s.get("insert_path") or []),
                "source_type": "curtain_single_line",
                "field_evidence": {
                    "position": {"value": [round(cx, 2), round(cy, 2)], "source": "curtain_single_line", "tier": "T1" if cw_handles else "T3", "status": "verified" if cw_handles else "unknown_default", "handles": list(cw_handles)},
                    "width_mm": {"value": round(float(s["len"]), 2), "source": "geometry_measured", "tier": "T1" if cw_handles else "T3", "status": "verified" if cw_handles else "unknown_default", "handles": list(cw_handles)},
                    "height_mm": {"value": cw_h, "source": "storey_elevation_span", "tier": "T2", "status": "inferred", "handles": []},
                    "sill_height_mm": {"value": 0.0, "source": "curtain_full_storey", "tier": "T2", "status": "inferred", "handles": []},
                    "host_wall": {"value": None, "source": "curtain_self_standing", "tier": "T1", "status": "verified"},
                },
            },
            "confidence": 0.55,
            "warnings": [],
        })
    return curtains


def _is_sheet_wrapper_block(doc, blk_name: str, cache: dict[str, bool]) -> bool:
    """判定是否为整幅楼层图块（如 AR_SHEET_01），避免误炸开单个门窗图块。"""
    if blk_name in cache:
        return cache[blk_name]
    nu = blk_name.upper()
    if any(k in nu for k in ("WIN", "DOR", "DOOR", "CURT", "AXIS", "GRID", "FURN", "SAN", "LVTRY")):
        cache[blk_name] = False
        return False
    try:
        blk = doc.blocks.get(blk_name)
    except Exception:
        cache[blk_name] = False
        return False
    if blk is None or len(blk) < 2:
        cache[blk_name] = False
        return False
    has_wall = False
    has_op = False
    for ent in blk:
        ly = decode_layer_name(str(ent.dxf.get("layer", "") or ""))
        lu = ly.upper()
        if "WALL" in lu or "墙" in ly:
            has_wall = True
        if any(k in lu for k in ("DOOR", "WINDOW", "WIND", "CURT")) or any(
            k in ly for k in ("门", "窗", "幕墙")
        ):
            has_op = True
        elif ent.dxftype() == "INSERT":
            sub_nm = decode_layer_name(str(ent.dxf.get("name", "") or "")).upper()
            if any(k in sub_nm for k in ("WIN", "DOR", "DOOR", "CURT")) or "幕墙" in sub_nm:
                has_op = True
        if has_wall and has_op:
            break
    is_wrapper = (len(blk) >= 80 and (has_wall or has_op)) or (has_wall and has_op)
    cache[blk_name] = is_wrapper
    return is_wrapper


class _FlattenedSheetMsp:
    """仅当模型空间存在整幅图纸封装 INSERT 块时按需展开，接口兼容 msp.query() 与遍历。"""

    def __init__(self, entities: list):
        self._entities = entities
        self._by_type: dict[str, list] = defaultdict(list)
        for e in entities:
            self._by_type[e.dxftype()].append(e)

    def __iter__(self):
        return iter(self._entities)

    def query(self, spec: str):
        types = spec.split()
        out = []
        for t in types:
            out.extend(self._by_type.get(t, ()))
        return out


def _maybe_flatten_sheet_msp(doc, msp, force: bool = False, wrapper_block: str | None = None):
    wb_name = wrapper_block.strip() if isinstance(wrapper_block, str) and wrapper_block.strip() else ""
    cache_key = (bool(force), wb_name)
    cache_map = getattr(doc, "_cad2bim_opening_sheet_msp_cache_map", None)
    if isinstance(cache_map, dict) and cache_key in cache_map:
        cached = cache_map[cache_key]
        return cached if cached is not False else msp

    def _store_cache(val):
        try:
            cmap = getattr(doc, "_cad2bim_opening_sheet_msp_cache_map", None)
            if not isinstance(cmap, dict):
                cmap = {}
                setattr(doc, "_cad2bim_opening_sheet_msp_cache_map", cmap)
            cmap[cache_key] = val
        except Exception:
            pass

    # 仅当 force=True（视图明确源自整幅封装图块）或模型空间几乎没有直属墙/门/窗几何时才展开，
    # 绝不误炸开平铺图纸中的详图/立面参考块（如 sample 002 中的 A$C... 块）。
    if not force:
        direct_arch_cnt = 0
        for ent in msp.query("LINE LWPOLYLINE"):
            ly = decode_layer_name(str(ent.dxf.get("layer", "") or ""))
            lu = ly.upper()
            if any(k in lu for k in ("WALL", "DOOR", "WIND")) or any(k in ly for k in ("墙", "门", "窗")):
                direct_arch_cnt += 1
                if direct_arch_cnt >= 10:
                    _store_cache(False)
                    return msp

    blk_cache: dict[str, bool] = {}
    has_wrapper = False
    for ent in msp.query("INSERT"):
        ly = str(ent.dxf.get("layer", "") or "")
        if _is_opening_vector_layer(ly) or _is_curtain_layer(ly):
            continue
        bname = str(ent.dxf.get("name", "") or "")
        if bname and (bname == wb_name or _is_sheet_wrapper_block(doc, bname, blk_cache)):
            has_wrapper = True
            break

    if not has_wrapper:
        _store_cache(False)
        return msp

    flat: list = []

    def _walk(entities, depth: int, insert_path: tuple[str, ...] = ()) -> None:
        for ent in entities:
            if ent.dxftype() == "INSERT":
                ly = str(ent.dxf.get("layer", "") or "")
                bname = str(ent.dxf.get("name", "") or "")
                if (
                    depth < 3
                    and not _is_opening_vector_layer(ly)
                    and not _is_curtain_layer(ly)
                    and bname
                    and (bname == wb_name or _is_sheet_wrapper_block(doc, bname, blk_cache))
                ):
                    ins_h, _ = resolve_entity_handle_and_path(ent, insert_path)
                    next_path = (
                        (*insert_path, ins_h)
                        if (ins_h and (not insert_path or insert_path[-1] != ins_h))
                        else insert_path
                    )
                    try:
                        _walk(list(ent.virtual_entities()), depth + 1, next_path)
                        continue
                    except Exception:
                        pass
            if depth > 0:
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
                        setattr(ent, "_cad2bim_insert_path", list(eff_path))
                    except Exception:
                        pass
            flat.append(ent)

    _walk(msp, 0, ())
    wrapped = _FlattenedSheetMsp(flat)
    _store_cache(wrapped)
    return wrapped


def _opening_footprint_polygon(elem: dict) -> Polygon | None:
    prof = elem.get("profile_mm")
    if prof and len(prof) >= 3:
        p = Polygon(prof)
        if p.is_valid and p.area > 0:
            return p
    vprof = elem.get("void_profile_mm")
    if vprof and len(vprof) >= 3:
        p = Polygon(vprof)
        if p.is_valid and p.area > 0:
            return p
    return None


def deduplicate_windows_in_curtain_walls(
    openings: list[dict],
    *,
    overlap_ratio_thresh: float = 0.50,
    z_overlap_min_mm: float = 100.0,
) -> list[dict]:
    """
    同楼层幕墙内嵌普通窗去重（STRtree 加速）：
    - 当普通窗（`category == "window"` 且 `ifc_class != "IfcCurtainWall"`）的 120 mm 缓冲轮廓
      与同楼层 `IfcCurtainWall` 的重叠面积占比 ≥ `overlap_ratio_thresh`（以窗自身轮廓面积为基准），
      且 Z 向重叠 ≥ `z_overlap_min_mm` 时，抑制该重复窗；
    - 同时将该窗的真实 DXF 句柄合并至覆盖幕墙的 `provenance["handles"]`，确保零证据丢失。
    """
    if not openings:
        return []

    items = [dict(op) for op in openings]
    cw_indices_by_storey: dict[str, list[int]] = defaultdict(list)
    cw_polys_by_storey: dict[str, list[Polygon]] = defaultdict(list)

    for idx, op in enumerate(items):
        if op.get("ifc_class") == "IfcCurtainWall":
            p = _opening_footprint_polygon(op)
            if p is not None and p.is_valid and p.area > 0:
                sid = str(op.get("storey_id") or "")
                cw_indices_by_storey[sid].append(idx)
                cw_polys_by_storey[sid].append(p)

    if not cw_indices_by_storey:
        return items

    cw_trees: dict[str, STRtree] = {
        sid: STRtree(polys) for sid, polys in cw_polys_by_storey.items() if polys
    }
    cw_buf_cache: dict[tuple[str, int], Polygon] = {}

    suppressed: set[int] = set()
    merged_handles_into: dict[int, list[str]] = defaultdict(list)
    merged_win_ids_into: dict[int, list[str]] = defaultdict(list)

    for idx, op in enumerate(items):
        if op.get("category") != "window" or op.get("ifc_class") == "IfcCurtainWall":
            continue
        sid = str(op.get("storey_id") or "")
        tree = cw_trees.get(sid)
        if tree is None:
            continue
        win_poly = _opening_footprint_polygon(op)
        if win_poly is None or not win_poly.is_valid or win_poly.area <= 0:
            continue

        win_zb = op.get("z_bottom_mm")
        win_zt = op.get("z_top_mm")
        if win_zb is None or win_zt is None:
            continue
        win_zb_f, win_zt_f = float(win_zb), float(win_zt)
        win_buf = win_poly.buffer(120.0)

        best_cw_global_idx: int | None = None
        best_ratio = 0.0
        cw_idx_list = cw_indices_by_storey[sid]
        cw_poly_list = cw_polys_by_storey[sid]

        for local_j in tree.query(win_buf):
            local_j = int(local_j)
            cw_idx = cw_idx_list[local_j]
            cw_el = items[cw_idx]
            cw_zb = cw_el.get("z_bottom_mm")
            cw_zt = cw_el.get("z_top_mm")
            if cw_zb is None or cw_zt is None:
                continue
            z_ov = min(win_zt_f, float(cw_zt)) - max(win_zb_f, float(cw_zb))
            if z_ov < z_overlap_min_mm:
                continue

            cw_poly = cw_poly_list[local_j]
            if not win_buf.intersects(cw_poly):
                continue
            ov_a = win_buf.intersection(cw_poly).area
            buf_key = (sid, local_j)
            cw_buf = cw_buf_cache.get(buf_key)
            if cw_buf is None:
                cw_buf = cw_poly.buffer(120.0)
                cw_buf_cache[buf_key] = cw_buf
            ov_b = win_poly.intersection(cw_buf).area
            ratio = min(ov_a, ov_b) / win_poly.area
            if ratio >= overlap_ratio_thresh and ratio > best_ratio:
                best_ratio = ratio
                best_cw_global_idx = cw_idx

        if best_cw_global_idx is not None:
            suppressed.add(idx)
            w_prov = op.get("provenance") or {}
            w_handles = _merge_handles(w_prov.get("handles"), [w_prov.get("handle")])
            if w_handles:
                merged_handles_into[best_cw_global_idx].extend(w_handles)
            wid = op.get("element_id")
            if wid:
                merged_win_ids_into[best_cw_global_idx].append(str(wid))

    for cw_idx, extra_handles in merged_handles_into.items():
        cw_el = items[cw_idx]
        prov = dict(cw_el.get("provenance") or {})
        prov["handles"] = _merge_handles(prov.get("handles"), extra_handles)
        if merged_win_ids_into.get(cw_idx):
            prev_ids = list(prov.get("deduped_window_ids") or [])
            for wid in merged_win_ids_into[cw_idx]:
                if wid not in prev_ids:
                    prev_ids.append(wid)
            prov["deduped_window_ids"] = prev_ids
        cw_el["provenance"] = prov

    return [op for idx, op in enumerate(items) if idx not in suppressed]


def build_curtain_wall_aggregate_from_parts(
    curtain_elem: dict,
    explicit_members: list[dict],
    explicit_plates: list[dict],
) -> list[dict]:
    """
    可选显式幕墙聚合封装辅助函数（严格遵循官方 `instruction.md`：“幕墙不用分出单根龙骨”）：
    - 默认幕墙保持简洁连续水密 `IfcCurtainWall` 实体，绝不合成估测龙骨；
    - 仅当外部确实提供了真实检测出的显式立柱/横梁（`explicit_members`）或玻璃面板（`explicit_plates`）时，
      将其打包为 IFC4 `aggregate_container` `IfcCurtainWall` + 子件 `IfcMember` / `IfcPlate`（兼容 `builder.py` 与 `verifier.py`）。
    """
    members_in = [m for m in (explicit_members or []) if isinstance(m, dict)]
    plates_in = [p for p in (explicit_plates or []) if isinstance(p, dict)]
    if not members_in and not plates_in:
        return [dict(curtain_elem)]

    cw_id = str(curtain_elem.get("element_id") or "CW-AGG-001")
    storey_id = str(curtain_elem.get("storey_id") or "F1")
    storey_name = str(curtain_elem.get("storey_name") or storey_id)
    zb = curtain_elem.get("z_bottom_mm")
    zt = curtain_elem.get("z_top_mm")
    base_prov = dict(curtain_elem.get("provenance") or {})
    base_handles = _merge_handles(base_prov.get("handles"), [base_prov.get("handle")])
    base_ipath = list(base_prov.get("insert_path") or [])
    base_file = base_prov.get("file") or "architecture.dxf"
    base_view = base_prov.get("view_id") or storey_id
    base_src = base_prov.get("source_type") or "curtain_double_line"
    base_conf = curtain_elem.get("confidence", 0.75)

    all_handles = list(base_handles)
    children: list[dict] = []

    def _normalize_child(raw: dict, ifc_cls: str, default_ptype: str, suffix: str) -> dict:
        c = dict(raw)
        c["element_id"] = str(c.get("element_id") or f"{cw_id}-{suffix}")
        c["category"] = c.get("category") or curtain_elem.get("category") or "curtain_wall"
        c["ifc_class"] = ifc_cls
        c["predefined_type"] = c.get("predefined_type") or default_ptype
        c["storey_id"] = str(c.get("storey_id") or storey_id)
        c["storey_name"] = str(c.get("storey_name") or storey_name)
        c["geometry_type"] = c.get("geometry_type") or "vertical_extrusion"
        if c.get("z_bottom_mm") is None and zb is not None:
            c["z_bottom_mm"] = round(float(zb), 2)
        if c.get("z_top_mm") is None and zt is not None:
            c["z_top_mm"] = round(float(zt), 2)
        c["host_id"] = None
        c["parent_id"] = cw_id
        c["confidence"] = c.get("confidence", base_conf)
        c["warnings"] = list(c.get("warnings") or [])
        c_prov = dict(c.get("provenance") or {})
        c_handles = _merge_handles(c_prov.get("handles"), [c_prov.get("handle")])
        if not c_handles:
            c_handles = list(base_handles)
        all_handles.extend(c_handles)
        c_prov["file"] = c_prov.get("file") or base_file
        c_prov["view_id"] = c_prov.get("view_id") or base_view
        c_prov["handles"] = list(c_handles)
        c_prov["insert_path"] = list(c_prov.get("insert_path") or base_ipath)
        c_prov["source_type"] = c_prov.get("source_type") or base_src
        c["provenance"] = c_prov
        return c

    for idx, m in enumerate(members_in, start=1):
        children.append(_normalize_child(m, "IfcMember", "MULLION", f"M{idx}"))
    for idx, p in enumerate(plates_in, start=1):
        children.append(_normalize_child(p, "IfcPlate", "CURTAIN_PANEL", f"P{idx}"))

    container = dict(curtain_elem)
    container["element_id"] = cw_id
    container["ifc_class"] = "IfcCurtainWall"
    container["predefined_type"] = container.get("predefined_type")
    container["storey_id"] = storey_id
    container["storey_name"] = storey_name
    container["geometry_type"] = "aggregate_container"
    container["host_id"] = None
    container["parent_id"] = None
    container["confidence"] = base_conf
    container["warnings"] = list(container.get("warnings") or [])
    cont_prov = dict(base_prov)
    cont_prov["file"] = base_file
    cont_prov["view_id"] = base_view
    cont_prov["handles"] = _merge_handles(all_handles)
    cont_prov["insert_path"] = list(base_ipath)
    cont_prov["source_type"] = base_src
    container["provenance"] = cont_prov

    return [container, *children]


def detect_openings_in_view(
    doc,
    view: dict,
    frame: dict,
    walls: list[dict],
    z_bottom_mm: float,
    z_top_mm: float,
    schedule: dict[str, dict] | None = None,
) -> tuple[list[dict], list[dict]]:
    """
    在单个楼层视图中识别门、窗与幕墙，返回 `(doors_and_windows, curtain_walls)`。
    """
    wb_raw = view.get("wrapper_block")
    msp = _maybe_flatten_sheet_msp(
        doc,
        doc.modelspace(),
        force=bool(wb_raw),
        wrapper_block=wb_raw if isinstance(wb_raw, str) else None,
    )
    bbox_mm = view["bbox_mm"]
    mat = frame["transform_2d"]
    storey_id = view["view_id"]
    storey_name = view["storey_name"]
    storey_height_mm = max(2000.0, float(z_top_mm) - float(z_bottom_mm))
    sched = schedule or {}

    wall_polys = [Polygon(w["profile_mm"]) for w in walls] if walls else []
    wall_tree = STRtree(wall_polys) if wall_polys else None
    codes = _collect_opening_codes_global(msp, bbox_mm, mat)

    chan_a = _detect_channel_a_inserts(
        msp, bbox_mm, mat, walls, wall_tree, codes, sched,
        storey_id, storey_name, z_bottom_mm, storey_height_mm,
    )
    all_openings = list(chan_a)
    if len(chan_a) < 3:
        chan_b = _detect_channel_b_vectors(
            msp, bbox_mm, mat, walls, wall_tree, codes, sched,
            storey_id, storey_name, z_bottom_mm, storey_height_mm,
        )
        all_openings.extend(chan_b)

    deduped = _dedupe_openings(all_openings)
    elements_dw: list[dict] = []
    for idx, op in enumerate(deduped, start=1):
        is_door = op["kind"] == "door"
        prefix = "D" if is_door else "WN"
        op_handles_merged = _merge_handles(op.get("handles"))
        op_fb_reasons = list(op.get("fallback_reasons") or [])
        field_evidence = build_opening_field_evidence(
            center_mm=op["center_mm"],
            width_mm=op["width_mm"],
            height_mm=op["height_mm"],
            sill_mm=op["sill_mm"],
            host_id=op["host_id"],
            handles=op_handles_merged,
            source_type=op["source_type"],
            dim_source=str(op.get("dim_source") or "fallback"),
            sill_source=op.get("sill_source"),
            sill_tier=op.get("sill_tier"),
            sill_status=op.get("sill_status"),
            fallback_reasons=op_fb_reasons,
            width_measured_override=bool(op.get("width_measured_override", False)),
        )
        elements_dw.append({
            "element_id": f"{prefix}-{storey_id}-{idx:03d}",
            "category": "door" if is_door else "window",
            "ifc_class": "IfcDoor" if is_door else "IfcWindow",
            "predefined_type": None,
            "storey_id": storey_id,
            "storey_name": storey_name,
            "geometry_type": "vertical_extrusion",
            "profile_mm": op["profile_mm"],
            "void_profile_mm": op.get("void_profile_mm", op["profile_mm"]),
            "center_mm": op["center_mm"],
            "angle_rad": op["angle_rad"],
            "width_mm": op["width_mm"],
            "height_mm": op["height_mm"],
            "sill_mm": op["sill_mm"],
            "thickness_mm": op["thickness_mm"],
            "host_thickness_mm": op.get("host_thickness_mm", op["thickness_mm"]),
            "z_bottom_mm": op["z_bottom_mm"],
            "z_top_mm": op["z_top_mm"],
            "host_id": op["host_id"],
            "parent_id": None,
            "provenance": {
                "file": "architecture.dxf",
                "view_id": storey_id,
                "handles": op_handles_merged,
                "insert_path": list(op.get("insert_path") or []),
                "code": op["code"],
                "source_type": op["source_type"],
                "dim_source": op.get("dim_source"),
                "fallback_reasons": list(op_fb_reasons),
                "field_evidence": field_evidence,
                **(
                    {"handle_fallback": op["handle_fallback"]}
                    if op.get("handle_fallback")
                    else {}
                ),
            },
            "fallback_reasons": list(op_fb_reasons),
            "confidence": 0.7 if op["code"] else 0.55,
            "warnings": [],
        })

    curtains = _detect_channel_c_curtain_walls(
        msp, bbox_mm, mat, storey_id, storey_name, z_bottom_mm, z_top_mm, doc=doc
    )
    if elements_dw and curtains:
        combined = deduplicate_windows_in_curtain_walls(elements_dw + curtains)
        elements_dw = [e for e in combined if e.get("ifc_class") != "IfcCurtainWall"]
        curtains = [e for e in combined if e.get("ifc_class") == "IfcCurtainWall"]
    return elements_dw, curtains


def apply_openings_to_walls(
    walls: list[dict],
    openings: list[dict],
    z_bottom_mm: float,
    z_top_mm: float,
) -> list[dict]:
    """
    在墙体上落实门窗留洞：
    - 若连续墙段被洞口穿过，按沿线区间拆分实墙段，并在洞口处补窗台墙/过梁墙；
    - 若墙线在洞口处本来已断开，直接按洞口矩形补建窗台墙（高 ≥ 100 mm）和过梁墙（高 ≥ 100 mm）。
    """
    if not openings:
        return list(walls)

    op_polys = [Polygon(op.get("void_profile_mm", op["profile_mm"])) for op in openings]
    op_tree = STRtree(op_polys)
    matched_op_indices: set[int] = set()
    wall_by_id = {w["element_id"]: w for w in walls if w.get("element_id")}
    new_walls: list[dict] = []

    for w in walls:
        w_poly = Polygon(w["profile_mm"])
        cl = w.get("centerline_mm")
        if not cl or len(cl) != 2 or not w_poly.is_valid or w_poly.area <= 0:
            new_walls.append(w)
            continue

        (wx1, wy1), (wx2, wy2) = cl
        dx, dy = wx2 - wx1, wy2 - wy1
        wl = math.hypot(dx, dy)
        if wl < 1.0:
            new_walls.append(w)
            continue
        ux, uy = dx / wl, dy / wl
        w_thick = float(w["thickness_mm"])

        cut_intervals: list[tuple[float, float, dict]] = []
        for idx in op_tree.query(w_poly):
            idx = int(idx)
            op = openings[idx]
            op_poly = op_polys[idx]
            if not op_poly.is_valid or not w_poly.intersects(op_poly):
                continue
            inter_area = w_poly.intersection(op_poly).area
            if inter_area < 20000.0:
                continue
            # 检查方向平行
            oa = float(op.get("angle_rad", 0.0))
            if abs(ux * math.sin(oa) - uy * math.cos(oa)) > math.sin(math.radians(20.0)):
                continue
            ocx, ocy = op["center_mm"]
            t_c = (ocx - wx1) * ux + (ocy - wy1) * uy
            hw = float(op["width_mm"]) * 0.5
            s0 = max(0.0, t_c - hw)
            s1 = min(wl, t_c + hw)
            if (s1 - s0) >= 150.0:
                cut_intervals.append((s0, s1, op))
                matched_op_indices.add(idx)

        if not cut_intervals:
            new_walls.append(w)
            continue

        # 合并重叠切除区间并拆分实墙段
        cut_intervals.sort(key=lambda it: it[0])
        merged: list[tuple[float, float, dict]] = []
        for s0, s1, op in cut_intervals:
            if not merged or s0 > merged[-1][1]:
                merged.append((s0, s1, op))
            else:
                prev = merged[-1]
                # 取较矮窗台/较高洞口覆盖交集，确保不穿门窗
                merged[-1] = (prev[0], max(prev[1], s1), op if op["height_mm"] >= prev[2]["height_mm"] else prev[2])

        cursor = 0.0
        part_idx = 0
        w_prov = w.get("provenance") or {}
        w_handles = _merge_handles(w_prov.get("handles"))
        for s0, s1, op in merged:
            if (s0 - cursor) >= 120.0:
                part_idx += 1
                mid_t = 0.5 * (cursor + s0)
                seg_len = s0 - cursor
                mx, my = wx1 + ux * mid_t, wy1 + uy * mid_t
                pw = dict(w)
                pw["provenance"] = dict(w_prov, handles=list(w_handles))
                pw["element_id"] = f"{w['element_id']}-P{part_idx}"
                pw["profile_mm"] = _rect_profile(mx, my, math.atan2(uy, ux), seg_len, w_thick)
                pw["centerline_mm"] = [
                    [round(wx1 + ux * cursor, 2), round(wy1 + uy * cursor, 2)],
                    [round(wx1 + ux * s0, 2), round(wy1 + uy * s0, 2)],
                ]
                pw["length_mm"] = round(seg_len, 2)
                new_walls.append(pw)

            # 洞口处补窗台墙 / 过梁墙（合并宿主墙 + 洞口句柄，避免独立副本丢失溯源）
            mid_t = 0.5 * (s0 + s1)
            seg_len = s1 - s0
            mx, my = wx1 + ux * mid_t, wy1 + uy * mid_t
            op_zb = float(op["z_bottom_mm"])
            op_zt = float(op["z_top_mm"])
            op_prov = op.get("provenance") or {}
            merged_sl_handles = _merge_handles(w_handles, op_prov.get("handles"))
            merged_sl_path = list(w_prov.get("insert_path") or op_prov.get("insert_path") or [])
            if (op_zb - z_bottom_mm) >= 100.0:
                part_idx += 1
                sw = dict(w)
                sw["provenance"] = dict(
                    w_prov,
                    handles=list(merged_sl_handles),
                    insert_path=list(merged_sl_path),
                )
                sw["element_id"] = f"{w['element_id']}-SL{part_idx}"
                sw["profile_mm"] = _rect_profile(mx, my, math.atan2(uy, ux), seg_len, w_thick)
                sw["length_mm"] = round(seg_len, 2)
                sw["z_bottom_mm"] = round(float(z_bottom_mm), 2)
                sw["z_top_mm"] = round(op_zb, 2)
                new_walls.append(sw)
            if (z_top_mm - op_zt) >= 100.0:
                part_idx += 1
                lw = dict(w)
                lw["provenance"] = dict(
                    w_prov,
                    handles=list(merged_sl_handles),
                    insert_path=list(merged_sl_path),
                )
                lw["element_id"] = f"{w['element_id']}-LN{part_idx}"
                lw["profile_mm"] = _rect_profile(mx, my, math.atan2(uy, ux), seg_len, w_thick)
                lw["length_mm"] = round(seg_len, 2)
                lw["z_bottom_mm"] = round(op_zt, 2)
                lw["z_top_mm"] = round(float(z_top_mm), 2)
                new_walls.append(lw)

            cursor = max(cursor, s1)

        if (wl - cursor) >= 120.0:
            part_idx += 1
            mid_t = 0.5 * (cursor + wl)
            seg_len = wl - cursor
            mx, my = wx1 + ux * mid_t, wy1 + uy * mid_t
            pw = dict(w)
            pw["provenance"] = dict(w_prov, handles=list(w_handles))
            pw["element_id"] = f"{w['element_id']}-P{part_idx}"
            pw["profile_mm"] = _rect_profile(mx, my, math.atan2(uy, ux), seg_len, w_thick)
            pw["centerline_mm"] = [
                [round(wx1 + ux * cursor, 2), round(wy1 + uy * cursor, 2)],
                [round(wx1 + ux * wl, 2), round(wy1 + uy * wl, 2)],
            ]
            pw["length_mm"] = round(seg_len, 2)
            new_walls.append(pw)

    # 对墙线本来已断开的门窗洞口补建窗台墙与过梁墙
    if new_walls:
        exist_polys = [Polygon(w["profile_mm"]) for w in new_walls]
        exist_tree = STRtree(exist_polys)
    else:
        exist_polys = []
        exist_tree = None

    for idx, op in enumerate(openings):
        if idx in matched_op_indices:
            continue
        # 夹在两柱间完全断开的宽洞口（即便 host_id=None）也补建窗台墙与过梁墙
        if float(op.get("width_mm", 0.0)) < 600.0:
            continue
        if float(op.get("host_thickness_mm", op.get("thickness_mm", 0.0))) < 100.0:
            continue
        op_poly = op_polys[idx]
        if not op_poly.is_valid or op_poly.area < 10000.0:
            continue
        # 避免与现有墙体严重重叠
        overlap_dup = False
        if exist_tree is not None:
            for ei in exist_tree.query(op_poly):
                ep = exist_polys[int(ei)]
                if ep.is_valid and op_poly.intersects(ep):
                    if op_poly.intersection(ep).area / op_poly.area > 0.5:
                        overlap_dup = True
                        break
        if overlap_dup:
            continue

        op_zb = float(op["z_bottom_mm"])
        op_zt = float(op["z_top_mm"])
        op_prov = op.get("provenance") or {}
        host_wall = wall_by_id.get(op.get("host_id"))
        host_prov = (host_wall.get("provenance") or {}) if host_wall else {}
        infill_handles = _merge_handles(host_prov.get("handles"), op_prov.get("handles"))
        infill_insert_path = list(host_prov.get("insert_path") or op_prov.get("insert_path") or [])
        if (op_zb - z_bottom_mm) >= 100.0:
            new_walls.append({
                "element_id": f"W-{op['storey_id']}-SL-{idx + 1:03d}",
                "category": "wall",
                "ifc_class": "IfcWall",
                "predefined_type": None,
                "storey_id": op["storey_id"],
                "storey_name": op["storey_name"],
                "geometry_type": "vertical_extrusion",
                "profile_mm": op.get("void_profile_mm", op["profile_mm"]),
                "thickness_mm": op.get("host_thickness_mm", op["thickness_mm"]),
                "length_mm": op["width_mm"],
                "z_bottom_mm": round(float(z_bottom_mm), 2),
                "z_top_mm": round(op_zb, 2),
                "host_id": None,
                "parent_id": None,
                "provenance": {
                    "file": "architecture.dxf",
                    "view_id": op["storey_id"],
                    "handles": list(infill_handles),
                    "insert_path": list(infill_insert_path),
                    "source_type": "opening_infill_wall",
                },
                "confidence": 0.6,
                "warnings": [],
            })
        if (z_top_mm - op_zt) >= 100.0:
            new_walls.append({
                "element_id": f"W-{op['storey_id']}-LN-{idx + 1:03d}",
                "category": "wall",
                "ifc_class": "IfcWall",
                "predefined_type": None,
                "storey_id": op["storey_id"],
                "storey_name": op["storey_name"],
                "geometry_type": "vertical_extrusion",
                "profile_mm": op.get("void_profile_mm", op["profile_mm"]),
                "thickness_mm": op.get("host_thickness_mm", op["thickness_mm"]),
                "length_mm": op["width_mm"],
                "z_bottom_mm": round(op_zt, 2),
                "z_top_mm": round(float(z_top_mm), 2),
                "host_id": None,
                "parent_id": None,
                "provenance": {
                    "file": "architecture.dxf",
                    "view_id": op["storey_id"],
                    "handles": list(infill_handles),
                    "insert_path": list(infill_insert_path),
                    "source_type": "opening_infill_wall",
                },
                "confidence": 0.6,
                "warnings": [],
            })

    return new_walls
