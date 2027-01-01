# -*- coding: utf-8 -*-
"""
平面图视图分幅模块（通用版，兼容 001–005 及多图框/共框布局）。

职责：
1. 从封闭 LWPOLYLINE 与图框 INSERT 双来源提取候选图框；
2. 识别单层、地下层、机房层、屋顶层及范围标准层（如“三~五层平面图”、“四~六层平面图”）标题；
3. 对同一图框内含 2–3 个楼层平面图的布局自动按标题位置切分子框；
4. 结合展开轴网图块后的“轴线 + 轴号圆圈”特征剔除目录、图签与无轴网详图。
"""

from __future__ import annotations

import math
import re
from collections import defaultdict, deque

from ezdxf import bbox as ezbbox

from cad2bim.views.dxf_utils import (
    decode_dxf_escapes,
    get_text_anchor_xy,
    get_text_content,
    is_grid_bubble_layer,
    is_grid_line_layer,
    iter_grid_entities,
)

CN_NUM_MAP = {
    "首": 1,
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}

# 用于将楼层编号转为规范中文名
INT_TO_CN = {
    1: "一层",
    2: "二层",
    3: "三层",
    4: "四层",
    5: "五层",
    6: "六层",
    7: "七层",
    8: "八层",
    9: "九层",
    10: "十层",
}

EXCLUDE_TITLE_KEYWORDS = ("总平面", "楼梯", "详图", "底层", "标准层", "索引", "节点", "大样", "说明", "目录")

FLOOR_TOKEN = r"(?:首|一|二|三|四|五|六|七|八|九|十|[1-9]|10)"
_FLOOR_TOKEN_EXT = (
    r"(?:首|[二三四五六七八九]十[一二三四五六七八九]?|十[一二三四五六七八九]?|"
    r"[一二三四五六七八九十]|[1-9]\d?)"
)
_BUILDING_PREFIX_RE = re.compile(
    r"^(?:[A-Za-z0-9#\-]+(?:号楼|栋|座|楼|#)\s*|"
    r"(?:主楼|裙房|副楼|辅楼|附楼|办公楼|住宅楼|综合楼|教学楼|宿舍楼|实验楼|商业楼|研发楼|厂房)\s*)"
)
_TRAILING_NOTE_RE = re.compile(r"\s*[\(（][^()（）]{1,8}[\)）]\s*$")
_LEADING_SHEET_INDEX_RE = re.compile(r"^\d{1,3}\s*[、.．\s]\s*(?!(?:层|F|f))")
LIST_PLAN_RE = re.compile(
    rf"^({_FLOOR_TOKEN_EXT}(?:\s*[、,，]\s*{_FLOOR_TOKEN_EXT})+)\s*层\s*(?:建筑)?平面(?:布置)?图$"
)
RANGE_PLAN_RE = re.compile(
    rf"^({_FLOOR_TOKEN_EXT})\s*层?\s*[~～至\-—到]\s*({_FLOOR_TOKEN_EXT})\s*层\s*(?:建筑)?平面(?:布置)?图$"
)
BASEMENT_PLAN_RE = re.compile(
    r"^(?:负|地下)\s*(一|二|三|四|五|[1-5])\s*层\s*(?:建筑)?平面(?:布置)?图$"
)
BASEMENT_ROOM_PLAN_RE = re.compile(r"^地下室\s*(?:建筑)?平面(?:布置)?图$")
SINGLE_PLAN_RE = re.compile(
    rf"^({_FLOOR_TOKEN_EXT})\s*层\s*(?:建筑)?平面(?:布置)?图$"
)
MECH_PLAN_RE = re.compile(
    r"^(?:出屋面)?(?:电梯)?机房层\s*(?:建筑)?平面(?:布置)?图$"
)
ROOF_PLAN_RE = re.compile(
    r"^(?:屋顶层|屋面层|屋顶构架层|屋面构架层|屋顶|顶层)\s*(?:建筑)?平面(?:布置)?图$"
)
B_CODE_PLAN_RE = re.compile(
    r"^(?:B|-)\s*([1-5])\s*[F层]?\s*(?:建筑)?平面(?:布置)?图$",
    re.IGNORECASE,
)
F_RANGE_PLAN_RE = re.compile(
    r"^F?\s*([1-9]\d?)\s*[~～至\-—到]\s*F?\s*([1-9]\d?)\s*F\s*(?:建筑)?平面(?:布置)?图$",
    re.IGNORECASE,
)
F_SINGLE_PLAN_RE = re.compile(
    r"^(?:F\s*([1-9]\d?)|([1-9]\d?)\s*F)\s*(?:建筑)?平面(?:布置)?图$",
    re.IGNORECASE,
)

# 初赛实测图名补充形式（公开样题不出现，故为纯增量）
#   三层-五层平面图 / 三至六层平面布置图 / 三、四层平面图
LAYER_SUFFIX_RANGE_RE = re.compile(
    rf"^({_FLOOR_TOKEN_EXT})\s*层\s*[~～至\-—到、]\s*({_FLOOR_TOKEN_EXT})\s*层\s*(?:建筑)?平面(?:布置)?图$"
)
#   地下室平面图 / 地下车库平面图 / 负一层防护平面图 / 地下一层人防平面图
BARE_BASEMENT_PLAN_RE = re.compile(
    r"^(?:地下(?:室|车库|层)|负\s*(?:[一二三123])?\s*层?\s*(?:防护|人防)?\s*地下室?)\s*(?:建筑)?平面(?:布置)?图$"
)

FRAME_INSERT_KEYWORDS = ("图框", "TK", "FRAME", "TLBK", "TITLE", "A0", "A1", "A2")
# R173: 结构判据的记忆化缓存(按 doc+块名+阈值)。prelim 图纸块定义可达 6900+ 个,
# 但 msp 里的 INSERT 种类只有几十到一百多, 每个只展开一层嵌套, 所以缓存后开销可控。
_FRAME_RECT_CACHE: dict = {}
TITLE_BLOCK_LAYER_KEYWORDS = ("TK", "PUB_TITLE")


def _parse_floor_num_ext(token: str) -> int | None:
    """解析 1–99 层阿拉伯或中文楼层数字（含 首、一..十、十一..十九、二十..九十九）。"""
    if not token:
        return None
    if token in CN_NUM_MAP:
        return CN_NUM_MAP[token]
    if token.isdigit():
        val = int(token)
        if 1 <= val <= 99:
            return val
        return None
    if token.startswith("十"):
        ones = CN_NUM_MAP.get(token[1:])
        if ones is not None and 1 <= ones <= 9:
            return 10 + ones
        return None
    if "十" in token:
        parts = token.split("十", 1)
        tens = CN_NUM_MAP.get(parts[0])
        if tens is None or not (2 <= tens <= 9):
            return None
        if parts[1] == "":
            return tens * 10
        ones = CN_NUM_MAP.get(parts[1])
        if ones is not None and 1 <= ones <= 9:
            return tens * 10 + ones
        return None
    return None


def _parse_floor_num(token: str) -> int | None:
    return _parse_floor_num_ext(token)


def _storey_sort_key(storey_id: str) -> int:
    if storey_id.startswith("B") and storey_id[1:].isdigit():
        return -int(storey_id[1:])
    if storey_id.startswith("F") and storey_id[1:].isdigit():
        return int(storey_id[1:])
    if storey_id == "M1":
        return 90
    if storey_id == "RF":
        return 99
    return 50


def _match_floor_plan_title_core(s: str, display_title: str) -> dict | None:
    m_bare = BARE_BASEMENT_PLAN_RE.match(s)
    if m_bare:
        return {
            "view_id": "B1",
            "storey_ids": ["B1"],
            "storey_name": "地下室",
            "title_text": display_title,
            "is_roof": False,
        }

    m_base = BASEMENT_PLAN_RE.match(s)
    if m_base:
        n = _parse_floor_num(m_base.group(1))
        if n is not None:
            sid = f"B{n}"
            cn_name = f"负{m_base.group(1)}层" if not m_base.group(1).isdigit() else f"负{n}层"
            return {
                "view_id": sid,
                "storey_ids": [sid],
                "storey_name": cn_name,
                "title_text": display_title,
                "is_roof": False,
            }

    if BASEMENT_ROOM_PLAN_RE.match(s):
        return {
            "view_id": "B1",
            "storey_ids": ["B1"],
            "storey_name": "负一层",
            "title_text": display_title,
            "is_roof": False,
        }

    m_bcode = B_CODE_PLAN_RE.match(s)
    if m_bcode:
        n = int(m_bcode.group(1))
        sid = f"B{n}"
        return {
            "view_id": sid,
            "storey_ids": [sid],
            "storey_name": f"负{n}层",
            "title_text": display_title,
            "is_roof": False,
        }

    m_list = LIST_PLAN_RE.match(s)
    if m_list:
        raw_toks = [t.strip() for t in re.split(r"[、,，]", m_list.group(1)) if t.strip()]
        nums = [_parse_floor_num(t) for t in raw_toks]
        if nums and all(n is not None for n in nums) and len(set(nums)) >= 2:
            uniq_nums = sorted(set(int(n) for n in nums if n is not None))
            sids = [f"F{k}" for k in uniq_nums]
            vid = "-".join(sids)
            return {
                "view_id": vid,
                "storey_ids": sids,
                "storey_name": "、".join(str(k) for k in uniq_nums) + "层",
                "title_text": display_title,
                "is_roof": False,
            }

    m_pair = LAYER_SUFFIX_RANGE_RE.match(s)
    if m_pair:
        n1 = _parse_floor_num_ext(m_pair.group(1))
        n2 = _parse_floor_num_ext(m_pair.group(2))
        if n1 is not None and n2 is not None and n1 < n2:
            sids = [f"F{k}" for k in range(n1, n2 + 1)]
            return {
                "view_id": f"F{n1}-F{n2}",
                "storey_ids": sids,
                "storey_name": f"{m_pair.group(1)}~{m_pair.group(2)}层",
                "title_text": display_title,
                "is_roof": False,
            }

    m_rng = RANGE_PLAN_RE.match(s)
    if m_rng:
        n1 = _parse_floor_num(m_rng.group(1))
        n2 = _parse_floor_num(m_rng.group(2))
        if n1 is not None and n2 is not None and n1 < n2:
            sids = [f"F{k}" for k in range(n1, n2 + 1)]
            vid = f"F{n1}-F{n2}"
            return {
                "view_id": vid,
                "storey_ids": sids,
                "storey_name": f"{m_rng.group(1)}~{m_rng.group(2)}层",
                "title_text": display_title,
                "is_roof": False,
            }

    m_frng = F_RANGE_PLAN_RE.match(s)
    if m_frng:
        n1 = int(m_frng.group(1))
        n2 = int(m_frng.group(2))
        if 1 <= n1 < n2 <= 99:
            sids = [f"F{k}" for k in range(n1, n2 + 1)]
            vid = f"F{n1}-F{n2}"
            return {
                "view_id": vid,
                "storey_ids": sids,
                "storey_name": f"{n1}~{n2}层",
                "title_text": display_title,
                "is_roof": False,
            }

    m_single = SINGLE_PLAN_RE.match(s)
    if m_single:
        n = _parse_floor_num(m_single.group(1))
        if n is not None:
            sid = f"F{n}"
            sname = "首层" if n == 1 else INT_TO_CN.get(n, f"{n}层")
            return {
                "view_id": sid,
                "storey_ids": [sid],
                "storey_name": sname,
                "title_text": display_title,
                "is_roof": False,
            }

    m_fsingle = F_SINGLE_PLAN_RE.match(s)
    if m_fsingle:
        n = int(m_fsingle.group(1) or m_fsingle.group(2))
        if 1 <= n <= 99:
            sid = f"F{n}"
            sname = "首层" if n == 1 else INT_TO_CN.get(n, f"{n}层")
            return {
                "view_id": sid,
                "storey_ids": [sid],
                "storey_name": sname,
                "title_text": display_title,
                "is_roof": False,
            }

    if MECH_PLAN_RE.match(s):
        return {
            "view_id": "M1",
            "storey_ids": ["M1"],
            "storey_name": "机房层",
            "title_text": display_title,
            "is_roof": False,
        }

    if ROOF_PLAN_RE.match(s):
        return {
            "view_id": "RF",
            "storey_ids": ["RF"],
            "storey_name": "屋顶层",
            "title_text": display_title,
            "is_roof": True,
        }

    return None


# ---------------------------------------------------------------------------
# 空白带分区（移植自 cad2revit-mcp engine/regions.py，单位毫米）
# ---------------------------------------------------------------------------

_SHEET_BBOX_CTX: dict = {}
_SHEET_GAP_MIN_MM = 8000.0
_SHEET_MAX_DEPTH = 6
_SHEET_MIN_ITEMS = 12


def _collect_sheet_item_boxes(doc, gap_min: float = _SHEET_GAP_MIN_MM):
    """收集可用于分区的图元包围盒。

    顶层 INSERT 不展开：一个图框块（如 AR_SHEET_01）本身就是一张图纸，
    展开反而会把它内部的构件打散成碎片。
    """
    items: list[dict] = []
    msp = doc.modelspace()
    for ent in msp:
        et = ent.dxftype()
        try:
            if et == "LINE":
                s, e = ent.dxf.start, ent.dxf.end
                box = (float(s.x), float(s.y), float(e.x), float(e.y))
                length = math.hypot(box[2] - box[0], box[3] - box[1])
                kind = "segment"
            elif et in ("LWPOLYLINE", "POLYLINE"):
                pts = [(float(a[0]), float(a[1])) for a in ent.get_points()] if et == "LWPOLYLINE" else [
                    (float(v.dxf.start.x), float(v.dxf.start.y)) for v in ent.vertices
                ]
                if len(pts) < 2:
                    continue
                xs = [q[0] for q in pts]
                ys = [q[1] for q in pts]
                box = (min(xs), min(ys), max(xs), max(ys))
                kind = "polyline"
                length = 0.0
                is_closed = bool(getattr(ent, "closed", False))
            elif et == "INSERT":
                # 用缓存上下文取块尺寸：逐个 extents 会递归展开整块，大图分钟级
                cache = _SHEET_BBOX_CTX.get(id(doc))
                if cache is None:
                    from ezdxf import bbox as _ezbbox

                    cache = _ezbbox.CachedContext(doc)
                    _SHEET_BBOX_CTX[id(doc)] = cache
                ext = cache.extents([ent])
                if not ext.has_data:
                    continue
                mn, mx = ext.min, ext.max
                box = (float(mn[0]), float(mn[1]), float(mx[0]), float(mx[1]))
                kind = "block"
                length = 0.0
            else:
                continue
        except Exception:  # noqa: BLE001
            continue
        box = (min(box[0], box[2]), min(box[1], box[3]), max(box[0], box[2]), max(box[1], box[3]))
        rec = {"box": box, "kind": kind}
        if kind == "segment":
            rec["length"] = length
        elif kind == "polyline":
            rec["closed"] = is_closed
        items.append(rec)
    return items


def _largest_gap_on_axis(boxes, axis: int):
    """返回某轴上最宽空白带 (gap_width, gap_start, gap_end)。"""
    spans = sorted((b[axis], b[axis + 2]) if axis == 0 else (b[1], b[3]) for b in boxes)
    if len(spans) < 2:
        return (0.0, 0.0, 0.0)
    best = (0.0, 0.0, 0.0)
    reach = spans[0][1]
    for lo, hi in spans[1:]:
        if lo - reach > best[0]:
            best = (lo - reach, reach, lo)
        reach = max(reach, hi)
    return best


def _plan_like_group(items) -> bool:
    """一组图元是否像一张平面图（而非图签/图例/详图）。沿用原作者判据。"""
    if len(items) < 6:
        return False
    closed = sum(1 for it in items if it["kind"] == "polyline" and it.get("closed"))
    blocks = sum(1 for it in items if it["kind"] == "block")
    long_lines = sum(1 for it in items if it["kind"] == "segment" and it.get("length", 0.0) >= 1500.0)
    return closed >= 1 or blocks >= 2 or long_lines >= 5


def _split_by_whitespace(items, gap_min: float, depth: int = 0):
    """沿最宽空白带递归切分，仅当两半都像平面图时才切。"""
    if depth >= _SHEET_MAX_DEPTH or len(items) < _SHEET_MIN_ITEMS:
        return [items]
    boxes = [it["box"] for it in items]
    gap_x = _largest_gap_on_axis(boxes, 0)
    gap_y = _largest_gap_on_axis(boxes, 1)
    use_x = gap_x[0] >= gap_y[0]
    gap = gap_x if use_x else gap_y
    if gap[0] < gap_min:
        return [items]
    cut = (gap[1] + gap[2]) / 2.0
    axis = 0 if use_x else 1
    left = [it for it in items if 0.5 * (it["box"][axis] + it["box"][axis + 2]) < cut]
    right = [it for it in items if 0.5 * (it["box"][axis] + it["box"][axis + 2]) >= cut]
    if not _plan_like_group(left) or not _plan_like_group(right):
        return [items]
    return _split_by_whitespace(left, gap_min, depth + 1) + _split_by_whitespace(right, gap_min, depth + 1)


def detect_sheet_regions(doc, gap_min: float = _SHEET_GAP_MIN_MM) -> list[list[float]]:
    """返回几何上独立、且看起来像平面图的区域包围盒列表 [x0,y0,x1,y1]。"""
    items = _collect_sheet_item_boxes(doc, gap_min=gap_min)
    if len(items) < _SHEET_MIN_ITEMS:
        return []
    groups = _split_by_whitespace(items, gap_min)
    out: list[list[float]] = []
    for grp in groups:
        if not grp or not _plan_like_group(grp):
            continue
        xs0 = min(it["box"][0] for it in grp)
        ys0 = min(it["box"][1] for it in grp)
        xs1 = max(it["box"][2] for it in grp)
        ys1 = max(it["box"][3] for it in grp)
        out.append([float(xs0), float(ys0), float(xs1), float(ys1)])
    return out


def parse_floor_plan_title(text: str) -> dict | None:
    """
    将 DXF 中的平面图标题文字解析为规范视图描述。

    支持形态：
    - 地下室：负一层平面图 / 地下一层建筑平面图 / B1平面图 -> B1
    - 地上单层：首层/一层..99层/1F 平面图/建筑平面布置图 -> F1..F99
    - 范围标准层：三~五层平面图 / 11~18层建筑平面图 / 3~5F平面图 -> F3-F5 / F11-F18
    - 机房层：机房层平面图 / 电梯机房层建筑平面图 -> M1 (is_roof=False)
    - 屋顶层：屋顶层/屋面层/屋顶构架层/屋顶/顶层 平面图/建筑平面布置图 -> RF (is_roof=True)
    - 可选楼栋前缀（如 1#楼、A栋、主楼）与尾部括号分区注记（如 (A区)）
    """
    if not text:
        return None
    s = text.replace("\u3000", " ").replace("\r", " ").replace("\n", " ").strip()
    # 去掉尾部可能附带的比例说明（如 "1:100"、"（1:100）"）
    s = re.sub(r"[\s:：]*[\(（]?\s*1\s*[:：]\s*\d+\s*[\)）]?\s*$", "", s).strip()
    s = _LEADING_SHEET_INDEX_RE.sub("", s).strip()
    if not s or len(s) > 36:
        return None
    if any(kw in s for kw in EXCLUDE_TITLE_KEYWORDS):
        return None

    candidates = [s]
    s_no_note = _TRAILING_NOTE_RE.sub("", s).strip()
    if s_no_note and s_no_note != s:
        candidates.append(s_no_note)
    for base in list(candidates):
        stripped = _BUILDING_PREFIX_RE.sub("", base, count=1).strip()
        if stripped and stripped != base and stripped not in candidates:
            candidates.append(stripped)

    # 图号前缀（"01 地下室平面图"、"05 三层-五层平面图"）作为追加候选处理：
    # 必须先试原串，否则 "12层平面图" 的 "12" 会被误当图号剥成 "层平面图"。
    for base in list(candidates):
        unprefixed = re.sub(r"^\d{1,3}\s*(?=[\u4e00-\u9fff])", "", base, count=1).strip()
        if unprefixed and unprefixed != base and unprefixed not in candidates:
            candidates.append(unprefixed)

    for cand in candidates:
        matched = _match_floor_plan_title_core(cand, s)
        if matched is not None:
            return matched

    return None


def _is_grid_layer(layer_name: str) -> bool:
    """兼容旧调用名的内部判定封装。"""
    return is_grid_line_layer(layer_name)


def _text_height(ent) -> float:
    if ent.dxftype() == "TEXT":
        return float(ent.dxf.get("height", 0.0) or 0.0)
    if ent.dxftype() == "MTEXT":
        return float(ent.dxf.get("char_height", 0.0) or 0.0)
    return 0.0


def _block_has_frame_rect(doc, block_name: str, wmin: float, hmin: float, _cache: dict | None = None) -> bool:
    """结构判据: 块内(含一层嵌套)是否存在达到图框尺度、且长宽比合理的闭合矩形多段线。

    用于替代"只认块名关键词"的做法(见 R173)。限制:
      - 只展开一层嵌套, 避免在天正巨图(块定义可达数千个)里递归爆量;
      - 长宽比限定 0.45~2.6, 覆盖 A 系列(√2≈1.41)与横竖两种放法, 排除细长表格框;
      - 点数 4~8, 与"矩形图框"一致。
    """
    if doc is None or not block_name:
        return False
    key = (id(doc), block_name, round(wmin), round(hmin))
    cache = _FRAME_RECT_CACHE
    hit = cache.get(key)
    if hit is not None:
        return hit
    found = False
    try:
        blocks = [doc.blocks.get(block_name)]
        parent = blocks[0]
        if parent is not None:
            for sub in parent:
                if sub.dxftype() == "INSERT":
                    try:
                        blocks.append(doc.blocks.get(sub.dxf.name))
                    except Exception:
                        continue
        for blk in blocks:
            if blk is None:
                continue
            for e in blk:
                if e.dxftype() != "LWPOLYLINE":
                    continue
                try:
                    pts = [(float(q[0]), float(q[1])) for q in e.get_points("xy")]
                    closed = bool(e.closed)
                except Exception:
                    continue
                if len(pts) < 4 or len(pts) > 8:
                    continue
                if not closed:
                    if math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) > 10.0:
                        continue
                xs = [q[0] for q in pts]
                ys = [q[1] for q in pts]
                w, h = max(xs) - min(xs), max(ys) - min(ys)
                if w < wmin or h < hmin:
                    continue
                if w * h < wmin * hmin * 1.2:
                    continue
                ratio = max(w, h) / max(1.0, min(w, h))
                if 0.45 <= ratio <= 2.6:
                    found = True
                    break
            if found:
                break
    except Exception:
        found = False
    cache[key] = found
    return found


def _collect_candidate_frames(
    msp,
    min_frame_w_mm: float,
    min_frame_h_mm: float,
) -> list[tuple[float, float, float, float, str]]:
    """从封闭 LWPOLYLINE 和图框 INSERT 双来源收集并去重候选图框。"""
    raw_frames: list[tuple[float, float, float, float, str]] = []

    # 来源 A：封闭大矩形 LWPOLYLINE（兼容首尾点重合 ≤ 10 mm 的未显式闭合矩形）
    for ent in msp.query("LWPOLYLINE"):
        pts = list(ent.get_points())
        if len(pts) < 4:
            continue
        if not ent.closed:
            p0, pn = pts[0], pts[-1]
            if math.hypot(float(p0[0]) - float(pn[0]), float(p0[1]) - float(pn[1])) > 10.0:
                continue
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        if (x1 - x0) >= min_frame_w_mm and (y1 - y0) >= min_frame_h_mm:
            raw_frames.append((x0, y0, x1, y1, ent.dxf.layer))

    # 来源 B：图框 INSERT。
    # R173: 原来**只按块名/图层名关键词**认领图框(`FRAME_INSERT_KEYWORDS`)。
    # 实测 prelim/005 因此整题 `frames.json` 为空(5 个视图一个框都建不起来, 而 sample 五题最少也有 4 个):
    #   它的 msp 里 LINE/LWPOLYLINE = 0, 全部内容放在 11 个 INSERT 中, 块名 `AR_SHEET_01..08`
    #   —— 不含 图框/TK/FRAME/TLBK/TITLE/A0/A1/A2 任何一个 => 关键词判据 0 命中;
    #   而块定义 `AR_SHEET_01` 内图层 `0` 上就有一条 **84.0 x 59.4 m、4 点、closed=True 的闭合
    #   LWPOLYLINE**, 这正是 A 系列图幅外框(AR_SHEET 是天正/鸿慈"图幅"块的典型命名)。
    # 处置: 保留关键词快速通道, 另加**结构判据**——块内(含一层嵌套)存在达到图框尺度的闭合矩形
    # 多段线即视为图框候选。这与 `dxf_utils.block_has_axis_bubble_geometry` 在 R56 的做法同构:
    # **从命名判据换成结构判据**, 不放宽任何对齐/证据门禁, 只是不再要求制图者用我们认识的块名。
    # R175: **结构判据只在关键词通道一无所获时兜底**, 不与关键词并列。
    # 原因(R174 实测回归): 与关键词并列时, prelim/001 的 frames 从 **5 掉到 3**
    #   (views 来源由 `GRID_CLUSTER_FALLBACK`×4 变成 `INSERT:yct-841-594`×3 + `INSERT:*U7`,
    #    新进来的块图框抢占了原本可用边界, 但它们自己的 align 又没通过)。
    # 改成"零候选才兜底"后: 能正常工作的题(001 等)完全走不到结构判据, 影响面被压到
    # "本来一个候选框都收集不到 => 整题 0 构件"的情形(正是 prelim/005), 只可能变好不会变坏。
    def _push_insert_frames(use_structural: bool) -> None:
        for ent in msp.query("INSERT"):
            nm = ent.dxf.get("name", "")
            ly = ent.dxf.layer
            nm_u, ly_u = nm.upper(), ly.upper()
            by_name = any(kw in nm_u or kw in ly_u or kw in nm or kw in ly
                          for kw in FRAME_INSERT_KEYWORDS)
            if not by_name:
                if not use_structural:
                    continue
                if not _block_has_frame_rect(
                        getattr(ent, "doc", None), nm, min_frame_w_mm, min_frame_h_mm):
                    continue
            try:
                ext = ezbbox.extents([ent], fast=True)
            except Exception:
                continue
            if not ext.has_data:
                continue
            x0, y0 = float(ext.extmin.x), float(ext.extmin.y)
            x1, y1 = float(ext.extmax.x), float(ext.extmax.y)
            if (x1 - x0) >= min_frame_w_mm and (y1 - y0) >= min_frame_h_mm:
                raw_frames.append((x0, y0, x1, y1, f"INSERT:{nm}"))

    _push_insert_frames(False)
    if not raw_frames:
        _push_insert_frames(True)

    # 去重（100 mm 容差）
    unique_frames: list[tuple[float, float, float, float, str]] = []
    for f in raw_frames:
        if not any(
            abs(f[0] - u[0]) < 100.0
            and abs(f[1] - u[1]) < 100.0
            and abs(f[2] - u[2]) < 100.0
            and abs(f[3] - u[3]) < 100.0
            for u in unique_frames
        ):
            unique_frames.append(f)
    return unique_frames


def _dedupe_titles_in_frame(titles_in_frame: list[dict]) -> list[dict]:
    """
    同一图框内若同一 view_id 出现多次（例如图底大标题 + 右下角图签标题），
    仅保留 1 个代表标题：优先排除 TK / PUB_TITLE 图层，其次选字高更大者。
    """
    by_vid: dict[str, dict] = {}
    for t in titles_in_frame:
        vid = t["view_id"]
        ly_u = t["layer"].upper()
        is_tb = any(k in ly_u for k in TITLE_BLOCK_LAYER_KEYWORDS)
        score = (0 if is_tb else 1, round(t["height"], 2))
        prev = by_vid.get(vid)
        if prev is None or score > prev["_score"]:
            item = dict(t)
            item["_score"] = score
            by_vid[vid] = item
    result = list(by_vid.values())
    for item in result:
        item.pop("_score", None)
    return result


def _split_multi_plan_frame(
    frame_bbox: tuple[float, float, float, float],
    titles: list[dict],
) -> list[tuple[tuple[float, float, float, float], dict]] | None:
    """
    将包含 2–3 个楼层平面图的同一图框自动切分为各自子框。
    若标题间距过近（疑似目录表），返回 None。
    """
    k = len(titles)
    for i in range(k):
        for j in range(i + 1, k):
            d = math.hypot(titles[i]["x"] - titles[j]["x"], titles[i]["y"] - titles[j]["y"])
            if d < 8000.0:
                return None

    x0, y0, x1, y1 = frame_bbox
    xs = [t["x"] for t in titles]
    ys = [t["y"] for t in titles]
    if (max(ys) - min(ys)) > (max(xs) - min(xs)):
        # 竖向排列：建筑平面图标题位于对应图形正下方，沿 Y 升序切分
        ordered = sorted(titles, key=lambda t: t["y"])
        sub_views: list[tuple[tuple[float, float, float, float], dict]] = []
        for i, t in enumerate(ordered):
            sy0 = y0 if i == 0 else (t["y"] - 2000.0)
            sy1 = y1 if i == k - 1 else (ordered[i + 1]["y"] - 2000.0)
            if sy1 > sy0 + 3000.0:
                sub_views.append(((x0, sy0, x1, sy1), t))
        return sub_views
    else:
        # 横向排列：在相邻标题 X 中点切分
        ordered = sorted(titles, key=lambda t: t["x"])
        sub_views = []
        for i, t in enumerate(ordered):
            sx0 = x0 if i == 0 else 0.5 * (ordered[i - 1]["x"] + t["x"])
            sx1 = x1 if i == k - 1 else 0.5 * (t["x"] + ordered[i + 1]["x"])
            if sx1 > sx0 + 3000.0:
                sub_views.append(((sx0, y0, sx1, y1), t))
        return sub_views


def _attrib_anchor_xy(att) -> tuple[float, float]:
    halign = int(att.dxf.get("halign", 0) or 0)
    valign = int(att.dxf.get("valign", 0) or 0)
    if (halign != 0 or valign != 0) and att.dxf.hasattr("align_point"):
        ap = att.dxf.align_point
        return (float(ap.x), float(ap.y))
    if att.dxf.hasattr("insert"):
        ins = att.dxf.insert
        return (float(ins.x), float(ins.y))
    return (0.0, 0.0)


def _detect_views_by_grid_clusters(
    grid_midpoints: list[tuple[float, float]],
    grid_circles: list[tuple[float, float]],
    titles: list[dict],
    excl_hits: list[dict],
    discipline: str,
    min_grid_lines: int,
    radius_mm: float = 12000.0,
) -> dict[str, dict]:
    """无图框裸排版兜底：对轴网图元做空间连通分量聚类，再向周边匹配平面图标题。"""
    pts: list[tuple[float, float, int]] = [
        (x, y, 0) for x, y in grid_midpoints
    ] + [
        (x, y, 1) for x, y in grid_circles
    ]
    if len(pts) < min_grid_lines:
        return {}

    cell = radius_mm
    r2 = radius_mm * radius_mm
    grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, (x, y, _) in enumerate(pts):
        grid[(int(x // cell), int(y // cell))].append(idx)

    visited = [False] * len(pts)
    clusters: list[dict] = []
    for start in range(len(pts)):
        if visited[start]:
            continue
        visited[start] = True
        queue = deque([start])
        cluster: list[int] = []
        while queue:
            cur = queue.popleft()
            cluster.append(cur)
            cx, cy, _ = pts[cur]
            bx, by = int(cx // cell), int(cy // cell)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for nb in grid.get((bx + dx, by + dy), ()):
                        if visited[nb]:
                            continue
                        nx, ny, _ = pts[nb]
                        if (nx - cx) ** 2 + (ny - cy) ** 2 <= r2:
                            visited[nb] = True
                            queue.append(nb)

        if len(cluster) < min_grid_lines:
            continue
        cxs = [pts[i][0] for i in cluster]
        cys = [pts[i][1] for i in cluster]
        clusters.append({
            "raw_box": (min(cxs), min(cys), max(cxs), max(cys)),
            "box": (min(cxs) - 6000.0, min(cys) - 10000.0, max(cxs) + 6000.0, max(cys) + 6000.0),
        })

    def _dist_to_box(px: float, py: float, b: tuple[float, float, float, float]) -> float:
        dx = max(b[0] - px, 0.0, px - b[2])
        dy = max(b[1] - py, 0.0, py - b[3])
        return math.hypot(dx, dy)

    best_by_view: dict[str, dict] = {}
    for ci, cinfo in enumerate(clusters):
        rx0, ry0, rx1, ry1 = cinfo["raw_box"]
        sx0, sy0, sx1, sy1 = cinfo["box"]

        if excl_hits and any(sx0 <= h["x"] <= sx1 and sy0 <= h["y"] <= sy1 for h in excl_hits):
            continue
        inside_raw = [t for t in titles if sx0 <= t["x"] <= sx1 and sy0 <= t["y"] <= sy1]
        if not inside_raw:
            # 兜底：无图框排版常把图号标题置于轴网外左上角（约 10–25 m）
            ext_cands: list[tuple[float, dict]] = []
            for t in titles:
                tx, ty = t["x"], t["y"]
                if not (rx0 - 20000.0 <= tx <= rx1 + 10000.0 and ry0 - 18000.0 <= ty <= ry1 + 26000.0):
                    continue
                d_self = _dist_to_box(tx, ty, cinfo["raw_box"])
                if any(
                    oi != ci and _dist_to_box(tx, ty, other["raw_box"]) + 1000.0 < d_self
                    for oi, other in enumerate(clusters)
                ):
                    continue
                ext_cands.append((d_self, t))
            if ext_cands:
                ext_cands.sort(key=lambda pair: pair[0])
                inside_raw = [ext_cands[0][1]]
        if not inside_raw:
            continue
        deduped = _dedupe_titles_in_frame(inside_raw)
        # 与图框主路径同口径（本文件 L824 那条已验证的判据）：区分「目录页」与「多平面共框」
        # 的依据是**轴网证据密度**，不是标题个数。这条 fallback 上一轮漏改，后果实测在 010：
        # 建筑图正 Y 区那一簇并排了 >=4 个楼层平面、轴网密集（_010_bbox.py 实测该簇
        # longV=19 / longH=7、含 7 个轴号气泡），却因裸 `>=4` 被整簇丢弃；
        # 剩下的负 Y 区杂线簇反而成框 → 010 三个视图框内轴号气泡全为 0、轴线全空。
        g_in = sum(1 for gx, gy in grid_midpoints if sx0 <= gx <= sx1 and sy0 <= gy <= sy1)
        c_in = sum(1 for cx, cy in grid_circles if sx0 <= cx <= sx1 and sy0 <= cy <= sy1)
        if len(deduped) >= 4 and (g_in + c_in) < max(8, 2 * len(deduped)):
            continue

        if len(deduped) == 1:
            candidates = [((sx0, sy0, sx1, sy1), deduped[0], False)]
        else:
            split = _split_multi_plan_frame((sx0, sy0, sx1, sy1), deduped)
            if not split:
                continue
            candidates = [(sb, t, True) for sb, t in split]

        for (vx0, vy0, vx1, vy1), t_info, is_split in candidates:
            g_lines = sum(1 for gx, gy in grid_midpoints if vx0 <= gx <= vx1 and vy0 <= gy <= vy1)
            g_circles = sum(1 for cx, cy in grid_circles if vx0 <= cx <= vx1 and vy0 <= cy <= vy1)
            g_total = g_lines + g_circles
            if g_total < min_grid_lines:
                continue
            vid = t_info["view_id"]
            area = (vx1 - vx0) * (vy1 - vy0)
            cand = {
                "view_id": vid,
                "storey_ids": list(t_info["storey_ids"]),
                "storey_name": t_info["storey_name"],
                "discipline": discipline,
                "title_text": t_info["title_text"],
                "is_roof": bool(t_info["is_roof"]),
                "frame_layer": "GRID_CLUSTER_FALLBACK#split" if is_split else "GRID_CLUSTER_FALLBACK",
                "bbox_mm": [round(vx0, 3), round(vy0, 3), round(vx1, 3), round(vy1, 3)],
                "width_mm": round(vx1 - vx0, 1),
                "height_mm": round(vy1 - vy0, 1),
                "grid_line_count": g_lines,
                "grid_circle_count": g_circles,
                "_g_total": g_total,
                "_area": area,
                "_split": 1 if is_split else 0,
            }
            prev = best_by_view.get(vid)
            key_new = (cand["_g_total"], -cand["_split"], cand["_area"])
            if prev is None or key_new > (prev["_g_total"], -prev["_split"], prev["_area"]):
                best_by_view[vid] = cand

    return best_by_view


def _filter_outer_wrapper_frames(
    unique_frames: list[tuple[float, float, float, float, str]],
    titles: list[dict],
) -> list[tuple[float, float, float, float, str]]:
    """
    剔除包住多张独立带标题图框的“整套图纸外包大框”（如 0 图层整图总边界）。

    判定准则：若某外框严格包含 ≥2 个互不重叠（重叠面积 / 较小框面积 < 0.10）、
    且各自含至少一个已识别楼层平面图标题的较小候选图框，则视为套图外包框而非单张图框，
    予以剔除，防止按标题切分时吞噬下游无标题图幅（立面/剖面/详图）。
    嵌套的单一内边距框因重叠比 ≈ 1.0，不会被误计为两个独立图框；真正的多平面共框
    若各子平面无各自独立带标题图框，同样不受影响。
    """
    if len(unique_frames) < 3 or not titles:
        return unique_frames

    def _area(f: tuple[float, float, float, float, str]) -> float:
        return max(0.0, f[2] - f[0]) * max(0.0, f[3] - f[1])

    def _overlap_ratio(a: tuple[float, float, float, float, str], b: tuple[float, float, float, float, str]) -> float:
        ix = min(a[2], b[2]) - max(a[0], b[0])
        iy = min(a[3], b[3]) - max(a[1], b[1])
        if ix <= 0.0 or iy <= 0.0:
            return 0.0
        denom = min(_area(a), _area(b))
        return (ix * iy / denom) if denom > 0.0 else 0.0

    titled_flags = [
        any(x0 <= t["x"] <= x1 and y0 <= t["y"] <= y1 for t in titles)
        for x0, y0, x1, y1, _ in unique_frames
    ]
    areas = [_area(f) for f in unique_frames]
    kept: list[tuple[float, float, float, float, str]] = []
    tol = 100.0
    for i, f in enumerate(unique_frames):
        fx0, fy0, fx1, fy1, _ = f
        f_area = areas[i]
        enclosed = [
            j
            for j, g in enumerate(unique_frames)
            if j != i
            and titled_flags[j]
            and areas[j] < 0.75 * f_area
            and (fx0 - tol <= g[0] and g[2] <= fx1 + tol and fy0 - tol <= g[1] and g[3] <= fy1 + tol)
        ]
        if len(enclosed) >= 2:
            # 贪心统计互不重叠（< 10%）的独立带标题子图框个数
            enclosed.sort(key=lambda idx: areas[idx], reverse=True)
            disjoint: list[tuple[float, float, float, float, str]] = []
            for j in enclosed:
                cand = unique_frames[j]
                if all(_overlap_ratio(cand, picked) < 0.10 for picked in disjoint):
                    disjoint.append(cand)
                    if len(disjoint) >= 2:
                        break
            if len(disjoint) >= 2:
                continue
        kept.append(f)
    return kept or unique_frames


def detect_floor_plan_views(
    doc,
    discipline: str = "arch",
    min_frame_w_mm: float = 15000.0,
    min_frame_h_mm: float = 10000.0,
    min_grid_lines: int = 4,
    exclusion_keywords: list[str] | None = None,
    excluded_out: list[dict] | None = None,
) -> list[dict]:
    """
    自动切分 DXF 模型空间中的各楼层平面图视图边界。

    返回：
        按楼层顺序排列的视图列表，每项含：
        view_id, storey_ids, storey_name, discipline, title_text, is_roof,
        frame_layer, bbox_mm, width_mm, height_mm, grid_line_count, grid_circle_count。
    """
    msp = doc.modelspace()

    # 1. 双来源提取候选图框
    unique_frames = _collect_candidate_frames(msp, min_frame_w_mm, min_frame_h_mm)

    # 2. 收集全部楼层平面图标题文本（含图签 INSERT.attribs）及排除关键词命中的图内短标题
    excl_kws = [str(k).strip() for k in (exclusion_keywords or []) if str(k).strip()]
    titles: list[dict] = []
    seen_titles: set[tuple[str, float, float]] = set()
    excl_hits: list[dict] = []

    def _record_title_text(txt: str, tx: float, ty: float, layer: str, height: float) -> None:
        if excl_kws and txt and len(txt) <= 32:
            matched_kw = next((kw for kw in excl_kws if kw in txt), None)
            if (
                matched_kw is not None
                and any(tag in txt for tag in ("平面", "详图", "大样", "布置图", "工艺图"))
                and not any(sk in txt for sk in ("说明", "接至", "排至", "参见", "详见"))
            ):
                excl_hits.append({"text": txt, "keyword": matched_kw, "x": tx, "y": ty})
        parsed = parse_floor_plan_title(txt)
        if parsed is None:
            return
        dedupe_key = (parsed["view_id"], round(tx, 1), round(ty, 1))
        if dedupe_key in seen_titles:
            return
        seen_titles.add(dedupe_key)
        titles.append({
            **parsed,
            "x": tx,
            "y": ty,
            "layer": layer,
            "height": height,
        })

    for ent in msp.query("TEXT MTEXT"):
        txt = get_text_content(ent)
        tx, ty = get_text_anchor_xy(ent)
        _record_title_text(txt, tx, ty, ent.dxf.layer, _text_height(ent))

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
            _record_title_text(txt, tx, ty, att.dxf.layer, ht)

    # 3. 展开轴网块后收集长轴线中点与轴号圆心
    grid_midpoints: list[tuple[float, float]] = []
    grid_circles: list[tuple[float, float]] = []
    for ent in iter_grid_entities(doc):
        et = ent.dxftype()
        ly = ent.dxf.layer
        if et == "LINE" and is_grid_line_layer(ly):
            s, t = ent.dxf.start, ent.dxf.end
            length = math.hypot(t.x - s.x, t.y - s.y)
            if length >= 2000.0:
                grid_midpoints.append(((s.x + t.x) * 0.5, (s.y + t.y) * 0.5))
        elif et == "CIRCLE" and is_grid_bubble_layer(ly):
            r = float(ent.dxf.radius)
            if 120.0 <= r <= 1500.0:
                c = ent.dxf.center
                grid_circles.append((float(c.x), float(c.y)))
        elif et == "INSERT" and getattr(ent, "attribs", None):
            bname = str(ent.dxf.get("name", "") or "").upper()
            if is_grid_bubble_layer(ly) or "AXIS" in bname or "GRID" in bname or "轴" in str(ent.dxf.get("name", "")):
                p = ent.dxf.insert
                grid_circles.append((float(p.x), float(p.y)))

    # 4. 剔除整套图纸外包大框，再筛选并切分图框，每个 view_id 选轴网特征最丰富的子框
    unique_frames = _filter_outer_wrapper_frames(unique_frames, titles)
    best_by_view: dict[str, dict] = {}
    for x0, y0, x1, y1, layer in unique_frames:
        frame_excl = [h for h in excl_hits if x0 <= h["x"] <= x1 and y0 <= h["y"] <= y1] if excl_kws else []
        if frame_excl:
            if excluded_out is not None:
                excluded_out.append({
                    "element_id": None,
                    "category": "arch_view",
                    "storey_id": "EXCLUDED",
                    "reason_code": "excluded_by_spec",
                    "evidence_summary": {
                        "titles": [h["text"] for h in frame_excl[:3]],
                        "matched_keyword": frame_excl[0]["keyword"],
                        "bbox_mm": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                    },
                })
            continue
        inside_raw = [t for t in titles if x0 <= t["x"] <= x1 and y0 <= t["y"] <= y1]
        if not inside_raw:
            continue
        deduped = _dedupe_titles_in_frame(inside_raw)
        # 目录页与"多平面共框"的区分依据是轴网证据密度，而不是标题个数：
        # 真目录页只列图名，框内几乎不存在轴线/轴号；而一张大图纸上并排多个楼层
        # 平面时，框内轴网密集，应按标题切分为多个视图，不能整框丢弃。
        g_in = sum(1 for gx, gy in grid_midpoints if x0 <= gx <= x1 and y0 <= gy <= y1)
        c_in = sum(1 for cx, cy in grid_circles if x0 <= cx <= x1 and y0 <= cy <= y1)
        if len(deduped) >= 4 and (g_in + c_in) < max(8, 2 * len(deduped)):
            continue

        if len(deduped) == 1:
            candidates = [((x0, y0, x1, y1), deduped[0], False)]
        else:
            split = _split_multi_plan_frame((x0, y0, x1, y1), deduped)
            if not split:
                continue
            candidates = [(sb, t, True) for sb, t in split]

        frame_cands: list[dict] = []
        for (sx0, sy0, sx1, sy1), t_info, is_split in candidates:
            g_lines = sum(1 for gx, gy in grid_midpoints if sx0 <= gx <= sx1 and sy0 <= gy <= sy1)
            g_circles = sum(1 for cx, cy in grid_circles if sx0 <= cx <= sx1 and sy0 <= cy <= sy1)
            g_total = g_lines + g_circles
            if g_total < min_grid_lines:
                continue

            vid = t_info["view_id"]
            area = (sx1 - sx0) * (sy1 - sy0)
            frame_cands.append({
                "view_id": vid,
                "storey_ids": list(t_info["storey_ids"]),
                "storey_name": t_info["storey_name"],
                "discipline": discipline,
                "title_text": t_info["title_text"],
                "is_roof": bool(t_info["is_roof"]),
                "frame_layer": f"{layer}#split" if is_split else layer,
                "bbox_mm": [round(sx0, 3), round(sy0, 3), round(sx1, 3), round(sy1, 3)],
                "width_mm": round(sx1 - sx0, 1),
                "height_mm": round(sy1 - sy0, 1),
                "grid_line_count": g_lines,
                "grid_circle_count": g_circles,
                "_g_total": g_total,
                "_area": area,
                "_split": 1 if is_split else 0,
            })

        # 多标题共框（>=4）若拆出的子框普遍狭长或轴网稀疏，属于目录页/图例表误命中，整框剔除
        if len(deduped) >= 4 and frame_cands:
            g_vals = sorted(c["_g_total"] for c in frame_cands)
            median_g = g_vals[len(g_vals) // 2]
            min_span = min(min(c["width_mm"], c["height_mm"]) for c in frame_cands)
            if median_g < 25 or min_span < 10000.0:
                continue

        for cand in frame_cands:
            vid = cand["view_id"]
            prev = best_by_view.get(vid)
            # R162: 择优键把"未经切分的完整图框"提到第一优先, 再比轴网特征数。
            # 原键 ( _g_total, -_split, _area ) 有个必现后果: 图层 0 上那个 163x947 m 的
            # **底图外包络**经 _split_multi_plan_frame 切出的子块, 因为吃下了同列多张图纸
            # (立面/剖面/节点详图)的内容, 轴网特征数天然远高于真图框, 于是永远顶掉真图框。
            # 实测(005): 六个楼层标题**各自都被一个 84x42 和一个 80x40 的真图框完整包住**
            # (tools/_title_in_frame.py), 但只有 RF 被容器切出的 163x409 m 子块抢走
            # (frame_layer="0#split"), 导致其轴号/轴线聚类混入其他图幅 -> alignment gate
            # 报 det=-1.000 拒建框 -> 005 屋顶层 slab(7.4%)/wall(6.0%)/railing(1004 段)全丢。
            # 图框是制图者亲手画的边界, 切分只是无框时的猜测, 因此"有真框就用真框"在工程上成立。
            # 该改动**不动候选集**(与 R158 删容器不同), 只影响"同一 view_id 同时有真框与切分子块"
            # 的竞争; det/残差/P07/证据门禁一条都不碰。
            key_new = (0 if cand["_split"] else 1, cand["_g_total"], cand["_area"])
            key_prev = (0 if prev["_split"] else 1, prev["_g_total"], prev["_area"]) if prev else None
            if key_prev is None or key_new > key_prev:
                best_by_view[vid] = cand

    # 5. 无图框兜底：仅在图框法零命中时启用轴网空间聚类分幅
    if not best_by_view:
        best_by_view = _detect_views_by_grid_clusters(
            grid_midpoints=grid_midpoints,
            grid_circles=grid_circles,
            titles=titles,
            excl_hits=excl_hits,
            discipline=discipline,
            min_grid_lines=min_grid_lines,
        )

    result = sorted(
        best_by_view.values(),
        key=lambda v: (_storey_sort_key(v["storey_ids"][0]), v["view_id"]),
    )

    # 5. 回退：图纸未画标准图框（初赛部分图纸只有轴网与图名，没有封闭图框多段线）
    #    此时按"图名栅格 + 轴网点分布"自建视图边界，而不是让整题视图数归零。
    covered_storeys: set[str] = set()
    for _v in best_by_view.values():
        covered_storeys.update(_v["storey_ids"])
    missing = [
        t for t in _dedupe_titles_in_frame(titles)
        if t["view_id"] not in best_by_view
        and not all(sid in covered_storeys for sid in t["storey_ids"])
    ]
    grid_pts = grid_midpoints + grid_circles
    if missing and len(grid_pts) >= min_grid_lines:
        gx_lo = min(a for a, _ in grid_pts)
        gx_hi = max(a for a, _ in grid_pts)
        gy_lo = min(b for _, b in grid_pts)
        gy_hi = max(b for _, b in grid_pts)

        # 图名排布主轴：跨度更大的一维即多张平面图的排列方向
        along_y = (max(t["y"] for t in missing) - min(t["y"] for t in missing)) >= (
            max(t["x"] for t in missing) - min(t["x"] for t in missing)
        )
        ordered = sorted(missing, key=lambda t: t["y"] if along_y else t["x"])
        MARGIN = 3000.0

        CLUSTER_GAP = 9000.0  # 相邻轴网簇之间的典型空白（mm）

        def _anchored_cluster(coords, anchor):
            """把一维坐标按间隙切簇，返回包含离 anchor 最近点的那一簇范围。"""
            if not coords:
                return None
            vals = sorted(coords)
            groups = [[vals[0]]]
            for v in vals[1:]:
                if v - groups[-1][-1] <= CLUSTER_GAP:
                    groups[-1].append(v)
                else:
                    groups.append([v])
            best_g = min(groups, key=lambda g: min(abs(c - anchor) for c in g))
            return best_g[0], best_g[-1]

        for idx, t in enumerate(ordered):
            ck = "y" if along_y else "x"
            cc = "x" if along_y else "y"
            c_t, c_o = float(t[ck]), float(t[cc])

            # 主方向切线：相邻图名的中点；无邻居一侧退回轴网总范围
            lo = (ordered[idx - 1][ck] + c_t) / 2.0 if idx > 0 else (gy_lo if along_y else gx_lo)
            hi = (c_t + ordered[idx + 1][ck]) / 2.0 if idx + 1 < len(ordered) else (
                gy_hi if along_y else gx_hi
            )

            main_of = (lambda a, b: b) if along_y else (lambda a, b: a)
            cross_of = (lambda a, b: a) if along_y else (lambda a, b: b)

            half = 60000.0
            near = [
                (main_of(a, b), cross_of(a, b))
                for a, b in grid_pts
                if abs(cross_of(a, b) - c_o) <= half
            ]
            if len(near) < min_grid_lines:
                continue

            # 图样在标题哪一舷：比较两侧轴网证据量
            n_lo = sum(1 for m, _ in near if lo <= m <= c_t)
            n_hi = sum(1 for m, _ in near if c_t <= m <= hi)
            if n_hi >= n_lo:
                m_lo, m_hi = c_t, hi
            else:
                m_lo, m_hi = lo, c_t

            band = [m for m, _ in near if m_lo <= m <= m_hi]
            if len(band) < min_grid_lines:
                continue
            got = _anchored_cluster(band, c_t)
            if got is None:
                continue
            m0, m1 = got

            band_c = [
                cr for m, cr in near if m0 - MARGIN <= m <= m1 + MARGIN
            ]
            if len(band_c) < min_grid_lines:
                continue
            got_c = _anchored_cluster(band_c, c_o)
            if got_c is None:
                continue
            c0, c1 = got_c

            if along_y:
                sy0, sy1 = m0 - MARGIN, m1 + MARGIN
                sx0, sx1 = c0 - MARGIN, c1 + MARGIN
            else:
                sx0, sx1 = m0 - MARGIN, m1 + MARGIN
                sy0, sy1 = c0 - MARGIN, c1 + MARGIN

            # 图幅合理性：单张平面图不会超过 200m 见方，超限说明簇跨了图
            if (sx1 - sx0) > 200000.0 or (sy1 - sy0) > 200000.0:
                continue
            sx0, sx1 = max(gx_lo, sx0), min(gx_hi, sx1)
            sy0, sy1 = max(gy_lo, sy0), min(gy_hi, sy1)
            if sx1 <= sx0 or sy1 <= sy0:
                continue

            g_lines = sum(1 for a, b in grid_midpoints if sx0 <= a <= sx1 and sy0 <= b <= sy1)
            g_circles = sum(1 for a, b in grid_circles if sx0 <= a <= sx1 and sy0 <= b <= sy1)
            g_total = g_lines + g_circles
            if g_total < min_grid_lines:
                continue

            cand = {
                "view_id": t["view_id"],
                "storey_ids": list(t["storey_ids"]),
                "storey_name": t["storey_name"],
                "discipline": discipline,
                "title_text": t["title_text"],
                "is_roof": bool(t["is_roof"]),
                "frame_layer": "inferred#no-frame",
                "bbox_mm": [round(sx0, 3), round(sy0, 3), round(sx1, 3), round(sy1, 3)],
                "width_mm": round(sx1 - sx0, 1),
                "height_mm": round(sy1 - sy0, 1),
                "grid_line_count": g_lines,
                "grid_circle_count": g_circles,
                "_g_total": g_total,
                "_area": (sx1 - sx0) * (sy1 - sy0),
                "_split": 1,
            }
            prev = best_by_view.get(t["view_id"])
            if prev is None or cand["_g_total"] > prev["_g_total"]:
                best_by_view[t["view_id"]] = cand
    # 6. 整幅楼层封装块兜底：当主流程仅拿到无长轴线的局部兜底视图（如整栋各层平面均封装在
    #    独立命名 INSERT 块内，且 modelspace 直属墙/轴图元多为局部详图）时，按封装块直接提取楼层视图。
    need_wrapper_check = (not best_by_view) or all(
        str(v.get("frame_layer", "")).startswith(("GRID_CLUSTER_FALLBACK", "inferred#"))
        and int(v.get("grid_line_count", 0)) == 0
        for v in best_by_view.values()
    )
    if need_wrapper_check:
        wrapper_views = _detect_views_from_wrapper_blocks(
            doc=doc,
            discipline=discipline,
            min_grid_lines=min_grid_lines,
        )
        if len(wrapper_views) >= 2:
            best_by_view = wrapper_views

    result = sorted(
        best_by_view.values(),
        key=lambda v: (_storey_sort_key(v["storey_ids"][0]), v["view_id"]),
    )

    for item in result:
        item.pop("_g_total", None)
        item.pop("_area", None)
        item.pop("_split", None)
    return result


_WRAPPER_SKIP_TOKENS = (
    "TK", "FRAME", "TITLE", "TLBK", "A0", "A1", "A2", "A3", "WIN", "DOR", "DOOR",
    "CURT", "FURN", "SAN", "LVTRY", "GRID", "AXIS", "AXISO", "ARCHTICK", "DIM", "说明", "目录", "图框",
)
_CN_NUM_ONLY_RE = re.compile(r"^[一二三四五六七八九十首\d]{1,2}$")


def _detect_views_from_wrapper_blocks(
    doc,
    discipline: str = "arch",
    min_grid_lines: int = 4,
) -> dict[str, dict]:
    """识别整幅楼层平面被封装在顶层 INSERT 图块中的图纸（如 prelim 010）。"""
    msp = doc.modelspace()
    best_by_view: dict[str, dict] = {}
    seen_blocks: set[str] = set()

    for ins in msp.query("INSERT"):
        bname = str(ins.dxf.get("name", "") or "")
        if not bname or bname.startswith("*") or bname in seen_blocks:
            continue
        nu = bname.upper()
        if any(tok in nu for tok in _WRAPPER_SKIP_TOKENS):
            continue
        sx = abs(float(ins.dxf.get("xscale", 1.0) or 1.0))
        sy = abs(float(ins.dxf.get("yscale", 1.0) or 1.0))
        if not (0.8 <= sx <= 1.25 and 0.8 <= sy <= 1.25):
            continue
        try:
            blk = doc.blocks.get(bname)
        except Exception:
            continue
        if blk is None or len(blk) < 200:
            continue

        # 收集块内文本、墙/屋面与轴网证据
        raw_texts: list[tuple[str, float, float, str, float]] = []
        has_wall_or_roof = False
        g_lines_long = 0
        g_bubbles = 0
        local_xs: list[float] = []
        local_ys: list[float] = []
        axis_xs: list[float] = []
        axis_ys: list[float] = []

        for ent in blk:
            et = ent.dxftype()
            ly = str(ent.dxf.get("layer", "") or "")
            lu = ly.upper()
            if not has_wall_or_roof and (
                "WALL" in lu or "墙" in ly or "屋面" in ly or "ROOF" in lu
            ):
                has_wall_or_roof = True
            if et in ("TEXT", "MTEXT"):
                txt = get_text_content(ent)
                if txt:
                    tx, ty = get_text_anchor_xy(ent)
                    raw_texts.append((txt, tx, ty, ly, _text_height(ent)))
            elif et == "LINE":
                s, t = ent.dxf.start, ent.dxf.end
                if is_grid_line_layer(ly):
                    if math.hypot(t.x - s.x, t.y - s.y) >= 2000.0:
                        g_lines_long += 1
                    local_xs.extend((float(s.x), float(t.x)))
                    local_ys.extend((float(s.y), float(t.y)))
                elif "WALL" in lu or "墙" in ly or "屋面" in ly or "STAIR" in lu or "梯" in ly:
                    local_xs.extend((float(s.x), float(t.x)))
                    local_ys.extend((float(s.y), float(t.y)))
            elif et == "LWPOLYLINE" and (
                "WALL" in lu or "墙" in ly or "屋面" in ly or "STAIR" in lu or "梯" in ly
            ):
                for p in ent.get_points():
                    local_xs.append(float(p[0]))
                    local_ys.append(float(p[1]))
            elif et == "INSERT":
                sub_name = str(ent.dxf.get("name", "") or "").upper()
                if is_grid_bubble_layer(ly) or "AXISO" in sub_name or "AXIS" in sub_name or "GRID" in sub_name:
                    p = ent.dxf.insert
                    g_bubbles += 1
                    local_xs.append(float(p.x))
                    local_ys.append(float(p.y))
                    axis_xs.append(float(p.x))
                    axis_ys.append(float(p.y))
            elif et == "CIRCLE" and is_grid_bubble_layer(ly):
                r = float(ent.dxf.radius)
                if 120.0 <= r <= 1500.0:
                    c = ent.dxf.center
                    g_bubbles += 1
                    local_xs.append(float(c.x))
                    local_ys.append(float(c.y))
                    axis_xs.append(float(c.x))
                    axis_ys.append(float(c.y))

        if not has_wall_or_roof or (g_lines_long + g_bubbles) < max(min_grid_lines, 10):
            continue
        if len(local_xs) < 10:
            continue

        # 识别块内楼层平面标题；兼容“四”与“七层平面图”被拆为两个相邻同高 TEXT 的情况
        matched_titles: list[dict] = []
        for idx, (txt, tx, ty, tly, tht) in enumerate(raw_texts):
            parsed = parse_floor_plan_title(txt)
            if parsed is None:
                continue
            if len(parsed["storey_ids"]) == 1 and parsed["storey_ids"][0].startswith("F"):
                # 查找左侧 3000 mm 内同高且仅为数字/中文数字的前缀（如“四”+“七层平面图”）
                best_prefix = None
                best_dx = 3000.0
                for j, (ptxt, ptx, pty, _, _) in enumerate(raw_texts):
                    if j == idx or not _CN_NUM_ONLY_RE.match(ptxt.strip()):
                        continue
                    dx = tx - ptx
                    dy = abs(ty - pty)
                    if 100.0 <= dx <= best_dx and dy <= 500.0:
                        best_dx = dx
                        best_prefix = ptxt.strip()
                if best_prefix:
                    joined = f"{best_prefix}-{txt}"
                    jp = parse_floor_plan_title(joined)
                    if jp is not None and len(jp["storey_ids"]) > 1:
                        parsed = jp
            matched_titles.append({**parsed, "x": tx, "y": ty, "layer": tly, "height": tht})

        if not matched_titles:
            continue
        deduped = _dedupe_titles_in_frame(matched_titles)
        if len(deduped) != 1:
            continue
        t_info = deduped[0]

        # 若封装块内混入了主平面外的局部附表/大样，按轴号点主连通簇收紧边界
        bx0, bx1 = min(local_xs), max(local_xs)
        by0, by1 = min(local_ys), max(local_ys)
        if len(axis_xs) >= 12 and ((bx1 - bx0) > 65000.0 or (by1 - by0) > 65000.0):
            apts = list(zip(axis_xs, axis_ys))
            vis_a = [False] * len(apts)
            best_cl: list[int] = []
            for s_i in range(len(apts)):
                if vis_a[s_i]:
                    continue
                vis_a[s_i] = True
                q_a = deque([s_i])
                cl_a: list[int] = []
                while q_a:
                    cur = q_a.popleft()
                    cl_a.append(cur)
                    cx, cy = apts[cur]
                    for j_i in range(len(apts)):
                        if not vis_a[j_i]:
                            nx, ny = apts[j_i]
                            if (nx - cx) ** 2 + (ny - cy) ** 2 <= 22000.0 ** 2:
                                vis_a[j_i] = True
                                q_a.append(j_i)
                if len(cl_a) > len(best_cl):
                    best_cl = cl_a
            if len(best_cl) >= 10:
                ax_c = [apts[i][0] for i in best_cl]
                ay_c = [apts[i][1] for i in best_cl]
                bx0, bx1 = min(ax_c) - 6000.0, max(ax_c) + 6000.0
                by0, by1 = min(ay_c) - 6000.0, max(ay_c) + 6000.0

        try:
            mat = ins.matrix44()
            corners_local = [
                (bx0, by0, 0.0),
                (bx0, by1, 0.0),
                (bx1, by0, 0.0),
                (bx1, by1, 0.0),
            ]
            corners_world = [mat.transform(c) for c in corners_local]
            wx0 = min(c[0] for c in corners_world) - 2500.0
            wy0 = min(c[1] for c in corners_world) - 2500.0
            wx1 = max(c[0] for c in corners_world) + 2500.0
            wy1 = max(c[1] for c in corners_world) + 2500.0
        except Exception:
            continue

        w, h = wx1 - wx0, wy1 - wy0
        if w < 15000.0 or h < 15000.0 or w > 200000.0 or h > 200000.0:
            continue

        seen_blocks.add(bname)
        vid = t_info["view_id"]
        g_total = g_lines_long + g_bubbles
        cand = {
            "view_id": vid,
            "storey_ids": list(t_info["storey_ids"]),
            "storey_name": t_info["storey_name"],
            "discipline": discipline,
            "title_text": t_info["title_text"],
            "is_roof": bool(t_info["is_roof"]),
            "frame_layer": f"BLOCK_WRAPPER:{bname}",
            "wrapper_block": bname,
            "bbox_mm": [round(wx0, 3), round(wy0, 3), round(wx1, 3), round(wy1, 3)],
            "width_mm": round(w, 1),
            "height_mm": round(h, 1),
            "grid_line_count": g_lines_long,
            "grid_circle_count": g_bubbles,
            "_g_total": g_total,
            "_area": w * h,
            "_split": 0,
        }
        prev = best_by_view.get(vid)
        if prev is None or cand["_g_total"] > prev["_g_total"]:
            best_by_view[vid] = cand

    return best_by_view
