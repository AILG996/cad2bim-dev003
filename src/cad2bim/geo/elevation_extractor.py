# -*- coding: utf-8 -*-
"""
通用立剖面标高自动提取模块（零题号硬编码）。

提取优先级：
1. 若题规 `instruction.md` 已给出足够覆盖各非屋顶楼层的完成面标高表，直接采用；
2. 否则扫描建筑图 `modelspace()` 中的垂直标高列，用 1:1 物理比例自验
   (`|(y - y0) - val_m * 1000| <= 150 mm`) 自动剔除缩放详图与表格杂数字，
   并对多张立面/剖面图的标高做投票共识，映射到平面图解析出的楼层序列。
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from cad2bim.exceptions import InvalidGeometryError
from cad2bim.views.dxf_utils import (
    decode_dxf_escapes,
    get_text_anchor_xy,
    get_text_candidate_points,
    get_text_content,
    is_grid_bubble_layer,
    iter_grid_entities,
)

ELEV_TEXT_RE = re.compile(
    r"^(?:%%[pP]|±|\+)?(-?\d+(?:\.\d{1,3})?)(?:\s*[\(（]([^\)）]{1,12})[\)）])?$"
)
_ELEV_BLOCK_KEYWORDS = ("ELEV", "LEVL", "BG")
_CN_STOREY_NUM = {
    "首": 1, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}
_INLINE_STOREY_ELEV_RE = re.compile(
    r"(地下[一二三四五1-5]层|负[一二三四五1-5]层|B[1-5]|"
    r"屋面层?|屋顶层?|机房层|闷顶层?|首层|"
    r"[一二三四五六七八九十1-9]\d?层|[1-9]\d?F)"
    r"[^0-9\-±]{0,10}?(?:%%[pP]|±|\+)?(-?\d+\.\d{2,3})\s*[mM米]?",
    re.IGNORECASE,
)
_STOREY_LABEL_ONLY_RE = re.compile(
    r"^(地下[一二三四五1-5]层|负[一二三四五1-5]层|B[1-5]|"
    r"屋面层?|屋顶层?|机房层|闷顶层?|首层|"
    r"[一二三四五六七八九十1-9]\d?层|[1-9]\d?F)(?:结构|建筑|板面|楼面|完成面)?(?:标高)?$",
    re.IGNORECASE,
)

INT_TO_CN_STOREY = {
    1: "首层",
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


def _storey_name_from_id(storey_id: str) -> str:
    if storey_id.startswith("B") and storey_id[1:].isdigit():
        return f"负{storey_id[1:]}层"
    if storey_id.startswith("F") and storey_id[1:].isdigit():
        n = int(storey_id[1:])
        return INT_TO_CN_STOREY.get(n, f"{n}层")
    if storey_id == "M1":
        return "机房层"
    if storey_id == "RF":
        return "屋顶层"
    if storey_id.startswith("RF") and storey_id != "RF":
        return "顶层"
    return storey_id


def _storey_sort_key(storey_id: str) -> int:
    if storey_id.startswith("B") and storey_id[1:].isdigit():
        return -int(storey_id[1:])
    if storey_id.startswith("F") and storey_id[1:].isdigit():
        return int(storey_id[1:])
    if storey_id == "M1":
        return 90
    if storey_id == "RF":
        return 99
    if storey_id.startswith("RF"):
        return 100
    return 50


def _collect_axis_circles(doc) -> list[tuple[float, float, float]]:
    circles: list[tuple[float, float, float]] = []
    for ent in iter_grid_entities(doc):
        if ent.dxftype() == "CIRCLE" and is_grid_bubble_layer(ent.dxf.layer):
            r = float(ent.dxf.radius)
            if 120.0 <= r <= 1500.0:
                c = ent.dxf.center
                circles.append((float(c.x), float(c.y), r))
    return circles


def _is_inside_any_circle(
    pts: list[tuple[float, float]],
    circles_by_bucket: dict[tuple[int, int], list[tuple[float, float, float]]],
    bucket_size: float = 2000.0,
) -> bool:
    for px, py in pts:
        bx, by = int(px // bucket_size), int(py // bucket_size)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for cx, cy, r in circles_by_bucket.get((bx + dx, by + dy), ()):
                    if math.hypot(px - cx, py - cy) <= r * 1.15:
                        return True
    return False


def _label_matches_storey(tag: str, storey_id: str) -> bool:
    if not tag:
        return False
    t = tag.upper().replace(" ", "")
    if storey_id == "RF":
        return any(k in t for k in ("屋顶", "屋面", "ROOF", "RF"))
    if storey_id == "M1":
        return "机房" in t
    if storey_id.startswith("F") and storey_id[1:].isdigit():
        n = storey_id[1:]
        return f"{n}F" in t or f"{n}层" in t or (n == "1" and "首层" in t)
    if storey_id.startswith("B") and storey_id[1:].isdigit():
        n = storey_id[1:]
        return f"B{n}" in t or f"负{n}" in t or f"地下{n}" in t
    return False


def _extrapolate_above_sequence(
    candidates: list[dict],
    target_above: list[str],
    min_step_mm: float = 2200.0,
    max_step_mm: float = 6500.0,
) -> list[dict] | None:
    """候选档位少于目标层数时，按中位层高等层高向上外推补齐。

    仅当已有档位从 0 起单调、步长落在合理层高区间时才允许外推，
    否则返回 None 交由上层报错（避免凭空造楼层）。
    """
    need = len(target_above)
    have = sorted({round(float(c["elevation_mm"]), 1) for c in candidates if float(c["elevation_mm"]) >= -1.0})
    if need < 2 or len(have) < 3 or len(have) >= need:
        return None
    steps = [have[i + 1] - have[i] for i in range(len(have) - 1)]
    steps = [s for s in steps if min_step_mm <= s <= max_step_mm]
    if len(steps) < 2:
        return None
    steps_sorted = sorted(steps)
    med = steps_sorted[len(steps_sorted) // 2]
    by_val = {round(float(c["elevation_mm"]), 1): c for c in candidates}
    out: list[dict] = []
    cur = have[0]
    for i in range(need):
        if i < len(have) and have[i] is not None:
            val = have[i]
        else:
            cur = (out[-1]["elevation_mm"] if out else 0.0) + med
            val = round(cur, 1)
        base = by_val.get(val) or by_val.get(min(by_val, key=lambda k: abs(k - val)))
        entry = dict(base) if base else {"elevation_mm": val, "votes": 0, "tags": [], "is_core": False}
        entry["elevation_mm"] = val
        if val not in by_val:
            entry["extrapolated"] = True
            entry["extrapolated_step_mm"] = med
        out.append(entry)
    return out


def _select_above_ground_sequence(
    candidates: list[dict],
    target_storeys: list[str],
    min_step_mm: float = 2400.0,
    max_step_mm: float = 6500.0,
) -> list[dict]:
    """
    从已投票的地上标高候选中（含 F1=0.0），为 target_storeys（如 [F1..F5, RF]）
    挑选满足相邻层高 [min_step_mm, max_step_mm] 且投票支持最高的单调递增序列。
    """
    need = len(target_storeys)
    zero_cand = next((c for c in candidates if abs(c["elevation_mm"]) < 1.0), None)
    if zero_cand is None:
        zero_cand = {"elevation_mm": 0.0, "votes": 0, "tags": [], "is_core": True}
    positives = sorted(
        [c for c in candidates if c["elevation_mm"] >= min_step_mm],
        key=lambda c: c["elevation_mm"],
    )

    if need == 1:
        return [zero_cand]

    # 动态规划：dp[step_idx][cand_idx] = (score_tuple, prev_cand_idx)
    # 评分优先级：核心1:1一致数 > 标签匹配数 > 总票数 > 偏爱标准层高(3.0–4.5m)与较低顶标高(避开女儿墙/机房顶)
    n_pos = len(positives)
    need_pos = need - 1
    if n_pos < need_pos:
        return []

    def _edge_bonus(step_mm: float, sid: str) -> float:
        if 2800.0 <= step_mm <= 5200.0:
            return 1.0
        if min_step_mm <= step_mm <= max_step_mm:
            return 0.4
        return -10.0

    def _node_score(cand: dict, sid: str) -> tuple[int, int, int, int, float]:
        tag_hit = 1 if any(_label_matches_storey(tg, sid) for tg in cand["tags"]) else 0
        core_hit = 1 if cand["is_core"] else 0
        return (core_hit, tag_hit, cand["votes"], 0, -cand["elevation_mm"])

    # dp[k][j] = (total_core, total_tag, total_votes, total_edge_bonus_int, neg_top_elev), prev_j
    dp: list[dict[int, tuple[tuple[int, int, int, int, float], int | None]]] = [{} for _ in range(need_pos)]
    sid1 = target_storeys[1]
    for j, c in enumerate(positives):
        step = c["elevation_mm"] - zero_cand["elevation_mm"]
        if min_step_mm <= step <= max_step_mm:
            core_h, tag_h, vt, _, _ = _node_score(c, sid1)
            eb = int(round(_edge_bonus(step, sid1) * 10))
            dp[0][j] = ((core_h, tag_h, vt, eb, -c["elevation_mm"]), None)

    for k in range(1, need_pos):
        sid = target_storeys[k + 1]
        for j, cj in enumerate(positives):
            best = None
            core_h, tag_h, vt, _, _ = _node_score(cj, sid)
            for i, prev_entry in dp[k - 1].items():
                ci = positives[i]
                step = cj["elevation_mm"] - ci["elevation_mm"]
                if not (min_step_mm <= step <= max_step_mm):
                    continue
                pscore = prev_entry[0]
                eb = int(round(_edge_bonus(step, sid) * 10))
                cand_score = (
                    pscore[0] + core_h,
                    pscore[1] + tag_h,
                    pscore[2] + vt,
                    pscore[3] + eb,
                    -cj["elevation_mm"],
                )
                if best is None or cand_score > best[0]:
                    best = (cand_score, i)
            if best is not None:
                dp[k][j] = best

    if not dp[need_pos - 1]:
        return []

    best_last = max(dp[need_pos - 1].items(), key=lambda kv: kv[1][0])[0]
    chosen_idxs: list[int] = []
    cur: int | None = best_last
    for k in range(need_pos - 1, -1, -1):
        assert cur is not None
        chosen_idxs.append(cur)
        cur = dp[k][cur][1]
    chosen_idxs.reverse()
    return [zero_cand] + [positives[i] for i in chosen_idxs]


def _attrib_candidate_points(att) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    if att.dxf.hasattr("insert"):
        ins = att.dxf.insert
        pts.append((float(ins.x), float(ins.y)))
    halign = int(att.dxf.get("halign", 0) or 0)
    valign = int(att.dxf.get("valign", 0) or 0)
    if (halign != 0 or valign != 0) and att.dxf.hasattr("align_point"):
        ap = att.dxf.align_point
        ap_xy = (float(ap.x), float(ap.y))
        if not pts or abs(ap_xy[0] - pts[0][0]) > 1e-6 or abs(ap_xy[1] - pts[0][1]) > 1e-6:
            pts.append(ap_xy)
    return pts


def _iter_elevation_text_records(doc) -> list[tuple[float, float, str, str, list[tuple[float, float]]]]:
    """统一读取模型空间文字、图块 ATTRIB 属性及轻量标高块内文字（去重）。"""
    records: list[tuple[float, float, str, str, list[tuple[float, float]]]] = []
    seen: set[tuple[float, float, str]] = set()
    msp = doc.modelspace()

    def _add(px: float, py: float, txt: str, layer: str, cand_pts: list[tuple[float, float]]) -> None:
        if not txt:
            return
        key = (round(px, 1), round(py, 1), txt)
        if key in seen:
            return
        seen.add(key)
        records.append((px, py, txt, layer, cand_pts))

    for ent in msp.query("TEXT MTEXT"):
        txt = get_text_content(ent)
        if not txt:
            continue
        cand_pts = get_text_candidate_points(ent)
        px, py = get_text_anchor_xy(ent)
        _add(px, py, txt, ent.dxf.layer, cand_pts)

    def _is_elev_like_text(txt: str, layer: str) -> bool:
        m = ELEV_TEXT_RE.match(txt)
        if not m:
            return False
        num_str = m.group(1)
        val_m = float(num_str)
        if not (-20.0 <= val_m <= 120.0):
            return False
        if "." in num_str:
            return True
        ly_u = layer.upper()
        return ("ELEV" in ly_u) or ("LEVL" in ly_u) or ("标高" in layer) or ("±" in txt) or ("%%P" in txt.upper())

    elev_blk_cache: dict[str, bool] = {}

    def _blk_has_elev_texts(blk_name: str, depth: int = 0) -> bool:
        if blk_name in elev_blk_cache:
            return elev_blk_cache[blk_name]
        try:
            blk = doc.blocks.get(blk_name)
        except Exception:
            elev_blk_cache[blk_name] = False
            return False
        if blk is None:
            elev_blk_cache[blk_name] = False
            return False
        uniq_vals: set[str] = set()
        for bent in blk:
            bt = bent.dxftype()
            if bt in ("TEXT", "MTEXT"):
                bt_txt = get_text_content(bent)
                if bt_txt and _is_elev_like_text(bt_txt, bent.dxf.layer):
                    m = ELEV_TEXT_RE.match(bt_txt)
                    if m:
                        uniq_vals.add(m.group(1))
                        if len(uniq_vals) >= 3:
                            elev_blk_cache[blk_name] = True
                            return True
            elif bt == "INSERT":
                for batt in getattr(bent, "attribs", ()):
                    raw = decode_dxf_escapes(batt.dxf.get("text", "") or "")
                    bt_txt = raw.replace("\r", " ").replace("\n", " ").strip()
                    if bt_txt and _is_elev_like_text(bt_txt, batt.dxf.layer):
                        m = ELEV_TEXT_RE.match(bt_txt)
                        if m:
                            uniq_vals.add(m.group(1))
                            if len(uniq_vals) >= 3:
                                elev_blk_cache[blk_name] = True
                                return True
                if depth < 2:
                    sub = str(bent.dxf.get("name", "") or "")
                    if sub and sub != blk_name and _blk_has_elev_texts(sub, depth + 1):
                        elev_blk_cache[blk_name] = True
                        return True
        elev_blk_cache[blk_name] = False
        return False

    def _expand_insert_elevs(ins, depth: int = 0) -> None:
        try:
            attribs = list(ins.attribs)
        except Exception:
            attribs = []
        for att in attribs:
            raw = decode_dxf_escapes(att.dxf.get("text", "") or "")
            txt = raw.replace("\r", " ").replace("\n", " ").strip()
            if not txt:
                continue
            cand_pts = _attrib_candidate_points(att)
            if not cand_pts:
                continue
            px, py = cand_pts[1] if len(cand_pts) >= 2 else cand_pts[0]
            _add(px, py, txt, att.dxf.layer, cand_pts)

        blk_name = str(ins.dxf.get("name", "") or "")
        blk_u = blk_name.upper()
        is_elev_blk = any(k in blk_u for k in _ELEV_BLOCK_KEYWORDS) or ("标高" in blk_name)
        if depth < 2 and (is_elev_blk or (blk_name and _blk_has_elev_texts(blk_name, depth + 1))):
            try:
                for vent in ins.virtual_entities():
                    vt = vent.dxftype()
                    if vt in ("TEXT", "MTEXT"):
                        txt = get_text_content(vent)
                        if not txt:
                            continue
                        cand_pts = get_text_candidate_points(vent)
                        if not cand_pts:
                            continue
                        px, py = get_text_anchor_xy(vent)
                        _add(px, py, txt, vent.dxf.layer, cand_pts)
                    elif vt == "INSERT" and depth + 1 < 2:
                        _expand_insert_elevs(vent, depth + 1)
            except Exception:
                return

    for ins in msp.query("INSERT"):
        _expand_insert_elevs(ins, 0)

    return records


def _parse_storey_id_from_label(label: str) -> str | None:
    if not label:
        return None
    t = label.strip().upper().replace(" ", "")
    if "闷顶" in t:
        return "ATTIC"
    if "机房" in t:
        return "M1"
    if any(k in t for k in ("屋面", "屋顶", "RF", "ROOF")):
        return "RF"
    if "首层" in t:
        return "F1"
    m_b = re.match(r"^(?:地下|负|B)([一二三四五1-5])层?$", t)
    if m_b:
        tok = m_b.group(1)
        n = _CN_STOREY_NUM.get(tok) or (int(tok) if tok.isdigit() else None)
        if n is not None:
            return f"B{n}"
    m_f = re.match(r"^([一二三四五六七八九十1-9]\d?)(?:层|F)$", t)
    if m_f:
        tok = m_f.group(1)
        if tok.isdigit():
            n = int(tok)
        elif tok in _CN_STOREY_NUM:
            n = _CN_STOREY_NUM[tok]
        elif tok.startswith("十") and len(tok) == 2 and tok[1] in _CN_STOREY_NUM:
            n = 10 + _CN_STOREY_NUM[tok[1]]
        elif "十" in tok:
            p0, p1 = tok.split("十", 1)
            if p0 in _CN_STOREY_NUM and (p1 == "" or p1 in _CN_STOREY_NUM):
                n = _CN_STOREY_NUM[p0] * 10 + (0 if p1 == "" else _CN_STOREY_NUM[p1])
            else:
                n = None
        else:
            n = None
        if n is not None and 1 <= n <= 99:
            return f"F{n}"
    return None


def _extract_struct_table_elevations(doc_struct) -> dict[str, list[float]]:
    """从结构图文字/表格/属性中提取楼层标签对应的标高值（毫米）。"""
    records = _iter_elevation_text_records(doc_struct)
    if not records:
        return {}

    mapped: dict[str, list[float]] = defaultdict(list)
    label_rows: list[tuple[float, float, str]] = []
    num_rows: list[tuple[float, float, float]] = []

    for px, py, txt, layer, _ in records:
        # 1) 行内模式：二层板面标高 3.800 / 屋面层 10.500 / B1 -4.500
        m_in = _INLINE_STOREY_ELEV_RE.search(txt)
        if m_in:
            sid = _parse_storey_id_from_label(m_in.group(1))
            val_m = float(m_in.group(2))
            if sid and -20.0 <= val_m <= 120.0:
                mapped[sid].append(round(val_m * 1000.0, 1))
                continue

        # 2) 分格表格模式：分别收集楼层标签与独立标高数值
        m_lbl = _STOREY_LABEL_ONLY_RE.match(txt)
        if m_lbl:
            sid = _parse_storey_id_from_label(m_lbl.group(1))
            if sid:
                label_rows.append((px, py, sid))
            continue

        m_num = ELEV_TEXT_RE.match(txt)
        if m_num:
            num_str = m_num.group(1)
            val_m = float(num_str)
            if not (-20.0 <= val_m <= 120.0):
                continue
            ly_u = layer.upper()
            if "." not in num_str and not (
                "ELEV" in ly_u or "LEVL" in ly_u or "标高" in layer or "±" in txt or "%%P" in txt.upper()
            ):
                continue
            num_rows.append((px, py, val_m))

    for lx, ly, sid in label_rows:
        candidates = [
            (nx - lx, val_m)
            for nx, ny, val_m in num_rows
            if abs(ny - ly) <= 600.0 and 0.0 < (nx - lx) <= 15000.0
        ]
        if candidates:
            candidates.sort(key=lambda it: it[0])
            mapped[sid].append(round(candidates[0][1] * 1000.0, 1))

    return dict(mapped)


def _extract_verified_columns(doc, min_uniq_pos: int = 3) -> list[dict]:
    """从 DXF 模型空间、图块属性及轻量标高块提取通过 1:1 物理比例自验的垂直标高列。"""
    circles = _collect_axis_circles(doc)
    bucket_size = 2000.0
    circles_by_bucket: dict[tuple[int, int], list[tuple[float, float, float]]] = defaultdict(list)
    for cx, cy, r in circles:
        circles_by_bucket[(int(cx // bucket_size), int(cy // bucket_size))].append((cx, cy, r))

    elev_pts: list[tuple[float, float, float, str, str]] = []
    for px, py, txt, ly, cand_pts in _iter_elevation_text_records(doc):
        m = ELEV_TEXT_RE.match(txt)
        if not m:
            continue
        num_str = m.group(1)
        tag = (m.group(2) or "").strip()
        val_m = float(num_str)
        if not (-20.0 <= val_m <= 120.0):
            continue

        ly_u = ly.upper()
        # 无小数点的纯整数（例如 '9' 或 '0(1F)'）仅在标高图层或带括号说明时保留
        if "." not in num_str:
            if not (("ELEV" in ly_u) or ("LEVL" in ly_u) or ("标高" in ly) or bool(tag)):
                continue

        if not cand_pts:
            continue
        if _is_inside_any_circle(cand_pts, circles_by_bucket, bucket_size=bucket_size):
            continue

        elev_pts.append((px, py, val_m, tag, txt))

    if not elev_pts:
        return []

    # 按 X 坐标聚类成垂直列。
    # 阈值放宽到 3000 mm：立面标高文字的插入点沿引出线天然有横向偏移，
    # 800 mm 会把一整列打散成 1–2 个点，导致 min_uniq_pos 永远不满足。
    # 同列内不同图纸的分隔仍由下方 25000 mm 的 Y 向断档保证。
    elev_pts.sort(key=lambda t: t[0])
    x_cols: list[list[tuple[float, float, float, str, str]]] = []
    for it in elev_pts:
        if not x_cols or abs(it[0] - x_cols[-1][0][0]) > 3000.0:
            x_cols.append([it])
        else:
            x_cols[-1].append(it)

    # 每列内按 Y 升序并按 > 25000 mm 间隔拆分成独立图纸子列
    verified_cols: list[dict] = []
    for col in x_cols:
        col.sort(key=lambda t: t[1])
        sub_cols: list[list[tuple[float, float, float, str, str]]] = []
        for it in col:
            if not sub_cols or abs(it[1] - sub_cols[-1][-1][1]) > 25000.0:
                sub_cols.append([it])
            else:
                sub_cols[-1].append(it)

        for sub in sub_cols:
            zeros = [it for it in sub if abs(it[2]) < 1e-6]
            if not zeros:
                continue
            y0 = zeros[0][1]

            # 1:1 物理比例自验核心点（|ΔY - Δz*1000| <= 150 mm）
            core_items: list[tuple[float, float, float, str, str]] = []
            for it in sub:
                val_m = it[2]
                if -1.8 < val_m < 0.0:
                    # 排除室外地坪（如 -0.150 / -0.300 / -0.450）
                    continue
                err_mm = abs((it[1] - y0) - val_m * 1000.0)
                if err_mm <= 150.0:
                    core_items.append(it)

            uniq_pos = {round(it[2], 3) for it in core_items if it[2] > 0.0}
            if len(uniq_pos) < min_uniq_pos:
                continue

            max_core_val = max(uniq_pos)
            items_out: dict[float, dict] = {}
            for it in core_items:
                v_mm = round(it[2] * 1000.0, 1)
                entry = items_out.setdefault(v_mm, {"elevation_mm": v_mm, "tags": set(), "is_core": True})
                if it[3]:
                    entry["tags"].add(it[3])

            # 放宽顶层避让标注：例如 005 中 18.600 在女儿墙下方让位约 1.1 m
            for it in sub:
                val_m = it[2]
                if val_m <= max_core_val:
                    continue
                dz_mm = (val_m - max_core_val) * 1000.0
                err_mm = abs((it[1] - y0) - val_m * 1000.0)
                if 2200.0 <= dz_mm <= 6500.0 and err_mm <= 1500.0:
                    v_mm = round(val_m * 1000.0, 1)
                    if v_mm not in items_out:
                        entry = {"elevation_mm": v_mm, "tags": set(), "is_core": False}
                        if it[3]:
                            entry["tags"].add(it[3])
                        items_out[v_mm] = entry
                    elif it[3]:
                        items_out[v_mm]["tags"].add(it[3])

            verified_cols.append({
                "x_mm": round(sub[0][0], 1),
                "y0_mm": round(y0, 1),
                "values": list(items_out.values()),
            })

    return verified_cols


def _build_result_from_columns(
    verified_cols: list[dict],
    target_above: list[str],
    basement_storeys: list[str],
    source_type: str,
) -> tuple[list[dict] | None, str | None]:
    if not verified_cols:
        return None, "no_verified_columns"

    vote_counter: Counter = Counter()
    core_flags: dict[float, bool] = {}
    tags_by_elev: dict[float, set[str]] = defaultdict(set)

    for col in verified_cols:
        for item in col["values"]:
            v_mm = round(float(item["elevation_mm"]), 1)
            vote_counter[v_mm] += 1
            core_flags[v_mm] = core_flags.get(v_mm, False) or bool(item["is_core"])
            tags_by_elev[v_mm].update(item["tags"])

    above_cands = [
        {
            "elevation_mm": v_mm,
            "votes": cnt,
            "is_core": core_flags[v_mm],
            "tags": sorted(tags_by_elev[v_mm]),
        }
        for v_mm, cnt in vote_counter.items()
        if v_mm >= -1.0
    ]

    chosen_above = _select_above_ground_sequence(above_cands, target_above)
    if not chosen_above:
        return None, f"标高候选无法匹配楼层序列 {target_above}；已检出候选={sorted(vote_counter.items())}"

    result: list[dict] = []
    partial_note: str | None = None
    if basement_storeys:
        neg_cands = sorted(
            [(v_mm, cnt) for v_mm, cnt in vote_counter.items() if v_mm <= -2000.0],
            key=lambda kv: (-kv[1], kv[0]),
        )
        if len(neg_cands) < len(basement_storeys):
            # 此处原实现 `return None, msg` → 整题 InvalidGeometryError、该题直接 0 分。
            # 实测触发场景：010 多识别出一个 B1 视图，但题规只写「首层 ±0.000」、图纸里
            # 没有任何负标高证据。改成**只剔除拿不到证据的地下室层**并留审计说明：
            #   ① 有证据的 B 层照常建；
            #   ② 无证据的 B 层不建——按猜测标高硬建会同时伤 P 与 R，也违反本模块
            #      「缺值严禁静默混用、无证据即 held」的既有红线。
            # 其余地上层不受影响，避免一个楼层的证据缺口拖垮全题。
            kept = basement_storeys[:len(neg_cands)]
            dropped = basement_storeys[len(neg_cands):]
            partial_note = (
                f"地下室层 {dropped} 缺少 1:1 自验的负标高候选，已剔除不建"
                f"（保留 {kept or '无'}；已检出负候选={neg_cands}）"
            )
            basement_storeys = kept
        chosen_neg = sorted([v for v, _ in neg_cands[: len(basement_storeys)]])
        for sid, v_mm in zip(basement_storeys, chosen_neg):
            result.append({
                "storey_id": sid,
                "storey_name": _storey_name_from_id(sid),
                "elevation_mm": v_mm,
                "kind": "arch_finish",
                "source_type": source_type,
                "votes": vote_counter[v_mm],
                "verified_columns": len(verified_cols),
                "is_core_1to1": core_flags.get(v_mm, False),
            })

    for sid, cand in zip(target_above, chosen_above):
        v_mm = cand["elevation_mm"]
        result.append({
            "storey_id": sid,
            "storey_name": _storey_name_from_id(sid),
            "elevation_mm": v_mm,
            "kind": "arch_finish",
            "source_type": source_type,
            "votes": cand["votes"],
            "verified_columns": len(verified_cols),
            "is_core_1to1": cand["is_core"],
            "tags": cand["tags"],
        })

    result.sort(key=lambda e: e["elevation_mm"])
    return result, partial_note


def _build_result_from_struct_table(
    table_map: dict[str, list[float]],
    target_above: list[str],
    basement_storeys: list[str],
) -> list[dict] | None:
    if not table_map:
        return None

    vote_counter: Counter = Counter()
    tags_by_elev: dict[float, set[str]] = defaultdict(set)
    for sid, vals in table_map.items():
        for v_mm in vals:
            rv = round(float(v_mm), 1)
            vote_counter[rv] += 1
            tags_by_elev[rv].add(sid)

    above_cands = [
        {
            "elevation_mm": v_mm,
            "votes": cnt,
            "is_core": True,
            "tags": sorted(tags_by_elev[v_mm]),
        }
        for v_mm, cnt in vote_counter.items()
        if v_mm >= -1.0
    ]
    chosen_above = _select_above_ground_sequence(above_cands, target_above)
    if not chosen_above:
        return None

    result: list[dict] = []
    if basement_storeys:
        neg_cands = sorted(
            [(v_mm, cnt) for v_mm, cnt in vote_counter.items() if v_mm <= -2000.0],
            key=lambda kv: (-kv[1], kv[0]),
        )
        if len(neg_cands) < len(basement_storeys):
            return None
        chosen_neg = sorted([v for v, _ in neg_cands[: len(basement_storeys)]])
        for sid, v_mm in zip(basement_storeys, chosen_neg):
            result.append({
                "storey_id": sid,
                "storey_name": _storey_name_from_id(sid),
                "elevation_mm": v_mm,
                "kind": "arch_finish",
                "source_type": "struct_elevation_table_fallback",
                "votes": vote_counter[v_mm],
                "verified_columns": 0,
                "is_core_1to1": False,
                "tags": sorted(tags_by_elev[v_mm]),
            })

    for sid, cand in zip(target_above, chosen_above):
        result.append({
            "storey_id": sid,
            "storey_name": _storey_name_from_id(sid),
            "elevation_mm": cand["elevation_mm"],
            "kind": "arch_finish",
            "source_type": "struct_elevation_table_fallback",
            "votes": cand["votes"],
            "verified_columns": 0,
            "is_core_1to1": False,
            "tags": cand["tags"],
        })

    result.sort(key=lambda e: e["elevation_mm"])
    return result

_ELEV_BLOCK_SCAN_MIN_TOP = 40
_ELEV_BLOCK_SCAN_MAX_INSERTS = 80
_ELEV_BLOCK_SCAN_MAX_SUBS = 25000


def _iter_elev_text_owners(doc):
    """产出 (entity, is_from_block)：顶层 TEXT/MTEXT，必要时补顶层 INSERT 展开。

    部分初赛图纸把整张图（含全部标注文字）放进若干 AR_SHEET_xx 块，模型空间只剩
    图名与插入点。此时必须展开块才能拿到标高文字；为避免大图性能退化，仅在顶层
    候选确实稀少时才展开，并限制展开规模。
    """
    top = list(doc.modelspace().query("TEXT MTEXT"))
    yield from ((ent, False) for ent in top)

    top_elev_like = 0
    for ent in top:
        txt = get_text_content(ent)
        m = ELEV_TEXT_RE.match(txt) if txt else None
        if m:
            try:
                v = float(m.group(1))
            except ValueError:
                continue
            if -20.0 <= v <= 120.0:
                top_elev_like += 1
    if top_elev_like >= _ELEV_BLOCK_SCAN_MIN_TOP:
        return

    inserts = [e for e in doc.modelspace().query("INSERT")][:_ELEV_BLOCK_SCAN_MAX_INSERTS]
    for ent in inserts:
        try:
            subs = list(ent.virtual_entities())
        except Exception:  # noqa: BLE001
            continue
        if not subs or len(subs) > _ELEV_BLOCK_SCAN_MAX_SUBS:
            continue
        for sub in subs:
            if sub.dxftype() in ("TEXT", "MTEXT"):
                yield (sub, True)


def _collect_elev_candidate_points(doc) -> list[tuple[float, float, float, str, str]]:
    """候选标高文字点 (px, py, val_m, tag, txt)。口径与 1:1 列提取一致，含块内补采。"""
    circles = _collect_axis_circles(doc)
    bucket_size = 2000.0
    circles_by_bucket: dict[tuple[int, int], list[tuple[float, float, float]]] = defaultdict(list)
    for cx, cy, r in circles:
        circles_by_bucket[(int(cx // bucket_size), int(cy // bucket_size))].append((cx, cy, r))

    elev_pts: list[tuple[float, float, float, str, str]] = []
    seen: set[tuple[float, float, float]] = set()
    for ent, _from_block in _iter_elev_text_owners(doc):
        txt = get_text_content(ent)
        m = ELEV_TEXT_RE.match(txt)
        if not m:
            continue
        num_str = m.group(1)
        tag = (m.group(2) or "").strip()
        val_m = float(num_str)
        if not (-20.0 <= val_m <= 120.0):
            continue
        ly = ent.dxf.layer
        ly_u = ly.upper()
        if "." not in num_str:
            if not (("ELEV" in ly_u) or ("LEVL" in ly_u) or ("标高" in ly) or bool(tag)):
                continue
        cand_pts = get_text_candidate_points(ent)
        if not cand_pts:
            continue
        if _is_inside_any_circle(cand_pts, circles_by_bucket, bucket_size=bucket_size):
            continue
        px, py = get_text_anchor_xy(ent)
        key = (round(px), round(py), round(val_m * 1000))
        if key in seen:
            continue
        seen.add(key)
        elev_pts.append((px, py, val_m, tag, txt))
    return elev_pts


def _extract_elevation_chain_columns(doc) -> list[dict]:
    """按同 X 竖列找"标高链"：相邻高差 2200–6500 mm 视为一层。

    初赛图纸的立面标高文字不是 1:1 绘制（1:1 物理自验全灭），但同一竖列上
    的标高文字仍按楼层顺序排列、层高落在合理范围。返回结构与
    _extract_verified_columns 相同，供上层投票共识复用。
    """
    pts = _collect_elev_candidate_points(doc)
    if not pts:
        return []
    buckets: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for px, py, val_m, _tag, _txt in pts:
        buckets[int(px // 3000.0)].append((py, round(val_m * 1000.0, 1)))
    runs: list[list[tuple[float, float]]] = []
    for items in buckets.values():
        items.sort(key=lambda it: it[0])
        run = [items[0]]
        for it in items[1:]:
            dv = it[1] - run[-1][1]
            dy = it[0] - run[-1][0]
            # 层高落在合理区间，且几何高差与标注值同步（1:1 立面），才计入同一条链
            if 2200.0 <= dv <= 6500.0 and abs(dy - dv) <= 400.0:
                run.append(it)
            else:
                if len(run) >= 4:
                    runs.append(run)
                run = [it]
        if len(run) >= 4:
            runs.append(run)
    if not runs:
        return []
    return [
        {
            "x_mm": 0.0,
            "y0_mm": 0.0,
            "values": [{"elevation_mm": v, "tags": [], "is_core": True} for _y, v in run],
        }
        for run in runs
    ]


def _storey_table_columns(doc, n_target: int) -> list[dict]:
    """读『工程概况表』的"各层层高 + 地上层数"，构造等层高候选带。"""
    texts: list[tuple[str, float, float]] = []
    for ent in doc.modelspace().query("TEXT MTEXT"):
        t = get_text_content(ent).strip()
        if t:
            x, y = get_text_anchor_xy(ent)
            texts.append((t, x, y))

    label = next(((t, x, y) for t, x, y in texts if "各层层高" in t), None)
    if label is None:
        return []
    _lt, _lx, ly = label

    h_mm = None
    for t, _x, y in texts:
        if abs(y - ly) <= 2000.0 and re.fullmatch(r"\d+(?:\.\d+)?\s*[mM]", t):
            v = float(re.sub(r"[^0-9.]", "", t))
            if 2000.0 <= v * 1000.0 <= 7000.0:
                h_mm = round(v * 1000.0, 1)
                break
    if h_mm is None:
        return []

    n = None
    for t, _x, y in texts:
        if t == "地上":
            for t2, _x2, y2 in texts:
                if abs(y2 - y) <= 2000.0 and re.fullmatch(r"\d+\s*/\s*\d+", t2):
                    n = int(t2.split("/")[0])
                    break
            break
    if n is None:
        n = max(1, n_target - 1)
    n = min(n, max(1, n_target - 1))
    if n <= 0:
        return []

    vals = [round(h_mm * i, 1) for i in range(n + 1)]
    return [
        {
            "x_mm": 0.0,
            "y0_mm": 0.0,
            "values": [{"elevation_mm": v, "tags": [], "is_core": True} for v in vals],
        }
    ]


def extract_storey_elevations(
    doc_arch,
    views: list[dict],
    spec: dict,
    doc_struct=None,
) -> list[dict]:
    """
    提取建筑全部楼层完成面标高表（含顶层封盖 RF/ATTIC）。

    返回与 `spec["elevations_mm"]` 兼容的字典列表（按标高升序）。
    优先级：
    1. 题规 `instruction.md` 完成面标高表；
    2. 建筑图立/剖面 1:1 比例自验标高列（含 ATTRIB 与轻量标高块）；
    3. 结构图回退（1:1 标高列 → 楼层标高表）。
    """
    # 展开所有实体层 ID（含屋顶/顶层视图，如 RF、RF2，都需要标高表）
    physical_storeys: list[str] = []
    for v in views:
        for sid in v.get("storey_ids", [v["view_id"]]):
            if sid not in physical_storeys:
                physical_storeys.append(sid)
    physical_storeys.sort(key=_storey_sort_key)

    # 优先级 1：题规已完整覆盖全部非屋顶实体层（如 001）
    spec_elevs = [e for e in spec.get("elevations_mm", []) if e.get("kind") == "arch_finish"]
    spec_ids = {e["storey_id"] for e in spec_elevs}
    if spec_elevs and set(physical_storeys).issubset(spec_ids):
        return [
            {
                **e,
                "source_type": "instruction_spec",
            }
            for e in sorted(spec_elevs, key=lambda e: e["elevation_mm"])
        ]

    # 拆分地下层与地上/屋顶层（地上层及顶层封盖均需要标高；RF/RF2 已由 views 直接供给）
    basement_storeys = [s for s in physical_storeys if s.startswith("B")]
    above_storeys = [s for s in physical_storeys if not s.startswith("B")]
    if not above_storeys:
        above_storeys = ["F1"]
    # target_above = 全部地上/屋顶层；若 views 未显式给出任何屋顶层，兜底补一个顶层封盖 RF
    # （保留旧"顶层多一个封盖标高"语义，兼容 views 不含 roof 的输入；有 RF/RF2 时不重复加）。
    _roof_kinds = ("RF", "M1", "ATTIC")
    has_roof = any(s.startswith(_roof_kinds) for s in above_storeys)
    target_above = above_storeys if has_roof else (above_storeys + ["RF"])
    min_uniq_pos = min(3, max(1, len(above_storeys)))

    def _finish(res: list[dict], note: str | None) -> list[dict]:
        """把"因缺证据而被剔除的层"作为审计条目挂在结果末尾后返回。

        审计条目的 `kind` 不是 `arch_finish`，所以 `pipeline_v01._resolve_storey_elevations`
        过滤后**不会**把它当成楼层（不建构件、不影响排序）；但它会随
        `artifacts/prelim/<题号>/elevations.json` 一起落盘——排障时第一眼就能看到
        "这层为什么没建"，而不是静默消失。
        """
        if note and res:
            top = max(float(e["elevation_mm"]) for e in res)
            res.append({
                "storey_id": "HELD_NO_EVIDENCE",
                "storey_name": note,
                "elevation_mm": top + 1_000_000.0,
                "kind": "audit_note",
                "source_type": "audit_note",
            })
        return res

    # 优先级 2：建筑立面/剖面图垂直标高列 + 1:1 物理比例自验 + 多列投票共识
    arch_cols = _extract_verified_columns(doc_arch, min_uniq_pos=min_uniq_pos)
    arch_res, arch_err = _build_result_from_columns(
        arch_cols,
        target_above,
        basement_storeys,
        source_type="arch_elevation_column_consensus",
    )
    if arch_res is not None:
        return _finish(arch_res, arch_err)

    # 优先级 2b：初赛立面非 1:1 绘制 → 同 X 竖列"标高链"（相邻高差 2.2–6.5 m 记一层）
    chain_cols = _extract_elevation_chain_columns(doc_arch)
    chain_res, chain_note = _build_result_from_columns(
        chain_cols,
        target_above,
        basement_storeys,
        source_type="arch_elevation_chain_consensus",
    )
    if chain_res is not None:
        return _finish(chain_res, chain_note)

    # 优先级 2c：工程概况表「各层层高 + 地上层数」→ 等层高候选带
    if chain_res is None and chain_cols:
        # 候选档位数不足目标层数：按中位层高等层高外推补齐（逐条标记来源）
        chain_vals = [
            {"elevation_mm": round(float(i["elevation_mm"]), 1), "votes": 1, "tags": [], "is_core": True}
            for col in chain_cols
            for i in col.get("values", [])
        ]
        uniq = sorted({v["elevation_mm"] for v in chain_vals})
        if len(uniq) < len(target_above):
            ext = _extrapolate_above_sequence(chain_vals, target_above)
            if ext is not None:
                out_ext: list[dict] = []
                for sid, cand in zip(target_above, ext):
                    out_ext.append(
                        {
                            "storey_id": sid,
                            "storey_name": _storey_name_from_id(sid),
                            "elevation_mm": cand["elevation_mm"],
                            "kind": "arch_finish",
                            "source_type": "arch_elevation_chain_extrapolated",
                            "votes": cand.get("votes", 1),
                            "is_core_1to1": bool(cand.get("is_core", False)),
                            "extrapolated": bool(cand.get("extrapolated", False)),
                        }
                    )
                if out_ext:
                    return _finish(out_ext, chain_note)

    table_cols = _storey_table_columns(doc_arch, len(target_above))
    table_res, table_note = _build_result_from_columns(
        table_cols,
        target_above,
        basement_storeys,
        source_type="arch_storey_height_table",
    )
    if table_res is not None:
        return _finish(table_res, table_note)

    # 优先级 2a：地上各层已通过建筑 1:1 标高列自验，仅立面图未画地下室负标高时，
    # 从建筑图（含封装平面/剖面块）负标高众数与结构层高表交叉补充地下层标高（绝不拍脑袋造标高）。
    if (
        arch_res is None
        and arch_cols
        and basement_storeys
        and arch_err
        and "负标高候选" in arch_err
    ):
        above_only_res, _ = _build_result_from_columns(
            arch_cols,
            target_above,
            [],
            source_type="arch_elevation_column_consensus",
        )
        if above_only_res is not None:
            neg_counts: Counter = Counter()
            for _, _, txt, _, _ in _iter_elevation_text_records(doc_arch):
                m_n = ELEV_TEXT_RE.match(txt)
                if not m_n:
                    continue
                ns = m_n.group(1)
                if "." not in ns or len(ns.split(".", 1)[1]) < 2:
                    continue
                try:
                    vm = float(ns)
                except ValueError:
                    continue
                if -15.0 <= vm <= -2.2:
                    neg_counts[round(vm * 1000.0, 1)] += 1
            if doc_struct is not None:
                struct_neg_counts: Counter = Counter()
                for _, _, txt, _, _ in _iter_elevation_text_records(doc_struct):
                    m_n = ELEV_TEXT_RE.match(txt)
                    if not m_n:
                        continue
                    ns = m_n.group(1)
                    if "." not in ns or len(ns.split(".", 1)[1]) < 2:
                        continue
                    try:
                        vm = float(ns)
                    except ValueError:
                        continue
                    if -15.0 <= vm <= -2.2:
                        struct_neg_counts[round(vm * 1000.0, 1)] += 1
            else:
                struct_neg_counts = Counter()

            verified_negs = sorted(
                [
                    (cnt, v_mm)
                    for v_mm, cnt in neg_counts.items()
                    if cnt >= 2 or any(abs(sv - v_mm) <= 250.0 for sv in struct_neg_counts)
                ],
                key=lambda kv: (-kv[0], -kv[1]),
            )
            if len(verified_negs) >= len(basement_storeys):
                chosen_negs = sorted(v for _, v in verified_negs[: len(basement_storeys)])
                bsmt_entries = [
                    {
                        "storey_id": sid,
                        "storey_name": _storey_name_from_id(sid),
                        "elevation_mm": v_mm,
                        "kind": "arch_finish",
                        "source_type": "arch_negative_elev_consensus",
                        "votes": int(neg_counts[v_mm]),
                        "verified_columns": len(arch_cols),
                        "is_core_1to1": False,
                        "tags": [],
                    }
                    for sid, v_mm in zip(basement_storeys, chosen_negs)
                ]
                return sorted(bsmt_entries + above_only_res, key=lambda e: e["elevation_mm"])

    # 优先级 2b：初赛立面非 1:1 绘制 → 同 X 竖列"标高链"（相邻高差 2.2–6.5 m 记一层）
    chain_cols = _extract_elevation_chain_columns(doc_arch)
    chain_res, _ = _build_result_from_columns(
        chain_cols,
        target_above,
        basement_storeys,
        source_type="arch_elevation_chain_consensus",
    )
    if chain_res is not None:
        return chain_res

    # 优先级 2c：工程概况表「各层层高 + 地上层数」→ 等层高候选带
    if chain_res is None and chain_cols:
        # 候选档位数不足目标层数：按中位层高等层高外推补齐（逐条标记来源）
        chain_vals = [
            {"elevation_mm": round(float(i["elevation_mm"]), 1), "votes": 1, "tags": [], "is_core": True}
            for col in chain_cols
            for i in col.get("values", [])
        ]
        uniq = sorted({v["elevation_mm"] for v in chain_vals})
        if len(uniq) < len(target_above):
            ext = _extrapolate_above_sequence(chain_vals, target_above)
            if ext is not None:
                out_ext: list[dict] = []
                for sid, cand in zip(target_above, ext):
                    out_ext.append(
                        {
                            "storey_id": sid,
                            "storey_name": _storey_name_from_id(sid),
                            "elevation_mm": cand["elevation_mm"],
                            "kind": "arch_finish",
                            "source_type": "arch_elevation_chain_extrapolated",
                            "votes": cand.get("votes", 1),
                            "is_core_1to1": bool(cand.get("is_core", False)),
                            "extrapolated": bool(cand.get("extrapolated", False)),
                        }
                    )
                if out_ext:
                    return out_ext

    table_cols = _storey_table_columns(doc_arch, len(target_above))
    table_res, _ = _build_result_from_columns(
        table_cols,
        target_above,
        basement_storeys,
        source_type="arch_storey_height_table",
    )
    if table_res is not None:
        return table_res

    # 优先级 3：结构图回退（仅当建筑图无可用 1:1 标高列或序列未匹配时）
    struct_cols: list[dict] = []
    table_keys: list[str] = []
    if doc_struct is not None:
        struct_cols = _extract_verified_columns(doc_struct, min_uniq_pos=min_uniq_pos)
        struct_res, struct_note = _build_result_from_columns(
            struct_cols,
            target_above,
            basement_storeys,
            source_type="struct_elevation_column_consensus",
        )
        if struct_res is not None:
            return _finish(struct_res, struct_note)

        table_map = _extract_struct_table_elevations(doc_struct)
        table_keys = sorted(table_map.keys())
        table_res = _build_result_from_struct_table(table_map, target_above, basement_storeys)
        if table_res is not None:
            return table_res

    if not arch_cols:
        raise InvalidGeometryError(
            "未能从题规、建筑立剖面图或结构图中提取到有效标高。"
            f"physical_storeys={physical_storeys}, arch_cols={len(arch_cols)}, "
            f"struct_cols={len(struct_cols)}, struct_table_keys={table_keys}"
        )
    raise InvalidGeometryError(
        f"{arch_err}（physical_storeys={physical_storeys}, arch_cols={len(arch_cols)}, "
        f"struct_cols={len(struct_cols)}, struct_table_keys={table_keys}）"
    )
