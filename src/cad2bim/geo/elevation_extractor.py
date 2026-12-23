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

    for ins in msp.query("INSERT"):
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
        if any(k in blk_u for k in _ELEV_BLOCK_KEYWORDS) or ("标高" in blk_name):
            try:
                for vent in ins.virtual_entities():
                    if vent.dxftype() not in ("TEXT", "MTEXT"):
                        continue
                    txt = get_text_content(vent)
                    if not txt:
                        continue
                    cand_pts = get_text_candidate_points(vent)
                    if not cand_pts:
                        continue
                    px, py = get_text_anchor_xy(vent)
                    _add(px, py, txt, vent.dxf.layer, cand_pts)
            except Exception:
                continue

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

    # 按 X 坐标 800 mm 聚类成垂直列
    elev_pts.sort(key=lambda t: t[0])
    x_cols: list[list[tuple[float, float, float, str, str]]] = []
    for it in elev_pts:
        if not x_cols or abs(it[0] - x_cols[-1][0][0]) > 800.0:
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
    if basement_storeys:
        neg_cands = sorted(
            [(v_mm, cnt) for v_mm, cnt in vote_counter.items() if v_mm <= -2000.0],
            key=lambda kv: (-kv[1], kv[0]),
        )
        if len(neg_cands) < len(basement_storeys):
            return None, f"地下室楼层 {basement_storeys} 缺少通过 1:1 自验的负标高候选；已检出={neg_cands}"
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
    return result, None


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
    # 展开所有非屋顶实体层 ID（按楼层顺序去重）
    physical_storeys: list[str] = []
    for v in views:
        if v.get("is_roof"):
            continue
        for sid in v.get("storey_ids", [v["view_id"]]):
            if sid != "RF" and sid not in physical_storeys:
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

    # 拆分地下层与地上层（地上层顶部需要多 1 个顶板/屋顶封盖标高）
    basement_storeys = [s for s in physical_storeys if s.startswith("B")]
    above_storeys = [s for s in physical_storeys if not s.startswith("B")]
    if not above_storeys:
        above_storeys = ["F1"]
    target_above = above_storeys + ["RF"]
    min_uniq_pos = min(3, max(1, len(above_storeys)))

    # 优先级 2：建筑立面/剖面图垂直标高列 + 1:1 物理比例自验 + 多列投票共识
    arch_cols = _extract_verified_columns(doc_arch, min_uniq_pos=min_uniq_pos)
    arch_res, arch_err = _build_result_from_columns(
        arch_cols,
        target_above,
        basement_storeys,
        source_type="arch_elevation_column_consensus",
    )
    if arch_res is not None:
        return arch_res

    # 优先级 3：结构图回退（仅当建筑图无可用 1:1 标高列或序列未匹配时）
    struct_cols: list[dict] = []
    table_keys: list[str] = []
    if doc_struct is not None:
        struct_cols = _extract_verified_columns(doc_struct, min_uniq_pos=min_uniq_pos)
        struct_res, _ = _build_result_from_columns(
            struct_cols,
            target_above,
            basement_storeys,
            source_type="struct_elevation_column_consensus",
        )
        if struct_res is not None:
            return struct_res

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
