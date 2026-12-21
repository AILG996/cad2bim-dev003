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
    get_text_anchor_xy,
    get_text_candidate_points,
    get_text_content,
    is_grid_bubble_layer,
    iter_grid_entities,
)

ELEV_TEXT_RE = re.compile(
    r"^(?:%%[pP]|±|\+)?(-?\d+(?:\.\d{1,3})?)(?:\s*[\(（]([^\)）]{1,12})[\)）])?$"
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


def _extract_verified_columns(doc) -> list[dict]:
    """从 DXF 模型空间提取通过 1:1 物理比例自验的垂直标高列。"""
    circles = _collect_axis_circles(doc)
    bucket_size = 2000.0
    circles_by_bucket: dict[tuple[int, int], list[tuple[float, float, float]]] = defaultdict(list)
    for cx, cy, r in circles:
        circles_by_bucket[(int(cx // bucket_size), int(cy // bucket_size))].append((cx, cy, r))

    elev_pts: list[tuple[float, float, float, str, str]] = []
    for ent in doc.modelspace().query("TEXT MTEXT"):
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
        # 无小数点的纯整数（例如 '9' 或 '0(1F)'）仅在标高图层或带括号说明时保留
        if "." not in num_str:
            if not (("ELEV" in ly_u) or ("LEVL" in ly_u) or ("标高" in ly) or bool(tag)):
                continue

        cand_pts = get_text_candidate_points(ent)
        if not cand_pts:
            continue
        if _is_inside_any_circle(cand_pts, circles_by_bucket, bucket_size=bucket_size):
            continue

        px, py = get_text_anchor_xy(ent)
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
            if len(uniq_pos) < 3:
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


def extract_storey_elevations(
    doc_arch,
    views: list[dict],
    spec: dict,
    doc_struct=None,
) -> list[dict]:
    """
    提取建筑全部楼层完成面标高表（含顶层封盖 RF/ATTIC）。

    返回与 `spec["elevations_mm"]` 兼容的字典列表（按标高升序）。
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
        out = [
            {
                **e,
                "source_type": "instruction_spec",
            }
            for e in sorted(spec_elevs, key=lambda e: e["elevation_mm"])
        ]
        return out

    # 优先级 2：立面/剖面图垂直标高列 + 1:1 物理比例自验 + 多列投票共识
    verified_cols = _extract_verified_columns(doc_arch)
    if not verified_cols:
        raise InvalidGeometryError("未能从题规或立剖面图中提取到通过 1:1 比例自验的标高列。")

    vote_counter: Counter = Counter()
    core_flags: dict[float, bool] = {}
    tags_by_elev: dict[float, set[str]] = defaultdict(set)

    for col in verified_cols:
        for item in col["values"]:
            v_mm = round(float(item["elevation_mm"]), 1)
            vote_counter[v_mm] += 1
            core_flags[v_mm] = core_flags.get(v_mm, False) or bool(item["is_core"])
            tags_by_elev[v_mm].update(item["tags"])

    # 拆分地下层与地上层（地上层顶部需要多 1 个顶板/屋顶封盖标高）
    basement_storeys = [s for s in physical_storeys if s.startswith("B")]
    above_storeys = [s for s in physical_storeys if not s.startswith("B")]
    if not above_storeys:
        above_storeys = ["F1"]
    target_above = above_storeys + ["RF"]

    # 仅保留“高票”或“紧贴已有楼层标签”的候选；去除孤立的楼梯半平台（与更高票主层差 < 2.2 m）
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
        raise InvalidGeometryError(
            f"标高候选无法匹配楼层序列 {target_above}；已检出候选={sorted(vote_counter.items())}"
        )

    result: list[dict] = []

    # 匹配地下室标高（如 002 B1 = -4500 mm）
    if basement_storeys:
        neg_cands = sorted(
            [(v_mm, cnt) for v_mm, cnt in vote_counter.items() if v_mm <= -2000.0],
            key=lambda kv: (-kv[1], kv[0]),
        )
        if len(neg_cands) < len(basement_storeys):
            raise InvalidGeometryError(
                f"地下室楼层 {basement_storeys} 缺少通过 1:1 自验的负标高候选；已检出={neg_cands}"
            )
        chosen_neg = sorted([v for v, _ in neg_cands[: len(basement_storeys)]])
        for sid, v_mm in zip(basement_storeys, chosen_neg):
            result.append({
                "storey_id": sid,
                "storey_name": _storey_name_from_id(sid),
                "elevation_mm": v_mm,
                "kind": "arch_finish",
                "source_type": "arch_elevation_column_consensus",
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
            "source_type": "arch_elevation_column_consensus",
            "votes": cand["votes"],
            "verified_columns": len(verified_cols),
            "is_core_1to1": cand["is_core"],
            "tags": cand["tags"],
        })

    result.sort(key=lambda e: e["elevation_mm"])
    return result
