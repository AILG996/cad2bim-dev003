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

from ezdxf import bbox as ezbbox

from cad2bim.views.dxf_utils import (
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
RANGE_PLAN_RE = re.compile(
    rf"^({FLOOR_TOKEN})\s*[~～至\-—到]\s*({FLOOR_TOKEN})\s*层\s*平面(?:布置)?图$"
)
BASEMENT_PLAN_RE = re.compile(
    r"^(?:负|地下)\s*(一|二|三|[123])\s*层\s*平面(?:布置)?图$"
)
SINGLE_PLAN_RE = re.compile(
    rf"^({FLOOR_TOKEN})\s*层\s*平面(?:布置)?图$"
)
MECH_PLAN_RE = re.compile(
    r"^(?:出屋面)?(?:电梯)?机房层\s*平面(?:布置)?图$"
)
ROOF_PLAN_RE = re.compile(
    r"^(?:屋顶层|屋面层|屋顶|顶层)\s*平面(?:布置)?图$"
)

FRAME_INSERT_KEYWORDS = ("图框", "TK", "FRAME", "TLBK", "TITLE", "A0", "A1", "A2")
TITLE_BLOCK_LAYER_KEYWORDS = ("TK", "PUB_TITLE")


def _parse_floor_num(token: str) -> int | None:
    if token in CN_NUM_MAP:
        return CN_NUM_MAP[token]
    if token.isdigit():
        val = int(token)
        if 1 <= val <= 10:
            return val
    return None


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


def parse_floor_plan_title(text: str) -> dict | None:
    """
    将 DXF 中的平面图标题文字解析为规范视图描述。

    支持形态：
    - 地下室：负一层平面图 / 地下一层平面图 -> B1
    - 地上单层：首层/一层..十层 平面图/平面布置图 -> F1..F10
    - 范围标准层：三~五层平面图 / 四~六层平面图 / 二至四层平面图 -> F3-F5
    - 机房层：机房层平面图 / 电梯机房层平面图 -> M1 (is_roof=False)
    - 屋顶层：屋顶层/屋面层/屋顶/顶层 平面图/平面布置图 -> RF (is_roof=True)
    """
    if not text:
        return None
    s = text.replace("\u3000", " ").replace("\r", " ").replace("\n", " ").strip()
    # 去掉尾部可能附带的比例说明（如 "1:100"、"（1:100）"）
    s = re.sub(r"[\s:：]*[\(（]?\s*1\s*[:：]\s*\d+\s*[\)）]?\s*$", "", s).strip()
    if not s or len(s) > 20:
        return None
    if any(kw in s for kw in EXCLUDE_TITLE_KEYWORDS):
        return None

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
                "title_text": s,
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
                "title_text": s,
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
                "title_text": s,
                "is_roof": False,
            }

    if MECH_PLAN_RE.match(s):
        return {
            "view_id": "M1",
            "storey_ids": ["M1"],
            "storey_name": "机房层",
            "title_text": s,
            "is_roof": False,
        }

    if ROOF_PLAN_RE.match(s):
        return {
            "view_id": "RF",
            "storey_ids": ["RF"],
            "storey_name": "屋顶层",
            "title_text": s,
            "is_roof": True,
        }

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


def _collect_candidate_frames(
    msp,
    min_frame_w_mm: float,
    min_frame_h_mm: float,
) -> list[tuple[float, float, float, float, str]]:
    """从封闭 LWPOLYLINE 和图框 INSERT 双来源收集并去重候选图框。"""
    raw_frames: list[tuple[float, float, float, float, str]] = []

    # 来源 A：封闭大矩形 LWPOLYLINE
    for ent in msp.query("LWPOLYLINE"):
        if not ent.closed:
            continue
        pts = list(ent.get_points())
        if len(pts) < 4:
            continue
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        if (x1 - x0) >= min_frame_w_mm and (y1 - y0) >= min_frame_h_mm:
            raw_frames.append((x0, y0, x1, y1, ent.dxf.layer))

    # 来源 B：图框 INSERT（如 "A0+ E图框"）
    for ent in msp.query("INSERT"):
        nm = ent.dxf.get("name", "")
        ly = ent.dxf.layer
        nm_u, ly_u = nm.upper(), ly.upper()
        if not any(kw in nm_u or kw in ly_u or kw in nm or kw in ly for kw in FRAME_INSERT_KEYWORDS):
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

    # 2. 收集全部楼层平面图标题文本（以及排除关键词命中的图内短标题）
    excl_kws = [str(k).strip() for k in (exclusion_keywords or []) if str(k).strip()]
    titles: list[dict] = []
    excl_hits: list[dict] = []
    for ent in msp.query("TEXT MTEXT"):
        txt = get_text_content(ent)
        if excl_kws and txt and len(txt) <= 32:
            matched_kw = next((kw for kw in excl_kws if kw in txt), None)
            if (
                matched_kw is not None
                and any(tag in txt for tag in ("平面", "详图", "大样", "布置图", "工艺图"))
                and not any(sk in txt for sk in ("说明", "接至", "排至", "参见", "详见"))
            ):
                tx, ty = get_text_anchor_xy(ent)
                excl_hits.append({"text": txt, "keyword": matched_kw, "x": tx, "y": ty})
        parsed = parse_floor_plan_title(txt)
        if parsed is None:
            continue
        tx, ty = get_text_anchor_xy(ent)
        titles.append({
            **parsed,
            "x": tx,
            "y": ty,
            "layer": ent.dxf.layer,
            "height": _text_height(ent),
        })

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

    # 4. 筛选并切分图框，每个 view_id 选轴网特征最丰富的子框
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
        if len(deduped) >= 4:
            # 疑似图纸目录，跳过
            continue

        if len(deduped) == 1:
            candidates = [((x0, y0, x1, y1), deduped[0], False)]
        else:
            split = _split_multi_plan_frame((x0, y0, x1, y1), deduped)
            if not split:
                continue
            candidates = [(sb, t, True) for sb, t in split]

        for (sx0, sy0, sx1, sy1), t_info, is_split in candidates:
            g_lines = sum(1 for gx, gy in grid_midpoints if sx0 <= gx <= sx1 and sy0 <= gy <= sy1)
            g_circles = sum(1 for cx, cy in grid_circles if sx0 <= cx <= sx1 and sy0 <= cy <= sy1)
            g_total = g_lines + g_circles
            if g_total < min_grid_lines:
                continue

            vid = t_info["view_id"]
            area = (sx1 - sx0) * (sy1 - sy0)
            cand = {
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
            }
            prev = best_by_view.get(vid)
            # 优先轴网特征更多；若相近优先非拆分子框，再选完整外框
            key_new = (cand["_g_total"], -cand["_split"], cand["_area"])
            if prev is None or key_new > (prev["_g_total"], -prev["_split"], prev["_area"]):
                best_by_view[vid] = cand

    result = sorted(
        best_by_view.values(),
        key=lambda v: (_storey_sort_key(v["storey_ids"][0]), v["view_id"]),
    )
    for item in result:
        item.pop("_g_total", None)
        item.pop("_area", None)
        item.pop("_split", None)
    return result
