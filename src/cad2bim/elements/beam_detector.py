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

from shapely.geometry import LineString, Point, Polygon
from shapely.strtree import STRtree

from cad2bim.adapters.codex_bridge import parse_codex_beam_mark, parse_codex_beam_section
from cad2bim.elements.wall_detector import pair_wall_edges
from cad2bim.geo.grid_aligner import apply_transform_2d
from cad2bim.views.dxf_utils import get_text_anchor_xy, get_text_content, iter_filtered_entities

BEAM_LABEL_RE = re.compile(
    r"(?:W?K?L|LL|XL|JZL|DL|JL|TL|BKL|KZL|JKL|L-)\d*[A-Za-z]?(?:\([^)]+\))?\s*(\d{3})\s*[xX×\*]\s*(\d{3,4})"
)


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
        for pa, pb in raw_pairs:
            mx, my = (pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            ga, gb = apply_transform_2d(pa, mat), apply_transform_2d(pb, mat)
            if math.hypot(gb[0] - ga[0], gb[1] - ga[1]) < 200.0:
                continue
            raw_h = ent.dxf.get("handle", None)
            clean_h = str(raw_h).strip() if (raw_h is not None and str(raw_h).strip()) else None
            ins_path = list(getattr(ent, "_cad2bim_insert_path", []) or [])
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


def _collect_all_beam_label_entities(doc) -> list:
    """一次性收集模型空间及含梁/标注文字的 INSERT 块内 TEXT/MTEXT 实体（带块缓存，避免重复展开）。"""
    ents: list = []
    cache: dict[str, bool] = {}

    def _blk_has_beam_label(bname: str, depth: int) -> bool:
        if bname in cache:
            return cache[bname]
        try:
            blk = doc.blocks.get(bname)
        except Exception:
            cache[bname] = False
            return False
        if blk is None:
            cache[bname] = False
            return False
        for e in blk:
            et = e.dxftype()
            if et in ("TEXT", "MTEXT") and BEAM_LABEL_RE.search(get_text_content(e)):
                cache[bname] = True
                return True
            if et == "INSERT" and depth < 2:
                sub = e.dxf.get("name", "")
                if sub and sub != bname and _blk_has_beam_label(sub, depth + 1):
                    cache[bname] = True
                    return True
        cache[bname] = False
        return False

    def _walk(entities, depth: int) -> None:
        for e in entities:
            et = e.dxftype()
            if et in ("TEXT", "MTEXT"):
                ents.append(e)
            elif et == "INSERT" and depth < 2:
                bname = e.dxf.get("name", "")
                if bname and _blk_has_beam_label(bname, depth + 1):
                    try:
                        _walk(list(e.virtual_entities()), depth + 1)
                    except Exception:
                        continue

    _walk(doc.modelspace(), 0)
    return ents


def _extract_beam_labels_global(doc, bbox_mm: list[float], mat: list[list[float]], precollected_text_ents: list | None = None) -> list[dict]:
    x0, y0, x1, y1 = bbox_mm
    labels: list[dict] = []
    source = precollected_text_ents if precollected_text_ents is not None else _collect_all_beam_label_entities(doc)
    for ent in source:
        tx, ty = get_text_anchor_xy(ent)
        if not (x0 <= tx <= x1 and y0 <= ty <= y1):
            continue
        txt = get_text_content(ent)
        m = BEAM_LABEL_RE.search(txt)
        if not m:
            continue
        b_mm, h_mm = float(m.group(1)), float(m.group(2))
        if not (120.0 <= b_mm <= 1000.0 and 200.0 <= h_mm <= 2000.0):
            continue
        gx, gy = apply_transform_2d((tx, ty), mat)
        rot_deg = float(ent.dxf.get("rotation", 0.0) or 0.0)
        labels.append({
            "x": gx,
            "y": gy,
            "b_mm": b_mm,
            "h_mm": h_mm,
            "rot_rad": math.radians(rot_deg),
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


_CENTRAL_LABEL_RE = re.compile(
    r"((?:W?K?L|LL|XL|JZL|DL|JL|TL|BKL|KZL|JKL|L-)\d*[A-Za-z]?)(\([^)]*\))?\s*(\d{3})\s*[xX×\*]\s*(\d{3,4})"
)
_MARK_ONLY_RE = re.compile(
    r"^\s*((?:W?K?L|LL|XL|JZL|DL|JL|TL|BKL|KZL|JKL|L-)\d+[A-Za-z]?)(\([^)]*\))?\s*$"
)
_BARE_SECTION_RE = re.compile(r"^\s*(\d{3})\s*[xX×\*]\s*(\d{3,4})\s*$")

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
    note_re = re.compile(r"未注明[^。\n]{0,16}?梁[^。\n]{0,12}?(\d{3})\s*[xX×\*]\s*(\d{3,4})")
    for ent in source:
        tx, ty = get_text_anchor_xy(ent)
        if not (x0 <= tx <= x1 and y0 <= ty <= y1):
            continue
        txt = get_text_content(ent).replace("\n", " ").strip()
        if "未注明" not in txt or "梁" not in txt:
            continue
        m = note_re.search(txt)
        if m:
            sec = parse_codex_beam_section(f"{m.group(1)}x{m.group(2)}")
            if sec is not None:
                raw_h = ent.dxf.get("handle", None)
                clean_h = str(raw_h).strip() if (raw_h is not None and str(raw_h).strip()) else None
                return {
                    "b_mm": float(sec[0]),
                    "h_mm": float(sec[1]),
                    "label": txt[:40],
                    "label_handle": clean_h,
                    "source": "plan_note_default",
                }
    return None


def _collect_leaders_in_bbox(doc, bbox_mm: list[float], mat: list[list[float]]) -> list[dict]:
    """收集视图内 LEADER 引线（箭端 -> 文字端），用于跨空隙集中标注唯一归属。"""
    x0, y0, x1, y1 = bbox_mm
    leaders: list[dict] = []
    try:
        leader_ents = list(doc.modelspace().query("LEADER"))
    except Exception:
        return leaders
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
        g_arrow = apply_transform_2d((ax, ay), mat)
        g_text = apply_transform_2d((tx, ty), mat)
        raw_h = ent.dxf.get("handle", None)
        clean_h = str(raw_h).strip() if (raw_h is not None and str(raw_h).strip()) else None
        leaders.append({
            "arrow_pt": g_arrow,
            "text_pt": g_text,
            "handle": clean_h,
        })
    return leaders


def extract_beam_annotations(
    doc,
    bbox_mm: list[float],
    mat: list[list[float]],
    precollected_text_ents: list | None = None,
) -> dict[str, list[dict]]:
    """
    一次性抽取三类梁标注与引线（均已变换到对齐坐标系）：
    - `central`：集中标注 `KL1(3) 250x600`（含编号 + 跨数 + 截面）；
    - `marks`：仅编号 `KL1(3)`（用于同编号梁集中标注回查）；
    - `bare`：跨内原位截面 `250x500`（无编号，仅作原位变截面，不得替代集中标注）；
    - `leaders`：标注引线（箭端 + 文字端），辅助精确归属。
    """
    x0, y0, x1, y1 = bbox_mm
    source = precollected_text_ents if precollected_text_ents is not None else _collect_all_beam_label_entities(doc)
    out: dict[str, list[dict]] = {"central": [], "marks": [], "bare": [], "leaders": []}
    for ent in source:
        tx, ty = get_text_anchor_xy(ent)
        if not (x0 <= tx <= x1 and y0 <= ty <= y1):
            continue
        txt = get_text_content(ent).replace("\n", " ").strip()
        if not txt or len(txt) > 60:
            continue
        gx, gy = apply_transform_2d((tx, ty), mat)
        raw_h = ent.dxf.get("handle", None)
        clean_h = str(raw_h).strip() if (raw_h is not None and str(raw_h).strip()) else None
        rec = {"x": gx, "y": gy, "raw_text": txt[:40], "handle": clean_h}

        # 优先复用 Codex framing.beam_mark() 严格解析标准 KL/WKL 集中标注
        cm = parse_codex_beam_mark(txt)
        if cm is not None:
            mk_name, sp_cnt, cant_flag, (cw, ch) = cm
            out["central"].append({
                **rec,
                "mark_key": _norm_mark(mk_name, f"({sp_cnt}{cant_flag})"),
                "mark_base": _norm_mark(mk_name, None, with_spans=False),
                "span_count": int(sp_cnt),
                "cantilever": cant_flag,
                "b_mm": float(cw),
                "h_mm": float(ch),
            })
            continue

        m = _CENTRAL_LABEL_RE.search(txt)
        if m:
            b_mm, h_mm = float(m.group(3)), float(m.group(4))
            if 120.0 <= b_mm <= 1000.0 and 200.0 <= h_mm <= 2000.0:
                sp_cnt, cant_flag = _extract_span_info(m.group(2))
                out["central"].append({
                    **rec,
                    "mark_key": _norm_mark(m.group(1), m.group(2)),
                    "mark_base": _norm_mark(m.group(1), None, with_spans=False),
                    "span_count": sp_cnt,
                    "cantilever": cant_flag,
                    "b_mm": b_mm,
                    "h_mm": h_mm,
                })
            continue
        mm = _MARK_ONLY_RE.match(txt)
        if mm:
            sp_cnt, cant_flag = _extract_span_info(mm.group(2))
            out["marks"].append({
                **rec,
                "mark_key": _norm_mark(mm.group(1), mm.group(2)),
                "mark_base": _norm_mark(mm.group(1), None, with_spans=False),
                "span_count": sp_cnt,
                "cantilever": cant_flag,
            })
            continue
        mb = _BARE_SECTION_RE.match(txt)
        if mb:
            b_mm, h_mm = float(mb.group(1)), float(mb.group(2))
            if 120.0 <= b_mm <= 1000.0 and 200.0 <= h_mm <= 2000.0 and h_mm > b_mm:
                out["bare"].append({**rec, "b_mm": b_mm, "h_mm": h_mm})
    out["leaders"] = _collect_leaders_in_bbox(doc, bbox_mm, mat)
    return out


BEAM_LABEL_OWNER_MAX_MM = 1800.0
BEAM_LABEL_OWNER_AMBIGUITY_MM = 150.0
BEAM_LEADER_TEXT_MAX_MM = 800.0
BEAM_LEADER_ARROW_MAX_MM = 900.0


def assign_label_owners(ann: dict[str, list[dict]], centerlines: list[list[list[float]]]) -> None:
    """
    标注归属唯一化（P1 反幻觉 + WP2 引线锚定）：
    - 若标注文字端 800 mm 内存在指向梁的 LEADER 引线，优先以引线箭端判定唯一归属（<= 900 mm）；
    - 否则按标注文字锚点找唯一最近梁（<= 1800 mm）；
    - 最近两根梁距离差 < 150 mm（归属二义）则置 `owner=None`，杜绝跨跨乱配。
    """
    if not centerlines:
        return
    segs = [LineString([tuple(c[0]), tuple(c[1])]) for c in centerlines]
    tree = STRtree(segs)
    leaders = ann.get("leaders") or []
    leader_pts = [Point(ld["text_pt"]) for ld in leaders]
    leader_tree = STRtree(leader_pts) if leader_pts else None

    for kind in ("central", "marks"):
        for lb in ann.get(kind, []):
            pt = Point(lb["x"], lb["y"])
            assigned_via_leader = False
            if leader_tree is not None:
                l_idxs = [int(i) for i in leader_tree.query(pt.buffer(BEAM_LEADER_TEXT_MAX_MM))]
                l_cands = sorted(
                    (leader_pts[i].distance(pt), i) for i in l_idxs
                )
                l_cands = [c for c in l_cands if c[0] <= BEAM_LEADER_TEXT_MAX_MM]
                if l_cands:
                    ld = leaders[l_cands[0][1]]
                    ap = Point(ld["arrow_pt"])
                    a_idxs = [int(i) for i in tree.query(ap.buffer(BEAM_LEADER_ARROW_MAX_MM))]
                    a_ds = sorted((segs[i].distance(ap), i) for i in a_idxs)
                    a_ds = [d for d in a_ds if d[0] <= BEAM_LEADER_ARROW_MAX_MM]
                    if a_ds and (len(a_ds) == 1 or a_ds[1][0] - a_ds[0][0] >= BEAM_LABEL_OWNER_AMBIGUITY_MM):
                        lb["owner"] = a_ds[0][1]
                        lb["leader_anchored"] = True
                        lb["leader_handle"] = ld.get("handle")
                        assigned_via_leader = True
            if assigned_via_leader:
                continue
            idxs = [int(i) for i in tree.query(pt.buffer(BEAM_LABEL_OWNER_MAX_MM))]
            ds = sorted((segs[i].distance(pt), i) for i in idxs)
            ds = [d for d in ds if d[0] <= BEAM_LABEL_OWNER_MAX_MM]
            if not ds:
                lb["owner"] = None
            elif len(ds) >= 2 and ds[1][0] - ds[0][0] < BEAM_LABEL_OWNER_AMBIGUITY_MM:
                lb["owner"] = None
            else:
                lb["owner"] = ds[0][1]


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
            secs = mark_table["by_key"].get(mk["mark_key"]) or mark_table["by_base"].get(mk["mark_base"])
            if not secs or len(secs) != 1:
                continue
            b_mm, h_mm = next(iter(secs))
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


def detect_beams_from_struct(
    doc_struct,
    struct_info: dict,
    storey_elev_map: dict[str, dict],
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
        ent for ent in iter_filtered_entities(doc_struct, _is_beam_layer, cache_key="beam")
        if ent.dxftype() in ("LINE", "LWPOLYLINE")
    ]
    if not all_beam_ents:
        return all_beams
    all_text_ents = _collect_all_beam_label_entities(doc_struct)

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
        ann = extract_beam_annotations(doc_struct, plan["bbox_mm"], mat, precollected_text_ents=all_text_ents)
        labels = ann["central"]
        mark_table = build_mark_section_table(labels)
        assign_label_owners(ann, [c["res"]["centerline_mm"] for c in paired])
        paired_idx = {id(c): i for i, c in enumerate(paired)}
        chains = build_collinear_beam_chains(paired)
        plan_note_default = _extract_plan_note_default_beam_section(
            doc_struct, plan["bbox_mm"], precollected_text_ents=all_text_ents
        )
        resolved_sections, chain_id_map = resolve_beam_sections_with_chains(
            paired, ann, mark_table, chains, plan_note_default=plan_note_default
        )
        default_h = float(Counter(int(lb["h_mm"]) for lb in labels).most_common(1)[0][0]) if labels else 550.0

        beam_drop = float(struct_info.get("beam_struct_drop_mm", 0.0))
        targets: list[tuple[str, str, float, list[str]]] = []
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
                beam_handles = [
                    str(h).strip()
                    for h in (cand.get("handles") or [])
                    if h is not None and str(h).strip().lower() not in ("", "none", "null")
                ]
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
