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

from shapely.geometry import LineString, Polygon
from shapely.strtree import STRtree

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
            segs.append({
                "handle": ent.dxf.handle,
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
            candidates.append({
                "i": i,
                "j": j,
                "ti": _seg_proj_interval(sa["seg_mm"], res),
                "tj": _seg_proj_interval(segs[j]["seg_mm"], res),
                "res": res,
                "poly": poly,
                "handles": [sa["handle"], segs[j]["handle"]],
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
        ent for ent in iter_filtered_entities(doc_struct, _is_beam_layer)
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
        labels = _extract_beam_labels_global(doc_struct, plan["bbox_mm"], mat, precollected_text_ents=all_text_ents)
        default_h = float(Counter(int(lb["h_mm"]) for lb in labels).most_common(1)[0][0]) if labels else 550.0

        beam_drop = float(struct_info.get("beam_struct_drop_mm", 0.0))
        targets: list[tuple[str, str, float]] = []
        if target_sids:
            for sid in target_sids:
                elev = storey_elev_map[sid]
                raw_z = float(elev["z_bottom_mm"])
                # 若结构图显式声明“结构基准楼面标高”且存在统一 -100 mm 降标高，则在室内标准层扣减
                z_top = (
                    raw_z - beam_drop
                    if (beam_drop > 0.0 and not sid.startswith("B") and sid not in ("F1", "RF", "ATTIC"))
                    else raw_z
                )
                targets.append((sid, elev["storey_name"], z_top))
        elif explicit_z is not None:
            ez_f = float(explicit_z)
            fallback_sid = min(
                storey_elev_map.keys(),
                key=lambda s: abs(float(storey_elev_map[s]["z_bottom_mm"]) - ez_f),
            )
            targets.append((fallback_sid, storey_elev_map[fallback_sid]["storey_name"], ez_f))

        for sid, sname, z_top in targets:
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
                h_mm, lbl_text = _match_beam_height(res["centerline_mm"], res["thickness_mm"], labels, default_h)
                z_bot = z_top - h_mm
                exist_polys.append(poly)
                added_this_target += 1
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
                    "provenance": {
                        "file": "structure.dxf",
                        "view_id": plan["view_id"],
                        "handles": cand["handles"],
                        "label": lbl_text,
                        "source_type": "struct_double_line_beam",
                    },
                    "confidence": 0.72 if lbl_text else 0.55,
                    "warnings": [],
                })
            if is_dedicated and added_this_target > 0:
                dedicated_covered_sids[sid] = dedicated_covered_sids.get(sid, 0) + added_this_target
    return all_beams
