# -*- coding: utf-8 -*-
"""
结构-建筑跨专业错位自检引擎（100% 离线自检，零读取 reference.ifc，零题号硬编码）。

基于 `shapely.STRtree` 对单栋建筑的全部导出构件执行 O(N log N) 几何与标高交叉体检，
自动暴露建筑与结构之间的系统性错位并生成按严重级别排序的人工速审队列：
1. 每层 XY 系统性刚体漂移（`SYSTEMATIC_XY_DRIFT`，HIGH）：柱相对墙交点/中心线的有符号偏移中位数 > `xy_tol_mm` 且 MAD <= 25 mm；
2. 建筑包络外孤立柱（`COLUMN_OUTSIDE_ARCH_ENVELOPE`，MEDIUM）：位于本层建筑墙板凸包外 > 500 mm 的柱；
3. 悬空脱节梁（`BEAM_FLOATING_END`，MEDIUM）：长 >= 1000 mm 且两端均未落在任何柱/墙/梁支承范围内的孤立梁；
4. 门窗洞口与结构柱三维冲突（`OPENING_COLUMN_CLASH`，HIGH）：XY 重叠比 > 20% 且 Z 重叠 > 50 mm；
5. 上下层同位柱竖向断层/重叠（`COLUMN_VERTICAL_GAP` / `COLUMN_VERTICAL_OVERLAP`，> `z_tol_mm` 为 HIGH，10..`z_tol_mm` 为 MEDIUM）；
6. 同层楼板与梁顶标高错台（`SLAB_BEAM_TOP_OFFSET`，MEDIUM / HIGH）；
7. 主楼板与双轨结构板顶标高 `dual_levels` 不一致（`SLAB_LEVEL_MISMATCH`，HIGH）。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import re
from typing import Any

import numpy as np
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.strtree import STRtree

from cad2bim.adapters.codex_bridge import clean_handles

_SEVERITY_RANK = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
_EXCLUDED_SLAB_IFC = {"IfcRoof", "IfcFooting"}
_EXCLUDED_SLAB_PREDEF = {"ROOF", "BASESLAB", "PAD_FOOTING", "STRIP_FOOTING", "PILE_CAP"}
_BASEMENT_SID_RE = re.compile(r"^B\d+$", re.IGNORECASE)
_EXPLICIT_GRADE_Z_SOURCES = {
    "beam_plan_explicit_z",
    "explicit_z_top",
    "foundation_top",
    "grade_beam_explicit_z",
}
_GRADE_BEAM_KW = ("地梁", "系梁", "基础梁", "承台梁", "拉梁", "grade_beam", "foundation_beam", "tie_beam")
_GRADE_BEAM_MARK_RE = re.compile(r"^(?:DL|JZL|JCL|CTL|JLL)\d*", re.IGNORECASE)


@dataclass(slots=True)
class _GeomItem:
    el: dict
    eid: str
    sid: str
    cat: str
    poly: Polygon
    cx: float
    cy: float
    zb: float | None
    zt: float | None
    handles: list[str]


def _extract_poly(el: dict) -> Polygon | None:
    gtype = el.get("geometry_type", "vertical_extrusion")
    if gtype == "aggregate_container":
        return None
    if gtype == "triangulated_mesh":
        verts = el.get("vertices_mm") or []
        if len(verts) < 3:
            return None
        pts = [(float(v[0]), float(v[1])) for v in verts if len(v) >= 2]
        if len(pts) < 3:
            return None
        hull = MultiPoint(pts).convex_hull
        return hull if (hull.geom_type == "Polygon" and hull.is_valid and hull.area > 0.0) else None
    prof = el.get("profile_mm") or []
    if len(prof) < 3:
        return None
    try:
        pg = Polygon(prof)
        if not pg.is_valid:
            pg = pg.buffer(0)
        if pg.geom_type == "MultiPolygon":
            pg = max(pg.geoms, key=lambda g: g.area, default=None)
        if pg is None or pg.is_empty or pg.geom_type != "Polygon" or pg.area <= 0.0:
            return None
        return pg
    except Exception:
        return None


def _extract_wall_axis(item: _GeomItem) -> tuple[tuple[float, float], tuple[float, float], float, float, float] | None:
    """返回墙体中心线端点 (a, b)、单位向量 (ux, uy) 与厚度 thick_mm。"""
    cl = item.el.get("centerline_mm")
    thick = item.el.get("thickness_mm")
    a = b = None
    thick_f = float(thick) if (thick is not None and float(thick) > 1.0) else 200.0
    if isinstance(cl, (list, tuple)) and len(cl) == 2:
        a = (float(cl[0][0]), float(cl[0][1]))
        b = (float(cl[1][0]), float(cl[1][1]))
    else:
        mrr = item.poly.minimum_rotated_rectangle
        if not mrr.is_valid or mrr.area <= 0.0:
            return None
        cs = list(mrr.exterior.coords)
        if len(cs) < 5:
            return None
        e1 = math.hypot(cs[1][0] - cs[0][0], cs[1][1] - cs[0][1])
        e2 = math.hypot(cs[2][0] - cs[1][0], cs[2][1] - cs[1][1])
        if e1 <= e2:
            thick_f = e1
            a = (0.5 * (cs[0][0] + cs[1][0]), 0.5 * (cs[0][1] + cs[1][1]))
            b = (0.5 * (cs[2][0] + cs[3][0]), 0.5 * (cs[2][1] + cs[3][1]))
        else:
            thick_f = e2
            a = (0.5 * (cs[1][0] + cs[2][0]), 0.5 * (cs[1][1] + cs[2][1]))
            b = (0.5 * (cs[3][0] + cs[0][0]), 0.5 * (cs[3][1] + cs[0][1]))
    vx, vy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(vx, vy)
    if length < 10.0:
        return None
    return a, b, vx / length, vy / length, thick_f


def _extract_beam_endpoints(item: _GeomItem) -> tuple[tuple[float, float], tuple[float, float], float, float] | None:
    """返回梁中心线起终点 (p0, p1)、长度 L_mm 与梁宽 w_mm。"""
    cl = item.el.get("centerline_mm")
    w_raw = item.el.get("width_mm") or item.el.get("thickness_mm")
    if isinstance(cl, (list, tuple)) and len(cl) == 2:
        p0 = (float(cl[0][0]), float(cl[0][1]))
        p1 = (float(cl[1][0]), float(cl[1][1]))
        length = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if length >= 1.0:
            if w_raw is not None and float(w_raw) > 1.0:
                w = float(w_raw)
            else:
                w = item.poly.area / length
            return p0, p1, length, max(w, 100.0)
    mrr = item.poly.minimum_rotated_rectangle
    if not mrr.is_valid or mrr.area <= 0.0:
        return None
    cs = list(mrr.exterior.coords)
    if len(cs) < 5:
        return None
    e1 = math.hypot(cs[1][0] - cs[0][0], cs[1][1] - cs[0][1])
    e2 = math.hypot(cs[2][0] - cs[1][0], cs[2][1] - cs[1][1])
    if e1 <= e2:
        w, length = e1, e2
        p0 = (0.5 * (cs[0][0] + cs[1][0]), 0.5 * (cs[0][1] + cs[1][1]))
        p1 = (0.5 * (cs[2][0] + cs[3][0]), 0.5 * (cs[2][1] + cs[3][1]))
    else:
        w, length = e2, e1
        p0 = (0.5 * (cs[1][0] + cs[2][0]), 0.5 * (cs[1][1] + cs[2][1]))
        p1 = (0.5 * (cs[3][0] + cs[0][0]), 0.5 * (cs[3][1] + cs[0][1]))
    if length < 1.0:
        return None
    return p0, p1, length, max(w, 100.0)


def _is_main_floor_slab(el: dict) -> bool:
    if el.get("category") != "slab":
        return False
    if el.get("ifc_class") in _EXCLUDED_SLAB_IFC:
        return False
    if el.get("predefined_type") in _EXCLUDED_SLAB_PREDEF:
        return False
    if str(el.get("storey_id") or "") == "RF":
        return False
    prov = el.get("provenance") if isinstance(el.get("provenance"), dict) else {}
    if el.get("is_drop_slab") or prov.get("is_drop_slab"):
        return False
    src_detail = str(prov.get("source_detail") or prov.get("source_type") or "").lower()
    if "drop" in src_detail or "footing" in src_detail or "raft" in src_detail or "roof" in src_detail:
        return False
    if "降板" in str(el.get("storey_name") or ""):
        return False
    return True


def _unwrap_dual_levels(dual_levels: dict | None) -> dict[str, dict]:
    if not isinstance(dual_levels, dict):
        return {}
    if "dual_levels" in dual_levels and isinstance(dual_levels["dual_levels"], dict):
        return dual_levels["dual_levels"]
    return dual_levels


def _is_basement_storey(sid: str, storey_elev_by_id: dict[str, float]) -> bool:
    if _BASEMENT_SID_RE.match((sid or "").strip()):
        return True
    elev = storey_elev_by_id.get(sid)
    return elev is not None and elev < -100.0


def _is_arch_wall_item(w: _GeomItem) -> bool:
    prov = w.el.get("provenance") or {}
    src = str(prov.get("source_detail") or prov.get("source_type") or "")
    if src == "struct_shear_wall_supplemented":
        return False
    if src == "struct_shear_wall" and not prov.get("fused_from_struct") and prov.get("file") == "structure.dxf":
        return False
    return True


def _build_storey_arch_hull(
    walls: list[_GeomItem],
    slabs: list[_GeomItem],
    openings: list[_GeomItem],
    *,
    include_baseslab: bool = False,
) -> Polygon | None:
    env_pts: list[tuple[float, float]] = []
    for w in walls:
        if _is_arch_wall_item(w):
            env_pts.extend(w.poly.exterior.coords)
    for sl in slabs:
        if _is_main_floor_slab(sl.el) or (
            include_baseslab and sl.el.get("predefined_type") == "BASESLAB"
        ):
            env_pts.extend(sl.poly.exterior.coords)
    for op in openings:
        env_pts.extend(op.poly.exterior.coords)
    if len(env_pts) < 3:
        return None
    hull = MultiPoint(env_pts).convex_hull
    return hull if (not hull.is_empty and hull.is_valid) else None


def _is_grade_beam_below_sog(bm: _GeomItem, slab_zt: float) -> bool:
    """判定首层楼板下方 >=300 mm 且携带显式标高/地梁溯源的地梁、系梁或基础梁。"""
    if bm.zt is None or (slab_zt - bm.zt) < 300.0:
        return False
    prov = bm.el.get("provenance") if isinstance(bm.el.get("provenance"), dict) else {}
    z_src = str(prov.get("z_source") or "")
    if z_src in _EXPLICIT_GRADE_Z_SOURCES:
        return True
    raw_ez = prov.get("explicit_z_top_mm")
    if raw_ez is not None:
        try:
            if float(raw_ez) <= slab_zt - 250.0:
                return True
        except (TypeError, ValueError):
            pass
    if prov.get("is_grade_beam") is True or prov.get("is_foundation_beam") is True:
        return True
    meta_text = " ".join(
        str(x)
        for x in (
            prov.get("view_title") or "",
            prov.get("title") or "",
            prov.get("source_detail") or "",
            prov.get("source_type") or "",
            prov.get("label") or "",
            bm.el.get("name") or "",
        )
        if x
    ).lower()
    if any(k in meta_text for k in _GRADE_BEAM_KW):
        return True
    lbl = str(prov.get("label") or "").strip()
    return bool(lbl and _GRADE_BEAM_MARK_RE.match(lbl))


def _is_flush_edge_aligned(
    col_min: float,
    col_max: float,
    col_center: float,
    wall_center: float,
    wall_thick: float,
    flush_tol_mm: float = 15.0,
) -> bool:
    """判断柱与墙在当前轴向上是否外皮或内皮齐平（合法构造偏心而非系统漂移）。"""
    col_w = col_max - col_min
    half_wt = 0.5 * wall_thick
    edge_diff = min(
        abs(col_min - (wall_center - half_wt)),
        abs(col_max - (wall_center + half_wt)),
    )
    if edge_diff > flush_tol_mm:
        return False
    return abs(col_center - wall_center) <= 0.5 * abs(col_w - wall_thick) + flush_tol_mm


def _intersect_extended_axes(
    w1: tuple[tuple[float, float], tuple[float, float], float, float, float],
    w2: tuple[tuple[float, float], tuple[float, float], float, float, float],
    ortho_sin_tol: float,
) -> tuple[float, float] | None:
    (a1, b1, u1x, u1y, t1) = w1
    (a2, b2, u2x, u2y, t2) = w2
    if abs(u1x * u2x + u1y * u2y) > ortho_sin_tol:
        return None
    cross = u1x * u2y - u1y * u2x
    if abs(cross) < 1e-6:
        return None
    dx, dy = a2[0] - a1[0], a2[1] - a1[1]
    s1 = (dx * u2y - dy * u2x) / cross
    ix = a1[0] + s1 * u1x
    iy = a1[1] + s1 * u1y
    l1 = math.hypot(b1[0] - a1[0], b1[1] - a1[1])
    l2 = math.hypot(b2[0] - a2[0], b2[1] - a2[1])
    s2 = (ix - a2[0]) * u2x + (iy - a2[1]) * u2y
    ext1 = min(500.0, 0.5 * t2 + 250.0)
    ext2 = min(500.0, 0.5 * t1 + 250.0)
    if -ext1 <= s1 <= l1 + ext1 and -ext2 <= s2 <= l2 + ext2:
        return (ix, iy)
    return None


def audit_arch_struct_alignment(
    elements: list[dict],
    storeys: list[dict],
    dual_levels: dict | None = None,
    *,
    xy_tol_mm: float = 50.0,
    z_tol_mm: float = 50.0,
    max_review_items: int = 200,
) -> dict[str, Any]:
    """
    执行建筑-结构跨专业对齐自检（XY 系统漂移、孤立柱、悬空梁、门窗撞柱、柱竖向断层/重叠、
    梁板顶错台、主楼板与双轨结构标高偏差），输出总状态、分楼层指标与按严重级别排序的人工速审队列。
    """
    dl_map = _unwrap_dual_levels(dual_levels)

    # 1. 解析全量有效几何构件并按 (storey_id, category) 分组
    by_storey_cat: dict[str, dict[str, list[_GeomItem]]] = defaultdict(lambda: defaultdict(list))
    all_storey_ids_seen: set[str] = set()
    min_zb_by_storey: dict[str, float] = {}
    checked_count = 0

    for el in elements or []:
        if not isinstance(el, dict):
            continue
        pg = _extract_poly(el)
        if pg is None:
            continue
        checked_count += 1
        sid = str(el.get("storey_id") or "")
        cat = str(el.get("category") or "")
        eid = str(el.get("element_id") or "")
        zb = float(el["z_bottom_mm"]) if el.get("z_bottom_mm") is not None else None
        zt = float(el["z_top_mm"]) if el.get("z_top_mm") is not None else None
        c = pg.centroid
        item = _GeomItem(
            el=el,
            eid=eid,
            sid=sid,
            cat=cat,
            poly=pg,
            cx=float(c.x),
            cy=float(c.y),
            zb=zb,
            zt=zt,
            handles=clean_handles(el.get("provenance")),
        )
        by_storey_cat[sid][cat].append(item)
        if sid:
            all_storey_ids_seen.add(sid)
            if zb is not None:
                if sid not in min_zb_by_storey or zb < min_zb_by_storey[sid]:
                    min_zb_by_storey[sid] = zb

    # 排序楼层列表（按 elevation_mm 升序，补充未在 storeys 列表中的构件楼层）
    ordered_storeys: list[str] = []
    seen_ord: set[str] = set()
    elev_by_sid: dict[str, float] = {}
    for st in sorted(storeys or [], key=lambda s: float(s.get("elevation_mm", 0.0))):
        sid = str(st.get("storey_id") or "")
        if sid and sid not in seen_ord:
            seen_ord.add(sid)
            ordered_storeys.append(sid)
            if st.get("elevation_mm") is not None:
                elev_by_sid[sid] = float(st["elevation_mm"])
    extra_sids = sorted(
        [sid for sid in all_storey_ids_seen if sid not in seen_ord],
        key=lambda s: min_zb_by_storey.get(s, 0.0),
    )
    ordered_storeys.extend(extra_sids)
    lowest_non_basement_sid = next(
        (s for s in ordered_storeys if not _is_basement_storey(s, elev_by_sid)),
        None,
    )

    findings: list[dict[str, Any]] = []
    xy_drift_by_storey: dict[str, dict[str, Any]] = {}
    z_consistency_by_storey: dict[str, dict[str, Any]] = {}
    ortho_sin_tol = math.sin(math.radians(5.0))

    def _add_finding(
        code: str,
        severity: str,
        storey_id: str,
        element_ids: list[str],
        metric_mm: float,
        message: str,
        handles: list[str],
        **extra: Any,
    ) -> None:
        dedup_h: list[str] = []
        seen_h: set[str] = set()
        for h in handles:
            if h and h not in seen_h:
                seen_h.add(h)
                dedup_h.append(h)
        rec = {
            "code": code,
            "severity": severity,
            "storey_id": storey_id,
            "element_ids": [e for e in element_ids if e],
            "metric_mm": round(float(metric_mm), 2),
            "message": message,
            "handles": dedup_h[:20],
        }
        if extra:
            rec.update(extra)
        findings.append(rec)

    # 预提取各层墙中心线，供 XY 漂移与支承查询复用
    wall_axes_by_storey: dict[str, list[tuple[tuple[float, float], tuple[float, float], float, float, float] | None]] = {}
    for sid in ordered_storeys:
        w_list = by_storey_cat[sid].get("wall") or []
        wall_axes_by_storey[sid] = [_extract_wall_axis(w) for w in w_list]

    # ------------------------------------------------------------------
    # Part 1: Per-Storey XY Checks (Drift, Orphan Columns, Floating Beams, Opening-Column Clashes)
    # ------------------------------------------------------------------
    for s_idx, sid in enumerate(ordered_storeys):
        walls = by_storey_cat[sid].get("wall") or []
        cols = by_storey_cat[sid].get("column") or []
        beams = by_storey_cat[sid].get("beam") or []
        slabs = by_storey_cat[sid].get("slab") or []
        openings = [
            it
            for cat in ("door", "window")
            for it in (by_storey_cat[sid].get(cat) or [])
            if it.el.get("ifc_class") != "IfcCurtainWall"
        ]

        wall_tree = STRtree([w.poly for w in walls]) if walls else None
        col_tree = STRtree([c.poly for c in cols]) if cols else None
        wall_axes = wall_axes_by_storey[sid]

        # 1a. Per-Storey XY Systematic Drift (Column vs Wall Centerlines/Corners within 500 mm)
        dx_samples: list[float] = []
        dy_samples: list[float] = []
        matched_col_ids: list[str] = []
        matched_col_handles: list[str] = []
        flush_aligned_count = 0
        flush_tol_mm = 15.0

        if wall_tree is not None and cols:
            for col in cols:
                c_pt = Point(col.cx, col.cy)
                near_w_indices = [int(wi) for wi in wall_tree.query(c_pt.buffer(500.0))]
                if not near_w_indices:
                    continue
                near_axes = [(wi, wall_axes[wi]) for wi in near_w_indices if wall_axes[wi] is not None]
                if not near_axes:
                    continue

                cx_min, cy_min, cx_max, cy_max = col.poly.bounds

                # 优先匹配 500 mm 内最近正交墙交点（同时精确约束 X 与 Y）
                # (dist, ix, iy, wt_x, wt_y)
                best_corner: tuple[float, float, float, float | None, float | None] | None = None
                n_na = len(near_axes)
                for i_a in range(n_na):
                    ax_a = near_axes[i_a][1]
                    assert ax_a is not None
                    for i_b in range(i_a + 1, n_na):
                        ax_b = near_axes[i_b][1]
                        assert ax_b is not None
                        pt_ix = _intersect_extended_axes(ax_a, ax_b, ortho_sin_tol)
                        if pt_ix is None:
                            continue
                        d_c = math.hypot(col.cx - pt_ix[0], col.cy - pt_ix[1])
                        if d_c <= 500.0 and (best_corner is None or d_c < best_corner[0]):
                            u1x, u1y, t1 = ax_a[2], ax_a[3], ax_a[4]
                            u2x, u2y, t2 = ax_b[2], ax_b[3], ax_b[4]
                            if abs(u1y) >= 0.85 and abs(u2x) >= 0.85:
                                wt_x, wt_y = t1, t2
                            elif abs(u2y) >= 0.85 and abs(u1x) >= 0.85:
                                wt_x, wt_y = t2, t1
                            else:
                                wt_x, wt_y = None, None
                            best_corner = (d_c, pt_ix[0], pt_ix[1], wt_x, wt_y)

                if best_corner is not None:
                    _, ix, iy, wt_x, wt_y = best_corner
                    flush_x = (
                        wt_x is not None
                        and _is_flush_edge_aligned(cx_min, cx_max, col.cx, ix, wt_x, flush_tol_mm)
                    )
                    flush_y = (
                        wt_y is not None
                        and _is_flush_edge_aligned(cy_min, cy_max, col.cy, iy, wt_y, flush_tol_mm)
                    )
                    eff_dx = 0.0 if flush_x else (col.cx - ix)
                    eff_dy = 0.0 if flush_y else (col.cy - iy)
                    dx_samples.append(eff_dx)
                    dy_samples.append(eff_dy)
                    if flush_x or flush_y:
                        flush_aligned_count += 1
                    matched_col_ids.append(col.eid)
                    matched_col_handles.extend(col.handles)
                    continue

                # 无正交角点时，按墙走向分别向垂直墙（约束 X）与水平墙（约束 Y）投影
                # (eff_delta, raw_delta, is_flush)
                best_dx: tuple[float, float, bool] | None = None
                best_dy: tuple[float, float, bool] | None = None
                best_any: tuple[float, float, float] | None = None
                for _wi, ax in near_axes:
                    assert ax is not None
                    a, b, ux, uy, wt = ax
                    seg_len = math.hypot(b[0] - a[0], b[1] - a[1])
                    t_proj = (col.cx - a[0]) * ux + (col.cy - a[1]) * uy
                    t_clamp = min(seg_len, max(0.0, t_proj))
                    px = a[0] + t_clamp * ux
                    py = a[1] + t_clamp * uy
                    dist = math.hypot(col.cx - px, col.cy - py)
                    if dist > 500.0:
                        continue
                    if abs(uy) >= 0.85 and (-500.0 <= t_proj <= seg_len + 500.0):
                        wx = a[0] + t_proj * ux
                        raw_dx = col.cx - wx
                        if abs(raw_dx) <= 500.0:
                            is_flush = _is_flush_edge_aligned(cx_min, cx_max, col.cx, wx, wt, flush_tol_mm)
                            eff_dx = 0.0 if is_flush else raw_dx
                            if best_dx is None or (abs(eff_dx), abs(raw_dx)) < (abs(best_dx[0]), abs(best_dx[1])):
                                best_dx = (eff_dx, raw_dx, is_flush)
                    elif abs(ux) >= 0.85 and (-500.0 <= t_proj <= seg_len + 500.0):
                        wy = a[1] + t_proj * uy
                        raw_dy = col.cy - wy
                        if abs(raw_dy) <= 500.0:
                            is_flush = _is_flush_edge_aligned(cy_min, cy_max, col.cy, wy, wt, flush_tol_mm)
                            eff_dy = 0.0 if is_flush else raw_dy
                            if best_dy is None or (abs(eff_dy), abs(raw_dy)) < (abs(best_dy[0]), abs(best_dy[1])):
                                best_dy = (eff_dy, raw_dy, is_flush)
                    else:
                        if best_any is None or dist < best_any[0]:
                            best_any = (dist, col.cx - px, col.cy - py)

                got_match = False
                col_flush = False
                if best_dx is not None:
                    dx_samples.append(best_dx[0])
                    col_flush = col_flush or best_dx[2]
                    got_match = True
                if best_dy is not None:
                    dy_samples.append(best_dy[0])
                    col_flush = col_flush or best_dy[2]
                    got_match = True
                if not got_match and best_any is not None:
                    dx_samples.append(best_any[1])
                    dy_samples.append(best_any[2])
                    got_match = True
                if got_match:
                    if col_flush:
                        flush_aligned_count += 1
                    matched_col_ids.append(col.eid)
                    matched_col_handles.extend(col.handles)

        med_dx = float(np.median(dx_samples)) if dx_samples else 0.0
        mad_dx = float(np.median([abs(v - med_dx) for v in dx_samples])) if dx_samples else 0.0
        med_dy = float(np.median(dy_samples)) if dy_samples else 0.0
        mad_dy = float(np.median([abs(v - med_dy) for v in dy_samples])) if dy_samples else 0.0

        drift_x = len(dx_samples) >= 4 and abs(med_dx) > xy_tol_mm and mad_dx <= 25.0
        drift_y = len(dy_samples) >= 4 and abs(med_dy) > xy_tol_mm and mad_dy <= 25.0
        is_systematic_drift = bool(drift_x or drift_y)
        if is_systematic_drift:
            drift_mag = math.hypot(med_dx if drift_x else 0.0, med_dy if drift_y else 0.0)
            _add_finding(
                code="SYSTEMATIC_XY_DRIFT",
                severity="HIGH",
                storey_id=sid,
                element_ids=matched_col_ids[:20],
                metric_mm=drift_mag,
                message=(
                    f"Storey {sid} columns show systematic XY rigid shift "
                    f"(median_dx={med_dx:+.1f} mm, median_dy={med_dy:+.1f} mm, "
                    f"MAD=({mad_dx:.1f}, {mad_dy:.1f}) mm, n={len(matched_col_ids)})"
                ),
                handles=matched_col_handles,
                median_dx_mm=round(med_dx, 2),
                median_dy_mm=round(med_dy, 2),
                sample_count=len(matched_col_ids),
            )

        # 1b. Orphan Columns Outside Arch Envelope (> 500 mm outside wall-slab-opening hull; skip storeys with no arch walls)
        #     地下室（B* / 负标高）使用本层墙+板(含筏板 BASESLAB)+洞口包络，并放行直接支承紧邻上层柱且位于上层建筑包络内的局部地下室基础柱。
        orphan_count = 0
        arch_walls = [w for w in walls if _is_arch_wall_item(w)]
        if arch_walls and cols:
            is_basement = _is_basement_storey(sid, elev_by_sid)
            own_hull = _build_storey_arch_hull(walls, slabs, openings, include_baseslab=is_basement)
            upper_hull: Polygon | None = None
            upper_cols: list[_GeomItem] = []
            upper_col_tree: STRtree | None = None
            if is_basement and (s_idx + 1) < len(ordered_storeys):
                s_hi = ordered_storeys[s_idx + 1]
                u_walls = by_storey_cat[s_hi].get("wall") or []
                u_slabs = by_storey_cat[s_hi].get("slab") or []
                u_openings = [
                    it
                    for cat in ("door", "window")
                    for it in (by_storey_cat[s_hi].get(cat) or [])
                    if it.el.get("ifc_class") != "IfcCurtainWall"
                ]
                upper_hull = _build_storey_arch_hull(u_walls, u_slabs, u_openings)
                upper_cols = by_storey_cat[s_hi].get("column") or []
                upper_col_tree = STRtree([uc.poly for uc in upper_cols]) if upper_cols else None

            if own_hull is not None:
                for col in cols:
                    dist_out = float(col.poly.distance(own_hull))
                    if dist_out <= 500.0:
                        continue
                    if is_basement and upper_hull is not None and upper_col_tree is not None:
                        if float(col.poly.distance(upper_hull)) <= 500.0:
                            supports_upper = False
                            for u_idx in upper_col_tree.query(col.poly.buffer(200.0)):
                                uc = upper_cols[int(u_idx)]
                                cdist = math.hypot(col.cx - uc.cx, col.cy - uc.cy)
                                inter = float(col.poly.intersection(uc.poly).area) if col.poly.intersects(uc.poly) else 0.0
                                union = col.poly.area + uc.poly.area - inter
                                iou = (inter / union) if union > 0.0 else 0.0
                                if cdist > 200.0 and iou < 0.3:
                                    continue
                                if col.zt is not None and uc.zb is not None and abs(uc.zb - col.zt) > 350.0:
                                    continue
                                supports_upper = True
                                break
                            if supports_upper:
                                continue
                    orphan_count += 1
                    _add_finding(
                        code="COLUMN_OUTSIDE_ARCH_ENVELOPE",
                        severity="MEDIUM",
                        storey_id=sid,
                        element_ids=[col.eid],
                        metric_mm=dist_out,
                        message=(
                            f"Column {col.eid} on {sid} lies {dist_out:.1f} mm outside "
                            f"the architectural wall-slab envelope"
                        ),
                        handles=col.handles,
                    )

        # 1c. Floating Beam Ends (length >= 1000 mm, NEITHER end supported by column/wall/other beam)
        floating_beam_count = 0
        if beams:
            # 本层柱+墙 + 相邻层顶/底标高相接的柱+墙（避免屋顶层或楼面层柱存储在下层导致误报）
            support_polys: list[Polygon] = [c.poly for c in cols] + [w.poly for w in walls]
            adj_sids = []
            if s_idx > 0:
                adj_sids.append(ordered_storeys[s_idx - 1])
            if s_idx + 1 < len(ordered_storeys):
                adj_sids.append(ordered_storeys[s_idx + 1])
            adj_polys: list[Polygon] = []
            adj_zs: list[tuple[float | None, float | None]] = []
            for asid in adj_sids:
                for it in (by_storey_cat[asid].get("column") or []) + (by_storey_cat[asid].get("wall") or []):
                    adj_polys.append(it.poly)
                    adj_zs.append((it.zb, it.zt))

            same_sup_tree = STRtree(support_polys) if support_polys else None
            adj_sup_tree = STRtree(adj_polys) if adj_polys else None
            beam_tree = STRtree([b.poly for b in beams])

            for bi, bm in enumerate(beams):
                b_info = _extract_beam_endpoints(bm)
                if b_info is None:
                    continue
                p0, p1, b_len, b_w = b_info
                if b_len < 1000.0:
                    continue
                tol = max(200.0, 0.5 * b_w + 100.0)

                def _end_supported(pt_xy: tuple[float, float]) -> bool:
                    pt = Point(pt_xy)
                    probe = pt.buffer(tol)
                    if same_sup_tree is not None:
                        for si_idx in same_sup_tree.query(probe):
                            if support_polys[int(si_idx)].distance(pt) <= tol:
                                return True
                    if adj_sup_tree is not None and bm.zb is not None and bm.zt is not None:
                        for ai_idx in adj_sup_tree.query(probe):
                            azb, azt = adj_zs[int(ai_idx)]
                            z_touch = (
                                (azt is not None and abs(azt - bm.zt) <= 350.0)
                                or (azb is not None and abs(azb - bm.zb) <= 350.0)
                                or (azt is not None and azb is not None and min(azt, bm.zt) >= max(azb, bm.zb) - 150.0)
                            )
                            if z_touch and adj_polys[int(ai_idx)].distance(pt) <= tol:
                                return True
                    for ob_idx in beam_tree.query(probe):
                        ob_i = int(ob_idx)
                        if ob_i == bi:
                            continue
                        if beams[ob_i].poly.distance(pt) <= tol:
                            return True
                    return False

                if not _end_supported(p0) and not _end_supported(p1):
                    floating_beam_count += 1
                    # 计算到最近支承构件的脱节距离（使用 STRtree 保持 O(log N)）
                    pt0, pt1 = Point(p0), Point(p1)
                    nearest_d = math.inf
                    if same_sup_tree is not None:
                        for pt in (pt0, pt1):
                            ni = int(same_sup_tree.nearest(pt))
                            nearest_d = min(nearest_d, float(support_polys[ni].distance(pt)))
                    for pt in (pt0, pt1):
                        for radius in (2000.0, 10000.0):
                            hit_other = False
                            for ob_idx in beam_tree.query(pt.buffer(radius)):
                                ob_i = int(ob_idx)
                                if ob_i == bi:
                                    continue
                                hit_other = True
                                d_b = float(beams[ob_i].poly.distance(pt))
                                if d_b < nearest_d:
                                    nearest_d = d_b
                            if hit_other:
                                break
                    metric_d = nearest_d if math.isfinite(nearest_d) else b_len
                    _add_finding(
                        code="BEAM_FLOATING_END",
                        severity="MEDIUM",
                        storey_id=sid,
                        element_ids=[bm.eid],
                        metric_mm=metric_d,
                        message=(
                            f"Beam {bm.eid} on {sid} (length={b_len:.0f} mm) has neither end "
                            f"supported within {tol:.0f} mm (nearest support {metric_d:.1f} mm)"
                        ),
                        handles=bm.handles,
                    )

        # 1d. Opening-Column Clashes (XY overlap > 20% of smaller area AND Z overlap > 50 mm)
        clash_count = 0
        if col_tree is not None and openings:
            for op in openings:
                for ci in col_tree.query(op.poly):
                    col = cols[int(ci)]
                    if not op.poly.intersects(col.poly):
                        continue
                    inter_area = float(op.poly.intersection(col.poly).area)
                    min_area = min(op.poly.area, col.poly.area)
                    if min_area <= 0.0:
                        continue
                    xy_ratio = inter_area / min_area
                    if xy_ratio <= 0.20:
                        continue
                    if op.zb is None or op.zt is None or col.zb is None or col.zt is None:
                        continue
                    z_ov = min(op.zt, col.zt) - max(op.zb, col.zb)
                    if z_ov <= 50.0:
                        continue
                    clash_count += 1
                    _add_finding(
                        code="OPENING_COLUMN_CLASH",
                        severity="HIGH",
                        storey_id=sid,
                        element_ids=[op.eid, col.eid],
                        metric_mm=z_ov,
                        message=(
                            f"Opening {op.eid} clashes with column {col.eid} on {sid} "
                            f"(XY overlap={xy_ratio * 100:.1f}%, Z overlap={z_ov:.1f} mm)"
                        ),
                        handles=op.handles + col.handles,
                        xy_overlap_ratio=round(xy_ratio, 3),
                    )

        xy_drift_by_storey[sid] = {
            "median_dx_mm": round(med_dx, 2),
            "median_dy_mm": round(med_dy, 2),
            "mad_dx_mm": round(mad_dx, 2),
            "mad_dy_mm": round(mad_dy, 2),
            "column_wall_matched": len(matched_col_ids),
            "flush_aligned_count": flush_aligned_count,
            "systematic_drift": is_systematic_drift,
            "orphan_column_count": orphan_count,
            "floating_beam_count": floating_beam_count,
            "opening_column_clash_count": clash_count,
        }

        z_consistency_by_storey[sid] = {
            "column_gaps": [],
            "slab_beam_offsets": [],
            "slab_level_mismatches": [],
        }

    # ------------------------------------------------------------------
    # Part 2: Per-Storey Z Elevation & Vertical Continuity
    # ------------------------------------------------------------------
    # 2a. Column Vertical Continuity across adjacent storeys (center_dist <= 150 mm or XY IoU >= 0.5)
    for i in range(len(ordered_storeys) - 1):
        s_lo, s_hi = ordered_storeys[i], ordered_storeys[i + 1]
        lo_cols = by_storey_cat[s_lo].get("column") or []
        hi_cols = by_storey_cat[s_hi].get("column") or []
        if not lo_cols or not hi_cols:
            continue
        hi_tree = STRtree([hc.poly for hc in hi_cols])
        for lc in lo_cols:
            if lc.zt is None:
                continue
            best_hc: _GeomItem | None = None
            best_score = (-1.0, -math.inf)  # (iou, -center_dist)
            for hi_idx in hi_tree.query(lc.poly.buffer(150.0)):
                hc = hi_cols[int(hi_idx)]
                if hc.zb is None:
                    continue
                cdist = math.hypot(lc.cx - hc.cx, lc.cy - hc.cy)
                inter = float(lc.poly.intersection(hc.poly).area) if lc.poly.intersects(hc.poly) else 0.0
                union = lc.poly.area + hc.poly.area - inter
                iou = (inter / union) if union > 0.0 else 0.0
                if cdist <= 150.0 or iou >= 0.5:
                    # 优先匹配竖向最衔接的柱段（避免同层同时存在主柱与屋顶机房短柱时误选机房柱报 3.6 m 假断层）
                    score = (-round(abs(hc.zb - lc.zt), 1), iou, -cdist)
                    if best_hc is None or score > best_score:
                        best_hc = hc
                        best_score = score
            if best_hc is None or best_hc.zb is None:
                continue
            gap = best_hc.zb - lc.zt
            abs_gap = abs(gap)
            if abs_gap > 10.0:
                code = "COLUMN_VERTICAL_GAP" if gap > 0.0 else "COLUMN_VERTICAL_OVERLAP"
                sev = "HIGH" if abs_gap > z_tol_mm else "MEDIUM"
                gap_rec = {
                    "lower": lc.eid,
                    "upper": best_hc.eid,
                    "lower_storey": s_lo,
                    "upper_storey": s_hi,
                    "gap_mm": round(gap, 2),
                    "severity": sev,
                }
                z_consistency_by_storey[s_hi]["column_gaps"].append(gap_rec)
                _add_finding(
                    code=code,
                    severity=sev,
                    storey_id=s_hi,
                    element_ids=[lc.eid, best_hc.eid],
                    metric_mm=abs_gap,
                    message=(
                        f"{s_lo}->{s_hi} column vertical "
                        f"{'gap' if gap > 0 else 'overlap'} of {abs_gap:.1f} mm "
                        f"({lc.eid} z_top={lc.zt:.1f} vs {best_hc.eid} z_bottom={best_hc.zb:.1f})"
                    ),
                    handles=lc.handles + best_hc.handles,
                    lower_storey=s_lo,
                    upper_storey=s_hi,
                    signed_gap_mm=round(gap, 2),
                )

    # 2b. Slab-Beam Top Alignment & 2c. Slab vs dual_levels Consistency
    for sid in ordered_storeys:
        main_slabs = [sl for sl in (by_storey_cat[sid].get("slab") or []) if _is_main_floor_slab(sl.el)]
        beams = by_storey_cat[sid].get("beam") or []
        beam_tree = STRtree([b.poly for b in beams]) if beams else None

        # 2b. Slab-Beam Top Alignment
        if main_slabs and beam_tree is not None:
            for sl in main_slabs:
                if sl.zt is None:
                    continue
                # 按偏差分桶汇总，避免同一块板下百根梁刷屏人工速审队列
                buckets: dict[int, list[tuple[_GeomItem, float]]] = defaultdict(list)
                for bi in beam_tree.query(sl.poly):
                    bm = beams[int(bi)]
                    if bm.zt is None or not sl.poly.intersects(bm.poly):
                        continue
                    inter = float(sl.poly.intersection(bm.poly).area)
                    if inter < 10_000.0 and (bm.poly.area <= 0.0 or inter / bm.poly.area <= 0.20):
                        continue
                    diff = sl.zt - bm.zt
                    if abs(diff) > z_tol_mm:
                        b_key = int(round(diff / 10.0))
                        buckets[b_key].append((bm, diff))
                for _bk, pairs in sorted(buckets.items(), key=lambda kv: -max(abs(d) for _, d in kv[1])):
                    med_off = float(np.median([d for _, d in pairs]))
                    abs_off = abs(med_off)
                    is_ground_grade_beam = (
                        sid == lowest_non_basement_sid
                        and med_off >= 300.0
                        and all(_is_grade_beam_below_sog(bm, sl.zt) for bm, _ in pairs)
                    )
                    if is_ground_grade_beam:
                        code = "GROUND_GRADE_BEAM_BELOW_SOG"
                        sev = "LOW"
                        msg = (
                            f"Ground slab-on-grade {sl.eid} on {sid} (z={sl.zt:.1f} mm) sits above "
                            f"{len(pairs)} explicit grade/foundation beam(s) by {med_off:+.1f} mm"
                        )
                    else:
                        code = "SLAB_BEAM_TOP_OFFSET"
                        sev = "HIGH" if abs_off > max(100.0, 2.0 * z_tol_mm) else "MEDIUM"
                        msg = (
                            f"Slab {sl.eid} on {sid} top (z={sl.zt:.1f} mm) differs from "
                            f"{len(pairs)} overlapping beam(s) by {med_off:+.1f} mm"
                        )
                    b_ids = [bm.eid for bm, _ in pairs]
                    b_handles = [h for bm, _ in pairs[:10] for h in bm.handles]
                    off_rec = {
                        "code": code,
                        "slab_id": sl.eid,
                        "beam_ids": b_ids[:10],
                        "beam_count": len(pairs),
                        "offset_mm": round(med_off, 2),
                        "severity": sev,
                    }
                    z_consistency_by_storey[sid]["slab_beam_offsets"].append(off_rec)
                    _add_finding(
                        code=code,
                        severity=sev,
                        storey_id=sid,
                        element_ids=[sl.eid, *b_ids[:10]],
                        metric_mm=abs_off,
                        message=msg,
                        handles=sl.handles + b_handles,
                        signed_offset_mm=round(med_off, 2),
                        beam_count=len(pairs),
                    )

        # 2c. Slab vs dual_levels Consistency
        dl_entry = dl_map.get(sid)
        target_struct_z: float | None = None
        if isinstance(dl_entry, dict):
            if dl_entry.get("struct_fill_to_arch_applied") and dl_entry.get("arch_finish_z_mm") is not None:
                target_struct_z = float(dl_entry["arch_finish_z_mm"])
            elif dl_entry.get("struct_top_z_mm") is not None:
                target_struct_z = float(dl_entry["struct_top_z_mm"])
        if target_struct_z is not None and main_slabs:
            for sl in main_slabs:
                if sl.zt is None:
                    continue
                diff = sl.zt - target_struct_z
                abs_diff = abs(diff)
                if abs_diff > z_tol_mm:
                    mm_rec = {
                        "slab_id": sl.eid,
                        "slab_z_top_mm": round(sl.zt, 2),
                        "expected_struct_top_z_mm": round(target_struct_z, 2),
                        "offset_mm": round(diff, 2),
                    }
                    z_consistency_by_storey[sid]["slab_level_mismatches"].append(mm_rec)
                    _add_finding(
                        code="SLAB_LEVEL_MISMATCH",
                        severity="HIGH",
                        storey_id=sid,
                        element_ids=[sl.eid],
                        metric_mm=abs_diff,
                        message=(
                            f"Slab {sl.eid} on {sid} z_top={sl.zt:.1f} mm differs from "
                            f"dual_levels struct_top_z={target_struct_z:.1f} mm by {diff:+.1f} mm"
                        ),
                        handles=sl.handles,
                        signed_offset_mm=round(diff, 2),
                        expected_struct_top_z_mm=round(target_struct_z, 2),
                        actual_slab_top_z_mm=round(sl.zt, 2),
                    )

    # ------------------------------------------------------------------
    # Part 3: Summary & Ranked Human Fast-Review Queue
    # ------------------------------------------------------------------
    findings.sort(
        key=lambda f: (
            _SEVERITY_RANK.get(str(f["severity"]), 9),
            -float(f["metric_mm"]),
            str(f["code"]),
            str(f["storey_id"]),
        )
    )
    high_count = sum(1 for f in findings if f["severity"] == "HIGH")
    medium_count = sum(1 for f in findings if f["severity"] == "MEDIUM")
    low_count = sum(1 for f in findings if f["severity"] == "LOW")
    counts_by_code = dict(Counter(str(f["code"]) for f in findings))

    if high_count > 0:
        status = "CRITICAL_DRIFT"
    elif medium_count > 0:
        status = "WARN"
    else:
        status = "OK"

    return {
        "status": status,
        "summary": {
            "total_elements_checked": checked_count,
            "high_count": high_count,
            "medium_count": medium_count,
            "low_count": low_count,
            "issue_counts_by_code": counts_by_code,
        },
        "xy_drift_by_storey": xy_drift_by_storey,
        "z_consistency_by_storey": z_consistency_by_storey,
        "review_queue": findings[: max(0, int(max_review_items))],
    }
