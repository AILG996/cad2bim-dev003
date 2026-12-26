# -*- coding: utf-8 -*-
"""主楼包络、屋面坡线与高程提取、洞口宿主重绑定、标准层复制与柱负证据区。"""

from __future__ import annotations

import math
import re

from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree

from cad2bim.geo.grid_aligner import apply_transform_2d
from cad2bim.views.dxf_utils import (
    get_text_anchor_xy,
    get_text_content,
    is_grid_bubble_layer,
    iter_grid_entities,
)

ROOF_SPOT_Z_RE = re.compile(r"^(?:%%[pP]|±|\+)?(\d+\.\d{2,3})$")
ROOF_SLOPE_PCT_RE = re.compile(r"(\d{2}(?:\.\d+)?)\s*%")


def is_pitched_roof_building(
    doc_arch,
    doc_struct,
    views: list[dict],
    roof_spot_pts_mm: list[tuple[float, float, float]],
    top_eave_z_mm: float,
    roof_lines_mm: list[tuple[tuple[float, float], tuple[float, float]]] | None = None,
) -> bool:
    """通用坡屋面判定：须同时具备高程点跨度与几何斜线/坡度百分比证据。"""
    if len(roof_spot_pts_mm) < 6:
        return False
    zs = [float(p[2]) for p in roof_spot_pts_mm]
    if max(zs) <= float(top_eave_z_mm) + 800.0:
        return False
    if not any(abs(z - float(top_eave_z_mm)) <= 600.0 for z in zs):
        return False
    if len({round(z / 100.0) for z in zs}) < 3:
        return False

    diag_cnt = 0
    for (ax, ay), (bx, by) in (roof_lines_mm or []):
        dx, dy = float(bx) - float(ax), float(by) - float(ay)
        ln = math.hypot(dx, dy)
        if ln < 1000.0:
            continue
        ang_deg = abs(math.degrees(math.atan2(abs(dy), abs(dx))))
        if 10.0 <= ang_deg <= 80.0:
            diag_cnt += 1
    if diag_cnt >= 2:
        return True

    roof_views = [v for v in views if v.get("is_roof") or v.get("view_id") == "RF"]
    for rv in roof_views:
        x0, y0, x1, y1 = rv["bbox_mm"]
        for ent in doc_arch.modelspace().query("TEXT MTEXT"):
            tx, ty = get_text_anchor_xy(ent)
            if not (x0 <= tx <= x1 and y0 <= ty <= y1):
                continue
            txt = get_text_content(ent)
            for m in ROOF_SLOPE_PCT_RE.finditer(txt):
                val = float(m.group(1))
                if 15.0 <= val <= 80.0:
                    return True
    return False


def rect_profile_from_center(cx: float, cy: float, ang_rad: float, width_mm: float, thick_mm: float) -> list[list[float]]:
    ux, uy = math.cos(ang_rad), math.sin(ang_rad)
    nx, ny = -uy, ux
    hw, ht = width_mm * 0.5, thick_mm * 0.5
    return [
        [round(cx - ux * hw - nx * ht, 2), round(cy - uy * hw - ny * ht, 2)],
        [round(cx + ux * hw - nx * ht, 2), round(cy + uy * hw - ny * ht, 2)],
        [round(cx + ux * hw + nx * ht, 2), round(cy + uy * hw + ny * ht, 2)],
        [round(cx - ux * hw + nx * ht, 2), round(cy - uy * hw + ny * ht, 2)],
    ]


def build_column_negative_zones(
    stairwells_by_storey: dict[str, list],
    beams_by_storey: dict[str, list[dict]],
    storey_elev_map: dict[str, dict],
) -> dict[str, list[tuple[Polygon, str]]]:
    """柱竖向补缺的负证据区：楼梯井与深转换梁（h >= 900 mm）跨中段。"""
    sorted_sids = sorted(storey_elev_map, key=lambda s: float(storey_elev_map[s]["z_bottom_mm"]))
    out: dict[str, list[tuple[Polygon, str]]] = {}
    for i, sid in enumerate(sorted_sids):
        zones: list[tuple[Polygon, str]] = []
        for w in stairwells_by_storey.get(sid, []) or []:
            if w is not None and getattr(w, "is_valid", False) and w.area > 0:
                zones.append((w, "stairwell"))
        near_sids = [sid] + ([sorted_sids[i + 1]] if i + 1 < len(sorted_sids) else [])
        for ns in near_sids:
            for b in beams_by_storey.get(ns, []) or []:
                if float(b.get("height_mm") or 0.0) < 900.0 or not b.get("centerline_mm"):
                    continue
                (ax, ay), (bx, by) = b["centerline_mm"]
                ln = math.hypot(bx - ax, by - ay)
                if ln <= 2000.0:
                    continue
                ux, uy = (bx - ax) / ln, (by - ay) / ln
                core = LineString([(ax + ux * 800.0, ay + uy * 800.0), (bx - ux * 800.0, by - uy * 800.0)])
                zones.append((core.buffer(0.4 * float(b.get("width_mm") or 300.0), cap_style=2), "transfer_beam"))
        if zones:
            out[sid] = zones
    return out


def build_main_building_envelope(
    f1_frame: dict | None,
    walls_by_storey: dict[str, list[dict]],
    grid_margin_mm: float = 3000.0,
    wall_margin_mm: float = 2500.0,
) -> Polygon | None:
    """基于首层主轴网外接框与各层墙体主要连通块构建通用建筑主包络。"""
    parts: list[Polygon] = []
    if f1_frame:
        gx = f1_frame.get("global_x_axes_mm") or {}
        gy = f1_frame.get("global_y_axes_mm") or {}
        if len(gx) >= 2 and len(gy) >= 2:
            x0, x1 = min(gx.values()), max(gx.values())
            y0, y1 = min(gy.values()), max(gy.values())
            if (x1 - x0) >= 2000.0 and (y1 - y0) >= 2000.0:
                parts.append(box(x0 - grid_margin_mm, y0 - grid_margin_mm, x1 + grid_margin_mm, y1 + grid_margin_mm))

    w_polys = []
    for storey_walls in walls_by_storey.values():
        for w in storey_walls:
            prof = w.get("profile_mm")
            if prof and len(prof) >= 3:
                p = Polygon(prof)
                if p.is_valid and p.area > 0:
                    w_polys.append(p.buffer(wall_margin_mm, join_style=2))
    if w_polys:
        u = unary_union(w_polys)
        if not u.is_empty:
            if u.geom_type == "MultiPolygon":
                max_area = max(g.area for g in u.geoms)
                for g in u.geoms:
                    if g.area >= max(15_000_000.0, 0.10 * max_area):
                        parts.append(Polygon(g.exterior))
            else:
                parts.append(Polygon(u.exterior))

    if not parts:
        return None
    env = unary_union(parts)
    return env if not env.is_empty else None


def is_roof_line_layer(layer_name: str) -> bool:
    u = layer_name.upper()
    if not (("ROOF" in u) or ("屋" in layer_name)):
        return False
    return not any(
        s in u for s in ("TEXT", "DIM", "SYMB", "HATCH", "NOTE", "GRID", "DRNG", "DRAIN", "SLOPE")
    ) and not any(s in layer_name for s in ("标注", "文字", "填充", "排水", "坡度", "找坡"))


def extract_roof_skeleton_lines_with_handles(
    doc_arch,
    views: list[dict],
    frames: dict[str, dict],
) -> tuple[list[tuple[tuple[float, float], tuple[float, float]]], list[str]]:
    """从已对齐的屋顶平面图提取屋面坡线/屋脊/檐口线段与真实句柄。"""
    roof_views = [v for v in views if (v.get("is_roof") or v.get("view_id") == "RF") and v["view_id"] in frames]
    if not roof_views:
        return [], []

    out_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    out_handles: list[str] = []
    for rv in roof_views:
        x0, y0, x1, y1 = rv["bbox_mm"]
        mat = frames[rv["view_id"]]["transform_2d"]
        for ent in doc_arch.modelspace().query("LINE"):
            if not is_roof_line_layer(ent.dxf.layer):
                continue
            s, t = ent.dxf.start, ent.dxf.end
            mx, my = (float(s.x) + float(t.x)) * 0.5, (float(s.y) + float(t.y)) * 0.5
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            ga = apply_transform_2d((float(s.x), float(s.y)), mat)
            gb = apply_transform_2d((float(t.x), float(t.y)), mat)
            if math.hypot(gb[0] - ga[0], gb[1] - ga[1]) >= 300.0:
                out_segs.append(((float(ga[0]), float(ga[1])), (float(gb[0]), float(gb[1]))))
                raw_h = ent.dxf.get("handle", None)
                out_handles.append(str(raw_h).strip() if (raw_h is not None and str(raw_h).strip()) else "")
    return out_segs, out_handles


def extract_roof_skeleton_lines(
    doc_arch,
    views: list[dict],
    frames: dict[str, dict],
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    segs, _ = extract_roof_skeleton_lines_with_handles(doc_arch, views, frames)
    return segs


def extract_void_texts_by_storey(
    doc_arch,
    views: list[dict],
    frames: dict[str, dict],
) -> dict[str, list[tuple[float, float, str]]]:
    """从各层已对齐建筑平面图收集明确洞口/中庭/挑空文字。"""
    void_kws = ("洞", "挑空", "上空", "天井", "中庭", "采光井", "板洞", "电梯井")
    out: dict[str, list[tuple[float, float, str]]] = {}
    for v in views:
        vid = v["view_id"]
        if vid not in frames or v.get("is_roof") or vid == "RF":
            continue
        x0, y0, x1, y1 = v["bbox_mm"]
        mat = frames[vid]["transform_2d"]
        sids = list(v.get("storey_ids", [vid]))
        for ent in doc_arch.modelspace().query("TEXT MTEXT"):
            tx, ty = get_text_anchor_xy(ent)
            if not (x0 <= tx <= x1 and y0 <= ty <= y1):
                continue
            txt = get_text_content(ent).strip()
            if not txt or len(txt) > 16:
                continue
            if any(kw in txt for kw in void_kws):
                gx, gy = apply_transform_2d((tx, ty), mat)
                for sid in sids:
                    out.setdefault(sid, []).append((float(gx), float(gy), txt))
    return out


def extract_roof_spot_elevations(
    doc_arch,
    views: list[dict],
    frames: dict[str, dict],
    top_eave_z_mm: float,
) -> list[tuple[float, float, float]]:
    """从已对齐的屋顶平面图提取全局坐标系下的屋面高程点。"""
    roof_views = [v for v in views if (v.get("is_roof") or v.get("view_id") == "RF") and v["view_id"] in frames]
    if not roof_views:
        return []

    axis_circles: list[tuple[float, float, float]] = []
    for ent in iter_grid_entities(doc_arch):
        if ent.dxftype() == "CIRCLE" and is_grid_bubble_layer(ent.dxf.layer):
            r = float(ent.dxf.radius)
            if 120.0 <= r <= 1500.0:
                c = ent.dxf.center
                axis_circles.append((float(c.x), float(c.y), r))

    z_lo = float(top_eave_z_mm) - 500.0
    z_hi = float(top_eave_z_mm) + 6000.0
    spot_pts: list[tuple[float, float, float]] = []

    for rv in roof_views:
        x0, y0, x1, y1 = rv["bbox_mm"]
        mat = frames[rv["view_id"]]["transform_2d"]
        local_circles = [
            (cx, cy, r) for cx, cy, r in axis_circles
            if (x0 - r) <= cx <= (x1 + r) and (y0 - r) <= cy <= (y1 + r)
        ]
        for ent in doc_arch.modelspace().query("TEXT MTEXT"):
            tx, ty = get_text_anchor_xy(ent)
            if not (x0 <= tx <= x1 and y0 <= ty <= y1):
                continue
            txt = get_text_content(ent).strip()
            if not txt or "%" in txt:
                continue
            m = ROOF_SPOT_Z_RE.match(txt)
            if not m:
                continue
            zm = float(m.group(1)) * 1000.0
            if not (z_lo <= zm <= z_hi):
                continue
            if any(math.hypot(tx - cx, ty - cy) <= r * 1.15 for cx, cy, r in local_circles):
                continue
            gx, gy = apply_transform_2d((tx, ty), mat)
            spot_pts.append((float(gx), float(gy), float(zm)))
    return spot_pts


def partition_elements_by_envelope(
    elems: list[dict],
    env_poly: Polygon | None,
) -> tuple[list[dict], list[dict]]:
    """划分主楼包络内保留构件与包络外暂缓构件（严禁静默丢弃）。"""
    if env_poly is None or not elems:
        return elems, []
    kept: list[dict] = []
    dropped: list[dict] = []
    for el in elems:
        prof = el.get("profile_mm")
        if not prof or len(prof) < 3:
            dropped.append(el)
            continue
        p = Polygon(prof)
        if not p.is_valid:
            dropped.append(el)
            continue
        if env_poly.contains(p.centroid):
            kept.append(el)
        else:
            dropped.append(el)
    return kept, dropped


def filter_elements_by_envelope(elems: list[dict], env_poly: Polygon | None) -> list[dict]:
    kept, _ = partition_elements_by_envelope(elems, env_poly)
    return kept


def rebind_opening_hosts(openings: list[dict], walls: list[dict]) -> int:
    """在标准层展开与墙体留洞切分后，确保门窗/幕墙 host_id 指向当层真实墙体。"""
    if not openings or not walls:
        return 0
    wall_by_storey: dict[str, list[dict]] = {}
    for w in walls:
        wall_by_storey.setdefault(str(w.get("storey_id", "")), []).append(w)

    tree_cache: dict[str, tuple[list[dict], list[Polygon], STRtree]] = {}
    rebound = 0
    for op in openings:
        sid = str(op.get("storey_id", ""))
        swalls = wall_by_storey.get(sid)
        if not swalls:
            continue
        id_set = {w["element_id"] for w in swalls}
        hid = op.get("host_id")
        if hid in id_set:
            continue
        prof = op.get("void_profile_mm") or op.get("profile_mm")
        if not prof or len(prof) < 3:
            op["host_id"] = None
            continue
        op_poly = Polygon(prof)
        if not op_poly.is_valid or op_poly.area <= 0:
            op["host_id"] = None
            continue
        if sid not in tree_cache:
            w_list: list[dict] = []
            w_polys: list[Polygon] = []
            for w in swalls:
                wp = Polygon(w["profile_mm"]) if w.get("profile_mm") else None
                if wp is not None and wp.is_valid and wp.area > 0:
                    w_list.append(w)
                    w_polys.append(wp)
            if not w_polys:
                op["host_id"] = None
                continue
            tree_cache[sid] = (w_list, w_polys, STRtree(w_polys))
        w_list, w_polys, w_tree = tree_cache[sid]
        query_geom = op_poly.buffer(80.0)
        best_id = None
        best_score = None
        for idx in w_tree.query(query_geom):
            idx = int(idx)
            wp = w_polys[idx]
            inter_a = op_poly.buffer(30.0).intersection(wp).area
            dist_v = op_poly.distance(wp)
            if dist_v > 150.0 and inter_a <= 0.0:
                continue
            wid = w_list[idx]["element_id"]
            is_infill = 1 if ("-SL" in wid or "-LN" in wid) else 0
            score = (is_infill, -inter_a, dist_v)
            if best_score is None or score < best_score:
                best_score = score
                best_id = wid
        if best_id is not None:
            op["host_id"] = best_id
            rebound += 1
        else:
            op["host_id"] = None
    return rebound


def clone_to_storey(
    elems: list[dict],
    prefix: str,
    sid: str,
    elev: dict,
    base_zb: float,
    view_id: str,
    is_expanded: bool,
) -> list[dict]:
    """将标准层识别出的构件平移复制到指定楼层标高并分配全局唯一 element_id。"""
    dz = float(elev["z_bottom_mm"]) - base_zb
    cloned: list[dict] = []
    for idx, el in enumerate(elems, start=1):
        ce = dict(el)
        ce["element_id"] = f"{prefix}-{sid}-{idx:03d}"
        ce["storey_id"] = sid
        ce["storey_name"] = elev["storey_name"]
        ce["z_bottom_mm"] = round(float(el["z_bottom_mm"]) + dz, 2)
        ce["z_top_mm"] = round(float(el["z_top_mm"]) + dz, 2)
        if is_expanded:
            ce["provenance"] = {**el.get("provenance", {}), "expanded_from_view": view_id}
        cloned.append(ce)
    return cloned
