# -*- coding: utf-8 -*-
"""主楼包络、屋面坡线与高程提取、洞口宿主重绑定、标准层复制与柱负证据区。"""

from __future__ import annotations

import copy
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


def _is_infill_wall(wall: dict) -> bool:
    prov = wall.get("provenance") or {}
    if prov.get("source_detail") == "opening_infill_wall" or prov.get("source_type") == "opening_infill_wall":
        return True
    wid = str(wall.get("element_id") or "")
    return ("-SL" in wid) or ("-LN" in wid)


def rebind_opening_hosts(openings: list[dict], walls: list[dict]) -> int:
    """
    在标准层展开与墙体留洞切分后，确保门窗/幕墙 host_id 指向当层真实、几何贴合的宿主墙。

    关键防线：
    - 绝不因 `hid in id_set` 就盲目信任旧 host_id：必须同时校验目标墙与洞口距离 <= 50 mm，
      彻底阻断切墙重编号造成的跨区撞号（如 10–90 m 远端无关墙）。
    - 优先按血缘（logical_wall_id / split_candidate_wall_ids）绑定贴合的实墙端（dist <= 20 mm）；
      若洞口夹在双柱/T形墙间无侧实墙，则优先绑定属于该洞口自身的过梁/窗台墙带，避免吸附到百毫米外无关墙。
    """
    if not openings or not walls:
        return 0
    wall_by_storey: dict[str, list[dict]] = {}
    for w in walls:
        wall_by_storey.setdefault(str(w.get("storey_id", "")), []).append(w)

    tree_cache: dict[str, tuple[list[dict], list[Polygon], STRtree, dict[str, tuple[dict, Polygon]]]] = {}
    rebound = 0
    for op in openings:
        sid = str(op.get("storey_id", ""))
        swalls = wall_by_storey.get(sid)
        if not swalls:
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
            by_id_map: dict[str, tuple[dict, Polygon]] = {}
            for w in swalls:
                wp = Polygon(w["profile_mm"]) if w.get("profile_mm") else None
                if wp is not None and wp.is_valid and wp.area > 0:
                    w_list.append(w)
                    w_polys.append(wp)
                    by_id_map[str(w["element_id"])] = (w, wp)
            if not w_polys:
                op["host_id"] = None
                continue
            tree_cache[sid] = (w_list, w_polys, STRtree(w_polys), by_id_map)
        w_list, w_polys, w_tree, by_id_map = tree_cache[sid]

        hid = op.get("host_id")
        if hid and str(hid) in by_id_map:
            cur_w, cur_wp = by_id_map[str(hid)]
            if op_poly.distance(cur_wp) <= 50.0:
                continue

        op_id = str(op.get("element_id") or "")
        op_prov = op.get("provenance") or {}
        op_logical = str(op_prov.get("logical_host_wall_id") or "")
        split_cands = set(str(x) for x in (op_prov.get("split_candidate_wall_ids") or []) if x)

        query_geom = op_poly.buffer(80.0)
        cand_indices = set(int(idx) for idx in w_tree.query(query_geom))
        if split_cands:
            for idx_w, w_item in enumerate(w_list):
                if str(w_item.get("element_id") or "") in split_cands:
                    cand_indices.add(idx_w)

        best_id = None
        best_score = None
        for idx in cand_indices:
            w_item = w_list[idx]
            wp = w_polys[idx]
            inter_a = op_poly.buffer(30.0).intersection(wp).area
            dist_v = op_poly.distance(wp)
            if dist_v > 150.0 and inter_a <= 0.0:
                continue
            wid = str(w_item["element_id"])
            w_prov = w_item.get("provenance") or {}
            is_infill = _is_infill_wall(w_item)
            is_own_infill = bool(is_infill and op_id and str(w_prov.get("opening_id") or "") == op_id)
            w_logical = str(w_prov.get("logical_wall_id") or "")
            same_lineage = bool(
                (wid in split_cands)
                or (op_logical and w_logical and op_logical == w_logical)
            )
            if (not is_infill) and dist_v <= 20.0:
                tier = 0
            elif is_own_infill and dist_v <= 20.0:
                tier = 1
            elif is_infill and dist_v <= 20.0:
                tier = 2
            elif not is_infill:
                tier = 3
            else:
                tier = 4
            score = (tier, 0 if same_lineage else 1, round(dist_v, 3), -inter_a)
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
    *,
    id_map_out: dict[str, str] | None = None,
) -> list[dict]:
    """将标准层识别出的构件平移复制到指定楼层标高并分配全局唯一 element_id，保留可逆旧号映射。"""
    dz = float(elev["z_bottom_mm"]) - base_zb
    cloned: list[dict] = []
    for idx, el in enumerate(elems, start=1):
        old_id = str(el.get("element_id") or "")
        new_id = f"{prefix}-{sid}-{idx:03d}"
        ce = dict(el)
        ce["element_id"] = new_id
        ce["storey_id"] = sid
        ce["storey_name"] = elev["storey_name"]
        ce["z_bottom_mm"] = round(float(el["z_bottom_mm"]) + dz, 2)
        ce["z_top_mm"] = round(float(el["z_top_mm"]) + dz, 2)
        prov = copy.deepcopy(el.get("provenance") or {})
        if old_id:
            prov["pre_clone_element_id"] = old_id
            if id_map_out is not None:
                id_map_out[old_id] = new_id
        if is_expanded:
            prov["expanded_from_view"] = view_id
        ce["provenance"] = prov
        cloned.append(ce)
    return cloned


def remap_storey_clone_relations(
    cloned_walls: list[dict],
    cloned_openings: list[dict],
    wall_id_map: dict[str, str],
    opening_id_map: dict[str, str],
    *,
    split_lineage: list[dict] | None = None,
    storey_id: str = "",
    lineage_edges_out: list[dict] | None = None,
) -> dict[str, int]:
    """
    在单层克隆与重编号完成后，精确重映射门窗宿主、补墙 opening_id 与切墙血缘边：
    1. 补墙（opening_infill_wall）的 `opening_id` 同步更新为最终门窗编号，并保留 `source_opening_id`；
    2. 门窗的 `host_id` 若指向被切分前的旧墙，清空旧号防撞号，写入 `logical_host_wall_id` 与
       `split_candidate_wall_ids`，交由 `rebind_opening_hosts` 绑定到真正的切分子墙；
    3. 产出真实可追溯的 `lineage_edges_out` 供 `EvidenceGraph.record_lineage` 持久化。
    """
    split_old_to_final: dict[str, list[str]] = {}
    split_old_handles: dict[str, list[str]] = {}
    for edge in (split_lineage or []):
        old_wid = str(edge.get("old_id") or "").strip()
        if not old_wid:
            continue
        mapped_children = [
            wall_id_map[cid]
            for cid in (edge.get("new_ids") or [])
            if cid in wall_id_map
        ]
        if mapped_children:
            split_old_to_final[old_wid] = mapped_children
            split_old_handles[old_wid] = list(edge.get("handles") or [])

    infill_remapped = 0
    host_remapped = 0
    host_cleared_for_split = 0
    sid_prefix = f"{storey_id}:" if storey_id else ""

    for w in cloned_walls:
        prov = w.setdefault("provenance", {})
        raw_logical = str(prov.get("logical_wall_id") or prov.get("parent_wall_id") or prov.get("pre_clone_element_id") or "")
        if raw_logical:
            prov["logical_wall_id"] = f"{sid_prefix}{raw_logical}"
        raw_parent = str(prov.get("parent_wall_id") or "")
        if raw_parent and raw_parent in wall_id_map and raw_parent not in split_old_to_final:
            prov["parent_wall_id"] = wall_id_map[raw_parent]
        if _is_infill_wall(w):
            old_op = str(prov.get("opening_id") or prov.get("source_opening_id") or "")
            if old_op and old_op in opening_id_map:
                new_op = opening_id_map[old_op]
                if old_op != new_op:
                    prov.setdefault("source_opening_id", old_op)
                prov["opening_id"] = new_op
                infill_remapped += 1

    for op in cloned_openings:
        prov = op.setdefault("provenance", {})
        raw_host = str(op.get("host_id") or "").strip()
        if not raw_host:
            continue
        if raw_host in split_old_to_final:
            prov["logical_host_wall_id"] = f"{sid_prefix}{raw_host}"
            prov["split_candidate_wall_ids"] = list(split_old_to_final[raw_host])
            op["host_id"] = None
            host_cleared_for_split += 1
        elif raw_host in wall_id_map:
            prov["logical_host_wall_id"] = f"{sid_prefix}{raw_host}"
            op["host_id"] = wall_id_map[raw_host]
            host_remapped += 1
        else:
            prov["logical_host_wall_id"] = f"{sid_prefix}{raw_host}"
            op["host_id"] = None
            host_cleared_for_split += 1

    if lineage_edges_out is not None:
        for old_wid, final_ids in split_old_to_final.items():
            lineage_edges_out.append({
                "old_id": f"LOGICAL:{sid_prefix}{old_wid}",
                "new_ids": list(final_ids),
                "reason": "opening_split_and_clone",
                "handles": list(split_old_handles.get(old_wid) or []),
            })
        for old_op, new_op in opening_id_map.items():
            if old_op != new_op:
                lineage_edges_out.append({
                    "old_id": f"PRECLONE:{sid_prefix}{old_op}",
                    "new_ids": [new_op],
                    "reason": "storey_opening_renumber",
                    "handles": [],
                })

    return {
        "infill_remapped": infill_remapped,
        "host_remapped": host_remapped,
        "host_cleared_for_split": host_cleared_for_split,
        "split_lineage_edges": len(split_old_to_final),
    }
