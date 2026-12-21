# -*- coding: utf-8 -*-
"""
柱识别模块（支持建筑图 + 结构图互补提取，零题号硬编码）。

提取通道：
1. 封闭 `LWPOLYLINE` 矩形/多边形（如 S-Cols / Pkpm_柱涂实）；
2. 散 `LINE` / 2 点 `LWPOLYLINE` 经 `shapely.ops.polygonize` 自动闭合为柱截面；
3. 柱 `INSERT` 块（如 `_FZHK`），取其外接框矩形或虚拟实体轮廓；
4. 混凝土实填 `HATCH` 外环（过滤墙体细长条，仅保留矩形度 ≥ 0.75、边长 180..1800 mm、宽高比 ≤ 3.5 的独立柱块）。
"""

from __future__ import annotations

import math

import numpy as np
from ezdxf import bbox as ezbbox
from scipy.interpolate import LinearNDInterpolator
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize
from shapely.strtree import STRtree

from cad2bim.geo.grid_aligner import apply_transform_2d
from cad2bim.views.dxf_utils import iter_filtered_entities


def _is_column_layer(layer_name: str, allow_hatch_layer: bool = False) -> bool:
    u = layer_name.upper()
    if any(skip in u for skip in ("TEXT", "DIM", "REIN", "HOOP", "MAINBAR", "FOCUS", "LOCAL", "PATT")):
        return False
    if any(skip_cn in layer_name for skip_cn in ("标注", "箍筋", "纵筋", "文字", "表", "说明")):
        return False
    if allow_hatch_layer and "柱涂实" in layer_name:
        return True
    if u in ("S_CL", "S-CL", "CL") or u.endswith(("_CL", "-CL")):
        return True
    return any(k in u for k in ("COL", "ZHU")) or ("柱" in layer_name)


def _insert_geom_only_bbox(ent):
    """仅对 INSERT 内部的几何实体计算外框，排除 TEXT/MTEXT/ATTRIB 干扰偏移。"""
    geom_ents = []
    try:
        for ve in ent.virtual_entities():
            if ve.dxftype() in ("LINE", "LWPOLYLINE", "POLYLINE", "SOLID", "ARC", "CIRCLE"):
                geom_ents.append(ve)
    except Exception:
        pass
    target = geom_ents if geom_ents else [ent]
    try:
        ext = ezbbox.extents(target, fast=True)
        return ext if ext.has_data else None
    except Exception:
        return None


def _valid_col_poly(poly: Polygon) -> Polygon | None:
    if not poly.is_valid or poly.area < 30000.0 or poly.area > 2500000.0:
        return None
    mrr = poly.minimum_rotated_rectangle
    if not mrr.is_valid or mrr.area <= 0:
        return None
    rectangularity = poly.area / mrr.area
    if rectangularity < 0.72:
        return None
    coords = list(mrr.exterior.coords)
    if len(coords) < 5:
        return None
    e1 = math.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
    e2 = math.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
    short_s, long_s = min(e1, e2), max(e1, e2)
    if short_s < 180.0 or long_s > 1800.0:
        return None
    if short_s > 0 and (long_s / short_s) > 3.5:
        return None
    return poly


def _extract_column_polygons(
    doc,
    bbox_mm: list[float],
    mat: list[list[float]],
    include_hatch: bool = False,
    precollected_ents: list | None = None,
) -> list[tuple[Polygon, str]]:
    x0, y0, x1, y1 = bbox_mm
    raw_polys: list[tuple[Polygon, str]] = []
    loose_lines: list[tuple[LineString, str]] = []

    def _pred(ly: str) -> bool:
        return _is_column_layer(ly, allow_hatch_layer=include_hatch)

    entities = precollected_ents if precollected_ents is not None else list(iter_filtered_entities(doc, _pred))
    for ent in entities:
        et = ent.dxftype()
        ly = ent.dxf.layer
        is_col = _is_column_layer(ly, allow_hatch_layer=False)
        is_hatch_col = include_hatch and (et == "HATCH") and _is_column_layer(ly, allow_hatch_layer=True)
        if not (is_col or is_hatch_col):
            continue

        if et == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in ent.get_points()]
            if len(pts) < 2:
                continue
            mx = sum(p[0] for p in pts) / len(pts)
            my = sum(p[1] for p in pts) / len(pts)
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            if ent.closed and len(pts) >= 4:
                gpts = [apply_transform_2d(p, mat) for p in pts]
                vp = _valid_col_poly(Polygon(gpts))
                if vp is not None:
                    raw_polys.append((vp, ent.dxf.handle))
            else:
                for a, b in zip(pts, pts[1:]):
                    ga, gb = apply_transform_2d(a, mat), apply_transform_2d(b, mat)
                    if math.hypot(gb[0] - ga[0], gb[1] - ga[1]) >= 100.0:
                        loose_lines.append((LineString([ga, gb]), ent.dxf.handle))

        elif et == "LINE":
            s, t = ent.dxf.start, ent.dxf.end
            mx, my = (s.x + t.x) * 0.5, (s.y + t.y) * 0.5
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            ga, gb = apply_transform_2d((float(s.x), float(s.y)), mat), apply_transform_2d((float(t.x), float(t.y)), mat)
            if math.hypot(gb[0] - ga[0], gb[1] - ga[1]) >= 100.0:
                loose_lines.append((LineString([ga, gb]), ent.dxf.handle))

        elif et == "INSERT":
            pt = ent.dxf.insert
            if not (x0 <= pt.x <= x1 and y0 <= pt.y <= y1):
                continue
            ext = _insert_geom_only_bbox(ent)
            if ext is None:
                continue
            corners_loc = [
                (float(ext.extmin.x), float(ext.extmin.y)),
                (float(ext.extmax.x), float(ext.extmin.y)),
                (float(ext.extmax.x), float(ext.extmax.y)),
                (float(ext.extmin.x), float(ext.extmax.y)),
            ]
            gpts = [apply_transform_2d(p, mat) for p in corners_loc]
            vp = _valid_col_poly(Polygon(gpts))
            if vp is not None:
                raw_polys.append((vp, ent.dxf.handle))

        elif et == "SOLID":
            try:
                raw_pts = [ent.dxf.vtx0, ent.dxf.vtx1, ent.dxf.vtx2, ent.dxf.vtx3]
                pts = [(float(p.x), float(p.y)) for p in raw_pts]
                mx = sum(p[0] for p in pts) / 4.0
                my = sum(p[1] for p in pts) / 4.0
                if not (x0 <= mx <= x1 and y0 <= my <= y1):
                    continue
                gpts = [apply_transform_2d(p, mat) for p in pts]
                # SOLID 常见蝴蝶结顶点顺序 (0,1,3,2)，尝试原序与交换后序
                vp = _valid_col_poly(Polygon(gpts))
                if vp is None:
                    vp = _valid_col_poly(Polygon([gpts[0], gpts[1], gpts[3], gpts[2]]))
                if vp is not None:
                    raw_polys.append((vp, ent.dxf.handle))
            except Exception:
                continue

        elif is_hatch_col:
            for path in ent.paths:
                pts_loc: list[tuple[float, float]] = []
                if hasattr(path, "vertices") and path.vertices:
                    pts_loc = [(float(v[0]), float(v[1])) for v in path.vertices]
                elif hasattr(path, "edges") and path.edges:
                    for edge in path.edges:
                        if hasattr(edge, "start"):
                            pts_loc.append((float(edge.start[0]), float(edge.start[1])))
                if len(pts_loc) < 3:
                    continue
                mx = sum(p[0] for p in pts_loc) / len(pts_loc)
                my = sum(p[1] for p in pts_loc) / len(pts_loc)
                if not (x0 <= mx <= x1 and y0 <= my <= y1):
                    continue
                gpts = [apply_transform_2d(p, mat) for p in pts_loc]
                vp = _valid_col_poly(Polygon(gpts))
                if vp is not None:
                    raw_polys.append((vp, ent.dxf.handle))

    # 对散线段执行 polygonize 自动闭合柱矩形
    if loose_lines:
        try:
            # 轻度量化避免 0.1 mm 端点微小缝隙导致闭合失败
            snapped_lines = [
                LineString([(round(c[0], 0), round(c[1], 0)) for c in ln.coords])
                for ln, _ in loose_lines
            ]
            for poly in polygonize(snapped_lines):
                vp = _valid_col_poly(poly)
                if vp is not None:
                    raw_polys.append((vp, "polygonized"))
        except Exception:
            pass

    return raw_polys


def _dedupe_column_polys(
    candidates: list[tuple[Polygon, str]],
    existing_polys: list[Polygon] | None = None,
) -> list[tuple[Polygon, str]]:
    kept: list[tuple[Polygon, str]] = []
    all_polys: list[Polygon] = list(existing_polys or [])
    tree = STRtree(all_polys) if all_polys else None
    pending: list[Polygon] = []

    candidates.sort(key=lambda it: -it[0].area)
    for poly, hdl in candidates:
        dup = False
        if tree is not None:
            for idx in tree.query(poly.buffer(50.0)):
                other = all_polys[int(idx)]
                if poly.intersects(other):
                    inter = poly.intersection(other).area
                    if inter / min(poly.area, other.area) > 0.35:
                        dup = True
                        break
                elif poly.centroid.distance(other.centroid) < 120.0:
                    dup = True
                    break
        if not dup and pending:
            for other in pending:
                if poly.intersects(other):
                    inter = poly.intersection(other).area
                    if inter / min(poly.area, other.area) > 0.35:
                        dup = True
                        break
                elif poly.centroid.distance(other.centroid) < 120.0:
                    dup = True
                    break
        if dup:
            continue
        kept.append((poly, hdl))
        pending.append(poly)
        if len(pending) >= 40:
            all_polys.extend(pending)
            pending.clear()
            tree = STRtree(all_polys)
    return kept


def _poly_to_col_elem(
    poly: Polygon,
    handle: str,
    storey_id: str,
    storey_name: str,
    z_bottom_mm: float,
    z_top_mm: float,
    seq: int,
    source_file: str,
    view_id: str,
) -> dict:
    # 保证输出简洁闭合多边形（不含重复末点）
    simp = poly.simplify(5.0, preserve_topology=True)
    coords = [[round(float(x), 2), round(float(y), 2)] for x, y in list(simp.exterior.coords)[:-1]]
    return {
        "element_id": f"C-{storey_id}-{seq:03d}",
        "category": "column",
        "ifc_class": "IfcColumn",
        "predefined_type": None,
        "storey_id": storey_id,
        "storey_name": storey_name,
        "geometry_type": "vertical_extrusion",
        "profile_mm": coords,
        "z_bottom_mm": round(float(z_bottom_mm), 2),
        "z_top_mm": round(float(z_top_mm), 2),
        "host_id": None,
        "parent_id": None,
        "provenance": {
            "file": source_file,
            "view_id": view_id,
            "handles": [handle],
            "source_type": "column_contour",
        },
        "confidence": 0.75 if source_file == "structure.dxf" else 0.7,
        "warnings": [],
    }


def detect_columns_in_arch_view(
    doc_arch,
    view: dict,
    frame: dict,
    z_bottom_mm: float,
    z_top_mm: float,
    include_hatch: bool = False,
) -> list[dict]:
    """在建筑平面图视图中识别柱截面（默认关闭通用填充层避免误采墙体短段）。"""
    raw = _extract_column_polygons(doc_arch, view["bbox_mm"], frame["transform_2d"], include_hatch=include_hatch)
    deduped = _dedupe_column_polys(raw)
    return [
        _poly_to_col_elem(
            poly, hdl, view["view_id"], view["storey_name"],
            z_bottom_mm, z_top_mm, i + 1, "architecture.dxf", view["view_id"],
        )
        for i, (poly, hdl) in enumerate(deduped)
    ]


def _median_short_side_mm(raw_polys: list[tuple[Polygon, str]]) -> float:
    sides: list[float] = []
    for poly, _ in raw_polys:
        mrr = poly.minimum_rotated_rectangle
        coords = list(mrr.exterior.coords)
        if len(coords) >= 5:
            e1 = math.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
            e2 = math.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
            sides.append(min(e1, e2))
    return float(np.median(sides)) if sides else 0.0


def extend_columns_z_extents(
    columns_by_storey: dict[str, list[dict]],
    storey_elev_map: dict[str, dict],
    foundation_top_z_mm: float | None = None,
    roof_spot_pts_mm: list[tuple[float, float, float]] | None = None,
    roof_slab_deduct_mm: float = 300.0,
) -> dict[str, int]:
    """
    通用柱 Z 轴延伸（零题号硬编码）：
    1. 柱脚延伸：若结构图提取出有效基础顶标高，将最低楼层贴地柱底延伸至基础顶；
    2. 柱顶延伸：若屋顶平面图同时含檐口与更高屋脊高程点（≥4 点非共线），
       构建连续坡屋面插值曲面，将最高非屋顶层柱顶按 `z_roof - 300 mm` 向上延伸。
    """
    stats = {"extended_bottom": 0, "extended_top": 0}
    if not storey_elev_map or not columns_by_storey:
        return stats

    sorted_sids = sorted(storey_elev_map.keys(), key=lambda s: float(storey_elev_map[s]["elevation_mm"] if "elevation_mm" in storey_elev_map[s] else storey_elev_map[s]["z_bottom_mm"]))
    # 1) 最低楼层柱底延伸至基础顶标高
    if foundation_top_z_mm is not None:
        lowest_sid = sorted_sids[0]
        lowest_z = float(storey_elev_map[lowest_sid]["z_bottom_mm"])
        if foundation_top_z_mm < lowest_z - 50.0:
            for col in columns_by_storey.get(lowest_sid, []):
                if abs(float(col["z_bottom_mm"]) - lowest_z) <= 50.0:
                    col["z_bottom_mm"] = round(float(foundation_top_z_mm), 2)
                    col.setdefault("provenance", {})["z_bottom_extended_to_foundation"] = round(float(foundation_top_z_mm), 1)
                    stats["extended_bottom"] += 1

    # 2) 最高非屋顶层柱顶向坡屋面高程曲面延伸
    non_roof_sids = [s for s in sorted_sids if s != "RF" and columns_by_storey.get(s)]
    if roof_spot_pts_mm and len(roof_spot_pts_mm) >= 4 and non_roof_sids:
        top_sid = non_roof_sids[-1]
        top_cols = columns_by_storey.get(top_sid, [])
        if top_cols:
            top_eave_z = float(storey_elev_map[top_sid]["z_top_mm"])
            zs = [p[2] for p in roof_spot_pts_mm]
            has_ridge = any(z > top_eave_z + 400.0 for z in zs)
            has_eave = any(abs(z - top_eave_z) <= 600.0 for z in zs)
            if has_ridge and has_eave:
                pts_xy = np.array([[p[0], p[1]] for p in roof_spot_pts_mm], dtype=float)
                vals_z = np.array(zs, dtype=float)
                try:
                    interp = LinearNDInterpolator(pts_xy, vals_z)
                    for col in top_cols:
                        poly = Polygon(col["profile_mm"])
                        if not poly.is_valid:
                            continue
                        cx, cy = float(poly.centroid.x), float(poly.centroid.y)
                        zr = float(interp(cx, cy))
                        if not math.isfinite(zr):
                            continue
                        target_zt = zr - float(roof_slab_deduct_mm)
                        if target_zt > float(col["z_top_mm"]) + 50.0:
                            col["z_top_mm"] = round(target_zt, 2)
                            col.setdefault("provenance", {})["z_top_extended_to_roof"] = round(target_zt, 1)
                            stats["extended_top"] += 1
                except Exception:
                    pass
    return stats


def detect_columns_from_struct(
    doc_struct,
    struct_info: dict,
    storey_elev_map: dict[str, dict],
    existing_cols_by_storey: dict[str, list[dict]],
) -> dict[str, list[dict]]:
    """
    从已对齐的结构柱图提取各层 `IfcColumn`（返回按楼层分组的新增结构柱字典）。
    自动跳过典型 2:1 放大详图比例的 `柱配筋平面图`（短边中位数 ≥ 950 mm），
    并将 `结构平面图` 上支撑该层楼板的柱子映射到紧邻下方楼层。
    """
    plans = list(struct_info.get("column_plans", []))
    if not plans:
        return {}

    pre_ents = list(iter_filtered_entities(doc_struct, lambda ly: _is_column_layer(ly, allow_hatch_layer=True)))
    struct_cols_by_storey: dict[str, list[dict]] = {}

    sorted_sids = sorted(storey_elev_map.keys(), key=lambda s: float(storey_elev_map[s]["z_bottom_mm"]))
    prev_sid_map = {sorted_sids[i]: sorted_sids[i - 1] for i in range(1, len(sorted_sids))}
    non_roof_sids = [s for s in sorted_sids if s != "RF"]
    highest_reg_sid = non_roof_sids[-1] if non_roof_sids else (sorted_sids[-1] if sorted_sids else None)

    # 先提取并识别是否为 2:1 放大柱配筋详图
    prepared: list[tuple[dict, list[tuple[Polygon, str]]]] = []
    dedicated_sids: set[str] = set()
    for plan in plans:
        raw = _extract_column_polygons(
            doc_struct, plan["bbox_mm"], plan["frame"]["transform_2d"],
            include_hatch=True, precollected_ents=pre_ents,
        )
        if not raw:
            continue
        t_joined = " ".join(plan.get("titles", []))
        if _median_short_side_mm(raw) >= 950.0:
            # 典型 2:1 放大配筋/柱结构详图截面，跳过以免覆盖 1:1 真实柱截面
            continue
        is_ded = bool(plan.get("is_dedicated_col_plan"))
        if is_ded:
            for sid in plan.get("target_storey_ids", []):
                if sid in storey_elev_map:
                    dedicated_sids.add(sid)
        prepared.append((plan, raw))

    # 专用柱图优先执行
    prepared.sort(key=lambda pair: (0 if pair[0].get("is_dedicated_col_plan") else 1))

    for plan, raw in prepared:
        is_ded = bool(plan.get("is_dedicated_col_plan"))
        main_title = (plan.get("titles") or [""])[0]
        t_title_chk = " ".join(plan.get("titles", []))
        is_struct_slab_plan = (
            (not is_ded)
            and any(k in t_title_chk for k in ("结构平面", "梁结构", "楼板结构", "屋面板", "梁配筋"))
            and not any(k in t_title_chk for k in ("柱平面", "柱配筋", "墙柱", "柱结构", "竖向构件"))
            and ("系梁" not in t_title_chk)
        )

        explicit_z_top = plan.get("explicit_z_top_mm")
        # 情况 A：非专用楼面/梁结构图的显式标高（如屋面机房 20.400 或裙房顶 13.550）
        if is_struct_slab_plan and explicit_z_top is not None and highest_reg_sid is not None:
            ez_f = float(explicit_z_top)
            reg_z_bot = float(storey_elev_map[highest_reg_sid]["z_top_mm"])
            if ez_f > reg_z_bot + 500.0:
                target_sid_ez = highest_reg_sid
                zb_ez = reg_z_bot
            else:
                below_cands = [
                    s for s in sorted_sids
                    if float(storey_elev_map[s]["z_bottom_mm"]) < ez_f - 1500.0
                ]
                target_sid_ez = below_cands[-1] if below_cands else None
                zb_ez = float(storey_elev_map[target_sid_ez]["z_bottom_mm"]) if target_sid_ez else 0.0
            if target_sid_ez is not None:
                elev = storey_elev_map[target_sid_ez]
                exist_polys = [
                    Polygon(c["profile_mm"])
                    for c in struct_cols_by_storey.get(target_sid_ez, [])
                    if abs(float(c["z_bottom_mm"]) - zb_ez) <= 200.0
                ]
                deduped = _dedupe_column_polys(list(raw), existing_polys=exist_polys)
                base_seq = len(struct_cols_by_storey.get(target_sid_ez, []))
                for k, (poly, hdl) in enumerate(deduped, start=1):
                    elem = _poly_to_col_elem(
                        poly, hdl, target_sid_ez, elev["storey_name"],
                        zb_ez, ez_f,
                        base_seq + k, "structure.dxf", plan["view_id"],
                    )
                    struct_cols_by_storey.setdefault(target_sid_ez, []).append(elem)
                continue

        raw_sids = [sid for sid in plan.get("target_storey_ids", []) if sid in storey_elev_map]
        if is_struct_slab_plan and raw_sids:
            # 结构楼面平面图上的柱支撑该标高楼板，归属紧邻下方一层
            mapped_sids: list[str] = []
            for sid in raw_sids:
                below = prev_sid_map.get(sid)
                if below and below not in mapped_sids:
                    mapped_sids.append(below)
            target_sids = mapped_sids
        else:
            target_sids = raw_sids

        if not target_sids:
            if (
                is_ded
                and explicit_z_top is None
                and not dedicated_sids
                and not any(k in t_title_chk for k in ("基础", "承台", "筏板"))
            ):
                target_sids = [sid for sid in storey_elev_map if not sid.startswith("B") and sid != "RF"]
            else:
                continue
        if not is_ded:
            filtered_sids: list[str] = []
            for sid in target_sids:
                if sid not in dedicated_sids:
                    filtered_sids.append(sid)
                    continue
                exist_list = struct_cols_by_storey.get(sid, [])
                if not exist_list:
                    filtered_sids.append(sid)
                    continue
                exist_centroids = [Polygon(c["profile_mm"]).centroid for c in exist_list]
                raw_centroids = [p.centroid for p, _ in raw]
                overlap_cnt = sum(
                    1 for rc in raw_centroids
                    if any(rc.distance(ec) <= 600.0 for ec in exist_centroids)
                )
                overlap_ratio = overlap_cnt / len(raw_centroids) if raw_centroids else 1.0
                # 仅当重叠率 ≥ 50% 时跳过；若属于独立裙房/另一翼（如专用柱图被跳过），自动补齐！
                if overlap_ratio < 0.50:
                    filtered_sids.append(sid)
            target_sids = filtered_sids
        if not target_sids:
            continue

        ordered_target_sids = sorted(target_sids, key=lambda s: float(storey_elev_map[s]["z_bottom_mm"]))
        top_target_sid = ordered_target_sids[-1]
        for sid in ordered_target_sids:
            elev = storey_elev_map[sid]
            col_zb = float(elev["z_bottom_mm"])
            col_zt = float(elev["z_top_mm"])
            if (
                is_ded
                and sid == top_target_sid
                and explicit_z_top is not None
                and float(explicit_z_top) > col_zb + 1000.0
                and abs(float(explicit_z_top) - col_zt) <= 1500.0
            ):
                col_zt = float(explicit_z_top)
            exist_polys = [
                Polygon(c["profile_mm"])
                for c in struct_cols_by_storey.get(sid, [])
                if abs(float(c["z_bottom_mm"]) - col_zb) <= 100.0
            ]
            deduped = _dedupe_column_polys(list(raw), existing_polys=exist_polys)
            base_seq = len(struct_cols_by_storey.get(sid, []))
            for k, (poly, hdl) in enumerate(deduped, start=1):
                elem = _poly_to_col_elem(
                    poly, hdl, sid, elev["storey_name"],
                    col_zb, col_zt,
                    base_seq + k, "structure.dxf", plan["view_id"],
                )
                struct_cols_by_storey.setdefault(sid, []).append(elem)
    fill_vertical_column_gaps(struct_cols_by_storey, storey_elev_map)
    return struct_cols_by_storey


def fill_vertical_column_gaps(
    columns_by_storey: dict[str, list[dict]],
    storey_elev_map: dict[str, dict],
) -> int:
    """
    竖向柱连续性补缺：若某一中间楼层缺失某柱，而紧邻下层与上层在平面 ≤300 mm 处
    均存在对应柱，自动沿用上层柱截面补齐当前楼层，杜绝柱子悬空断层。
    """
    if not columns_by_storey or not storey_elev_map:
        return 0
    non_roof_sids = sorted(
        [s for s in storey_elev_map if s != "RF"],
        key=lambda s: float(storey_elev_map[s]["z_bottom_mm"]),
    )
    filled = 0
    for i in range(1, len(non_roof_sids) - 1):
        s_below, s_curr, s_above = non_roof_sids[i - 1], non_roof_sids[i], non_roof_sids[i + 1]
        below_cols = columns_by_storey.get(s_below, [])
        curr_cols = columns_by_storey.get(s_curr, [])
        above_cols = columns_by_storey.get(s_above, [])
        if not below_cols or not above_cols:
            continue
        below_pts = [Polygon(c["profile_mm"]).centroid for c in below_cols if len(c.get("profile_mm", [])) >= 3]
        curr_pts = [Polygon(c["profile_mm"]).centroid for c in curr_cols if len(c.get("profile_mm", [])) >= 3]
        elev = storey_elev_map[s_curr]
        for ca in above_cols:
            prof = ca.get("profile_mm")
            if not prof or len(prof) < 3:
                continue
            pa = Polygon(prof).centroid
            if not any(pa.distance(pb) <= 300.0 for pb in below_pts):
                continue
            if any(pa.distance(pc) <= 350.0 for pc in curr_pts):
                continue
            new_col = dict(ca)
            new_col["element_id"] = f"C-{s_curr}-VF{len(curr_cols) + 1:03d}"
            new_col["storey_id"] = s_curr
            new_col["storey_name"] = elev["storey_name"]
            new_col["z_bottom_mm"] = round(float(elev["z_bottom_mm"]), 2)
            new_col["z_top_mm"] = round(float(elev["z_top_mm"]), 2)
            new_col["provenance"] = {
                **ca.get("provenance", {}),
                "source_type": "vertical_continuity_fill",
            }
            columns_by_storey.setdefault(s_curr, []).append(new_col)
            curr_cols = columns_by_storey[s_curr]
            curr_pts.append(pa)
            filled += 1
    return filled
