# -*- coding: utf-8 -*-
"""
IFC4 建模写入引擎（阶段四核心，v0.1 支持垂直拉伸闭合实体）。

坐标防错设计（关键！）：
- 文件声明单位为毫米（MILLIMETERS）；
- 所有构件的 ObjectPlacement 统一设为单位阵（无局部偏移）；
- storey.Elevation 仅作为楼层标高属性记录；
- 每个构件的 IfcExtrudedAreaSolid 直接把全局毫米 2D 轮廓放置在 (0, 0, z_bottom_mm)
  沿 (0, 0, 1) 向上拉伸 (z_top_mm - z_bottom_mm)。
这样可以彻底杜绝“楼层标高在 Storey 和构件局部坐标上重复叠加两次”的经典错误。
"""

from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path

import ifcopenshell
import ifcopenshell.api
import ifcopenshell.guid
import numpy as np
from shapely.geometry import Polygon, box as shapely_box
from shapely.ops import unary_union

from cad2bim.exceptions import InvalidGeometryError

ALLOWED_IFC_CLASSES = {
    "IfcWall", "IfcColumn", "IfcBeam", "IfcSlab", "IfcFooting",
    "IfcRoof", "IfcDoor", "IfcWindow", "IfcCurtainWall", "IfcPlate",
    "IfcMember", "IfcStair", "IfcStairFlight", "IfcRailing",
}
VALID_WALL_OPENING_MODES = frozenset({"elevation_extrusion", "ifc_native_void", "split_legacy"})
_VALID_PATH_CONN_TYPES = frozenset({"ATPATH", "ATSTART", "ATEND", "NOTDEFINED"})


def validate_canonical_element(elem: dict) -> None:
    """校验单个规范构件记录是否满足最小有效 3D 几何语义。"""
    ifc_cls = elem.get("ifc_class")
    if ifc_cls not in ALLOWED_IFC_CLASSES:
        raise InvalidGeometryError(f"不支持的 IFC 类别：{ifc_cls}（{elem.get('element_id')}）")

    geom_type = elem.get("geometry_type", "vertical_extrusion")
    if geom_type == "aggregate_container":
        zb = elem.get("z_bottom_mm")
        zt = elem.get("z_top_mm")
        if zb is not None and zt is not None and float(zt) <= float(zb):
            raise InvalidGeometryError(
                f"聚合容器顶标高必须大于底标高（{zb} -> {zt}）：{elem.get('element_id')}"
            )
        return
    if geom_type == "triangulated_mesh":
        verts = elem.get("vertices_mm") or []
        faces = elem.get("faces") or []
        if len(verts) < 4:
            raise InvalidGeometryError(f"三角网格顶点数不足 4：{elem.get('element_id')}")
        for v_idx, v in enumerate(verts):
            if not (isinstance(v, (list, tuple)) and len(v) == 3):
                raise InvalidGeometryError(f"三角网格顶点 {v_idx} 维度非法：{elem.get('element_id')}")
        if len(faces) < 4:
            raise InvalidGeometryError(f"三角网格面片数不足 4：{elem.get('element_id')}")
        n_v = len(verts)
        for f_idx, fc in enumerate(faces):
            if not (isinstance(fc, (list, tuple)) and len(fc) == 3) or any(not (0 <= int(idx) < n_v) for idx in fc):
                raise InvalidGeometryError(f"三角网格面片 {f_idx} 索引越界：{elem.get('element_id')}")
        zb = elem.get("z_bottom_mm")
        zt = elem.get("z_top_mm")
        if zb is None or zt is None:
            raise InvalidGeometryError(f"构件缺少起止标高（严禁默认填 0）：{elem.get('element_id')}")
        if float(zt) <= float(zb):
            raise InvalidGeometryError(
                f"构件顶标高必须大于底标高（{zb} -> {zt}）：{elem.get('element_id')}"
            )
        return

    pts = elem.get("profile_mm") or []
    if len(pts) < 3:
        raise InvalidGeometryError(f"构件轮廓点数不足 3：{elem.get('element_id')}")

    poly = Polygon(pts)
    if not poly.is_valid or poly.area < 1.0:
        raise InvalidGeometryError(f"构件轮廓自交或面积过小（{poly.area:.2f} mm²）：{elem.get('element_id')}")

    for h_idx, hole_pts in enumerate(elem.get("holes_mm") or []):
        if len(hole_pts) < 3:
            raise InvalidGeometryError(f"构件第 {h_idx} 个内环点数不足 3：{elem.get('element_id')}")
        h_poly = Polygon(hole_pts)
        if not h_poly.is_valid or h_poly.area < 100.0:
            raise InvalidGeometryError(
                f"构件第 {h_idx} 个内环无效或面积过小（{h_poly.area:.2f} mm²）：{elem.get('element_id')}"
            )

    zb = elem.get("z_bottom_mm")
    zt = elem.get("z_top_mm")
    if zb is None or zt is None:
        raise InvalidGeometryError(f"构件缺少起止标高（严禁默认填 0）：{elem.get('element_id')}")
    if float(zt) <= float(zb):
        raise InvalidGeometryError(
            f"构件顶标高必须大于底标高（{zb} -> {zt}）：{elem.get('element_id')}"
        )

    for op_idx, wop in enumerate(elem.get("wall_openings") or []):
        if not isinstance(wop, dict):
            raise InvalidGeometryError(f"墙洞口 {op_idx} 格式非法：{elem.get('element_id')}")
        s0, s1 = wop.get("s0_mm"), wop.get("s1_mm")
        oz0, oz1 = wop.get("z0_mm"), wop.get("z1_mm")
        if None in (s0, s1, oz0, oz1) or float(s1) <= float(s0) or float(oz1) <= float(oz0):
            raise InvalidGeometryError(f"墙洞口 {op_idx} 区间非法：{elem.get('element_id')}")


def _wall_canonical_frame(elem: dict) -> tuple[float, float, float, float, float, float, float, float] | None:
    """提取整墙统一局部坐标系 `(ax, ay, ux, uy, wall_len, thickness, zb, zt)`，确保 Mode A 与 Mode B 几何零差。"""
    cl = elem.get("centerline_mm")
    thick_raw = elem.get("thickness_mm")
    if not isinstance(cl, (list, tuple)) or len(cl) != 2 or thick_raw is None:
        return None
    thickness = float(thick_raw)
    if thickness <= 1.0:
        return None
    (ax, ay), (bx, by) = (float(cl[0][0]), float(cl[0][1])), (float(cl[1][0]), float(cl[1][1]))
    dx, dy = bx - ax, by - ay
    wall_len = math.hypot(dx, dy)
    if wall_len <= 1.0:
        return None
    ux, uy = dx / wall_len, dy / wall_len
    decl_len = elem.get("length_mm")
    if decl_len is not None and abs(float(decl_len) - wall_len) <= 0.1:
        wall_len = float(decl_len)
    zb = float(elem["z_bottom_mm"])
    zt = float(elem["z_top_mm"])
    return ax, ay, ux, uy, wall_len, thickness, zb, zt


def _build_elevation_extrusion_solids(
    f,
    elem: dict,
) -> list | None:
    """构造立面净轮廓沿墙厚法向拉伸闭合体（支持窗洞内环、门洞凹口与错层多洞，零布尔风险）。"""
    frame = _wall_canonical_frame(elem)
    if frame is None:
        return None
    ax, ay, ux, uy, wall_len, thickness, zb, zt = frame

    # 局部坐标：X = (ux, uy, 0) [沿墙 s]，Z = (uy, -ux, 0) [法向拉伸轴]，
    # 由右手系 Y = Z × X = (0, 0, +1) [全局高度 z]，原点退至后壁面并正向拉伸 thickness
    ex_x, ex_y = uy, -ux
    orig_x = ax - 0.5 * thickness * ex_x
    orig_y = ay - 0.5 * thickness * ex_y
    solid_pos = f.createIfcAxis2Placement3D(
        f.createIfcCartesianPoint((orig_x, orig_y, 0.0)),
        f.createIfcDirection((ex_x, ex_y, 0.0)),
        f.createIfcDirection((ux, uy, 0.0)),
    )
    z_local = f.createIfcDirection((0.0, 0.0, 1.0))

    net_polys: list[Polygon] = []
    elev_prof = elem.get("elevation_profile_sz_mm")
    if isinstance(elev_prof, dict) and isinstance(elev_prof.get("exterior_sz_mm"), list) and len(elev_prof["exterior_sz_mm"]) >= 3:
        ext_pts = elev_prof["exterior_sz_mm"]
        hole_rings = [h for h in (elev_prof.get("holes_sz_mm") or []) if isinstance(h, list) and len(h) >= 3]
        pg = Polygon(ext_pts, hole_rings)
        if pg.is_valid and not pg.is_empty and pg.area >= 100.0:
            net_polys.append(pg)

    if not net_polys:
        wall_box = shapely_box(0.0, zb, wall_len, zt)
        op_geoms = []
        for wop in elem.get("wall_openings") or []:
            vpoly = wop.get("void_polygon_sz_mm")
            if isinstance(vpoly, list) and len(vpoly) >= 3:
                vp = Polygon(vpoly)
                if vp.is_valid and vp.area > 1.0:
                    op_geoms.append(vp)
                    continue
            op_geoms.append(
                shapely_box(float(wop["s0_mm"]), float(wop["z0_mm"]), float(wop["s1_mm"]), float(wop["z1_mm"]))
            )
        net = wall_box.difference(unary_union(op_geoms)) if op_geoms else wall_box
        if net.geom_type == "Polygon" and net.is_valid and net.area >= 100.0:
            net_polys = [net]
        elif net.geom_type == "MultiPolygon":
            net_polys = [g for g in net.geoms if g.is_valid and g.area >= 100.0]

    if not net_polys:
        return None

    solids = []
    eid = str(elem["element_id"])
    for idx_p, pg in enumerate(net_polys):
        ext_ring = [(float(s), float(z)) for s, z in pg.exterior.coords]
        if ext_ring[0] != ext_ring[-1]:
            ext_ring.append(ext_ring[0])
        outer_pl = f.createIfcPolyline([f.createIfcCartesianPoint(pt) for pt in ext_ring])
        inner_pls = []
        for interior in pg.interiors:
            iring = [(float(s), float(z)) for s, z in interior.coords]
            if iring[0] != iring[-1]:
                iring.append(iring[0])
            inner_pls.append(f.createIfcPolyline([f.createIfcCartesianPoint(pt) for pt in iring]))
        prof_name = eid if len(net_polys) == 1 else f"{eid}-S{idx_p + 1}"
        if inner_pls:
            prof = f.createIfcArbitraryProfileDefWithVoids("AREA", prof_name, outer_pl, inner_pls)
        else:
            prof = f.createIfcArbitraryClosedProfileDef("AREA", prof_name, outer_pl)
        solids.append(f.createIfcExtrudedAreaSolid(prof, solid_pos, z_local, thickness))
    return solids


def _attach_native_ifc_openings(
    f,
    ctx_body,
    shared_placement,
    z_dir,
    wall_elem: dict,
    wall_ent,
    element_id_map: dict[str, object],
    *,
    oversize_thick_mm: float = 20.0,
    oversize_flush_mm: float = 10.0,
) -> tuple[int, int]:
    """
    为单面整墙挂接原生 IFC4 `IfcOpeningElement` + `IfcRelVoidsElement` + `IfcRelFillsElement`。
    采用 OpenCASCADE 工程最佳实践：洞口厚度法向双侧外伸 `oversize_thick_mm`，
    齐底/齐顶/齐端边界外伸 `oversize_flush_mm`，彻底避免共面布尔退化。
    """
    wops = wall_elem.get("wall_openings") or []
    frame = _wall_canonical_frame(wall_elem)
    if not wops or frame is None:
        return 0, 0
    ax, ay, ux, uy, wall_len, thickness, w_zb, w_zt = frame
    nx, ny = -uy, ux
    ht_op = 0.5 * thickness + float(oversize_thick_mm)
    wid = str(wall_elem["element_id"])

    voids_created = 0
    fills_created = 0
    filled_ent_ids: set[int] = set()

    for idx, wop in enumerate(wops, start=1):
        s0 = float(wop["s0_mm"])
        s1 = float(wop["s1_mm"])
        oz0 = float(wop["z0_mm"])
        oz1 = float(wop["z1_mm"])
        if s1 <= s0 + 1.0 or oz1 <= oz0 + 1.0:
            continue
        op_name = f"{wid}-OP-{idx:02d}"
        vpoly_raw = wop.get("void_polygon_sz_mm")
        use_poly_extrude = (
            (not wop.get("is_rectangular", True))
            and isinstance(vpoly_raw, list)
            and len(vpoly_raw) >= 3
        )
        if use_poly_extrude:
            # 非矩形复洞（如紧贴的门+窗 L 形洞）：按法向沿墙厚双侧过切拉伸，确保 100% 精确扣洞
            vp = Polygon(vpoly_raw)
            if vp.is_valid and vp.area > 1.0:
                ex_x, ex_y = uy, -ux
                orig_x = ax - ht_op * ex_x
                orig_y = ay - ht_op * ex_y
                op_pos = f.createIfcAxis2Placement3D(
                    f.createIfcCartesianPoint((orig_x, orig_y, 0.0)),
                    f.createIfcDirection((ex_x, ex_y, 0.0)),
                    f.createIfcDirection((ux, uy, 0.0)),
                )
                vring = [(float(s), float(z)) for s, z in vp.exterior.coords]
                if vring[0] != vring[-1]:
                    vring.append(vring[0])
                o_prof = f.createIfcArbitraryClosedProfileDef(
                    "AREA", op_name, f.createIfcPolyline([f.createIfcCartesianPoint(pt) for pt in vring])
                )
                o_solid = f.createIfcExtrudedAreaSolid(o_prof, op_pos, z_dir, 2.0 * ht_op)
            else:
                use_poly_extrude = False

        if not use_poly_extrude:
            # 仅在贴齐墙端/墙底/墙顶时外伸防共面，内部窗台与墙垛尺寸精确零误差
            vs0 = s0 - (oversize_flush_mm if s0 <= 1.0 else 0.0)
            vs1 = s1 + (oversize_flush_mm if abs(s1 - wall_len) <= 1.0 else 0.0)
            vz0 = oz0 - (oversize_flush_mm if abs(oz0 - w_zb) <= 1.0 else 0.0)
            vz1 = oz1 + (oversize_flush_mm if abs(oz1 - w_zt) <= 1.0 else 0.0)

            p0x, p0y = ax + ux * vs0, ay + uy * vs0
            p1x, p1y = ax + ux * vs1, ay + uy * vs1
            o_pts = [
                (p0x - nx * ht_op, p0y - ny * ht_op),
                (p1x - nx * ht_op, p1y - ny * ht_op),
                (p1x + nx * ht_op, p1y + ny * ht_op),
                (p0x + nx * ht_op, p0y + ny * ht_op),
                (p0x - nx * ht_op, p0y - ny * ht_op),
            ]
            o_prof = f.createIfcArbitraryClosedProfileDef(
                "AREA", op_name, f.createIfcPolyline([f.createIfcCartesianPoint(pt) for pt in o_pts])
            )
            o_solid = f.createIfcExtrudedAreaSolid(
                o_prof,
                f.createIfcAxis2Placement3D(f.createIfcCartesianPoint((0.0, 0.0, vz0))),
                z_dir,
                vz1 - vz0,
            )
        op_ent = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcOpeningElement", name=op_name)
        op_ent.PredefinedType = "OPENING"
        op_ent.ObjectType = "DoorOpening" if str(wop.get("category") or "") == "door" else "WindowOpening"
        op_ent.Representation = f.createIfcProductDefinitionShape(
            None, None, [f.createIfcShapeRepresentation(ctx_body, "Body", "SweptSolid", [o_solid])]
        )
        op_ent.ObjectPlacement = shared_placement
        f.createIfcRelVoidsElement(ifcopenshell.guid.new(), None, None, None, wall_ent, op_ent)
        voids_created += 1

        oid = str(wop.get("opening_id") or "")
        filler_ent = element_id_map.get(oid) if oid else None
        if filler_ent is not None and filler_ent.id() not in filled_ent_ids:
            f.createIfcRelFillsElement(ifcopenshell.guid.new(), None, None, None, op_ent, filler_ent)
            filled_ent_ids.add(filler_ent.id())
            fills_created += 1

    return voids_created, fills_created


def export_elements_to_ifc(
    elements: list[dict],
    storeys: list[dict],
    out_ifc_path: str | Path,
    project_name: str = "CAD2BIM_v01",
    *,
    wall_opening_mode: str = "elevation_extrusion",
    wall_connections: list[dict] | None = None,
) -> dict:
    """
    将一组通过校验的 CanonicalElement 导出为合法的 IFC4 文件（毫米单位，闭合 Body 几何）。

    参数：
        elements: 规范构件列表（全部使用全局毫米坐标）。
        storeys: 楼层表，每项含 storey_id、storey_name、elevation_mm。
        out_ifc_path: 目标 .ifc 输出路径。
        project_name: IFC 项目名称。
        wall_opening_mode: 整墙多洞导出模式：
            - `"elevation_extrusion"`：立面净轮廓沿墙厚法向拉伸（零布尔风险、全消费端兼容）；
            - `"ifc_native_void"`：整墙基体 + 原生 `IfcOpeningElement` + `IfcRelVoidsElement` + `IfcRelFillsElement`；
            - `"split_legacy"`：忽略 `wall_openings`，退回纯 Z 拉伸矩形。
        wall_connections: 可选墙路径连接表（导出 IFC4 `IfcRelConnectsPathElements`）。

    返回：
        导出摘要字典（文件路径、Schema、楼层数、各类别构件计数与开洞/连接统计）。
    """
    if wall_opening_mode not in VALID_WALL_OPENING_MODES:
        raise ValueError(f"不支持的 wall_opening_mode={wall_opening_mode!r}，允许 {sorted(VALID_WALL_OPENING_MODES)}")

    # 先全量校验，拦截脏数据后再写文件
    for elem in elements:
        validate_canonical_element(elem)

    out_path = Path(out_ifc_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    f = ifcopenshell.api.run("project.create_file", version="IFC4")
    proj = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcProject", name=project_name)
    ifcopenshell.api.run("unit.assign_unit", f, length={"is_metric": True, "raw": "MILLIMETERS"})

    ctx_model = ifcopenshell.api.run("context.add_context", f, context_type="Model")
    ctx_body = ifcopenshell.api.run(
        "context.add_context",
        f,
        context_type="Model",
        context_identifier="Body",
        target_view="MODEL_VIEW",
        parent=ctx_model,
    )

    site = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcSite", name="DefaultSite")
    bldg = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcBuilding", name="DefaultBuilding")
    ifcopenshell.api.run("aggregate.assign_object", f, relating_object=proj, products=[site])
    ifcopenshell.api.run("aggregate.assign_object", f, relating_object=site, products=[bldg])

    storey_entities: dict[str, object] = {}
    for st in storeys:
        st_ent = ifcopenshell.api.run(
            "root.create_entity",
            f,
            ifc_class="IfcBuildingStorey",
            name=st["storey_name"],
        )
        st_ent.Elevation = float(st["elevation_mm"])
        ifcopenshell.api.run("aggregate.assign_object", f, relating_object=bldg, products=[st_ent])
        storey_entities[st["storey_id"]] = st_ent

    # 兜底确保楼层存在
    if not storey_entities:
        st_ent = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcBuildingStorey", name="F1")
        st_ent.Elevation = 0.0
        ifcopenshell.api.run("aggregate.assign_object", f, relating_object=bldg, products=[st_ent])
        storey_entities["F1"] = st_ent

    z_dir = f.createIfcDirection((0.0, 0.0, 1.0))
    # 所有构件共用同一个原点恒等放置：省去逐件 geometry.edit_object_placement 的矩阵计算，
    # 与“ObjectPlacement 恒为单位阵、几何用全局毫米坐标”的约定完全等价。
    shared_placement = f.createIfcLocalPlacement(
        None,
        f.createIfcAxis2Placement3D(f.createIfcCartesianPoint((0.0, 0.0, 0.0))),
    )
    class_counts: dict[str, int] = {}
    assigned: dict[str, list] = defaultdict(list)
    element_id_map: dict[str, object] = {}
    created_pairs: list[tuple[dict, object]] = []

    for elem in elements:
        ifc_cls = elem["ifc_class"]
        ent = ifcopenshell.api.run(
            "root.create_entity",
            f,
            ifc_class=ifc_cls,
            name=elem["element_id"],
        )
        if elem.get("predefined_type") and hasattr(ent, "PredefinedType"):
            ent.PredefinedType = elem["predefined_type"]

        geom_type = elem.get("geometry_type", "vertical_extrusion")
        has_wall_openings = bool(ifc_cls == "IfcWall" and (elem.get("wall_openings") or []))
        if geom_type == "aggregate_container":
            # IFC4 聚合容器（如 IfcCurtainWall / IfcStair）本身不承载 Body 几何，仅聚合子构件
            pass
        elif geom_type == "triangulated_mesh":
            coord_list = f.createIfcCartesianPointList3D(
                [(float(x), float(y), float(z)) for x, y, z in elem["vertices_mm"]]
            )
            coord_index = [(int(a) + 1, int(b) + 1, int(c) + 1) for a, b, c in elem["faces"]]
            tfs = f.createIfcTriangulatedFaceSet(coord_list, None, True, coord_index)
            shape_rep = f.createIfcShapeRepresentation(ctx_body, "Body", "Tessellation", [tfs])
            ent.Representation = f.createIfcProductDefinitionShape(None, None, [shape_rep])
        elif has_wall_openings and wall_opening_mode == "elevation_extrusion":
            elev_solids = _build_elevation_extrusion_solids(f, elem)
            if elev_solids:
                shape_rep = f.createIfcShapeRepresentation(ctx_body, "Body", "SweptSolid", elev_solids)
                ent.Representation = f.createIfcProductDefinitionShape(None, None, [shape_rep])
            else:
                # 兜底常规拉伸（绝不丢体）
                pts = elem["profile_mm"]
                ring = list(pts)
                if ring[0] != ring[-1]:
                    ring.append(ring[0])
                outer_polyline = f.createIfcPolyline([f.createIfcCartesianPoint((float(x), float(y))) for x, y in ring])
                profile = f.createIfcArbitraryClosedProfileDef("AREA", elem["element_id"], outer_polyline)
                zb = float(elem["z_bottom_mm"])
                solid = f.createIfcExtrudedAreaSolid(
                    profile, f.createIfcAxis2Placement3D(f.createIfcCartesianPoint((0.0, 0.0, zb))), z_dir, float(elem["z_top_mm"]) - zb
                )
                ent.Representation = f.createIfcProductDefinitionShape(
                    None, None, [f.createIfcShapeRepresentation(ctx_body, "Body", "SweptSolid", [solid])]
                )
        else:
            # 构造闭合二维轮廓（可选内环孔洞）并沿 Z 方向拉伸为闭合三维 Body。
            # 对 ifc_native_void 模式下的带洞整墙，采用与 Mode A 完全一致的规范墙框
            # (ax, ay, ux, uy, wall_len, thickness) 生成基体，确保斜墙双模体积零误差。
            pts = elem["profile_mm"]
            if has_wall_openings and wall_opening_mode == "ifc_native_void":
                w_frame = _wall_canonical_frame(elem)
                if w_frame is not None:
                    fax, fay, fux, fuy, flen, fth, _, _ = w_frame
                    fnx, fny = -fuy, fux
                    fht = 0.5 * fth
                    fbx, fby = fax + fux * flen, fay + fuy * flen
                    pts = [
                        (fax - fnx * fht, fay - fny * fht),
                        (fbx - fnx * fht, fby - fny * fht),
                        (fbx + fnx * fht, fby + fny * fht),
                        (fax + fnx * fht, fay + fny * fht),
                    ]
            ring = list(pts)
            if ring[0] != ring[-1]:
                ring.append(ring[0])
            ifc_pts = [f.createIfcCartesianPoint((float(x), float(y))) for x, y in ring]
            outer_polyline = f.createIfcPolyline(ifc_pts)

            inner_polylines = []
            raw_holes = elem.get("holes_mm") or []
            if raw_holes:
                outer_poly = Polygon(pts)
                for hole_pts in raw_holes:
                    h_poly = Polygon(hole_pts)
                    if h_poly.is_valid and h_poly.area >= 100.0 and outer_poly.contains(h_poly):
                        h_ring = list(hole_pts)
                        if h_ring[0] != h_ring[-1]:
                            h_ring.append(h_ring[0])
                        h_ifc_pts = [f.createIfcCartesianPoint((float(x), float(y))) for x, y in h_ring]
                        inner_polylines.append(f.createIfcPolyline(h_ifc_pts))

            if inner_polylines:
                profile = f.createIfcArbitraryProfileDefWithVoids("AREA", elem["element_id"], outer_polyline, inner_polylines)
            else:
                profile = f.createIfcArbitraryClosedProfileDef("AREA", elem["element_id"], outer_polyline)

            zb = float(elem["z_bottom_mm"])
            height_mm = float(elem["z_top_mm"]) - zb
            solid_pos = f.createIfcAxis2Placement3D(f.createIfcCartesianPoint((0.0, 0.0, zb)))
            solid = f.createIfcExtrudedAreaSolid(profile, solid_pos, z_dir, height_mm)

            shape_rep = f.createIfcShapeRepresentation(ctx_body, "Body", "SweptSolid", [solid])
            ent.Representation = f.createIfcProductDefinitionShape(None, None, [shape_rep])
        ent.ObjectPlacement = shared_placement

        # 直接构造溯源属性集，避免逐件 pset API 的对象查找/重建开销。
        prov = elem.get("provenance") or {}
        props = [
            f.createIfcPropertySingleValue("ElementId", None, f.createIfcLabel(str(elem["element_id"])), None),
            f.createIfcPropertySingleValue("SourceType", None, f.createIfcLabel(str(prov.get("source_type", "unknown"))), None),
            f.createIfcPropertySingleValue("SourceView", None, f.createIfcLabel(str(prov.get("view_id", ""))), None),
            f.createIfcPropertySingleValue(
                "SourceHandles", None, f.createIfcLabel(",".join(str(h) for h in prov.get("handles", []))), None
            ),
        ]
        if prov.get("hosted_opening_ids"):
            props.append(
                f.createIfcPropertySingleValue(
                    "HostedOpenings", None, f.createIfcLabel(",".join(str(x) for x in prov["hosted_opening_ids"])), None
                )
            )
        if prov.get("consolidated_member_ids"):
            props.append(
                f.createIfcPropertySingleValue(
                    "ConsolidatedMembers", None, f.createIfcLabel(",".join(str(x) for x in prov["consolidated_member_ids"])), None
                )
            )
        pset = f.createIfcPropertySet(ifcopenshell.guid.new(), None, "Pset_Cad2BimProvenance", None, props)
        f.createIfcRelDefinesByProperties(ifcopenshell.guid.new(), None, None, None, [ent], pset)
        class_counts[ifc_cls] = class_counts.get(ifc_cls, 0) + 1
        element_id_map[str(elem["element_id"])] = ent
        created_pairs.append((elem, ent))

    # 原生 IFC4 开洞关系（IfcOpeningElement + IfcRelVoidsElement + IfcRelFillsElement）
    # 仅在 wall_opening_mode == "ifc_native_void" 下创建，严禁对 elevation_extrusion 重复扣洞！
    opening_void_count = 0
    opening_fill_count = 0
    if wall_opening_mode == "ifc_native_void":
        for elem, ent in created_pairs:
            if elem.get("ifc_class") == "IfcWall" and (elem.get("wall_openings") or []):
                vc, fc = _attach_native_ifc_openings(
                    f, ctx_body, shared_placement, z_dir, elem, ent, element_id_map
                )
                opening_void_count += vc
                opening_fill_count += fc

    # 可选墙路径拓扑连接关系（IfcRelConnectsPathElements：L/T/十字节点，不改变实体几何）
    wall_connection_count = 0
    for conn in (wall_connections or []):
        if not isinstance(conn, dict):
            continue
        ra_id = str(conn.get("relating_wall_id") or "")
        rb_id = str(conn.get("related_wall_id") or "")
        ent_a = element_id_map.get(ra_id)
        ent_b = element_id_map.get(rb_id)
        if ent_a is None or ent_b is None or ent_a.id() == ent_b.id():
            continue
        ca = str(conn.get("relating_connection_type") or "NOTDEFINED").upper()
        cb = str(conn.get("related_connection_type") or "NOTDEFINED").upper()
        if ca not in _VALID_PATH_CONN_TYPES:
            ca = "NOTDEFINED"
        if cb not in _VALID_PATH_CONN_TYPES:
            cb = "NOTDEFINED"
        f.createIfcRelConnectsPathElements(
            ifcopenshell.guid.new(),
            None,
            f"CONN-{ra_id}-{rb_id}",
            str(conn.get("junction_type") or ""),
            None,
            ent_a,
            ent_b,
            [],
            [],
            cb,
            ca,
        )
        wall_connection_count += 1

    # 建立 IFC4 聚合关系（IfcRelAggregates）：被聚合子构件不再重复挂入 IfcRelContainedInSpatialStructure
    children_by_parent: dict[str, list] = defaultdict(list)
    aggregated_child_ids: set[int] = set()
    for elem, ent in created_pairs:
        pid = elem.get("parent_id")
        if pid is not None:
            pid_str = str(pid)
            if pid_str in element_id_map and pid_str != str(elem["element_id"]):
                children_by_parent[pid_str].append(ent)
                aggregated_child_ids.add(ent.id())

    for pid_str, child_ents in children_by_parent.items():
        parent_ent = element_id_map[pid_str]
        f.createIfcRelAggregates(
            ifcopenshell.guid.new(), None, None, None, parent_ent, child_ents
        )

    for elem, ent in created_pairs:
        if ent.id() in aggregated_child_ids:
            continue
        st_key = elem.get("storey_id")
        assigned[st_key].append(ent)

    # 直接建 IfcRelContainedInSpatialStructure：构件自身已用全局毫米坐标 + 恒等放置，
    # 不需要 assign_container 的逐件“相对楼层局部化”重算（004 上可省约 5–8 秒）。
    for st_key, products in assigned.items():
        if not products:
            continue
        st_ent = storey_entities.get(st_key, next(iter(storey_entities.values())))
        f.createIfcRelContainedInSpatialStructure(
            ifcopenshell.guid.new(), None, None, None, products, st_ent
        )

    f.write(str(out_path))
    return {
        "ifc_path": str(out_path),
        "schema": f.schema,
        "length_unit": "MILLIMETERS",
        "storey_count": len(storey_entities),
        "element_count": len(elements),
        "class_counts": class_counts,
        "wall_opening_mode": wall_opening_mode,
        "opening_void_count": opening_void_count,
        "opening_fill_count": opening_fill_count,
        "wall_connection_count": wall_connection_count,
        "file_size_bytes": out_path.stat().st_size,
    }
