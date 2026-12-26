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
from pathlib import Path

import ifcopenshell
import ifcopenshell.api
import ifcopenshell.guid
import numpy as np
from shapely.geometry import Polygon

from cad2bim.exceptions import InvalidGeometryError

ALLOWED_IFC_CLASSES = {
    "IfcWall", "IfcColumn", "IfcBeam", "IfcSlab", "IfcFooting",
    "IfcRoof", "IfcDoor", "IfcWindow", "IfcCurtainWall", "IfcPlate",
    "IfcMember", "IfcStair", "IfcStairFlight", "IfcRailing",
}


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


def export_elements_to_ifc(
    elements: list[dict],
    storeys: list[dict],
    out_ifc_path: str | Path,
    project_name: str = "CAD2BIM_v01",
) -> dict:
    """
    将一组通过校验的 CanonicalElement 导出为合法的 IFC4 文件（毫米单位，闭合 Body 几何）。

    参数：
        elements: 规范构件列表（全部使用全局毫米坐标）。
        storeys: 楼层表，每项含 storey_id、storey_name、elevation_mm。
        out_ifc_path: 目标 .ifc 输出路径。
        project_name: IFC 项目名称。

    返回：
        导出摘要字典（文件路径、Schema、楼层数、各类别构件计数）。
    """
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
        else:
            # 构造闭合二维轮廓（可选内环孔洞）并沿 Z 方向拉伸为闭合三维 Body
            pts = elem["profile_mm"]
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
        pset = f.createIfcPropertySet(ifcopenshell.guid.new(), None, "Pset_Cad2BimProvenance", None, props)
        f.createIfcRelDefinesByProperties(ifcopenshell.guid.new(), None, None, None, [ent], pset)
        class_counts[ifc_cls] = class_counts.get(ifc_cls, 0) + 1
        element_id_map[str(elem["element_id"])] = ent
        created_pairs.append((elem, ent))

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
        "file_size_bytes": out_path.stat().st_size,
    }
