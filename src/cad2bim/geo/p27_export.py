"""P27 整楼 IFC4 导出、独立回读与副本错例对抗。

严格隔离：不导入 pipeline_v01/batch_v01/codex_bridge/showcase/eval，
不读取 reference.ifc 或任何评测派生数据。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from math import hypot
from pathlib import Path
import shutil

import ifcopenshell
import ifcopenshell.api
import ifcopenshell.geom
import ifcopenshell.guid
from ifcopenshell.util.element import get_pset
from ifcopenshell.util.placement import get_local_placement
import numpy as np
from shapely import Polygon, constrained_delaunay_triangles
from shapely.geometry import LineString
import trimesh

from cad2bim.common import sha256_file as digest
from cad2bim.geo.column_sections import require
from cad2bim.geo.compare import is_test_element, test_leak_components
from cad2bim.ifc_engine.records import finite

STOREY_LONG_NAMES = {
    "BASE": "基础层",
    "F1": "一层",
    "F2": "二层",
    "F3": "三层",
    "ATTIC": "闷顶层",
    "RF": "坡屋面层",
}

PANEL_HALF_THICK_MM = 12.0
RAIL_HALF_THICK_MM = 20.0
DIST_TOL_MM = 1.0
VOL_TOL_MIN_M3 = 1e-5
VOL_TOL_REL = 1e-4

AGGREGATE_PARENT_CATEGORIES = ("curtain_wall", "stair")
AGGREGATE_CHILD_CATEGORIES = ("curtain_panel", "stair_flight", "stair_landing")
WALL_RUN_CATEGORIES = ("wall_segment", "wall_lintel", "wall_sill", "door", "window")

CATEGORY_TO_IFC = {
    "column": ("IfcColumn", "COLUMN"),
    "beam": ("IfcBeam", "BEAM"),
    "slab": ("IfcSlab", "FLOOR"),
    "foundation": ("IfcFooting", "NOTDEFINED"),
    "roof": ("IfcSlab", "ROOF"),
    "wall_segment": ("IfcWall", "STANDARD"),
    "wall_lintel": ("IfcWall", "STANDARD"),
    "wall_sill": ("IfcWall", "STANDARD"),
    "door": ("IfcDoor", "DOOR"),
    "window": ("IfcWindow", "WINDOW"),
    "curtain_wall": ("IfcCurtainWall", None),
    "curtain_panel": ("IfcPlate", "CURTAIN_PANEL"),
    "stair": ("IfcStair", None),
    "stair_flight": ("IfcStairFlight", None),
    "stair_landing": ("IfcSlab", "LANDING"),
    "railing": ("IfcRailing", None),
}


def _close_ring(pts):
    ring = [[float(p[0]), float(p[1])] for p in pts]
    if ring[0] != ring[-1]:
        ring.append(list(ring[0]))
    return ring


def _prism_mesh_world(profile, bottom, top, holes=None):
    poly = Polygon(profile, holes or [])
    require(poly.is_valid and poly.area > 1.0 and top > bottom, "拉伸轮廓或高度无效")
    tris = constrained_delaunay_triangles(poly)
    flat = np.vstack([np.asarray(t.exterior.coords)[:3] for t in tris.geoms])
    verts, idx = np.unique(flat, axis=0, return_inverse=True)
    mesh = trimesh.creation.extrude_triangulation(verts, idx.reshape(-1, 3), top - bottom)
    mesh.apply_translation([0.0, 0.0, float(bottom)])
    v = mesh.vertices.copy()
    f = mesh.faces.copy()
    if float(trimesh.Trimesh(v, f, process=False).volume) < 0:
        f = f[:, [0, 2, 1]]
    checked = trimesh.Trimesh(v, f, process=False)
    require(checked.is_watertight and checked.volume > 0, "拉伸网格未闭合或体积非正")
    return v, f, float(checked.volume) / 1e9


def _ensure_positive_closed_mesh(vertices, faces, label):
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces, dtype=int).reshape(-1, 3)
    require(len(v) >= 4 and len(f) >= 4 and np.isfinite(v).all(), f"三角网非法 {label}")
    require(f.min() >= 0 and f.max() < len(v), f"三角网索引越界 {label}")
    mesh = trimesh.Trimesh(v, f, process=False)
    if float(mesh.volume) < 0:
        f = f[:, [0, 2, 1]]
        mesh = trimesh.Trimesh(v, f, process=False)
    require(mesh.is_watertight and mesh.is_volume and float(mesh.volume) > 0, f"三角网未闭合或非正体积 {label}")
    return v, f, float(mesh.volume) / 1e9


def _panel_profile_mm(panel, parent_band):
    plane = float(parent_band["plane_mm"])
    u0, u1 = float(panel["u0_mm"]), float(panel["u1_mm"])
    if parent_band["vertical"]:
        return [
            [plane - PANEL_HALF_THICK_MM, u0],
            [plane + PANEL_HALF_THICK_MM, u0],
            [plane + PANEL_HALF_THICK_MM, u1],
            [plane - PANEL_HALF_THICK_MM, u1],
        ]
    return [
        [u0, plane - PANEL_HALF_THICK_MM],
        [u1, plane - PANEL_HALF_THICK_MM],
        [u1, plane + PANEL_HALF_THICK_MM],
        [u0, plane + PANEL_HALF_THICK_MM],
    ]


def _stair_flight_mesh_world(comp):
    v, f, _vol = _prism_mesh_world(comp["section_profile_mm"], float(comp["y0_mm"]), float(comp["y1_mm"]))
    v = v[:, [0, 2, 1]].copy()
    dx = float(comp["end_mm"][0]) - float(comp["start_mm"][0])
    sign = 1.0 if dx >= 0 else -1.0
    v[:, 0] = float(comp["start_mm"][0]) + sign * v[:, 0]
    return _ensure_positive_closed_mesh(v, f, comp["component_id"])


def _railing_geometry_world(comp):
    """生成闭合栏杆几何：水平多段用 buffer 拉伸，斜向 2 点用闭合六面体三角网。"""
    pts = np.asarray(comp["path"], dtype=float)
    require(len(pts) >= 2 and np.isfinite(pts).all(), f"栏杆路径非法 {comp['component_id']}")
    height = float(comp["height_mm"])
    require(height > 0, f"栏杆高度非正 {comp['component_id']}")
    z_vals = pts[:, 2]
    if np.allclose(z_vals, z_vals[0], atol=1e-6):
        line = LineString([(float(p[0]), float(p[1])) for p in pts])
        poly = line.buffer(RAIL_HALF_THICK_MM, cap_style="flat", join_style="mitre")
        require(poly.is_valid and poly.geom_type == "Polygon" and poly.area > 1.0, f"水平栏杆轮廓无效 {comp['component_id']}")
        profile = [[float(x), float(y)] for x, y in list(poly.exterior.coords)[:-1]]
        z_top = float(z_vals[0])
        z_bot = z_top - height
        v, f, vol = _prism_mesh_world(profile, z_bot, z_top)
        return dict(
            kind="extrusion",
            profile_mm=profile,
            holes_mm=[],
            z0_mm=z_bot,
            z1_mm=z_top,
            min_mm=v.min(axis=0).tolist(),
            max_mm=v.max(axis=0).tolist(),
            volume_m3=vol,
        )
    require(len(pts) == 2, f"斜向栏杆仅支持两点段 {comp['component_id']}")
    p0, p1 = pts[0], pts[1]
    dx, dy = float(p1[0] - p0[0]), float(p1[1] - p0[1])
    length = hypot(dx, dy)
    require(length > 1.0, f"栏杆水平投影过短 {comp['component_id']}")
    nx, ny = -dy / length * RAIL_HALF_THICK_MM, dx / length * RAIL_HALF_THICK_MM
    # 8 顶点：p0 底左右/顶左右，p1 底左右/顶左右
    v = np.array(
        [
            [p0[0] - nx, p0[1] - ny, p0[2] - height],
            [p0[0] + nx, p0[1] + ny, p0[2] - height],
            [p0[0] + nx, p0[1] + ny, p0[2]],
            [p0[0] - nx, p0[1] - ny, p0[2]],
            [p1[0] - nx, p1[1] - ny, p1[2] - height],
            [p1[0] + nx, p1[1] + ny, p1[2] - height],
            [p1[0] + nx, p1[1] + ny, p1[2]],
            [p1[0] - nx, p1[1] - ny, p1[2]],
        ],
        dtype=float,
    )
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # start cap
            [4, 5, 6], [4, 6, 7],  # end cap
            [0, 1, 5], [0, 5, 4],  # bottom
            [3, 6, 2], [3, 7, 6],  # top
            [1, 2, 6], [1, 6, 5],  # +n side
            [0, 4, 7], [0, 7, 3],  # -n side
        ],
        dtype=int,
    )
    v, f, vol = _ensure_positive_closed_mesh(v, f, comp["component_id"])
    return dict(
        kind="mesh",
        vertices_mm=v.tolist(),
        faces=f.tolist(),
        min_mm=v.min(axis=0).tolist(),
        max_mm=v.max(axis=0).tolist(),
        volume_m3=vol,
    )


def _is_aggregate_child(comp):
    cat = comp["category"]
    if cat in AGGREGATE_CHILD_CATEGORIES:
        return True
    if cat == "railing" and comp.get("parent_id"):
        return True
    return False


def _validate_input_model(model_doc):
    require(model_doc.get("unit") == "mm", "整楼模型单位必须为 mm")
    components = model_doc.get("components") or []
    storeys = model_doc.get("storeys") or []
    require(components and storeys, "整楼模型缺少构件或楼层")
    leaks = test_leak_components(components)
    require(not leaks, f"整楼模型混入 TEST 测试件: {leaks[:3]}")

    ids = [c["component_id"] for c in components]
    require(len(set(ids)) == len(ids), "整楼模型存在重复构件编号")
    by_id = {c["component_id"]: c for c in components}
    storey_ids = {s["storey_id"] for s in storeys}
    run_ids = {r["run_id"] for r in model_doc.get("wall_runs") or []}

    for c in components:
        cid = c["component_id"]
        require(c.get("category") in CATEGORY_TO_IFC, f"未知构件类别 {c.get('category')} ({cid})")
        require(c.get("storey_id") in storey_ids, f"未知楼层 {c.get('storey_id')} ({cid})")
        pid = c.get("parent_id")
        if _is_aggregate_child(c):
            require(pid in by_id, f"聚合子项缺少父项 {pid} ({cid})")
            # 防止成环
            seen = {cid}
            cur = pid
            while cur in by_id:
                require(cur not in seen, f"父子关系成环 ({cid})")
                seen.add(cur)
                cur = by_id[cur].get("parent_id")
        elif c["category"] in WALL_RUN_CATEGORIES:
            require(pid is None or pid in run_ids or pid in by_id, f"墙/洞口父项缺失 {pid} ({cid})")
        elif pid is not None:
            require(pid in by_id or pid in run_ids, f"构件父项缺失 {pid} ({cid})")
    return components, storeys, by_id


def _build_component_geom(comp, by_id):
    cat = comp["category"]
    cid = comp["component_id"]
    if cat in AGGREGATE_PARENT_CATEGORIES:
        return dict(kind="aggregate")
    if cat == "railing":
        return _railing_geometry_world(comp)
    if cat == "curtain_panel":
        parent = by_id[comp["parent_id"]]
        profile = _panel_profile_mm(comp, parent)
        z0, z1 = float(comp["z0_mm"]), float(comp["z1_mm"])
        v, f, vol = _prism_mesh_world(profile, z0, z1)
        return dict(
            kind="extrusion",
            profile_mm=profile,
            holes_mm=[],
            z0_mm=z0,
            z1_mm=z1,
            min_mm=v.min(axis=0).tolist(),
            max_mm=v.max(axis=0).tolist(),
            volume_m3=vol,
        )
    if cat == "stair_flight":
        v, f, vol = _stair_flight_mesh_world(comp)
        return dict(
            kind="mesh",
            vertices_mm=v.tolist(),
            faces=f.tolist(),
            min_mm=v.min(axis=0).tolist(),
            max_mm=v.max(axis=0).tolist(),
            volume_m3=vol,
        )
    if cat == "stair_landing":
        x0, x1, y0, y1 = (float(comp[k + "_mm"]) for k in ("x0", "x1", "y0", "y1"))
        profile = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        z0, z1 = float(comp["z0_mm"]), float(comp["z1_mm"])
        v, f, vol = _prism_mesh_world(profile, z0, z1)
        return dict(
            kind="extrusion",
            profile_mm=profile,
            holes_mm=[],
            z0_mm=z0,
            z1_mm=z1,
            min_mm=v.min(axis=0).tolist(),
            max_mm=v.max(axis=0).tolist(),
            volume_m3=vol,
        )
    if comp.get("geometry_type") == "triangulated_mesh":
        v, f, vol = _ensure_positive_closed_mesh(comp["vertices_mm"], comp["faces"], cid)
        return dict(
            kind="mesh",
            vertices_mm=v.tolist(),
            faces=f.tolist(),
            min_mm=v.min(axis=0).tolist(),
            max_mm=v.max(axis=0).tolist(),
            volume_m3=vol,
        )
    profile = comp["profile_mm"]
    holes = comp.get("holes_mm") or []
    z0, z1 = float(comp["z0_mm"]), float(comp["z1_mm"])
    v, f, vol = _prism_mesh_world(profile, z0, z1, holes)
    return dict(
        kind="extrusion",
        profile_mm=profile,
        holes_mm=holes,
        z0_mm=z0,
        z1_mm=z1,
        min_mm=v.min(axis=0).tolist(),
        max_mm=v.max(axis=0).tolist(),
        volume_m3=vol,
    )


def _provenance_fields(comp):
    prov = comp.get("provenance") or {}
    raw = prov.get("raw") if isinstance(prov.get("raw"), dict) else {}
    src_file = str(raw.get("file") or prov.get("source") or "P26")
    src_type = str(raw.get("source_type") or prov.get("source") or "codex")
    src_view = str(raw.get("view_id") or prov.get("storey_id") or comp.get("storey_id") or "")
    handles = raw.get("handles")
    if not handles:
        h = raw.get("handle") or prov.get("wall_id") or prov.get("host") or prov.get("opening") or prov.get("band") or comp["component_id"]
        if isinstance(h, list):
            handles = h
        else:
            handles = [h]
    return dict(
        SourceType=src_type,
        SourceView=src_view,
        SourceFile=src_file,
        SourceHandles=",".join(str(x) for x in handles if x is not None),
    )


def _local_placement(model, parent_placement, z_mm=0.0):
    pos = model.createIfcAxis2Placement3D(
        model.createIfcCartesianPoint((0.0, 0.0, float(z_mm)))
    )
    return model.createIfcLocalPlacement(parent_placement, pos)


def export_full_model_to_ifc(
    model_doc: dict,
    out_ifc_path: str | Path,
    project_name: str = "CAD2BIM_P27",
):
    """导出 P26 整楼模型为 IFC4（毫米单位，6 楼层，闭合体 + 聚合父子关系）。"""
    components, storeys, by_id = _validate_input_model(model_doc)
    storey_elev = {s["storey_id"]: float(s["z_mm"]) for s in storeys}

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
    case_key = model_doc.get("case_key")
    require(isinstance(case_key, str) and case_key.strip(), "模型缺少显式 case_key，禁止回退默认值")
    bldg = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcBuilding", name=case_key.strip())
    ifcopenshell.api.run("aggregate.assign_object", f, relating_object=proj, products=[site])
    ifcopenshell.api.run("aggregate.assign_object", f, relating_object=site, products=[bldg])

    storey_ents = {}
    for st in storeys:
        sid = st["storey_id"]
        st_ent = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcBuildingStorey", name=sid)
        st_ent.LongName = STOREY_LONG_NAMES.get(sid, sid)
        st_ent.Elevation = float(st["z_mm"])
        st_ent.ObjectPlacement = _local_placement(f, None, float(st["z_mm"]))
        ifcopenshell.api.run("aggregate.assign_object", f, relating_object=bldg, products=[st_ent])
        storey_ents[sid] = st_ent

    z_dir = f.createIfcDirection((0.0, 0.0, 1.0))

    entities = {}
    children_by_parent = defaultdict(list)
    contained_by_storey = defaultdict(list)
    mapping = []
    expected_elements = []
    class_counts = Counter()

    # 先创建聚合父实体，确保子项可直接挂接其 ObjectPlacement
    ordered = sorted(components, key=lambda c: (0 if c["category"] in AGGREGATE_PARENT_CATEGORIES else 1))
    for comp in ordered:
        cid = comp["component_id"]
        cat = comp["category"]
        sid = comp["storey_id"]
        pid = comp.get("parent_id")
        is_agg_parent = cat in AGGREGATE_PARENT_CATEGORIES
        is_agg_child = _is_aggregate_child(comp)
        ifc_cls, predefined = CATEGORY_TO_IFC[cat]
        geom_spec = _build_component_geom(comp, by_id)

        ent = ifcopenshell.api.run("root.create_entity", f, ifc_class=ifc_cls, name=cid)
        if predefined and hasattr(ent, "PredefinedType"):
            ent.PredefinedType = predefined

        if is_agg_child:
            parent_comp = by_id[pid]
            parent_ent = entities[pid]
            parent_storey = parent_comp["storey_id"]
            floor_z = storey_elev[parent_storey]
            ent.ObjectPlacement = _local_placement(f, parent_ent.ObjectPlacement, 0.0)
            children_by_parent[pid].append(ent)
            effective_storey = parent_storey
        else:
            floor_z = storey_elev[sid]
            # 独立 LocalPlacement（相对楼层原点偏移 0）：支持单件错例偏移不影响他件
            ent.ObjectPlacement = _local_placement(f, storey_ents[sid].ObjectPlacement, 0.0)
            contained_by_storey[sid].append(ent)
            effective_storey = sid

        if geom_spec["kind"] == "extrusion":
            ring = _close_ring(geom_spec["profile_mm"])
            outer_poly = Polygon(ring)
            outer_wire = f.createIfcPolyline([f.createIfcCartesianPoint((x, y)) for x, y in ring])
            inner_wires = []
            for hole in geom_spec["holes_mm"]:
                h_ring = _close_ring(hole)
                h_poly = Polygon(h_ring)
                if h_poly.is_valid and h_poly.area >= 100.0 and outer_poly.contains(h_poly):
                    inner_wires.append(f.createIfcPolyline([f.createIfcCartesianPoint((x, y)) for x, y in h_ring]))
            if inner_wires:
                prof = f.createIfcArbitraryProfileDefWithVoids("AREA", cid, outer_wire, inner_wires)
            else:
                prof = f.createIfcArbitraryClosedProfileDef("AREA", cid, outer_wire)
            zb_local = float(geom_spec["z0_mm"]) - floor_z
            depth = float(geom_spec["z1_mm"]) - float(geom_spec["z0_mm"])
            solid_pos = f.createIfcAxis2Placement3D(f.createIfcCartesianPoint((0.0, 0.0, zb_local)))
            solid = f.createIfcExtrudedAreaSolid(prof, solid_pos, z_dir, depth)
            rep = f.createIfcShapeRepresentation(ctx_body, "Body", "SweptSolid", [solid])
            ent.Representation = f.createIfcProductDefinitionShape(None, None, [rep])
        elif geom_spec["kind"] == "mesh":
            pts3d = [
                (float(x), float(y), float(z) - floor_z)
                for x, y, z in geom_spec["vertices_mm"]
            ]
            coord_list = f.createIfcCartesianPointList3D(pts3d)
            coord_index = [(int(a) + 1, int(b) + 1, int(c) + 1) for a, b, c in geom_spec["faces"]]
            tfs = f.createIfcTriangulatedFaceSet(coord_list, None, True, coord_index)
            rep = f.createIfcShapeRepresentation(ctx_body, "Body", "Tessellation", [tfs])
            ent.Representation = f.createIfcProductDefinitionShape(None, None, [rep])

        prov = _provenance_fields(comp)
        wall_run_id = str(pid) if (cat in WALL_RUN_CATEGORIES and pid) else ""
        agg_parent_id = str(pid) if is_agg_child else ""
        role = str(comp.get("role") or "")
        props = [
            f.createIfcPropertySingleValue("ElementId", None, f.createIfcLabel(cid), None),
            f.createIfcPropertySingleValue("Category", None, f.createIfcLabel(cat), None),
            f.createIfcPropertySingleValue("StoreyId", None, f.createIfcLabel(effective_storey), None),
            f.createIfcPropertySingleValue("ParentId", None, f.createIfcLabel(agg_parent_id), None),
            f.createIfcPropertySingleValue("WallRunId", None, f.createIfcLabel(wall_run_id), None),
            f.createIfcPropertySingleValue("Role", None, f.createIfcLabel(role), None),
            f.createIfcPropertySingleValue("SourceType", None, f.createIfcLabel(prov["SourceType"]), None),
            f.createIfcPropertySingleValue("SourceView", None, f.createIfcLabel(prov["SourceView"]), None),
            f.createIfcPropertySingleValue("SourceFile", None, f.createIfcLabel(prov["SourceFile"]), None),
            f.createIfcPropertySingleValue("SourceHandles", None, f.createIfcLabel(prov["SourceHandles"]), None),
        ]
        pset = f.createIfcPropertySet(ifcopenshell.guid.new(), None, "Pset_Cad2BimProvenance", None, props)
        f.createIfcRelDefinesByProperties(ifcopenshell.guid.new(), None, None, None, [ent], pset)

        entities[cid] = ent
        class_counts[ifc_cls] += 1
        mapping.append(
            dict(
                element_id=cid,
                component_id=cid,
                global_id=ent.GlobalId,
                step_id=ent.id(),
                ifc_class=ifc_cls,
                category=cat,
                storey_id=effective_storey,
                parent_id=agg_parent_id or None,
                wall_run_id=wall_run_id or None,
                is_aggregate=is_agg_parent,
            )
        )
        exp_row = dict(
            element_id=cid,
            ifc_class=ifc_cls,
            category=cat,
            storey_id=effective_storey,
            parent_id=agg_parent_id or None,
            wall_run_id=wall_run_id or None,
            is_aggregate=is_agg_parent,
        )
        if not is_agg_parent:
            exp_row.update(
                min_mm=geom_spec["min_mm"],
                max_mm=geom_spec["max_mm"],
                volume_m3=geom_spec["volume_m3"],
            )
        expected_elements.append(exp_row)

    for sid, products in contained_by_storey.items():
        f.createIfcRelContainedInSpatialStructure(
            ifcopenshell.guid.new(), None, None, None, products, storey_ents[sid]
        )
    for pid, kids in children_by_parent.items():
        f.createIfcRelAggregates(
            ifcopenshell.guid.new(), None, None, None, entities[pid], kids
        )

    f.write(str(out_path))

    # 写明各聚合父项的预期子项集合，供独立回读逐一核对
    expected_children = defaultdict(list)
    for row in expected_elements:
        if row["parent_id"]:
            expected_children[row["parent_id"]].append(row["element_id"])
    for row in expected_elements:
        if row["is_aggregate"]:
            row["children"] = sorted(expected_children[row["element_id"]])

    expected_table = dict(
        version="P27.1",
        case_key=case_key.strip(),
        unit="mm",
        storeys=[
            dict(storey_id=s["storey_id"], elevation_mm=float(s["z_mm"]))
            for s in storeys
        ],
        elements=expected_elements,
    )
    summary = dict(
        ifc_path=str(out_path),
        sha256=digest(out_path),
        schema=f.schema,
        length_unit="MILLIMETERS",
        storey_count=len(storey_ents),
        element_count=len(components),
        aggregate_parents=sum(1 for r in expected_elements if r["is_aggregate"]),
        aggregate_children=sum(1 for r in expected_elements if r["parent_id"]),
        geometric_elements=sum(1 for r in expected_elements if not r["is_aggregate"]),
        class_counts=dict(sorted(class_counts.items())),
        file_size_bytes=out_path.stat().st_size,
    )
    return summary, mapping, expected_table


def _measure_world_mesh(vertices_mm, faces):
    v = np.asarray(vertices_mm, dtype=float)
    f = np.asarray(faces, dtype=int).reshape(-1, 3)
    if not len(v) or not len(f) or not np.isfinite(v).all() or f.min() < 0 or f.max() >= len(v):
        raise ValueError("三角网为空、非有限或索引越界")
    mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
    counts = np.bincount(mesh.edges_unique_inverse)
    gaps = mesh.edges_unique[counts != 2]
    vol = float(mesh.volume) / 1e9
    closed = bool(mesh.is_volume and finite(vol) and vol > 0 and (mesh.area_faces > 0).all())
    return dict(
        min_mm=v.min(axis=0).tolist(),
        max_mm=v.max(axis=0).tolist(),
        size_mm=np.ptp(v, axis=0).tolist(),
        volume_m3=vol if closed else None,
        closed=closed,
        open_edge_count=int(len(gaps)),
    )


def _check_ifc_test_leak(obj, pset):
    probe = dict(
        component_id=obj.Name or "",
        element_id=str(pset.get("ElementId") or ""),
        provenance=dict(
            source_type=str(pset.get("SourceType") or ""),
            source=str(pset.get("SourceFile") or ""),
        ),
    )
    if is_test_element(probe):
        return True
    name_up = (obj.Name or "").upper()
    if name_up.startswith("TEST-") or name_up.startswith("TEST_") or "TEST" in str(pset.get("SourceType") or "").upper().split("_"):
        return True
    return False


def readback_full_ifc(ifc_path: Path, expected_table: dict, mapping: list[dict] | None = None) -> dict:
    """独立从磁盘回读整楼 IFC4，全面核查闭合体、重复、重号、错层、空几何、父子关系、标高、偏移、漏件与 TEST。"""
    path = Path(ifc_path).resolve()
    if path.name.lower() == "reference.ifc":
        raise ValueError("禁止读取参考模型")
    before = digest(path)
    model = ifcopenshell.open(str(path))

    errors: list[str] = []
    test_leaks: list[str] = []
    parent_errors: list[str] = []
    storey_errors: list[str] = []
    empty_geometries: list[str] = []
    non_closed: list[str] = []
    shift_errors: list[dict] = []

    projects = model.by_type("IfcProject")
    sites = model.by_type("IfcSite")
    buildings = model.by_type("IfcBuilding")
    if model.schema != "IFC4" or len(projects) != 1 or len(sites) != 1 or len(buildings) != 1:
        errors.append("要求 IFC4 且项目、场地、建筑各一个")

    units = projects[0].UnitsInContext if len(projects) == 1 else None
    lengths = [u for u in units.Units if getattr(u, "UnitType", None) == "LENGTHUNIT"] if units else []
    is_mm = (
        len(lengths) == 1
        and lengths[0].is_a("IfcSIUnit")
        and lengths[0].Prefix == "MILLI"
        and lengths[0].Name == "METRE"
    )
    if not is_mm:
        errors.append("长度单位不是毫米")

    floors = model.by_type("IfcBuildingStorey")
    for nodes, parents in ((sites, projects), (buildings, sites), (floors, buildings)):
        for node in nodes:
            if len(node.Decomposes) != 1 or node.Decomposes[0].RelatingObject not in parents:
                errors.append(f"{node.Name} 空间树断开")

    levels = []
    floor_map = {}
    for floor in floors:
        origin = get_local_placement(floor.ObjectPlacement)[:3, 3].tolist() if floor.ObjectPlacement else None
        if origin is None or not finite(floor.Elevation) or not np.allclose(origin, [0.0, 0.0, floor.Elevation], atol=1e-6, rtol=0):
            errors.append(f"{floor.Name} 楼层原点与标高声明不符")
        floor_map[floor.Name] = floor
        levels.append(dict(storey_id=floor.Name, elevation_mm=float(floor.Elevation), origin_mm=origin))

    if len(floor_map) != len(floors) or not floors:
        errors.append("无楼层或楼层重号")

    exp_storeys = {s["storey_id"]: float(s["elevation_mm"]) for s in expected_table.get("storeys", [])}
    if exp_storeys and {k: float(v.Elevation) for k, v in floor_map.items()} != exp_storeys:
        errors.append("楼层清单或标高与预期表不符")

    elements = model.by_type("IfcElement")
    names = Counter(o.Name for o in elements)
    dup_names = sorted(k for k, v in names.items() if v > 1 or not k)
    if dup_names:
        errors.append(f"构件编号重复或为空: {dup_names[:5]}")

    guids = Counter(o.GlobalId for o in model.by_type("IfcRoot"))
    dup_guids = sorted(k for k, v in guids.items() if v > 1 or not k)
    if dup_guids:
        errors.append(f"GlobalId 重复或为空: {dup_guids[:5]}")

    targets = {e["element_id"]: e for e in expected_table["elements"]}
    actual_ids = {o.Name for o in elements if o.Name}
    missing_ids = sorted(targets.keys() - actual_ids)
    extra_ids = sorted(actual_ids - targets.keys())
    if missing_ids:
        errors.append(f"漏件 {len(missing_ids)}: {missing_ids[:5]}")
    if extra_ids:
        errors.append(f"计划外构件 {len(extra_ids)}: {extra_ids[:5]}")

    links = {}
    if mapping is not None:
        links = {m["element_id"]: m for m in mapping}
        if len(links) != len(mapping) or links.keys() != targets.keys():
            errors.append("映射与预期编号不一一对应")

    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)

    geom_clusters = defaultdict(list)
    rows = []
    closed_count = 0
    agg_count = 0

    for obj in elements:
        key = obj.Name or f"#{obj.id()}"
        issues = []
        pset = get_pset(obj, "Pset_Cad2BimProvenance") or {}
        if _check_ifc_test_leak(obj, pset):
            test_leaks.append(key)
            issues.append("TEST 测试件混入")

        if pset.get("ElementId") != obj.Name or not all(
            pset.get(k) for k in ("SourceView", "SourceType", "SourceHandles", "SourceFile")
        ):
            issues.append("构件出处不全或编号不符")

        containers = obj.ContainedInStructure
        decomposes = obj.Decomposes
        target = targets.get(obj.Name)

        effective_storey = None
        actual_parent = None
        if target is not None:
            if mapping is not None and links.get(key, {}).get("global_id") != obj.GlobalId:
                issues.append("GlobalId 与映射不符")
            if obj.is_a() != target["ifc_class"]:
                issues.append(f"IFC 类别不符: {obj.is_a()} != {target['ifc_class']}")

            if target["parent_id"]:
                if containers:
                    msg = f"{key} 聚合子项不应直接挂接楼层"
                    parent_errors.append(msg)
                    issues.append(msg)
                if len(decomposes) != 1:
                    msg = f"{key} 聚合子项缺少唯一父关系"
                    parent_errors.append(msg)
                    issues.append(msg)
                else:
                    parent_obj = decomposes[0].RelatingObject
                    actual_parent = parent_obj.Name
                    if actual_parent != target["parent_id"]:
                        msg = f"{key} 父项不符: {actual_parent} != {target['parent_id']}"
                        parent_errors.append(msg)
                        issues.append(msg)
                    p_containers = parent_obj.ContainedInStructure
                    if len(p_containers) == 1:
                        effective_storey = p_containers[0].RelatingStructure.Name
            else:
                if decomposes:
                    msg = f"{key} 顶层构件不应有聚合父关系"
                    parent_errors.append(msg)
                    issues.append(msg)
                if len(containers) != 1 or containers[0].RelatingStructure not in floors:
                    msg = f"{key} 楼层关联缺失或重复"
                    storey_errors.append(msg)
                    issues.append(msg)
                else:
                    effective_storey = containers[0].RelatingStructure.Name

            if target.get("wall_run_id") and str(pset.get("WallRunId") or "") != target["wall_run_id"]:
                msg = f"{key} 墙跑父项属性不符: {pset.get('WallRunId')} != {target['wall_run_id']}"
                parent_errors.append(msg)
                issues.append(msg)

            if effective_storey != target["storey_id"]:
                msg = f"{key} 错层: {effective_storey} != {target['storey_id']}"
                storey_errors.append(msg)
                issues.append(msg)

            if target["is_aggregate"]:
                agg_count += 1
                actual_children = sorted(
                    child.Name for rel in (obj.IsDecomposedBy or []) for child in rel.RelatedObjects
                )
                expected_children = sorted(target.get("children", []))
                if actual_children != expected_children:
                    msg = f"{key} 子项集合不符: {len(actual_children)} != {len(expected_children)}"
                    parent_errors.append(msg)
                    issues.append(msg)
                if obj.Representation:
                    issues.append("聚合父项不应含冗余 Body")
                rows.append(
                    dict(
                        element_id=key,
                        global_id=obj.GlobalId,
                        ifc_class=obj.is_a(),
                        storey_id=effective_storey,
                        parent_id=actual_parent,
                        is_aggregate=True,
                        issues=issues,
                    )
                )
                continue
        else:
            issues.append("计划外构件")
            if len(containers) == 1:
                effective_storey = containers[0].RelatingStructure.Name

        row = dict(
            element_id=key,
            global_id=obj.GlobalId,
            ifc_class=obj.is_a(),
            storey_id=effective_storey,
            parent_id=actual_parent,
            is_aggregate=False,
            issues=issues,
        )
        rows.append(row)

        reps = obj.Representation.Representations if obj.Representation else []
        body = [r for r in reps if r.RepresentationIdentifier == "Body"]
        if len(body) != 1 or not body[0].Items:
            empty_geometries.append(key)
            issues.append("缺少唯一三维 Body")
            continue

        try:
            shape = ifcopenshell.geom.create_shape(settings, obj)
            verts = np.array(shape.geometry.verts).reshape(-1, 3) * 1000.0
            faces = np.array(shape.geometry.faces).reshape(-1, 3)
            measured = _measure_world_mesh(verts, faces)
            row.update(measured)
            if not measured["closed"]:
                non_closed.append(key)
                issues.append(f"非闭合或非正体积实体 (open_edges={measured['open_edge_count']})")
            else:
                closed_count += 1
                cluster_key = (
                    obj.is_a(),
                    effective_storey or "",
                    tuple(round(x, 1) for x in measured["min_mm"]),
                    tuple(round(x, 1) for x in measured["max_mm"]),
                    round(measured["volume_m3"], 5),
                )
                geom_clusters[cluster_key].append(key)
        except (ValueError, RuntimeError, IndexError, TypeError) as exc:
            empty_geometries.append(key)
            issues.append(f"无法回读三维实体: {exc}")
            continue

        if target is not None and "min_mm" in target:
            ref_min = target["min_mm"]
            ref_max = target["max_mm"]
            ref_size = np.subtract(ref_max, ref_min).tolist()
            item_shifts = []
            for field, title, ref_vec in (
                ("min_mm", "下界", ref_min),
                ("max_mm", "上界", ref_max),
                ("size_mm", "尺寸", ref_size),
            ):
                delta = np.subtract(row[field], ref_vec)
                row["delta_" + field] = delta.tolist()
                for axis, d in zip("XYZ", delta):
                    if abs(d) > DIST_TOL_MM + 1e-9:
                        msg = f"{axis} {title} {d:+.6g} mm"
                        issues.append(msg)
                        item_shifts.append(msg)
            if row["volume_m3"] is not None:
                dv = row["volume_m3"] - float(target["volume_m3"])
                row["delta_volume_m3"] = dv
                tol_v = max(VOL_TOL_MIN_M3, VOL_TOL_REL * float(target["volume_m3"]))
                if abs(dv) > tol_v:
                    msg = f"体积偏差 {dv:+.8g} m³"
                    issues.append(msg)
                    item_shifts.append(msg)
            if item_shifts:
                shift_errors.append(dict(element_id=key, details=item_shifts))

    dup_geometries = [
        dict(key=[str(x) for x in k], elements=sorted(v))
        for k, v in geom_clusters.items()
        if len(v) > 1
    ]
    if dup_geometries:
        errors.append(f"发现 {len(dup_geometries)} 组重复重合几何")

    after = digest(path)
    if before != after:
        raise ValueError("回读过程中 IFC 文件发生意外变化")

    max_coord_err = 0.0
    max_vol_err = 0.0
    for row in rows:
        for field in ("delta_min_mm", "delta_max_mm", "delta_size_mm"):
            if field in row:
                max_coord_err = max(max_coord_err, max(abs(x) for x in row[field]))
        if "delta_volume_m3" in row:
            max_vol_err = max(max_vol_err, abs(row["delta_volume_m3"]))

    issue_rows = [r for r in rows if r["issues"]]
    ok = (
        not errors
        and not test_leaks
        and not parent_errors
        and not storey_errors
        and not empty_geometries
        and not non_closed
        and not shift_errors
        and not dup_geometries
        and not issue_rows
    )
    return dict(
        file=path.name,
        sha256=before,
        schema=model.schema,
        unit="mm" if is_mm else None,
        storeys=levels,
        total_elements=len(elements),
        expected_elements=len(targets),
        aggregate_parents=agg_count,
        geometric_elements=sum(1 for r in rows if not r["is_aggregate"]),
        closed_elements=closed_count,
        empty_geometries=empty_geometries,
        non_closed=non_closed,
        duplicate_names=dup_names,
        duplicate_guids=dup_guids,
        duplicate_geometries=dup_geometries,
        missing_ids=missing_ids,
        extra_ids=extra_ids,
        test_leaks=test_leaks,
        parent_errors=parent_errors,
        storey_errors=storey_errors,
        shift_errors=shift_errors,
        max_coord_error_mm=round(max_coord_err, 6),
        max_volume_error_m3=round(max_vol_err, 8),
        tolerance_mm=DIST_TOL_MM,
        issues=errors,
        element_issue_count=len(issue_rows),
        element_issues_sample=[
            dict(element_id=r["element_id"], issues=r["issues"])
            for r in issue_rows[:10]
        ],
        ok=ok,
    )


def _pick_target_id(expected_table, ifc_classes, preferred_prefix=None):
    classes = (ifc_classes,) if isinstance(ifc_classes, str) else tuple(ifc_classes)
    rows = [e for e in expected_table["elements"] if not e["is_aggregate"] and e["ifc_class"] in classes]
    if preferred_prefix:
        for r in rows:
            if r["element_id"].startswith(preferred_prefix):
                return r["element_id"]
    require(rows, f"找不到用于错例验证的 {'/'.join(classes)} 构件")
    return rows[0]["element_id"]


def run_adversarial_checks(
    ifc_path: Path,
    model_doc: dict,
    expected_table: dict,
    mapping: list[dict],
    work_dir: Path,
) -> dict:
    """在副本上执行四类错例对抗验证（原数据严格不动，前后校验 SHA-256）。"""
    ifc_path = Path(ifc_path).resolve()
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    orig_sha = digest(ifc_path)

    results = {}

    # 1. +100 mm 临时偏移
    shift_id = _pick_target_id(expected_table, ("IfcColumn", "IfcBeam", "IfcWall", "IfcSlab"), "S-column-F2-KZ6")
    copy_shift = work_dir / "adv_shift_100mm.ifc"
    shutil.copy2(ifc_path, copy_shift)
    f1 = ifcopenshell.open(str(copy_shift))
    target1 = next(e for e in f1.by_type("IfcElement") if e.Name == shift_id)
    loc = target1.ObjectPlacement.RelativePlacement.Location
    x, y, z = loc.Coordinates
    loc.Coordinates = (float(x) + 100.0, float(y), float(z))
    f1.write(str(copy_shift))
    res_shift = readback_full_ifc(copy_shift, expected_table, mapping)
    shift_hit = any(
        s["element_id"] == shift_id and any("+100" in d for d in s["details"])
        for s in res_shift["shift_errors"]
    )
    results["shift_100mm"] = dict(
        target_id=shift_id,
        detected=bool((not res_shift["ok"]) and shift_hit),
        readback_ok=res_shift["ok"],
        shift_errors=res_shift["shift_errors"][:3],
    )

    # 2. 删 1 件
    drop_id = _pick_target_id(expected_table, ("IfcSlab", "IfcWall", "IfcBeam", "IfcColumn"), "S-slab-F2-S-02")
    copy_drop = work_dir / "adv_drop_one.ifc"
    shutil.copy2(ifc_path, copy_drop)
    f2 = ifcopenshell.open(str(copy_drop))
    target2 = next(e for e in f2.by_type("IfcElement") if e.Name == drop_id)
    ifcopenshell.api.run("root.remove_product", f2, product=target2)
    f2.write(str(copy_drop))
    res_drop = readback_full_ifc(copy_drop, expected_table, mapping)
    results["drop_one"] = dict(
        target_id=drop_id,
        detected=bool((not res_drop["ok"]) and drop_id in res_drop["missing_ids"]),
        readback_ok=res_drop["ok"],
        missing_ids=res_drop["missing_ids"][:5],
    )

    # 3. 同数量编号替换
    swap_id = _pick_target_id(expected_table, ("IfcFooting", "IfcBeam", "IfcWall", "IfcColumn", "IfcSlab"), "S-foundation-BASE-1")
    fake_id = swap_id + "-FAKE"
    copy_swap = work_dir / "adv_swap_id.ifc"
    shutil.copy2(ifc_path, copy_swap)
    f3 = ifcopenshell.open(str(copy_swap))
    target3 = next(e for e in f3.by_type("IfcElement") if e.Name == swap_id)
    target3.Name = fake_id
    for rel in target3.IsDefinedBy:
        pset = rel.RelatingPropertyDefinition
        if pset.is_a("IfcPropertySet") and pset.Name == "Pset_Cad2BimProvenance":
            for prop in pset.HasProperties:
                if prop.Name == "ElementId":
                    prop.NominalValue = f3.createIfcLabel(fake_id)
    f3.write(str(copy_swap))
    res_swap = readback_full_ifc(copy_swap, expected_table, mapping)
    results["swap_id"] = dict(
        target_id=swap_id,
        fake_id=fake_id,
        total_elements=res_swap["total_elements"],
        detected=bool(
            (not res_swap["ok"])
            and res_swap["total_elements"] == res_swap["expected_elements"]
            and swap_id in res_swap["missing_ids"]
            and fake_id in res_swap["extra_ids"]
        ),
        readback_ok=res_swap["ok"],
        missing_ids=res_swap["missing_ids"][:5],
        extra_ids=res_swap["extra_ids"][:5],
    )

    # 4. 混入 TEST（清单侧 + IFC 回读侧双检）
    poisoned_comps = list(model_doc["components"]) + [
        dict(
            component_id="TEST-STEP-01",
            category="slab",
            storey_id="BASE",
            provenance=dict(source_type="TEST", source="hand_calc"),
        )
    ]
    model_leaks = test_leak_components(poisoned_comps)

    copy_test = work_dir / "adv_inject_test.ifc"
    shutil.copy2(ifc_path, copy_test)
    f4 = ifcopenshell.open(str(copy_test))
    storeys_f4 = list(f4.by_type("IfcBuildingStorey"))
    base_floor = next(
        (s for s in storeys_f4 if s.Name == "BASE"),
        min(storeys_f4, key=lambda s: float(s.Elevation or 0.0)),
    )
    fake_test = ifcopenshell.api.run("root.create_entity", f4, ifc_class="IfcSlab", name="TEST-STEP-01")
    fake_test.ObjectPlacement = _local_placement(f4, base_floor.ObjectPlacement, 0.0)
    f4.createIfcRelContainedInSpatialStructure(
        ifcopenshell.guid.new(), None, None, None, [fake_test], base_floor
    )
    t_props = [
        f4.createIfcPropertySingleValue("ElementId", None, f4.createIfcLabel("TEST-STEP-01"), None),
        f4.createIfcPropertySingleValue("SourceType", None, f4.createIfcLabel("TEST"), None),
        f4.createIfcPropertySingleValue("SourceView", None, f4.createIfcLabel("BASE"), None),
        f4.createIfcPropertySingleValue("SourceFile", None, f4.createIfcLabel("demo.json"), None),
        f4.createIfcPropertySingleValue("SourceHandles", None, f4.createIfcLabel("TEST-01"), None),
    ]
    t_pset = f4.createIfcPropertySet(ifcopenshell.guid.new(), None, "Pset_Cad2BimProvenance", None, t_props)
    f4.createIfcRelDefinesByProperties(ifcopenshell.guid.new(), None, None, None, [fake_test], t_pset)
    f4.write(str(copy_test))
    res_test = readback_full_ifc(copy_test, expected_table, mapping)
    results["inject_test"] = dict(
        model_leaks=list(model_leaks),
        ifc_leaks=res_test["test_leaks"],
        detected=bool(
            len(model_leaks) >= 1
            and (not res_test["ok"])
            and "TEST-STEP-01" in res_test["test_leaks"]
        ),
        readback_ok=res_test["ok"],
    )

    after_sha = digest(ifc_path)
    original_unchanged = orig_sha == after_sha
    require(original_unchanged, "对抗验证意外修改了原始 IFC 文件")

    # 清理临时副本，仅留轻量校验结论
    shutil.rmtree(work_dir, ignore_errors=True)
    all_detected = all(item["detected"] for item in results.values())
    return dict(
        original_sha256_before=orig_sha,
        original_sha256_after=after_sha,
        original_unchanged=original_unchanged,
        checks=results,
        detected_count=sum(1 for item in results.values() if item["detected"]),
        total_checks=len(results),
        ok=all_detected and original_unchanged,
    )
