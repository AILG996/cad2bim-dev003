"""独立打开 IFC4 并检查空间树、来源、闭合体和手算偏差。所有距离均为世界坐标毫米。"""

from collections import Counter
from hashlib import sha256
from pathlib import Path

import ifcopenshell
import ifcopenshell.geom
from ifcopenshell.ifcopenshell_wrapper import triangulation_element, triangulation
from ifcopenshell.util.element import get_pset
from ifcopenshell.util.placement import get_local_placement
import numpy as np
import trimesh

from cad2bim.ifc_engine.records import finite

DIST_MM = 1.0
VOL_M3 = 1e-12


def digest(path: Path):
    return sha256(path.read_bytes()).hexdigest()


def measure(vertices_mm, faces):
    """按原三角面计数边的使用次数，不自动补洞或重排绕序。"""
    v = np.asarray(vertices_mm, dtype=float)
    f = np.asarray(faces, dtype=int)
    if not len(v) or not len(f) or not np.isfinite(v).all() or f.min() < 0 or f.max() >= len(v):
        raise ValueError("三角网为空、非有限或索引越界")
    mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
    counts = np.bincount(mesh.edges_unique_inverse)
    gaps = mesh.edges_unique[counts != 2]
    volume = float(mesh.volume) / 1e9
    closed = bool(mesh.is_volume and finite(volume) and volume > 0 and (mesh.area_faces > 0).all())
    return dict(
        min_mm=v.min(axis=0).tolist(),
        max_mm=v.max(axis=0).tolist(),
        size_mm=np.ptp(v, axis=0).tolist(),
        volume_m3=volume if closed else None,
        closed=closed,
        open_edges=gaps.tolist(),
        vertices_mm=v.tolist(),
        faces=f.tolist(),
    )


def read_model(path: Path):
    """只从磁盘读取，不导入导出模块。保留对象级错误，以便定位缺失关联。"""
    if path.resolve().name.lower() == "reference.ifc":
        raise ValueError("禁止读取参考模型")
    before = digest(path)
    model = ifcopenshell.open(str(path))
    errors = []
    projects = model.by_type("IfcProject")
    buildings = model.by_type("IfcBuilding")
    sites = model.by_type("IfcSite")
    if model.schema != "IFC4" or len(projects) != 1 or len(sites) != 1 or len(buildings) != 1:
        errors.append("要求 IFC4 且项目、场地、建筑各一个")
    units = projects[0].UnitsInContext if len(projects) == 1 else None
    lengths = [u for u in units.Units if getattr(u, "UnitType", None) == "LENGTHUNIT"] if units else []
    mm = (
        len(lengths) == 1
        and lengths[0].is_a("IfcSIUnit")
        and lengths[0].Prefix == "MILLI"
        and lengths[0].Name == "METRE"
    )
    if not mm:
        errors.append("长度单位不是毫米")
    floors = model.by_type("IfcBuildingStorey")
    for nodes, parents in ((sites, projects), (buildings, sites), (floors, buildings)):
        for node in nodes:
            if len(node.Decomposes) != 1 or node.Decomposes[0].RelatingObject not in parents:
                errors.append(f"{node.Name} 空间树断开")
    levels = []
    for floor in floors:
        origin = get_local_placement(floor.ObjectPlacement)[:3, 3].tolist()
        if (
            not floor.ObjectPlacement
            or not finite(floor.Elevation)
            or not np.allclose(origin, [0, 0, floor.Elevation], atol=1e-6, rtol=0)
        ):
            errors.append(f"{floor.Name} 楼层原点与声明不符")
        levels.append(
            dict(
                storey_id=floor.Name,
                storey_name=floor.LongName,
                elevation_mm=floor.Elevation,
                origin_mm=origin,
            )
        )
    if not levels or len({s["storey_id"] for s in levels}) != len(levels):
        errors.append("无楼层或楼层重号")
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    rows = []
    elements = model.by_type("IfcElement")
    names = Counter(o.Name for o in elements)
    guids = Counter(o.GlobalId for o in model.by_type("IfcRoot"))
    if any(n != 1 for n in guids.values()):
        errors.append("全局编号重复")
    for obj in elements:
        if not isinstance(obj, ifcopenshell.entity_instance):
            raise ValueError("仅支持 IFC 实体")
        issues = []
        containers = obj.ContainedInStructure
        host_floor = containers[0].RelatingStructure if len(containers) == 1 else None
        if host_floor not in floors:
            issues.append("楼层关联缺失或重复")
        if not obj.Name or names[obj.Name] != 1 or not obj.GlobalId:
            issues.append("构件编号缺失或重复")
        source = get_pset(obj, "Pset_Cad2BimProvenance") or {}
        if source.get("ElementId") != obj.Name or not all(
            source.get(k) for k in ("SourceView", "SourceType", "SourceHandles", "SourceFile")
        ):
            issues.append("构件出处不全或编号不符")
        row = dict(
            element_id=obj.Name,
            global_id=obj.GlobalId,
            step_id=obj.id(),
            ifc_class=obj.is_a(),
            storey_id=host_floor.Name if host_floor else None,
            source=source,
            issues=issues,
        )
        rows.append(row)
        reps = obj.Representation.Representations if obj.Representation else []
        body = [r for r in reps if r.RepresentationIdentifier == "Body"]
        if len(body) != 1 or not body[0].Items:
            issues.append("缺少唯一三维 Body")
            continue
        try:
            shape = ifcopenshell.geom.create_shape(settings, obj)
            if not isinstance(shape, triangulation_element) or not isinstance(shape.geometry, triangulation):
                raise ValueError("实体未返回三角网")
            vertices = np.array(shape.geometry.verts).reshape(-1, 3) * 1000.0
            faces = np.array(shape.geometry.faces).reshape(-1, 3)
            row.update(measure(vertices, faces))
            if not row["closed"]:
                issues.append("非闭合正体积实体")
        except (ValueError, RuntimeError, IndexError, TypeError) as exc:
            issues.append(f"无法回读三维实体 {exc}")
    if before != digest(path):
        raise ValueError("回读过程中模型文件改变")
    return dict(
        file=path.name,
        sha256=before,
        schema=model.schema,
        unit="mm" if mm else None,
        storeys=levels,
        elements=rows,
        issues=errors,
        ok=not errors and not any(r["issues"] for r in rows),
    )


def compare(path, expected, mapping=None):
    """从独立手算表核对六个边界、三个尺寸和体积，带映射时再核对原始编号。"""
    if (
        expected.get("unit") != "mm"
        or not isinstance(expected.get("elements"), list)
        or not expected["elements"]
    ):
        raise ValueError("须提供毫米手算表")
    targets = {}
    for e in expected["elements"]:
        key = e["element_id"]
        if (
            not all(isinstance(e[k], str) and e[k].strip() for k in ("element_id", "storey_id", "ifc_class"))
            or key in targets
        ):
            raise ValueError("手算表编号重复或标识无效")
        if not all(
            isinstance(e[k], list) and len(e[k]) == 3 and all(map(finite, e[k])) for k in ("min_mm", "max_mm")
        ):
            raise ValueError("手算表须给出三维有限坐标")
        if (
            any(a >= b for a, b in zip(e["min_mm"], e["max_mm"]))
            or not finite(e["volume_m3"])
            or e["volume_m3"] <= 0
        ):
            raise ValueError("手算尺寸或体积无效")
        targets[key] = e
    result = read_model(path)
    errors = result["issues"]
    rows = result["elements"]
    ids = {r["element_id"] for r in rows}
    for key in sorted(targets.keys() - ids):
        errors.append(f"{key} 缺少构件")
    links = {}
    if mapping is not None:
        links = {m["element_id"]: m for m in mapping}
        if len(links) != len(mapping) or links.keys() != targets.keys():
            errors.append("映射与预期编号不一一对应")
    for row in rows:
        key = row["element_id"]
        issues = row["issues"]
        if key not in targets:
            issues.append("计划外构件")
            continue
        e = targets[key]
        if mapping is not None and links.get(key, {}).get("global_id") != row["global_id"]:
            issues.append("GlobalId 与映射不符")
        if any(row[k] != e[k] for k in ("ifc_class", "storey_id")):
            issues.append("类别或楼层与预期不符")
        row["expected"] = e
        if "min_mm" not in row:
            continue
        size = np.subtract(e["max_mm"], e["min_mm"])
        for k, title, ref in (
            ("min_mm", "下界", e["min_mm"]),
            ("max_mm", "上界", e["max_mm"]),
            ("size_mm", "尺寸", size),
        ):
            delta = np.subtract(row[k], ref)
            row["delta_" + k] = delta.tolist()
            for axis, d in zip("XYZ", delta):
                if abs(d) > DIST_MM + 1e-9:
                    issues.append(f"{axis} {title} {d:+.6g} mm")
        if row["volume_m3"] is not None:
            dv = row["volume_m3"] - e["volume_m3"]
            row["delta_volume_m3"] = dv
            if abs(dv) > VOL_M3:
                issues.append(f"体积偏差 {dv:+.8g} m³")
    result.update(
        ok=not errors and not any(r["issues"] for r in rows), tolerance_mm=DIST_MM, tolerance_m3=VOL_M3
    )
    return result
