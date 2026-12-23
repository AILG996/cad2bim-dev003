"""将封存的 P19/P27 记录还原为诊断几何，并独立解读题包的标准 IFC。"""

from pathlib import Path
import hashlib
import json
import numpy as np
import shapely
import trimesh

LABELS = dict(
    wall="墙",
    slab="板 / 基础 / 屋面",
    column="柱",
    beam="梁",
    door="门",
    window="窗 / 幕墙",
    stair="楼梯 / 平台",
    rail="栏杆",
)

STOREY_ORDER = ("BASE", "F1", "F2", "F3", "ATTIC", "RF")


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prism(profile, bottom, top, holes=None):
    polygon = shapely.Polygon(profile, holes or [])
    if not polygon.is_valid or not polygon.area or not top > bottom:
        raise ValueError("拉伸轮廓或高度无效")
    triangles = shapely.constrained_delaunay_triangles(polygon)
    flat = np.vstack([np.asarray(t.exterior.coords)[:3] for t in triangles.geoms])
    vertices, indices = np.unique(flat, axis=0, return_inverse=True)
    mesh = trimesh.creation.extrude_triangulation(
        vertices, indices.reshape(-1, 3), top - bottom
    )
    mesh.apply_translation([0, 0, bottom])
    if not mesh.is_watertight or not np.isclose(
        abs(mesh.volume), polygon.area * (top - bottom)
    ):
        raise ValueError("诊断网格未闭合或体积异常")
    return mesh.vertices.copy(), mesh.faces.copy()


def record(key, cat, kind, xyz, faces, **meta):
    v = np.asarray(xyz, dtype=float)
    f = np.asarray(faces, dtype=int).reshape(-1, 3)
    if (
        not np.isfinite(v).all()
        or not len(v)
        or (len(f) and (f.max() >= len(v) or f.min() < 0))
    ):
        raise ValueError("网格异常 " + key)
    return dict(id=key, cat=cat, kind=kind, v=v, f=f, **meta)


def resolve_frozen_model(root):
    """同时兼容旧版 P19 封存格式与 P27 整楼封存格式。"""
    root = Path(root).resolve()
    frozen = load(root / "frozen.json")
    if "model_path" in frozen or "model_full_path" in frozen:
        model_path = Path(frozen.get("model_path") or frozen["model_full_path"])
        if not model_path.is_absolute():
            model_path = root / model_path
    else:
        model_path = Path(frozen["chain"]["P19"]) / "model.json"
    model_path = model_path.resolve()
    if sha(model_path) != frozen["sha256"] or not model_path.is_relative_to(root):
        raise ValueError("合并模型不在本轮封存批次内，或文件已发生变化")

    ifc_path = None
    if frozen.get("ifc_path"):
        ifc_path = Path(frozen["ifc_path"])
        if not ifc_path.is_absolute():
            ifc_path = root / ifc_path
        ifc_path = ifc_path.resolve()
        if not ifc_path.is_relative_to(root):
            raise ValueError("导出 IFC 不在本轮封存批次内")
        if frozen.get("ifc_sha256") and sha(ifc_path) != frozen["ifc_sha256"]:
            raise ValueError("导出 IFC 文件已发生变化")
    return frozen, model_path, ifc_path


def codex_model(root):
    frozen, path, _ifc_path = resolve_frozen_model(root)
    doc = load(path)
    expected_run_id = frozen.get("source_run_id", path.parent.name)
    if (
        doc["case_key"] != frozen.get("case_key", "sample:001")
        or doc["unit"] != "mm"
        or doc["run_id"] != expected_run_id
    ):
        raise ValueError("模型坐标或题号不符")
    components = doc["components"]
    lookup = {r["component_id"]: r for r in components}
    if len(lookup) != len(components) or len(components) != frozen["components"]:
        raise ValueError("构件数量异常")
    output, excluded = [], []
    for r in components:
        k, key = r["category"], r["component_id"]
        storey = r.get("storey_id", "UNKNOWN")
        if k in ("curtain_wall", "stair"):
            excluded.append([key, "聚合父项"])
            continue
        if k == "curtain_panel" and r["role"] == "door_glass":
            excluded.append([key, "门内玻璃，已按门洞计"])
            continue
        if k == "railing":
            v, f, cat = r["path"], [], "rail"
        elif k == "curtain_panel":
            band = lookup[r["parent_id"]]
            x = band["plane_mm"]
            a, b = r["u0_mm"], r["u1_mm"]
            low, high = r["z0_mm"], r["z1_mm"]
            v = [
                [x, u, z] if band["vertical"] else [u, x, z]
                for u, z in ((a, low), (b, low), (b, high), (a, high))
            ]
            f, cat = [[0, 1, 2], [0, 2, 3]], "window"
        elif k == "stair_flight":
            v, f = prism(r["section_profile_mm"], r["y0_mm"], r["y1_mm"])
            v = v[:, [0, 2, 1]]
            v[:, 0] = (
                r["start_mm"][0] + np.sign(r["end_mm"][0] - r["start_mm"][0]) * v[:, 0]
            )
            cat = "stair"
        elif r.get("geometry_type") == "triangulated_mesh":
            v = np.asarray(r["vertices_mm"], dtype=float)
            f = np.asarray(r["faces"], dtype=int).reshape(-1, 3)
            mesh = trimesh.Trimesh(v, f, process=False)
            if not mesh.is_watertight or abs(mesh.volume) <= 0:
                raise ValueError("三角网未闭合或体积异常 " + key)
            cat = "slab" if k in ("roof", "foundation", "slab") else k
        else:
            holes = r.get("holes_mm") or []
            if k == "stair_landing":
                a, b, c, d = (r[x + "_mm"] for x in ("x0", "x1", "y0", "y1"))
                profile, holes, cat = [[a, c], [a, d], [b, d], [b, c]], [], "stair"
            else:
                profile = r["profile_mm"]
                if k.startswith("wall_"):
                    cat = "wall"
                elif k in ("foundation", "roof"):
                    cat = "slab"
                else:
                    cat = k
            v, f = prism(profile, r["z0_mm"], r["z1_mm"], holes)
        if cat not in LABELS:
            raise ValueError(k)
        if "volume_m3" in r and len(f):
            volume = abs(trimesh.Trimesh(v, f, process=False).volume) / 1e9
            if abs(volume - r["volume_m3"]) > 0.000002:
                raise ValueError(f"{key} 体积不符 {volume} {r['volume_m3']}")
        output.append(
            record(
                key,
                cat,
                k,
                np.asarray(v) / 1000,
                f,
                parent=r["parent_id"],
                storey=storey,
            )
        )
    return output, excluded, frozen


def _map_answer_storey(tag, predefined_type, container_name, elev_m, z_min, z_max):
    """按标高与 IFC 类型映射标准答案构件至统一楼层桶（仅用于诊断分组）。"""
    z_mid = (z_min + z_max) * 0.5
    ref_z = elev_m if elev_m is not None else z_mid
    is_roof_like = tag == "IfcRoof" or (tag == "IfcSlab" and predefined_type == "ROOF")
    name_low = (container_name or "").lower()
    if is_roof_like:
        return "RF"
    if tag == "IfcFooting" or ref_z < -0.2 or any(k in name_low for k in ("base", "基础", "筏", "地下")):
        return "BASE"
    if z_mid >= 10.6 or (z_max - z_min > 0.4 and z_mid >= 10.0 and tag == "IfcSlab"):
        return "RF"
    if ref_z < 3.4:
        return "F1"
    if ref_z < 6.7:
        return "F2"
    if ref_z < 10.0:
        return "F3"
    if ref_z < 10.8:
        return "ATTIC"
    return "RF"


def answer(path):
    import ifcopenshell
    import ifcopenshell.geom as geom
    from ifcopenshell.util.element import get_container
    from ifcopenshell.util.unit import calculate_unit_scale

    f = ifcopenshell.open(str(path))
    unit_scale = calculate_unit_scale(f)
    settings = geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)
    results, ignored = [], []
    # 世界坐标由 IFC 自带单位及放置关系还原，不依据预测模型拟合平移。
    for r in f.by_type("IfcElement"):
        tag = r.is_a()
        category = None
        if r.is_a("IfcWall"):
            category = "wall"
        elif r.is_a("IfcSlab"):
            category = "stair" if r.PredefinedType == "LANDING" else "slab"
        elif tag in ("IfcMember", "IfcPlate"):
            if any(d.RelatingObject.is_a("IfcCurtainWall") for d in r.Decomposes):
                category = "window"
        else:
            category = dict(
                IfcDoor="door",
                IfcWindow="window",
                IfcColumn="column",
                IfcBeam="beam",
                IfcStairFlight="stair",
                IfcRailing="rail",
                IfcFooting="slab",
                IfcRoof="slab",
                IfcCurtainWall="window",
                IfcStair="stair",
            ).get(tag)
        if not category or not r.Representation:
            ignored.append([r.GlobalId, tag])
            continue
        shape = geom.create_shape(settings, r)
        verts = np.asarray(shape.geometry.verts).reshape(-1, 3)
        container = get_container(r)
        ref_storey = container.Name if container else None
        elev_m = (
            float(container.Elevation) * unit_scale
            if container is not None and container.Elevation is not None
            else None
        )
        storey = _map_answer_storey(
            tag,
            getattr(r, "PredefinedType", None),
            ref_storey,
            elev_m,
            float(verts[:, 2].min()),
            float(verts[:, 2].max()),
        )
        results.append(
            record(
                "#" + str(r.id()),
                category,
                tag,
                verts,
                shape.geometry.faces,
                name=r.Name,
                guid=r.GlobalId,
                storey=storey,
                ref_storey=ref_storey,
                ref_elev_m=round(elev_m, 4) if elev_m is not None else None,
            )
        )
    return results, ignored
