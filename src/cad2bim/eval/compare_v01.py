# -*- coding: utf-8 -*-
"""
物理隔离的 v0.1 效果对照可视化与 50 mm 本地近似诊断脚本。

重要说明：
- 本模块属于 `cad2bim.eval`，与生成程序 `pipeline_v01` 严格物理隔离；
- 仅用于开发期对比“我们自动生成的 IFC”和“公开 reference.ifc”，
  输出 3 张直观对照图与 8 类本地近似基线表（明确标注：不等价官方最终分）。

命令行示例：
    python -m cad2bim.eval.compare_v01 --pred-ifc d:\\开发003\\artifacts\\sample\\001\\001.ifc ^
        --ref-ifc d:\\开发003\\data\\sample\\001\\reference.ifc ^
        --work-dir d:\\开发003\\artifacts\\sample\\001
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
import json
import math
import os
from pathlib import Path

import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.unit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import PolyCollection
from matplotlib.patches import Polygon as MplPolygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from shapely import box as shapely_box
from shapely.geometry import MultiPoint
from shapely.strtree import STRtree
import trimesh

from cad2bim.defaults import CJK_FONT_CANDIDATES
from cad2bim.geo.grid_aligner import apply_transform_2d
from cad2bim.pipeline.run_registry import (
    now_local_iso,
    read_conversion_metadata,
    resolve_latest_case_ifc,
)

# 赛题 8 类构件映射（幕墙归窗类；基础/屋面归板类）
IFC_CLASS_TO_CAT = {
    "IfcBeam": "beam",
    "IfcSlab": "slab",
    "IfcFooting": "slab",
    "IfcRoof": "slab",
    "IfcColumn": "column",
    "IfcWall": "wall",
    "IfcWallStandardCase": "wall",
    "IfcDoor": "door",
    "IfcWindow": "window",
    "IfcCurtainWall": "window",
    "IfcStair": "stair",
    "IfcStairFlight": "stair",
    "IfcRailing": "railing",
}
CAT_LABELS_CN = {
    "wall": "墙 (Wall)",
    "slab": "板/基础/屋面 (Slab)",
    "column": "柱 (Column)",
    "beam": "梁 (Beam)",
    "door": "门 (Door)",
    "window": "窗/幕墙 (Window)",
    "stair": "楼梯 (Stair)",
    "railing": "栏杆 (Railing)",
}
ALL_CATS = ["wall", "slab", "column", "beam", "door", "window", "stair", "railing"]


def _configure_cjk_font() -> None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((name for name in CJK_FONT_CANDIDATES if name in available), "DejaVu Sans")
    plt.rcParams["font.sans-serif"] = [chosen]
    plt.rcParams["axes.unicode_minus"] = False


_SPATIAL_IFC_CLASSES = {
    "IfcProject",
    "IfcSite",
    "IfcBuilding",
    "IfcBuildingStorey",
    "IfcSpace",
}
_EMPTY_PREDEFINED_TYPES = {"", "NOTDEFINED", "USERDEFINED"}


_LOGICAL_MERGE_PARENTS_BY_CAT = {
    "window": {"IfcCurtainWall"},
    "slab": {"IfcSlab"},
    "wall": {"IfcWall", "IfcWallStandardCase"},
}
_SUBPART_IFC_CLASSES = {"IfcBuildingElementPart", "IfcMember", "IfcPlate"}
_VALID_AGGREGATE_HOST_CLASSES = {
    "IfcCurtainWall",
    "IfcRailing",
    "IfcStair",
    "IfcSlab",
    "IfcWall",
    "IfcWallStandardCase",
    "IfcRoof",
    "IfcFooting",
    "IfcElementAssembly",
}


def _extract_ifc_eval_bundle(ifc_path: Path) -> dict:
    """单次读取 IFC 文件，多线程提取 8 类三角网格、逻辑父构件聚合、逐实例元数据、楼层表及语义/拓扑统计。

    口径校准：
    - 使用多线程 `ifcopenshell.geom.iterator` 提速几何提取，并对极少数遗漏件逐件 `create_shape` 兜底；
    - 遍历 `IfcRelAggregates` 分解关系，使无直接分类的 `IfcBuildingElementPart`、
      `IfcMember`、`IfcPlate` 继承其父构件分类（例如装配式空心板、幕墙构件等）；
    - 构建 `logical_meshes_by_cat` / `logical_instances_by_cat`：将同一父级 `IfcCurtainWall`
      下的 `IfcPlate`/`IfcMember`/`IfcBuildingElementPart` 及同一父级 `IfcSlab`/`IfcWall`
      下的 `IfcBuildingElementPart` 聚合为 1 个逻辑实例；
    - 将 `IfcSlab(PredefinedType="LANDING")` 或作为 `IfcStair` 分解子件的 `IfcSlab`
      统一归入 `stair` 桶，而非 `slab` 桶；
    - 几何顶点统一转换为全局毫米坐标，楼层标高按文件长度单位换算为毫米。
    """
    f = ifcopenshell.open(str(ifc_path))
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)

    try:
        unit_scale_m = float(ifcopenshell.util.unit.calculate_unit_scale(f) or 0.001)
    except Exception:
        unit_scale_m = 0.001

    raw_storeys: list[tuple[float, int, str]] = []
    for st in f.by_type("IfcBuildingStorey"):
        elev_raw = getattr(st, "Elevation", None)
        elev_mm = float(elev_raw) * unit_scale_m * 1000.0 if elev_raw is not None else 0.0
        st_name = str(getattr(st, "Name", "") or "").strip()
        raw_storeys.append((elev_mm, int(st.id()), st_name))
    raw_storeys.sort(key=lambda item: (item[0], item[1]))

    storeys: list[dict] = []
    storey_id_to_name: dict[int, str] = {}
    used_names: Counter[str] = Counter()
    for idx, (elev_mm, st_id, raw_name) in enumerate(raw_storeys):
        base_name = raw_name or f"Storey_{idx + 1}"
        used_names[base_name] += 1
        unique_name = base_name if used_names[base_name] == 1 else f"{base_name}#{used_names[base_name]}"
        storeys.append({
            "name": unique_name,
            "elevation_mm": round(elev_mm, 3),
            "step_id": st_id,
        })
        storey_id_to_name[st_id] = unique_name

    parent_of: dict[int, object] = {}
    parent_ent_by_id: dict[int, object] = {}
    for rel in f.by_type("IfcRelAggregates"):
        parent = getattr(rel, "RelatingObject", None)
        if parent is None:
            continue
        parent_ent_by_id[int(parent.id())] = parent
        for child in (getattr(rel, "RelatedObjects", None) or []):
            parent_of[child.id()] = parent

    direct_storey_of: dict[int, str] = {}
    for rel in f.by_type("IfcRelContainedInSpatialStructure"):
        struct = getattr(rel, "RelatingStructure", None)
        if struct is None:
            continue
        st_name = storey_id_to_name.get(struct.id())
        if st_name is None:
            continue
        for prod in (getattr(rel, "RelatedElements", None) or []):
            direct_storey_of[prod.id()] = st_name

    opening_to_host: dict[int, int] = {}
    voids_rels = list(f.by_type("IfcRelVoidsElement"))
    for rel in voids_rels:
        host = getattr(rel, "RelatingBuildingElement", None)
        opening = getattr(rel, "RelatedOpeningElement", None)
        if host is not None and opening is not None:
            opening_to_host[opening.id()] = host.id()

    filler_to_opening: dict[int, int] = {}
    fills_rels = list(f.by_type("IfcRelFillsElement"))
    for rel in fills_rels:
        opening = getattr(rel, "RelatingOpeningElement", None)
        filler = getattr(rel, "RelatedBuildingElement", None)
        if opening is not None and filler is not None:
            filler_to_opening[filler.id()] = opening.id()

    def _has_ancestor_type(ent, target_cls: str) -> bool:
        seen: set[int] = {ent.id()}
        cur = parent_of.get(ent.id())
        while cur is not None and cur.id() not in seen:
            seen.add(cur.id())
            if cur.is_a() == target_cls:
                return True
            cur = parent_of.get(cur.id())
        return False

    def _resolve_category(ent) -> str | None:
        cls = ent.is_a()
        if cls == "IfcSlab":
            ptype = str(getattr(ent, "PredefinedType", "") or "").upper()
            if ptype == "LANDING" or _has_ancestor_type(ent, "IfcStair"):
                return "stair"
        direct = IFC_CLASS_TO_CAT.get(cls)
        if direct is not None:
            return direct
        if cls in _SUBPART_IFC_CLASSES:
            seen: set[int] = {ent.id()}
            cur = parent_of.get(ent.id())
            while cur is not None and cur.id() not in seen:
                seen.add(cur.id())
                pcat = _resolve_category(cur)
                if pcat is not None:
                    return pcat
                cur = parent_of.get(cur.id())
        return None

    def _resolve_storey_name(ent) -> str | None:
        st_name = direct_storey_of.get(ent.id())
        if st_name is not None:
            return st_name
        seen: set[int] = {ent.id()}
        cur = parent_of.get(ent.id())
        while cur is not None and cur.id() not in seen:
            seen.add(cur.id())
            st_name = direct_storey_of.get(cur.id())
            if st_name is not None:
                return st_name
            cur = parent_of.get(cur.id())
        return None

    def _resolve_aggregate_parent_info(ent) -> tuple[int | None, str | None, str | None]:
        """返回最近非空间聚合父构件的 (step_id, ifc_class, category)。"""
        seen: set[int] = {ent.id()}
        cur = parent_of.get(ent.id())
        first_info: tuple[int | None, str | None, str | None] = (None, None, None)
        while cur is not None and cur.id() not in seen:
            seen.add(cur.id())
            c_cls = str(cur.is_a())
            if c_cls not in _SPATIAL_IFC_CLASSES:
                pcat = _resolve_category(cur)
                if first_info[0] is None:
                    first_info = (int(cur.id()), c_cls, pcat or c_cls)
                if c_cls in ("IfcCurtainWall", "IfcSlab", "IfcWall", "IfcWallStandardCase", "IfcStair", "IfcRoof", "IfcRailing"):
                    return (int(cur.id()), c_cls, pcat or c_cls)
            cur = parent_of.get(cur.id())
        return first_info

    # 1. 筛选候选构件并用多线程 ifcopenshell.geom.iterator 批量提取几何
    candidates: list[object] = []
    cand_cats: dict[int, str] = {}
    for ent in f.by_type("IfcProduct"):
        if getattr(ent, "Representation", None) is None:
            continue
        cat = _resolve_category(ent)
        if cat is None:
            continue
        eid = int(ent.id())
        candidates.append(ent)
        cand_cats[eid] = cat

    candidates.sort(key=lambda e: int(e.id()))

    extracted_geom: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if candidates:
        threads = 1 if len(candidates) <= 12 else max(1, min(os.cpu_count() or 4, 8))
        try:
            it = ifcopenshell.geom.iterator(settings, f, threads, include=candidates)
            if it.initialize():
                while True:
                    shape = it.get()
                    verts_m = np.asarray(shape.geometry.verts, dtype=float).reshape(-1, 3)
                    faces = np.asarray(shape.geometry.faces, dtype=int).reshape(-1, 3)
                    if len(verts_m) > 0 and len(faces) > 0:
                        extracted_geom[int(shape.id)] = (verts_m * 1000.0, faces)
                    if not it.next():
                        break
        except Exception:
            pass

        # 对 iterator 遗漏的极少数构件逐件 create_shape 兜底
        for ent in candidates:
            eid = int(ent.id())
            if eid in extracted_geom:
                continue
            try:
                shape = ifcopenshell.geom.create_shape(settings, ent)
                verts_m = np.asarray(shape.geometry.verts, dtype=float).reshape(-1, 3)
                faces = np.asarray(shape.geometry.faces, dtype=int).reshape(-1, 3)
                if len(verts_m) > 0 and len(faces) > 0:
                    extracted_geom[eid] = (verts_m * 1000.0, faces)
            except Exception:
                continue

    meshes: dict[str, list[trimesh.Trimesh]] = {c: [] for c in ALL_CATS}
    instances: dict[str, list[dict]] = {c: [] for c in ALL_CATS}

    for ent in candidates:
        ent_id = int(ent.id())
        geom = extracted_geom.get(ent_id)
        if geom is None:
            continue
        cat = cand_cats[ent_id]
        verts_mm, faces = geom
        m = trimesh.Trimesh(vertices=verts_mm, faces=faces, process=False)
        bounds = m.bounds
        st_name = _resolve_storey_name(ent)
        agg_pid, agg_pcls, agg_pcat = _resolve_aggregate_parent_info(ent)
        has_explicit_host = (
            ent_id in filler_to_opening and filler_to_opening[ent_id] in opening_to_host
        )
        area_m2 = float(m.area) / 1e6 if m.area > 0 else 0.0
        meshes[cat].append(m)
        instances[cat].append({
            "global_id": str(getattr(ent, "GlobalId", "") or ""),
            "step_id": ent_id,
            "ifc_class": str(ent.is_a()),
            "predefined_type": str(getattr(ent, "PredefinedType", "") or "").upper(),
            "category": cat,
            "storey_name": st_name,
            "has_storey": st_name is not None,
            "is_element_aggregate_child": agg_pid is not None,
            "aggregate_parent_step_id": agg_pid,
            "aggregate_parent_cls": agg_pcls,
            "aggregate_parent_cat": agg_pcat,
            "has_explicit_host": has_explicit_host,
            "z_min_mm": float(bounds[0, 2]),
            "z_max_mm": float(bounds[1, 2]),
            "z_center_mm": float(0.5 * (bounds[0, 2] + bounds[1, 2])),
            "aabb_min": bounds[0].astype(float),
            "aabb_max": bounds[1].astype(float),
            "area_m2": area_m2,
            "mesh": m,
        })

    # 2. 构建逻辑父构件聚合：将同一父级 IfcCurtainWall 下的龙骨/嵌板及同一父级 IfcSlab/IfcWall 下的预制子件合并为 1 个逻辑实例
    logical_meshes: dict[str, list[trimesh.Trimesh]] = {c: [] for c in ALL_CATS}
    logical_instances: dict[str, list[dict]] = {c: [] for c in ALL_CATS}

    for cat in ALL_CATS:
        merge_parents = _LOGICAL_MERGE_PARENTS_BY_CAT.get(cat, set())
        grouped_by_parent: dict[int, list[dict]] = {}
        ordered_slots: list[tuple[str, int | dict]] = []
        seen_group_ids: set[int] = set()

        for inst in instances[cat]:
            cls = inst["ifc_class"]
            pid = inst.get("aggregate_parent_step_id")
            pcls = inst.get("aggregate_parent_cls")
            merge_key: int | None = None
            if (
                cat == "window"
                and cls in _SUBPART_IFC_CLASSES
                and pid is not None
                and pcls in merge_parents
            ):
                merge_key = int(pid)
            elif (
                cat in ("slab", "wall")
                and cls == "IfcBuildingElementPart"
                and pid is not None
                and pcls in merge_parents
            ):
                merge_key = int(pid)
            elif cat == "window" and cls == "IfcCurtainWall":
                # 若 IfcCurtainWall 自身也有几何且下挂子件，合并到同一个 step_id 槽位
                merge_key = int(inst["step_id"])

            if merge_key is not None:
                if merge_key not in seen_group_ids:
                    seen_group_ids.add(merge_key)
                    ordered_slots.append(("group", merge_key))
                grouped_by_parent.setdefault(merge_key, []).append(inst)
            else:
                ordered_slots.append(("single", inst))

        for kind, payload in ordered_slots:
            if kind == "single":
                inst = payload  # type: ignore[assignment]
                logical_meshes[cat].append(inst["mesh"])
                logical_instances[cat].append(inst)
            else:
                gid = int(payload)  # type: ignore[arg-type]
                grp = grouped_by_parent[gid]
                if len(grp) == 1 and grp[0]["ifc_class"] not in _SUBPART_IFC_CLASSES:
                    logical_meshes[cat].append(grp[0]["mesh"])
                    logical_instances[cat].append(grp[0])
                    continue
                merged_mesh = grp[0]["mesh"] if len(grp) == 1 else trimesh.util.concatenate([x["mesh"] for x in grp])
                b = merged_mesh.bounds
                parent_ent = parent_ent_by_id.get(gid)
                p_cls = (
                    str(parent_ent.is_a())
                    if parent_ent is not None
                    else str(grp[0].get("aggregate_parent_cls") or grp[0]["ifc_class"])
                )
                p_guid = str(getattr(parent_ent, "GlobalId", "") or grp[0]["global_id"]) if parent_ent is not None else grp[0]["global_id"]
                p_predef = (
                    str(getattr(parent_ent, "PredefinedType", "") or "").upper()
                    if parent_ent is not None
                    else grp[0]["predefined_type"]
                )
                st_name = next((x["storey_name"] for x in grp if x["storey_name"] is not None), None)
                merged_inst = {
                    "global_id": p_guid,
                    "step_id": gid,
                    "ifc_class": p_cls,
                    "predefined_type": p_predef,
                    "category": cat,
                    "storey_name": st_name,
                    "has_storey": any(x["has_storey"] for x in grp),
                    "is_element_aggregate_child": False,
                    "aggregate_parent_step_id": None,
                    "aggregate_parent_cls": None,
                    "aggregate_parent_cat": None,
                    "has_explicit_host": any(x["has_explicit_host"] for x in grp),
                    "z_min_mm": float(b[0, 2]),
                    "z_max_mm": float(b[1, 2]),
                    "z_center_mm": float(0.5 * (b[0, 2] + b[1, 2])),
                    "aabb_min": b[0].astype(float),
                    "aabb_max": b[1].astype(float),
                    "area_m2": float(merged_mesh.area) / 1e6 if merged_mesh.area > 0 else 0.0,
                    "child_count": len(grp),
                    "mesh": merged_mesh,
                }
                logical_meshes[cat].append(merged_mesh)
                logical_instances[cat].append(merged_inst)

    # 3. 拓扑统计：楼层归属、主体结构楼层、装配分解合规、门窗洞口宿主关联/邻接
    all_insts = [inst for cat in ALL_CATS for inst in instances[cat]]
    wall_insts = instances["wall"]
    wall_mins = np.array([w["aabb_min"] for w in wall_insts], dtype=float) if wall_insts else np.zeros((0, 3))
    wall_maxs = np.array([w["aabb_max"] for w in wall_insts], dtype=float) if wall_insts else np.zeros((0, 3))

    opening_insts = [
        inst for cat in ("door", "window") for inst in logical_instances[cat]
        if inst["ifc_class"] in ("IfcDoor", "IfcWindow")
    ]
    opening_hosted_count = 0
    adj_tol_mm = 150.0
    for op in opening_insts:
        if op["has_explicit_host"]:
            opening_hosted_count += 1
        elif len(wall_mins) > 0:
            omin = op["aabb_min"] - adj_tol_mm
            omax = op["aabb_max"] + adj_tol_mm
            overlap = np.all((wall_mins <= omax) & (wall_maxs >= omin), axis=1)
            if bool(np.any(overlap)):
                opening_hosted_count += 1

    agg_children = [inst for inst in all_insts if inst["is_element_aggregate_child"]]
    agg_parent_cats = sorted({
        inst["aggregate_parent_cat"]
        for inst in agg_children
        if inst["aggregate_parent_cat"] is not None
    })

    subparts = [inst for inst in all_insts if inst["ifc_class"] in _SUBPART_IFC_CLASSES]
    orphan_subpart_count = sum(
        1
        for inst in subparts
        if inst.get("aggregate_parent_step_id") is None
        or inst.get("aggregate_parent_cls") not in _VALID_AGGREGATE_HOST_CLASSES
    )

    storey_elem_counts: Counter[str] = Counter()
    for inst in all_insts:
        sn = inst.get("storey_name")
        if sn is not None:
            storey_elem_counts[sn] += 1
    min_main_elems = 3 if len(all_insts) >= 12 else 1
    main_storey_elevs = [
        st["elevation_mm"]
        for st in storeys
        if storey_elem_counts.get(st["name"], 0) >= min_main_elems
    ]
    if not main_storey_elevs:
        main_storey_elevs = [
            st["elevation_mm"]
            for st in storeys
            if storey_elem_counts.get(st["name"], 0) >= 1
        ] or [st["elevation_mm"] for st in storeys]

    topology_stats = {
        "total_eval_products": len(all_insts),
        "storey_assigned_count": sum(1 for inst in all_insts if inst["has_storey"]),
        "storey_elevations_mm": [st["elevation_mm"] for st in storeys],
        "main_storey_elevations_mm": main_storey_elevs,
        "aggregate_child_count": len(agg_children),
        "aggregate_parent_cats": agg_parent_cats,
        "subpart_count": len(subparts),
        "orphan_subpart_count": int(orphan_subpart_count),
        "voids_count": len(voids_rels),
        "fills_count": len(fills_rels),
        "opening_count": len(opening_insts),
        "opening_hosted_count": opening_hosted_count,
    }
    return {
        "meshes_by_cat": meshes,
        "instances_by_cat": instances,
        "logical_meshes_by_cat": logical_meshes,
        "logical_instances_by_cat": logical_instances,
        "storeys": storeys,
        "topology_stats": topology_stats,
    }


def _extract_meshes_by_category(ifc_path: Path) -> dict[str, list[trimesh.Trimesh]]:
    """读取 IFC 文件并按 8 类提取全局毫米坐标系下的三角网格。"""
    return _extract_ifc_eval_bundle(ifc_path)["meshes_by_cat"]


def _point_to_triangles_exact_dist(p: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """向量化精确计算点集 p (M,3) 到对应三角面 tri (M,3,3) 的欧氏距离。"""
    a = tri[:, 0, :]
    b = tri[:, 1, :]
    c = tri[:, 2, :]
    ab = b - a
    ac = c - a
    bc = c - b
    ap = p - a
    bp = p - b
    cp = p - c
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    n = np.cross(ab, ac)
    nl_sq = np.einsum("ij,ij->i", n, n)
    valid_tri = nl_sq > 1e-12
    nl_safe = np.sqrt(np.where(valid_tri, nl_sq, 1.0))[:, None]
    n_unit = n / nl_safe
    inside = valid_tri & (va >= 0.0) & (vb >= 0.0) & (vc >= 0.0)
    dist_plane = np.abs(np.einsum("ij,ij->i", ap, n_unit))

    ab_den = np.einsum("ij,ij->i", ab, ab)
    ab_den = np.where(ab_den > 1e-12, ab_den, 1.0)
    t_ab = np.clip(d1 / ab_den, 0.0, 1.0)[:, None]
    diff_ab = ap - t_ab * ab
    d_ab_sq = np.einsum("ij,ij->i", diff_ab, diff_ab)

    bc_den = np.einsum("ij,ij->i", bc, bc)
    bc_den = np.where(bc_den > 1e-12, bc_den, 1.0)
    t_bc = np.clip(np.einsum("ij,ij->i", bp, bc) / bc_den, 0.0, 1.0)[:, None]
    diff_bc = bp - t_bc * bc
    d_bc_sq = np.einsum("ij,ij->i", diff_bc, diff_bc)

    ac_den = np.einsum("ij,ij->i", ac, ac)
    ac_den = np.where(ac_den > 1e-12, ac_den, 1.0)
    t_ca = np.clip(-d6 / ac_den, 0.0, 1.0)[:, None]
    diff_ca = cp + t_ca * ac
    d_ca_sq = np.einsum("ij,ij->i", diff_ca, diff_ca)

    d_edge = np.sqrt(np.maximum(0.0, np.minimum(d_ab_sq, np.minimum(d_bc_sq, d_ca_sq))))
    return np.where(inside, dist_plane, d_edge)


def _point_to_triangles_closest_diff(p: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """向量化精确计算点集 p (M,3) 到对应三角面 tri (M,3,3) 最近点的向量差 (p - closest)。"""
    a = tri[:, 0, :]
    b = tri[:, 1, :]
    c = tri[:, 2, :]
    ab = b - a
    ac = c - a
    bc = c - b
    ap = p - a
    bp = p - b
    cp = p - c
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    n = np.cross(ab, ac)
    nl_sq = np.einsum("ij,ij->i", n, n)
    valid_tri = nl_sq > 1e-12
    nl_safe = np.sqrt(np.where(valid_tri, nl_sq, 1.0))[:, None]
    n_unit = n / nl_safe
    inside = valid_tri & (va >= 0.0) & (vb >= 0.0) & (vc >= 0.0)
    diff_plane = np.einsum("ij,ij->i", ap, n_unit)[:, None] * n_unit

    ab_den = np.einsum("ij,ij->i", ab, ab)
    ab_den = np.where(ab_den > 1e-12, ab_den, 1.0)
    t_ab = np.clip(d1 / ab_den, 0.0, 1.0)[:, None]
    diff_ab = ap - t_ab * ab
    d_ab_sq = np.einsum("ij,ij->i", diff_ab, diff_ab)

    bc_den = np.einsum("ij,ij->i", bc, bc)
    bc_den = np.where(bc_den > 1e-12, bc_den, 1.0)
    t_bc = np.clip(np.einsum("ij,ij->i", bp, bc) / bc_den, 0.0, 1.0)[:, None]
    diff_bc = bp - t_bc * bc
    d_bc_sq = np.einsum("ij,ij->i", diff_bc, diff_bc)

    ac_den = np.einsum("ij,ij->i", ac, ac)
    ac_den = np.where(ac_den > 1e-12, ac_den, 1.0)
    t_ca = np.clip(-d6 / ac_den, 0.0, 1.0)[:, None]
    diff_ca = cp + t_ca * ac
    d_ca_sq = np.einsum("ij,ij->i", diff_ca, diff_ca)

    use_bc = d_bc_sq < d_ab_sq
    best_edge = np.where(use_bc[:, None], diff_bc, diff_ab)
    best_edge_sq = np.where(use_bc, d_bc_sq, d_ab_sq)
    use_ca = d_ca_sq < best_edge_sq
    best_edge = np.where(use_ca[:, None], diff_ca, best_edge)
    return np.where(inside[:, None], diff_plane, best_edge)


def _build_mesh_strtree(target_mesh: trimesh.Trimesh | None) -> dict | None:
    """为目标三角网格的全部三角面构建 2D XY AABB STRtree 空间索引。"""
    if target_mesh is None or len(target_mesh.faces) == 0 or len(target_mesh.vertices) == 0:
        return None
    tris = np.asarray(target_mesh.triangles, dtype=np.float64)
    tmin = tris.min(axis=1)
    tmax = tris.max(axis=1)
    tri_boxes = shapely_box(tmin[:, 0], tmin[:, 1], tmax[:, 0], tmax[:, 1])
    tree = STRtree(tri_boxes)
    return {
        "mesh": target_mesh,
        "tris": tris,
        "tmin": tmin,
        "tmax": tmax,
        "tree": tree,
        "fallback_kdtree": None,
    }


def _strtree_query_exact_dist(
    query_pts: np.ndarray,
    mesh_index: dict,
    radius_xy: float,
    radius_z: float | None = None,
    chunk_size: int = 200_000,
) -> np.ndarray:
    """在 3D AABB 扩展盒内召回全部候选三角面并计算精确点到三角形最近距离。"""
    n_q = len(query_pts)
    best = np.full(n_q, np.inf, dtype=np.float64)
    if n_q == 0 or mesh_index is None:
        return best
    rz = radius_xy if radius_z is None else radius_z
    q_boxes = shapely_box(
        query_pts[:, 0] - radius_xy,
        query_pts[:, 1] - radius_xy,
        query_pts[:, 0] + radius_xy,
        query_pts[:, 1] + radius_xy,
    )
    hits = mesh_index["tree"].query(q_boxes)
    if hits.size == 0:
        return best
    qi = hits[0]
    fi = hits[1]
    tmin_z = mesh_index["tmin"][fi, 2]
    tmax_z = mesh_index["tmax"][fi, 2]
    qz = query_pts[qi, 2]
    keep_z = (tmin_z - rz <= qz) & (qz <= tmax_z + rz)
    qi = qi[keep_z]
    fi = fi[keep_z]
    if len(qi) == 0:
        return best
    tris = mesh_index["tris"]
    for start in range(0, len(qi), chunk_size):
        end = start + chunk_size
        qi_c = qi[start:end]
        fi_c = fi[start:end]
        cand_d = _point_to_triangles_exact_dist(query_pts[qi_c], tris[fi_c])
        np.minimum.at(best, qi_c, cand_d)
    return best


def _strtree_query_anisotropic_hit(
    query_pts: np.ndarray,
    mesh_index: dict | None,
    tol_xy: float,
    tol_z: float,
    chunk_size: int = 200_000,
) -> np.ndarray:
    """在 STRtree 中精确判定各点是否存在距目标网格满足 d_xy <= tol_xy 且 |d_z| <= tol_z 的面片点。"""
    n_q = len(query_pts)
    hit = np.zeros(n_q, dtype=bool)
    if n_q == 0 or mesh_index is None:
        return hit
    q_boxes = shapely_box(
        query_pts[:, 0] - tol_xy,
        query_pts[:, 1] - tol_xy,
        query_pts[:, 0] + tol_xy,
        query_pts[:, 1] + tol_xy,
    )
    hits = mesh_index["tree"].query(q_boxes)
    if hits.size == 0:
        return hit
    qi = hits[0]
    fi = hits[1]
    tmin_z = mesh_index["tmin"][fi, 2]
    tmax_z = mesh_index["tmax"][fi, 2]
    qz = query_pts[qi, 2]
    keep_z = (tmin_z - tol_z <= qz) & (qz <= tmax_z + tol_z)
    qi = qi[keep_z]
    fi = fi[keep_z]
    if len(qi) == 0:
        return hit

    scale = np.array([1.0 / max(tol_xy, 1e-6), 1.0 / max(tol_xy, 1e-6), 1.0 / max(tol_z, 1e-6)], dtype=np.float64)
    inv_scale = np.array([tol_xy, tol_xy, tol_z], dtype=np.float64)
    tris = mesh_index["tris"]
    tol_xy_sq = tol_xy * tol_xy

    for start in range(0, len(qi), chunk_size):
        end = start + chunk_size
        qi_c = qi[start:end]
        fi_c = fi[start:end]
        # 仅处理尚未命中的查询点
        need = ~hit[qi_c]
        if not np.any(need):
            continue
        qi_c = qi_c[need]
        fi_c = fi_c[need]
        p_s = query_pts[qi_c] * scale[None, :]
        tri_s = tris[fi_c] * scale[None, None, :]
        diff_mm = _point_to_triangles_closest_diff(p_s, tri_s) * inv_scale[None, :]
        d_xy_sq = diff_mm[:, 0] * diff_mm[:, 0] + diff_mm[:, 1] * diff_mm[:, 1]
        d_z = np.abs(diff_mm[:, 2])
        ok = (d_xy_sq <= tol_xy_sq + 1e-9) & (d_z <= tol_z + 1e-9)
        if np.any(ok):
            hit[qi_c[ok]] = True
    return hit


def _exact_p2mesh_dist(
    query_pts: np.ndarray,
    target_mesh: trimesh.Trimesh,
    ref_sample_n: int = 120000,
    k: int = 8,
    tol_mm: float = 50.0,
    mesh_index: dict | None = None,
) -> np.ndarray:
    """
    基于全三角面 `shapely.STRtree` 空间索引计算查询点到目标三角网格的精确最近距离（毫米）。

    数学保证：
    - 对所有真实距离 `<= tol_mm` 的点，100% 召回全部相交候选三角面并做精确点到三角形投影，
      零采样盲区（彻底消除大面积稀疏网格上的固定点云抽样虚低偏差）；
    - 对超过 `tol_mm` 未命中的点（用于中位数诊断）：先用 `tol_mm * 8` 精确复查，仍未命中者
      用三角面顶点+质心 `cKDTree` 给出近似下界（严格 `>= tol_mm + 1e-3`，绝不污染 `<= tol_mm` 掩码）。
    """
    pts = np.asarray(query_pts, dtype=np.float64)
    n_q = len(pts)
    if n_q == 0:
        return np.zeros(0, dtype=np.float64)
    idx = mesh_index if mesh_index is not None else _build_mesh_strtree(target_mesh)
    if idx is None:
        return np.full(n_q, np.inf, dtype=np.float64)

    # Pass 1: 严格 tol_mm 精确点面距离（零采样误差）
    best = _strtree_query_exact_dist(pts, idx, radius_xy=tol_mm, radius_z=tol_mm)

    # Pass 2: 对未命中 tol_mm 的点用 tol_mm * 8 再做一次精确查询
    miss_idx = np.flatnonzero(~np.isfinite(best))
    if len(miss_idx) > 0:
        r2 = max(tol_mm * 8.0, 400.0)
        d2 = _strtree_query_exact_dist(pts[miss_idx], idx, radius_xy=r2, radius_z=r2)
        finite_d2 = np.isfinite(d2)
        if np.any(finite_d2):
            best[miss_idx[finite_d2]] = np.maximum(d2[finite_d2], tol_mm + 1e-3)

    # Pass 3: 仍为 inf 的远点用顶点 + 面质心 cKDTree 估算距离（不污染 <= tol_mm）
    still_idx = np.flatnonzero(~np.isfinite(best))
    if len(still_idx) > 0:
        kd = idx.get("fallback_kdtree")
        if kd is None:
            m = idx["mesh"]
            v_arr = np.asarray(m.vertices, dtype=np.float64)
            c_arr = np.asarray(m.triangles_center, dtype=np.float64)
            ref_cloud = np.vstack([v_arr, c_arr]) if len(c_arr) > 0 else v_arr
            kd = cKDTree(ref_cloud)
            idx["fallback_kdtree"] = kd
        d3, _ = kd.query(pts[still_idx], k=1)
        best[still_idx] = np.maximum(np.asarray(d3, dtype=np.float64), tol_mm + 1e-3)

    return best


def _compute_prf1(
    pred_mesh: trimesh.Trimesh | None,
    ref_mesh: trimesh.Trimesh | None,
    tol_mm: float = 50.0,
    n_query: int = 6000,
    ref_sample_n: int = 120000,
    pred_index: dict | None = None,
    ref_index: dict | None = None,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    has_p = pred_mesh is not None and pred_mesh.area > 0 and len(pred_mesh.faces) > 0
    has_r = ref_mesh is not None and ref_mesh.area > 0 and len(ref_mesh.faces) > 0
    empty_pts = np.zeros((0, 3), dtype=float)
    empty_mask = np.zeros(0, dtype=bool)
    if not has_p and not has_r:
        return {"involved": False, "precision": None, "recall": None, "f1": None, "pred_pts": 0, "ref_pts": 0}, empty_pts, empty_pts, empty_mask
    if not has_p or not has_r:
        return {"involved": True, "precision": 0.0, "recall": 0.0, "f1": 0.0, "pred_pts": n_query if has_p else 0, "ref_pts": n_query if has_r else 0}, empty_pts, empty_pts, empty_mask

    max_area_m2 = max(float(pred_mesh.area), float(ref_mesh.area)) / 1e6
    if max_area_m2 > 20000.0 and n_query >= 4000:
        n_query_eff = int(min(10000, max(n_query, round(n_query + (max_area_m2 - 20000.0) * 0.08))))
    else:
        n_query_eff = n_query

    pred_pts, _ = trimesh.sample.sample_surface(pred_mesh, n_query_eff, seed=42)
    ref_pts, _ = trimesh.sample.sample_surface(ref_mesh, n_query_eff, seed=1042)

    d_p2r = _exact_p2mesh_dist(pred_pts, ref_mesh, ref_sample_n=ref_sample_n, tol_mm=tol_mm, mesh_index=ref_index)
    d_r2p = _exact_p2mesh_dist(ref_pts, pred_mesh, ref_sample_n=ref_sample_n, tol_mm=tol_mm, mesh_index=pred_index)
    hit_mask = d_p2r <= tol_mm
    p = float(np.mean(hit_mask))
    r = float(np.mean(d_r2p <= tol_mm))
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    stats = {
        "involved": True,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "pred_pts": int(len(pred_pts)),
        "ref_pts": int(len(ref_pts)),
        "p2r_median_mm": round(float(np.median(d_p2r)), 1),
        "r2p_median_mm": round(float(np.median(d_r2p)), 1),
    }
    return stats, pred_pts, ref_pts, hit_mask


def _prepare_instance_mesh_cache(mesh: trimesh.Trimesh, seed_offset: int) -> dict:
    """为单个实例网格构建确定性表面采样点与三角面几何缓存（毫米坐标系）。"""
    area_m2 = float(mesh.area) / 1e6
    n_pts = int(np.clip(round(64.0 + area_m2 * 8.0), 64, 256))
    pts, _ = trimesh.sample.sample_surface(mesh, n_pts, seed=42 + seed_offset)
    pts = np.asarray(pts, dtype=float)
    tris = np.asarray(mesh.triangles, dtype=float)
    a = tris[:, 0, :]
    b = tris[:, 1, :]
    c = tris[:, 2, :]
    ab = b - a
    ac = c - a
    bc = c - b
    n = np.cross(ab, ac)
    nl_sq = np.einsum("ij,ij->i", n, n)
    nl_safe = np.sqrt(np.where(nl_sq > 1e-12, nl_sq, 1.0))[:, None]
    n_unit = n / nl_safe
    ab_den = np.where(np.einsum("ij,ij->i", ab, ab) > 1e-12, np.einsum("ij,ij->i", ab, ab), 1.0)
    bc_den = np.where(np.einsum("ij,ij->i", bc, bc) > 1e-12, np.einsum("ij,ij->i", bc, bc), 1.0)
    ac_den = np.where(np.einsum("ij,ij->i", ac, ac) > 1e-12, np.einsum("ij,ij->i", ac, ac), 1.0)

    tree = None
    cand_face_idx = None
    if len(tris) > 64:
        n_dense = int(np.clip(len(tris) * 2, 512, 2048))
        s_pts, s_fidx = trimesh.sample.sample_surface(mesh, n_dense, seed=1000 + seed_offset)
        centers = np.asarray(mesh.triangles_center, dtype=float)
        c_fidx = np.arange(len(tris), dtype=int)
        all_pts = np.vstack([centers, np.asarray(s_pts, dtype=float)])
        cand_face_idx = np.concatenate([c_fidx, np.asarray(s_fidx, dtype=int)])
        tree = cKDTree(all_pts)

    bounds = mesh.bounds
    return {
        "pts": pts,
        "aabb_min": bounds[0].astype(float),
        "aabb_max": bounds[1].astype(float),
        "a": a,
        "b": b,
        "c": c,
        "ab": ab,
        "ac": ac,
        "bc": bc,
        "n_unit": n_unit,
        "valid_tri": nl_sq > 1e-12,
        "ab_den": ab_den,
        "bc_den": bc_den,
        "ac_den": ac_den,
        "n_faces": len(tris),
        "tree": tree,
        "cand_face_idx": cand_face_idx,
    }


def _points_to_cached_mesh_dist(query_pts: np.ndarray, cache: dict) -> np.ndarray:
    """计算一组查询点到缓存目标实例网格表面的精确最近距离（毫米）。"""
    n_q = len(query_pts)
    n_f = cache["n_faces"]
    if n_q == 0 or n_f == 0:
        return np.full(n_q, np.inf, dtype=float)

    if cache["tree"] is None:
        # 低面数实例（<=64 面，覆盖绝大多数墙/板/柱/梁/门/窗）：一次性向量化精确投影
        a = cache["a"][None, :, :]
        b = cache["b"][None, :, :]
        c = cache["c"][None, :, :]
        ab = cache["ab"][None, :, :]
        ac = cache["ac"][None, :, :]
        bc = cache["bc"][None, :, :]
        n_unit = cache["n_unit"][None, :, :]
        valid_tri = cache["valid_tri"][None, :]
        ab_den = cache["ab_den"][None, :]
        bc_den = cache["bc_den"][None, :]
        ac_den = cache["ac_den"][None, :]
        p = query_pts[:, None, :]

        ap = p - a
        bp = p - b
        cp = p - c
        d1 = np.einsum("qfj,qfj->qf", ab, ap)
        d2 = np.einsum("qfj,qfj->qf", ac, ap)
        d3 = np.einsum("qfj,qfj->qf", ab, bp)
        d4 = np.einsum("qfj,qfj->qf", ac, bp)
        d5 = np.einsum("qfj,qfj->qf", ab, cp)
        d6 = np.einsum("qfj,qfj->qf", ac, cp)
        vc = d1 * d4 - d3 * d2
        vb = d5 * d2 - d1 * d6
        va = d3 * d6 - d5 * d4

        inside = valid_tri & (va >= 0.0) & (vb >= 0.0) & (vc >= 0.0)
        dist_plane = np.einsum("qfj,qfj->qf", ap, n_unit)
        dist_plane_sq = dist_plane * dist_plane

        t_ab = np.clip(d1 / ab_den, 0.0, 1.0)[:, :, None]
        diff_ab = ap - t_ab * ab
        d_ab_sq = np.einsum("qfj,qfj->qf", diff_ab, diff_ab)

        t_bc = np.clip(np.einsum("qfj,qfj->qf", bp, bc) / bc_den, 0.0, 1.0)[:, :, None]
        diff_bc = bp - t_bc * bc
        d_bc_sq = np.einsum("qfj,qfj->qf", diff_bc, diff_bc)

        t_ca = np.clip(-d6 / ac_den, 0.0, 1.0)[:, :, None]
        diff_ca = cp + t_ca * ac
        d_ca_sq = np.einsum("qfj,qfj->qf", diff_ca, diff_ca)

        d_edge_sq = np.minimum(d_ab_sq, np.minimum(d_bc_sq, d_ca_sq))
        d_sq = np.where(inside, dist_plane_sq, d_edge_sq)
        return np.sqrt(np.maximum(0.0, np.min(d_sq, axis=1)))

    # 高面数实例（>64 面）：cKDTree 召回 k 个最近邻候选三角面，再精确投影
    k = min(12, len(cache["cand_face_idx"]))
    _, idxs = cache["tree"].query(query_pts, k=k)
    if idxs.ndim == 1:
        idxs = idxs[:, None]
    f_idxs = cache["cand_face_idx"][idxs]  # (Q, k)

    a = cache["a"][f_idxs]
    b = cache["b"][f_idxs]
    c = cache["c"][f_idxs]
    ab = cache["ab"][f_idxs]
    ac = cache["ac"][f_idxs]
    bc = cache["bc"][f_idxs]
    n_unit = cache["n_unit"][f_idxs]
    valid_tri = cache["valid_tri"][f_idxs]
    ab_den = cache["ab_den"][f_idxs]
    bc_den = cache["bc_den"][f_idxs]
    ac_den = cache["ac_den"][f_idxs]
    p = query_pts[:, None, :]

    ap = p - a
    bp = p - b
    cp = p - c
    d1 = np.einsum("qkj,qkj->qk", ab, ap)
    d2 = np.einsum("qkj,qkj->qk", ac, ap)
    d3 = np.einsum("qkj,qkj->qk", ab, bp)
    d4 = np.einsum("qkj,qkj->qk", ac, bp)
    d5 = np.einsum("qkj,qkj->qk", ab, cp)
    d6 = np.einsum("qkj,qkj->qk", ac, cp)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    inside = valid_tri & (va >= 0.0) & (vb >= 0.0) & (vc >= 0.0)
    dist_plane = np.einsum("qkj,qkj->qk", ap, n_unit)
    dist_plane_sq = dist_plane * dist_plane

    t_ab = np.clip(d1 / ab_den, 0.0, 1.0)[:, :, None]
    diff_ab = ap - t_ab * ab
    d_ab_sq = np.einsum("qkj,qkj->qk", diff_ab, diff_ab)

    t_bc = np.clip(np.einsum("qkj,qkj->qk", bp, bc) / bc_den, 0.0, 1.0)[:, :, None]
    diff_bc = bp - t_bc * bc
    d_bc_sq = np.einsum("qkj,qkj->qk", diff_bc, diff_bc)

    t_ca = np.clip(-d6 / ac_den, 0.0, 1.0)[:, :, None]
    diff_ca = cp + t_ca * ac
    d_ca_sq = np.einsum("qkj,qkj->qk", diff_ca, diff_ca)

    d_edge_sq = np.minimum(d_ab_sq, np.minimum(d_bc_sq, d_ca_sq))
    d_sq = np.where(inside, dist_plane_sq, d_edge_sq)
    return np.sqrt(np.maximum(0.0, np.min(d_sq, axis=1)))


def _pairwise_instance_f1_50mm(
    p_cache: dict,
    r_cache: dict,
    tol_mm: float,
    match_f1_thresh: float,
) -> float:
    """计算单个预测实例与参考实例的双向 50 mm 表面 F1（带精确 AABB 剪枝）。"""
    p_pts = p_cache["pts"]
    r_pts = r_cache["pts"]
    if len(p_pts) == 0 or len(r_pts) == 0:
        return 0.0

    # 先用目标扩展 AABB 剪枝：落在扩展 AABB 外的采样点距离必然 > tol_mm
    r_min_exp = r_cache["aabb_min"] - tol_mm
    r_max_exp = r_cache["aabb_max"] + tol_mm
    in_r = np.all((p_pts >= r_min_exp) & (p_pts <= r_max_exp), axis=1)
    max_p = float(np.mean(in_r))
    if max_p <= 0.0:
        return 0.0
    if match_f1_thresh > 0.0 and (2.0 * max_p / (1.0 + max_p)) + 1e-9 < match_f1_thresh:
        return 0.0

    p_min_exp = p_cache["aabb_min"] - tol_mm
    p_max_exp = p_cache["aabb_max"] + tol_mm
    in_p = np.all((r_pts >= p_min_exp) & (r_pts <= p_max_exp), axis=1)
    max_r = float(np.mean(in_p))
    if max_r <= 0.0:
        return 0.0
    if match_f1_thresh > 0.0 and (2.0 * max_p * max_r / (max_p + max_r)) + 1e-9 < match_f1_thresh:
        return 0.0

    d_p2r = _points_to_cached_mesh_dist(p_pts[in_r], r_cache)
    p = float(np.sum(d_p2r <= tol_mm)) / float(len(p_pts))
    if p <= 0.0:
        return 0.0
    if match_f1_thresh > 0.0 and (2.0 * p * max_r / (p + max_r)) + 1e-9 < match_f1_thresh:
        return 0.0

    d_r2p = _points_to_cached_mesh_dist(r_pts[in_p], p_cache)
    r = float(np.sum(d_r2p <= tol_mm)) / float(len(r_pts))
    if (p + r) <= 0.0:
        return 0.0
    return float(2.0 * p * r / (p + r))


def compute_instance_matching_50mm(
    pred_meshes: list[trimesh.Trimesh],
    ref_meshes: list[trimesh.Trimesh],
    tol_mm: float = 50.0,
    match_f1_thresh: float = 0.5,
) -> dict:
    """1-to-1 实例级 50 mm 双向表面 F1 + 稀疏连通分量匈牙利匹配。

    算法流程：
    1. 计算所有有效预测/参考实例的 3D AABB（毫米坐标）；
    2. 按 X 轴排序 + 前缀最大值 sweep-and-prune 召回 `tol_mm` 扩展后 AABB 相交的候选对；
    3. 仅对候选对按需缓存实例表面采样与三角面几何，计算双向 `tol_mm` 精确表面 F1；
    4. 对满足 `F1 >= match_f1_thresh` 的稀疏二分图按连通分量运行 `linear_sum_assignment`
       求解最大匹配数优先、总 F1 次优的 1-to-1 匹配。
    """
    n_pred = len(pred_meshes)
    n_ref = len(ref_meshes)
    frag_ratio = round(n_pred / n_ref, 3) if n_ref > 0 else 0.0

    if n_pred == 0 or n_ref == 0:
        return {
            "tp": 0,
            "fp": int(n_pred),
            "fn": int(n_ref),
            "pred_instance_count": int(n_pred),
            "ref_instance_count": int(n_ref),
            "instance_precision": 0.0,
            "instance_recall": 0.0,
            "instance_f1": 0.0,
            "mean_matched_f1": 0.0,
            "fragmentation_ratio": float(frag_ratio),
        }

    # 1. 提取有效网格 3D AABB
    valid_p_idx: list[int] = []
    p_mins_list: list[np.ndarray] = []
    p_maxs_list: list[np.ndarray] = []
    for i, m in enumerate(pred_meshes):
        if m is not None and len(m.vertices) > 0 and len(m.faces) > 0 and m.area > 0:
            b = m.bounds
            valid_p_idx.append(i)
            p_mins_list.append(b[0])
            p_maxs_list.append(b[1])

    valid_r_idx: list[int] = []
    r_mins_list: list[np.ndarray] = []
    r_maxs_list: list[np.ndarray] = []
    for j, m in enumerate(ref_meshes):
        if m is not None and len(m.vertices) > 0 and len(m.faces) > 0 and m.area > 0:
            b = m.bounds
            valid_r_idx.append(j)
            r_mins_list.append(b[0])
            r_maxs_list.append(b[1])

    if not valid_p_idx or not valid_r_idx:
        return {
            "tp": 0,
            "fp": int(n_pred),
            "fn": int(n_ref),
            "pred_instance_count": int(n_pred),
            "ref_instance_count": int(n_ref),
            "instance_precision": 0.0,
            "instance_recall": 0.0,
            "instance_f1": 0.0,
            "mean_matched_f1": 0.0,
            "fragmentation_ratio": float(frag_ratio),
        }

    p_mins = np.asarray(p_mins_list, dtype=float)
    p_maxs = np.asarray(p_maxs_list, dtype=float)
    r_mins = np.asarray(r_mins_list, dtype=float)
    r_maxs = np.asarray(r_maxs_list, dtype=float)

    # 2. X 轴排序 + 前缀最大值 sweep-and-prune 找 3D AABB 候选对
    order_r = np.argsort(r_mins[:, 0])
    r_min_x_sorted = r_mins[order_r, 0]
    r_max_x_sorted = r_maxs[order_r, 0]
    prefix_max_x = np.maximum.accumulate(r_max_x_sorted)

    cand_pairs: list[tuple[int, int]] = []
    for pi_loc in range(len(valid_p_idx)):
        p_min = p_mins[pi_loc]
        p_max = p_maxs[pi_loc]
        hi = int(np.searchsorted(r_min_x_sorted, p_max[0] + tol_mm, side="right"))
        if hi == 0:
            continue
        lo = int(np.searchsorted(prefix_max_x[:hi], p_min[0] - tol_mm, side="left"))
        if lo >= hi:
            continue
        sub = order_r[lo:hi]
        mask = (
            (r_maxs[sub, 0] >= p_min[0] - tol_mm)
            & (r_mins[sub, 1] <= p_max[1] + tol_mm)
            & (r_maxs[sub, 1] >= p_min[1] - tol_mm)
            & (r_mins[sub, 2] <= p_max[2] + tol_mm)
            & (r_maxs[sub, 2] >= p_min[2] - tol_mm)
        )
        if np.any(mask):
            p_orig = valid_p_idx[pi_loc]
            for r_loc in sub[mask]:
                cand_pairs.append((p_orig, valid_r_idx[int(r_loc)]))

    # 3. 按需缓存实例几何，计算候选对双向 50 mm F1
    p_cache_map: dict[int, dict] = {}
    r_cache_map: dict[int, dict] = {}
    valid_edges: list[tuple[int, int, float]] = []
    for i, j in cand_pairs:
        if i not in p_cache_map:
            p_cache_map[i] = _prepare_instance_mesh_cache(pred_meshes[i], seed_offset=i)
        if j not in r_cache_map:
            r_cache_map[j] = _prepare_instance_mesh_cache(ref_meshes[j], seed_offset=100000 + j)
        f1_val = _pairwise_instance_f1_50mm(p_cache_map[i], r_cache_map[j], tol_mm=tol_mm, match_f1_thresh=match_f1_thresh)
        if f1_val >= match_f1_thresh and (f1_val > 0.0 or match_f1_thresh <= 0.0):
            valid_edges.append((i, j, f1_val))

    # 4. 稀疏二分图连通分量 + 匈牙利 1-to-1 最大匹配
    adj_p: dict[int, list[tuple[int, float]]] = {}
    adj_r: dict[int, list[tuple[int, float]]] = {}
    for i, j, w in valid_edges:
        adj_p.setdefault(i, []).append((j, w))
        adj_r.setdefault(j, []).append((i, w))

    visited_p: set[int] = set()
    visited_r: set[int] = set()
    matched_f1s: list[float] = []

    for start_p in adj_p:
        if start_p in visited_p:
            continue
        comp_p: list[int] = []
        comp_r: list[int] = []
        q: deque[tuple[str, int]] = deque([("p", start_p)])
        visited_p.add(start_p)
        while q:
            side, node = q.popleft()
            if side == "p":
                comp_p.append(node)
                for r_node, _ in adj_p[node]:
                    if r_node not in visited_r:
                        visited_r.add(r_node)
                        q.append(("r", r_node))
            else:
                comp_r.append(node)
                for p_node, _ in adj_r[node]:
                    if p_node not in visited_p:
                        visited_p.add(p_node)
                        q.append(("p", p_node))

        if len(comp_p) == 1:
            best_f1 = max(w for _, w in adj_p[comp_p[0]])
            matched_f1s.append(best_f1)
            continue
        if len(comp_r) == 1:
            best_f1 = max(w for _, w in adj_r[comp_r[0]])
            matched_f1s.append(best_f1)
            continue

        p_to_loc = {node: idx for idx, node in enumerate(comp_p)}
        r_to_loc = {node: idx for idx, node in enumerate(comp_r)}
        cost = np.zeros((len(comp_p), len(comp_r)), dtype=float)
        edge_f1: dict[tuple[int, int], float] = {}
        base_w = float(min(len(comp_p), len(comp_r)) + 1)
        for p_node in comp_p:
            pl = p_to_loc[p_node]
            for r_node, f1_val in adj_p[p_node]:
                rl = r_to_loc[r_node]
                # 权重 = (min(|P|, |R|) + 1) + F1，数学保证任意规模下严格优先最大化 TP 数量，同等 TP 下最大化 F1 之和
                cost[pl, rl] = -(base_w + f1_val)
                edge_f1[(pl, rl)] = f1_val

        row_ind, col_ind = linear_sum_assignment(cost)
        for rl_row, cl_col in zip(row_ind.tolist(), col_ind.tolist()):
            f1_val = edge_f1.get((rl_row, cl_col))
            if f1_val is not None:
                matched_f1s.append(f1_val)

    tp = len(matched_f1s)
    fp = n_pred - tp
    fn = n_ref - tp
    inst_p = (tp / n_pred) if n_pred > 0 else 0.0
    inst_r = (tp / n_ref) if n_ref > 0 else 0.0
    inst_f1 = (2.0 * inst_p * inst_r / (inst_p + inst_r)) if (inst_p + inst_r) > 0 else 0.0
    mean_mf1 = float(np.mean(matched_f1s)) if matched_f1s else 0.0

    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "pred_instance_count": int(n_pred),
        "ref_instance_count": int(n_ref),
        "instance_precision": round(inst_p, 4),
        "instance_recall": round(inst_r, 4),
        "instance_f1": round(inst_f1, 4),
        "mean_matched_f1": round(mean_mf1, 4),
        "fragmentation_ratio": float(frag_ratio),
    }


def _compute_coverage_categories(
    pred_logical_meshes: dict[str, list[trimesh.Trimesh]],
    ref_logical_meshes: dict[str, list[trimesh.Trimesh]],
    pred_union_indices: dict[str, dict | None],
    ref_union_indices: dict[str, dict | None],
    tol_mm: float = 50.0,
    cov_thresh: float = 0.70,
) -> tuple[dict[str, dict], float]:
    """拆分/合并无关的 Many-to-Many 实例覆盖率（落实官方“同类构件可以拆分或合并”）。"""
    cov_cats: dict[str, dict] = {}
    cov_f1s: list[float] = []

    def _eval_side(
        inst_meshes: list[trimesh.Trimesh],
        opp_index: dict | None,
        seed_base: int,
    ) -> tuple[int, float]:
        if not inst_meshes or opp_index is None:
            return 0, 0.0
        pts_list: list[np.ndarray] = []
        slices: list[tuple[int, int, float]] = []
        cursor = 0
        for idx, m in enumerate(inst_meshes):
            if m is None or len(m.faces) == 0 or m.area <= 0:
                slices.append((cursor, cursor, 0.0))
                continue
            area_m2 = float(m.area) / 1e6
            n_pts = int(np.clip(round(64.0 + area_m2 * 4.0), 64, 128))
            pts, _ = trimesh.sample.sample_surface(m, n_pts, seed=seed_base + idx)
            pts_arr = np.asarray(pts, dtype=np.float64)
            pts_list.append(pts_arr)
            slices.append((cursor, cursor + len(pts_arr), max(area_m2, 1e-6)))
            cursor += len(pts_arr)
        if not pts_list:
            return 0, 0.0
        all_pts = np.vstack(pts_list)
        dists = _strtree_query_exact_dist(all_pts, opp_index, radius_xy=tol_mm, radius_z=tol_mm)
        hits = dists <= tol_mm
        covered = 0
        w_sum = 0.0
        w_cov = 0.0
        for s0, s1, w in slices:
            if s1 <= s0:
                continue
            c_ratio = float(np.mean(hits[s0:s1]))
            if c_ratio >= cov_thresh:
                covered += 1
            w_sum += w
            w_cov += c_ratio * w
        mean_cov = (w_cov / w_sum) if w_sum > 0.0 else 0.0
        return covered, mean_cov

    for cat in ALL_CATS:
        p_list = pred_logical_meshes.get(cat, [])
        r_list = ref_logical_meshes.get(cat, [])
        n_p = len(p_list)
        n_r = len(r_list)
        if n_p == 0 and n_r == 0:
            cov_cats[cat] = {
                "involved": False,
                "pred_count": 0,
                "ref_count": 0,
                "covered_pred": 0,
                "covered_ref": 0,
                "pred_coverage_rate": None,
                "ref_coverage_rate": None,
                "coverage_f1": None,
                "mean_pred_cov": None,
                "mean_ref_cov": None,
                "area_weighted_pred_cov": None,
                "area_weighted_ref_cov": None,
                "area_weighted_coverage_f1": None,
            }
            continue
        if n_p == 0 or n_r == 0:
            cov_cats[cat] = {
                "involved": True,
                "pred_count": int(n_p),
                "ref_count": int(n_r),
                "covered_pred": 0,
                "covered_ref": 0,
                "pred_coverage_rate": 0.0,
                "ref_coverage_rate": 0.0,
                "coverage_f1": 0.0,
                "mean_pred_cov": 0.0,
                "mean_ref_cov": 0.0,
                "area_weighted_pred_cov": 0.0,
                "area_weighted_ref_cov": 0.0,
                "area_weighted_coverage_f1": 0.0,
            }
            cov_f1s.append(0.0)
            continue

        cov_p, mean_p_cov = _eval_side(p_list, ref_union_indices.get(cat), seed_base=42)
        cov_r, mean_r_cov = _eval_side(r_list, pred_union_indices.get(cat), seed_base=50000)
        p_rate = cov_p / n_p
        r_rate = cov_r / n_r
        f1_val = (2.0 * p_rate * r_rate / (p_rate + r_rate)) if (p_rate + r_rate) > 0.0 else 0.0
        aw_f1_val = (
            (2.0 * mean_p_cov * mean_r_cov / (mean_p_cov + mean_r_cov))
            if (mean_p_cov > 0.0 and mean_r_cov > 0.0)
            else 0.0
        )
        cov_cats[cat] = {
            "involved": True,
            "pred_count": int(n_p),
            "ref_count": int(n_r),
            "covered_pred": int(cov_p),
            "covered_ref": int(cov_r),
            "pred_coverage_rate": round(p_rate, 4),
            "ref_coverage_rate": round(r_rate, 4),
            "coverage_f1": round(f1_val, 4),
            "mean_pred_cov": round(mean_p_cov, 4),
            "mean_ref_cov": round(mean_r_cov, 4),
            "area_weighted_pred_cov": round(mean_p_cov, 4),
            "area_weighted_ref_cov": round(mean_r_cov, 4),
            "area_weighted_coverage_f1": round(aw_f1_val, 4),
        }
        cov_f1s.append(f1_val)

    score_100 = round(100.0 * float(np.mean(cov_f1s)), 2) if cov_f1s else 0.0
    return cov_cats, score_100


def _build_opening_prism_spec(mesh: trimesh.Trimesh) -> dict | None:
    """为单个逻辑门/窗/幕墙构件构建定向外包洞口实体盒（Oriented Opening Prism）。"""
    if mesh is None or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return None
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if not np.isfinite(verts).all():
        return None
    b_min = verts.min(axis=0)
    b_max = verts.max(axis=0)
    z0, z1 = float(b_min[2]), float(b_max[2])
    h = max(0.0, z1 - z0)
    dx = max(0.0, float(b_max[0] - b_min[0]))
    dy = max(0.0, float(b_max[1] - b_min[1]))

    # 默认轴对齐矩形
    cx = 0.5 * (float(b_min[0]) + float(b_max[0]))
    cy = 0.5 * (float(b_min[1]) + float(b_max[1]))
    if dx >= dy:
        ux, uy = 1.0, 0.0
        vx, vy = 0.0, 1.0
        length, width = dx, dy
    else:
        ux, uy = 0.0, 1.0
        vx, vy = -1.0, 0.0
        length, width = dy, dx

    try:
        xy_q = np.ascontiguousarray(np.round(verts[:, :2] * 10.0).astype(np.int64))
        xy_view = xy_q.view(np.dtype((np.void, xy_q.dtype.itemsize * 2))).ravel()
        _, uniq_idx = np.unique(xy_view, return_index=True)
        if len(uniq_idx) >= 3:
            xy_u = xy_q[uniq_idx].astype(np.float64) * 0.1
            mrr = MultiPoint(xy_u).minimum_rotated_rectangle
            if mrr.geom_type == "Polygon":
                coords = list(mrr.exterior.coords)[:4]
                if len(coords) == 4:
                    p0, p1, p2, p3 = coords
                    e0 = (p1[0] - p0[0], p1[1] - p0[1])
                    e1 = (p2[0] - p1[0], p2[1] - p1[1])
                    l0 = math.hypot(*e0)
                    l1 = math.hypot(*e1)
                    if max(l0, l1) > 1e-3:
                        cx = 0.25 * (p0[0] + p1[0] + p2[0] + p3[0])
                        cy = 0.25 * (p0[1] + p1[1] + p2[1] + p3[1])
                        if l0 >= l1:
                            ux, uy = e0[0] / l0, e0[1] / l0
                            vx, vy = -uy, ux
                            length, width = l0, l1
                        else:
                            ux, uy = e1[0] / l1, e1[1] / l1
                            vx, vy = -uy, ux
                            length, width = l1, l0
    except Exception:
        pass

    # 若短边 > 600mm（例如 L/U 形转角幕墙或异形凸窗），不强行用实心外接矩形包络，改由精确三角面处理
    is_planar = width <= 600.0
    opening_area = max(length * h, 1.0)
    return {
        "is_planar": is_planar,
        "cx": cx,
        "cy": cy,
        "ux": ux,
        "uy": uy,
        "vx": vx,
        "vy": vy,
        "hl": 0.5 * length,
        "hw": 0.5 * width,
        "z0": z0,
        "z1": z1,
        "aabb_min": b_min,
        "aabb_max": b_max,
        "weight": opening_area,
        "mesh": mesh,
    }


def _sample_opening_specs(specs: list[dict], total_pts: int, seed: int) -> np.ndarray:
    """按洞口包络面积比例在所有门/窗/幕墙逻辑实例的中心面及表面采样确定性点集。"""
    if not specs:
        return np.zeros((0, 3), dtype=np.float64)
    rng = np.random.default_rng(seed)
    weights = np.array([max(float(s["weight"]), 1.0) for s in specs], dtype=np.float64)
    counts = np.maximum(16, np.round(weights / weights.sum() * total_pts).astype(int))
    pts_all: list[np.ndarray] = []
    for idx, (s, n) in enumerate(zip(specs, counts.tolist())):
        if s["is_planar"]:
            u_s = rng.uniform(-s["hl"], s["hl"], size=n)
            v_s = rng.uniform(-s["hw"], s["hw"], size=n)
            z_s = rng.uniform(s["z0"], s["z1"], size=n)
            xs = s["cx"] + u_s * s["ux"] + v_s * s["vx"]
            ys = s["cy"] + u_s * s["uy"] + v_s * s["vy"]
            pts_all.append(np.column_stack([xs, ys, z_s]))
        else:
            p_m, _ = trimesh.sample.sample_surface(s["mesh"], n, seed=seed + idx + 1)
            pts_all.append(np.asarray(p_m, dtype=np.float64))
    return np.vstack(pts_all) if pts_all else np.zeros((0, 3), dtype=np.float64)


def _eval_points_against_opening_specs(
    query_pts: np.ndarray,
    target_specs: list[dict],
    tol_u: float = 50.0,
    tol_z: float = 50.0,
    tol_v: float = 120.0,
) -> np.ndarray:
    """判定查询点是否落在任一目标门窗洞口定向包络容差内（长度/高度/标高 ±50mm，墙厚法向 ±120mm）。"""
    n_q = len(query_pts)
    hit = np.zeros(n_q, dtype=bool)
    if n_q == 0 or not target_specs:
        return hit

    planar_specs = [s for s in target_specs if s["is_planar"]]
    nonplanar_meshes = [s["mesh"] for s in target_specs if not s["is_planar"]]

    if planar_specs:
        cx_arr = np.array([s["cx"] for s in planar_specs], dtype=np.float64)
        cy_arr = np.array([s["cy"] for s in planar_specs], dtype=np.float64)
        ux_arr = np.array([s["ux"] for s in planar_specs], dtype=np.float64)
        uy_arr = np.array([s["uy"] for s in planar_specs], dtype=np.float64)
        vx_arr = np.array([s["vx"] for s in planar_specs], dtype=np.float64)
        vy_arr = np.array([s["vy"] for s in planar_specs], dtype=np.float64)
        hl_arr = np.array([s["hl"] for s in planar_specs], dtype=np.float64)
        hw_arr = np.array([s["hw"] for s in planar_specs], dtype=np.float64)
        z0_arr = np.array([s["z0"] for s in planar_specs], dtype=np.float64)
        z1_arr = np.array([s["z1"] for s in planar_specs], dtype=np.float64)

        # 按定向外包盒精确计算扩展后的世界 XY 包围盒，避免 45° 旋转或非矩形洞口粗筛欠扩张
        ex = (hl_arr + tol_u) * np.abs(ux_arr) + (hw_arr + tol_v) * np.abs(vx_arr)
        ey = (hl_arr + tol_u) * np.abs(uy_arr) + (hw_arr + tol_v) * np.abs(vy_arr)
        t_boxes = shapely_box(cx_arr - ex, cy_arr - ey, cx_arr + ex, cy_arr + ey)
        tree = STRtree(t_boxes)
        q_boxes = shapely_box(query_pts[:, 0], query_pts[:, 1], query_pts[:, 0], query_pts[:, 1])
        pairs = tree.query(q_boxes)
        if pairs.size > 0:
            qi = pairs[0]
            si = pairs[1]
            cx = cx_arr[si]
            cy = cy_arr[si]
            ux = ux_arr[si]
            uy = uy_arr[si]
            vx = vx_arr[si]
            vy = vy_arr[si]
            hl = hl_arr[si]
            hw = hw_arr[si]
            z0 = z0_arr[si]
            z1 = z1_arr[si]

            dx = query_pts[qi, 0] - cx
            dy = query_pts[qi, 1] - cy
            qz = query_pts[qi, 2]
            du = np.abs(dx * ux + dy * uy)
            dv = np.abs(dx * vx + dy * vy)
            ok = (
                (du <= hl + tol_u)
                & (dv <= hw + tol_v)
                & (qz >= z0 - tol_z)
                & (qz <= z1 + tol_z)
            )
            if np.any(ok):
                hit[qi[ok]] = True

    if nonplanar_meshes and not np.all(hit):
        miss_idx = np.flatnonzero(~hit)
        np_union = nonplanar_meshes[0] if len(nonplanar_meshes) == 1 else trimesh.util.concatenate(nonplanar_meshes)
        np_index = _build_mesh_strtree(np_union)
        if np_index is not None:
            sub_hit = _strtree_query_anisotropic_hit(query_pts[miss_idx], np_index, tol_xy=tol_v, tol_z=tol_z)
            hit[miss_idx[sub_hit]] = True

    return hit


def _compute_official_opening_prf1(
    pred_logical_meshes: list[trimesh.Trimesh],
    ref_logical_meshes: list[trimesh.Trimesh],
    tol_u: float = 50.0,
    tol_z: float = 50.0,
    tol_v: float = 120.0,
    n_query: int = 6000,
) -> dict:
    p_specs = [s for m in pred_logical_meshes if (s := _build_opening_prism_spec(m)) is not None]
    r_specs = [s for m in ref_logical_meshes if (s := _build_opening_prism_spec(m)) is not None]
    if not p_specs and not r_specs:
        return {"involved": False, "precision": None, "recall": None, "f1": None, "rule": "opening_prism_50x120mm"}
    if not p_specs or not r_specs:
        return {"involved": True, "precision": 0.0, "recall": 0.0, "f1": 0.0, "rule": "opening_prism_50x120mm"}

    p_pts = _sample_opening_specs(p_specs, total_pts=n_query, seed=142)
    r_pts = _sample_opening_specs(r_specs, total_pts=n_query, seed=242)
    p_hit = _eval_points_against_opening_specs(p_pts, r_specs, tol_u=tol_u, tol_z=tol_z, tol_v=tol_v)
    r_hit = _eval_points_against_opening_specs(r_pts, p_specs, tol_u=tol_u, tol_z=tol_z, tol_v=tol_v)
    p = float(np.mean(p_hit)) if len(p_hit) > 0 else 0.0
    r = float(np.mean(r_hit)) if len(r_hit) > 0 else 0.0
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0
    return {
        "involved": True,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "rule": "opening_prism_50x120mm",
    }


def _compute_official_railing_prf1(
    pred_mesh: trimesh.Trimesh | None,
    ref_mesh: trimesh.Trimesh | None,
    pred_index: dict | None,
    ref_index: dict | None,
    tol_xy_pred: float = 100.0,
    tol_z_pred: float = 50.0,
    tol_ref: float = 50.0,
    n_query: int = 6000,
) -> dict:
    has_p = pred_mesh is not None and pred_mesh.area > 0 and len(pred_mesh.faces) > 0
    has_r = ref_mesh is not None and ref_mesh.area > 0 and len(ref_mesh.faces) > 0
    if not has_p and not has_r:
        return {"involved": False, "precision": None, "recall": None, "f1": None, "rule": "railing_continuous_100xy_50z"}
    if not has_p or not has_r:
        return {"involved": True, "precision": 0.0, "recall": 0.0, "f1": 0.0, "rule": "railing_continuous_100xy_50z"}

    pred_pts, _ = trimesh.sample.sample_surface(pred_mesh, n_query, seed=342)
    ref_pts, _ = trimesh.sample.sample_surface(ref_mesh, n_query, seed=1342)
    pred_pts = np.asarray(pred_pts, dtype=np.float64)
    ref_pts = np.asarray(ref_pts, dtype=np.float64)

    # Precision (pred -> ref): 连续栏板允许水平 <= 100mm（20cm立杆净空的一半）且 Z <= 50mm
    p_hit = _strtree_query_anisotropic_hit(pred_pts, ref_index, tol_xy=tol_xy_pred, tol_z=tol_z_pred)
    # Recall (ref -> pred): 保持严格 50mm 双向表面命中
    d_r2p = _strtree_query_exact_dist(ref_pts, pred_index, radius_xy=tol_ref, radius_z=tol_ref)
    r_hit = d_r2p <= tol_ref

    p = float(np.mean(p_hit))
    r = float(np.mean(r_hit))
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0
    top_z_err_mm = round(
        abs(float(np.percentile(pred_pts[:, 2], 95)) - float(np.percentile(ref_pts[:, 2], 95))),
        1,
    )
    return {
        "involved": True,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "top_z_err_mm": top_z_err_mm,
        "rule": "railing_continuous_100xy_50z",
    }


def _compute_official_aligned(
    per_cat: dict[str, dict],
    pred_logical_meshes: dict[str, list[trimesh.Trimesh]],
    ref_logical_meshes: dict[str, list[trimesh.Trimesh]],
    pred_union_meshes: dict[str, trimesh.Trimesh | None],
    ref_union_meshes: dict[str, trimesh.Trimesh | None],
    pred_union_indices: dict[str, dict | None],
    ref_union_indices: dict[str, dict | None],
) -> dict:
    """严格贴合 instruction.md 官方规则的 8 类口径对齐诊断。"""
    off_cats: dict[str, dict] = {}
    off_f1s: list[float] = []

    for cat in ALL_CATS:
        if cat in ("door", "window"):
            st = _compute_official_opening_prf1(
                pred_logical_meshes.get(cat, []),
                ref_logical_meshes.get(cat, []),
                tol_u=50.0,
                tol_z=50.0,
                tol_v=120.0,
            )
        elif cat == "railing":
            st = _compute_official_railing_prf1(
                pred_union_meshes.get("railing"),
                ref_union_meshes.get("railing"),
                pred_union_indices.get("railing"),
                ref_union_indices.get("railing"),
            )
        else:
            base = per_cat[cat]
            st = {
                "involved": bool(base["involved"]),
                "precision": base["precision"],
                "recall": base["recall"],
                "f1": base["f1"],
                "rule": "exact_surface_50mm",
            }
        st["label_cn"] = CAT_LABELS_CN[cat]
        off_cats[cat] = st
        if st["involved"] and st["f1"] is not None:
            off_f1s.append(float(st["f1"]))

    return {
        "official_approx_score_100": round(100.0 * float(np.mean(off_f1s)), 2) if off_f1s else 0.0,
        "involved_categories": len(off_f1s),
        "categories": off_cats,
        "note": "依据 instruction.md 官方口径：墙/板/柱/梁/梯采用零采样误差精确 50mm 双向表面 F1；门窗/幕墙采用定向洞口实体包络（长高标高 ±50mm、墙厚法向 ±120mm）；栏杆允许 20cm 立杆净空半距（水平 100mm、Z 向 50mm）连续防护判定。",
    }


def _normalize_ifc_class_for_semantic(ifc_class: str, predefined_type: str = "", cat: str = "") -> str:
    cls = str(ifc_class or "")
    ptype = str(predefined_type or "").upper()
    if cls == "IfcWallStandardCase":
        return "IfcWall"
    if cat == "slab" or cls in ("IfcSlab", "IfcFooting", "IfcRoof"):
        if cls == "IfcFooting" or ptype == "BASESLAB":
            return "FOUNDATION"
        if cls == "IfcRoof" or ptype == "ROOF":
            return "ROOF"
        return "FLOOR/SLAB"
    return cls


def _weighted_histogram_intersection(c1: dict[str, float], c2: dict[str, float]) -> float:
    t1 = float(sum(c1.values()))
    t2 = float(sum(c2.values()))
    if t1 <= 0.0 or t2 <= 0.0:
        return 0.0
    keys = set(c1.keys()) | set(c2.keys())
    return float(sum(min(c1.get(k, 0.0) / t1, c2.get(k, 0.0) / t2) for k in keys))


def _histogram_intersection(c1: Counter, c2: Counter) -> float:
    t1 = sum(c1.values())
    t2 = sum(c2.values())
    if t1 == 0 or t2 == 0:
        return 0.0
    keys = set(c1.keys()) | set(c2.keys())
    return float(sum(min(c1[k] / t1, c2[k] / t2) for k in keys))


def _compute_elevation_set_f1(pred_elevs: list[float], ref_elevs: list[float], tol_mm: float = 200.0) -> float:
    if not pred_elevs and not ref_elevs:
        return 1.0
    if not pred_elevs or not ref_elevs:
        return 0.0
    # 1-to-1 贪心双指针匹配（已按升序排列，对一维区间 1-to-1 匹配是最优解）
    ps = sorted(pred_elevs)
    rs = sorted(ref_elevs)
    i = 0
    j = 0
    matched = 0
    while i < len(ps) and j < len(rs):
        diff = ps[i] - rs[j]
        if abs(diff) <= tol_mm:
            matched += 1
            i += 1
            j += 1
        elif diff < 0:
            i += 1
        else:
            j += 1
    p = matched / len(ps)
    r = matched / len(rs)
    return (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0


def _inst_area_m2(inst: dict) -> float:
    val = inst.get("area_m2")
    if isinstance(val, (int, float)) and val > 0:
        return float(val)
    m = inst.get("mesh")
    if m is not None and getattr(m, "area", 0.0) > 0:
        return float(m.area) / 1e6
    return 1.0


def _compute_bim_edit_3axis(
    pred_bundle: dict,
    ref_bundle: dict,
    per_cat: dict[str, dict],
    approx_total_score_100: float,
) -> dict[str, float]:
    """按 BIM-Edit (arXiv:2606.20146) §3.2 并对齐 instruction.md 实现几何/语义/拓扑三轴诊断评分（0~100）。"""
    involved_cats = [c for c in ALL_CATS if per_cat[c]["involved"]]

    # 1. Geometry Axis: involved categories 等权精确 50mm F1
    geometry_score = float(np.clip(approx_total_score_100, 0.0, 100.0))

    # 2. Semantic Axis: 无保底分；采用逻辑实例 + 官方等价类归一化 + 面积均衡度（拆分/合并无关）
    pred_insts = pred_bundle.get("logical_instances_by_cat") or pred_bundle["instances_by_cat"]
    ref_insts = ref_bundle.get("logical_instances_by_cat") or ref_bundle["instances_by_cat"]
    sem_scores: list[float] = []
    for cat in involved_cats:
        p_list = pred_insts[cat]
        r_list = ref_insts[cat]
        if not p_list or not r_list:
            sem_scores.append(0.0)
            continue

        p_cls_area: dict[str, float] = {}
        r_cls_area: dict[str, float] = {}
        area_p = 0.0
        area_r = 0.0
        for x in p_list:
            a = max(_inst_area_m2(x), 1e-6)
            k = _normalize_ifc_class_for_semantic(x.get("ifc_class", ""), x.get("predefined_type", ""), cat=cat)
            p_cls_area[k] = p_cls_area.get(k, 0.0) + a
            area_p += a
        for x in r_list:
            a = max(_inst_area_m2(x), 1e-6)
            k = _normalize_ifc_class_for_semantic(x.get("ifc_class", ""), x.get("predefined_type", ""), cat=cat)
            r_cls_area[k] = r_cls_area.get(k, 0.0) + a
            area_r += a

        class_total_sim = _weighted_histogram_intersection(p_cls_area, r_cls_area)
        area_balance_sim = (min(area_p, area_r) / max(area_p, area_r)) if max(area_p, area_r) > 0.0 else 0.0
        sem_scores.append(0.50 * class_total_sim + 0.50 * area_balance_sim)

    semantic_score = float(np.clip(100.0 * float(np.mean(sem_scores)), 0.0, 100.0)) if sem_scores else 0.0

    # 3. Topology Axis: 对齐 instruction.md（主结构楼层归属 + 零孤立子构件合规 + 门窗宿主邻接/填洞依附）
    p_topo = pred_bundle["topology_stats"]
    r_topo = ref_bundle["topology_stats"]
    topo_subscores: list[float] = []

    # 3a. 空间楼层归属覆盖率 + 主体结构楼层标高对齐 F1（忽略无主体构件的辅助参考层；空模型得 0 分）
    if p_topo["total_eval_products"] > 0 or r_topo["total_eval_products"] > 0:
        if p_topo["total_eval_products"] == 0:
            topo_subscores.append(0.0)
        else:
            pred_cov = p_topo["storey_assigned_count"] / p_topo["total_eval_products"]
            p_elevs = p_topo.get("main_storey_elevations_mm") or p_topo["storey_elevations_mm"]
            r_elevs = r_topo.get("main_storey_elevations_mm") or r_topo["storey_elevations_mm"]
            elev_f1 = _compute_elevation_set_f1(p_elevs, r_elevs, tol_mm=200.0)
            topo_subscores.append(0.5 * pred_cov + 0.5 * elev_f1)

    # 3b. 聚合关系合规度：仅惩罚预测模型中未挂载父构件的孤立 IfcMember/IfcPlate/IfcBuildingElementPart
    if p_topo["total_eval_products"] > 0 or r_topo["total_eval_products"] > 0:
        if p_topo["total_eval_products"] == 0:
            topo_subscores.append(0.0)
        else:
            orphan_cnt = int(p_topo.get("orphan_subpart_count", 0))
            if orphan_cnt <= 0:
                topo_subscores.append(1.0)
            else:
                denom = max(1, int(p_topo.get("subpart_count", orphan_cnt)))
                topo_subscores.append(max(0.0, 1.0 - orphan_cnt / denom))

    # 3c. 门窗-宿主墙几何拓扑依附度（按 instruction.md 门窗与墙可分别建模，显式填洞或 <=150mm 邻接均合法）
    ref_vf = r_topo["voids_count"] + r_topo["fills_count"]
    pred_vf = p_topo["voids_count"] + p_topo["fills_count"]
    has_openings = r_topo["opening_count"] > 0 or p_topo["opening_count"] > 0
    if has_openings:
        pred_adj_rate = (
            p_topo["opening_hosted_count"] / p_topo["opening_count"]
            if p_topo["opening_count"] > 0
            else 0.0
        )
        topo_subscores.append(pred_adj_rate)
    elif ref_vf > 0 or pred_vf > 0:
        vf_sim = min(pred_vf, ref_vf) / max(pred_vf, ref_vf) if max(pred_vf, ref_vf) > 0 else 1.0
        topo_subscores.append(vf_sim)

    topology_score = float(np.clip(100.0 * float(np.mean(topo_subscores)), 0.0, 100.0)) if topo_subscores else 0.0

    geometry_score = round(geometry_score, 2)
    semantic_score = round(semantic_score, 2)
    topology_score = round(topology_score, 2)
    overall_3axis = round((geometry_score + semantic_score + topology_score) / 3.0, 2)
    return {
        "geometry_score": geometry_score,
        "semantic_score": semantic_score,
        "topology_score": topology_score,
        "overall_3axis_score": overall_3axis,
    }


def _compute_per_storey_f1(
    pred_bundle: dict,
    ref_bundle: dict,
    tol_mm: float = 50.0,
) -> dict[str, dict[str, float | None]]:
    """按参考模型 IfcBuildingStorey 升序标高区间分桶，计算逐层 8 类 50 mm pooled F1。"""
    storeys = ref_bundle["storeys"] or pred_bundle["storeys"]
    if not storeys:
        return {}

    elevs = [float(st["elevation_mm"]) for st in storeys]
    names = [str(st["name"]) for st in storeys]
    n_st = len(storeys)

    # 合并标高差 < 500 mm 的窄辅助夹层（如“裙房顶”高出 F4 50~100 mm），避免吞噬主楼层构件
    ref_storey_counts: Counter[str] = Counter()
    ref_storey_major_counts: Counter[str] = Counter()
    for cat in ALL_CATS:
        for inst in ref_bundle["instances_by_cat"][cat]:
            sn = inst.get("storey_name")
            if sn is not None:
                ref_storey_counts[sn] += 1
                if cat in ("slab", "wall", "column"):
                    ref_storey_major_counts[sn] += 1

    clusters: list[list[int]] = [[0]]
    for k in range(1, n_st):
        if elevs[k] - elevs[clusters[-1][0]] < 500.0:
            clusters[-1].append(k)
        else:
            clusters.append([k])

    cluster_base_elevs = [elevs[cl[0]] for cl in clusters]
    cluster_primary_idx = [
        max(cl, key=lambda idx: (ref_storey_counts.get(names[idx], 0), -idx))
        for cl in clusters
    ]
    n_cl = len(clusters)

    # 判定最高参考楼层簇是否仅为屋脊/零星辅助层（<3件且无主楼板/墙/柱），避免从屋面主层错抢屋面梁/板
    top_cluster_is_ridge_only = False
    if n_cl >= 2:
        top_cl = clusters[-1]
        top_total_ref = sum(ref_storey_counts.get(names[idx], 0) for idx in top_cl)
        top_major_ref = sum(ref_storey_major_counts.get(names[idx], 0) for idx in top_cl)
        if top_total_ref < 3 and top_major_ref == 0:
            top_cluster_is_ridge_only = True

    def _bucket_index(cat: str, inst: dict) -> int:
        if n_cl == 1:
            return cluster_primary_idx[0]
        z_center = float(inst["z_center_mm"])
        z_max = float(inst.get("z_max_mm", z_center))
        # 对所有非首层有效楼层边界 elev_k：顶面紧贴 elev_k（z_max >= elev_k - 100 且 z_center >= elev_k - 800）
        # 的 slab / beam 统一归入 elev_k 所在层，彻底消除 RF/各层顶梁错桶
        if cat in ("slab", "beam"):
            max_snap_cl = (n_cl - 2) if top_cluster_is_ridge_only else (n_cl - 1)
            for c_idx in range(max_snap_cl, 0, -1):
                ek = cluster_base_elevs[c_idx]
                next_ek = cluster_base_elevs[c_idx + 1] if (c_idx + 1) < n_cl else float("inf")
                if z_max >= ek - 100.0 and z_center >= ek - 800.0 and z_center < next_ek:
                    return cluster_primary_idx[c_idx]
        for c_idx in range(n_cl - 1):
            if z_center < cluster_base_elevs[c_idx + 1]:
                return cluster_primary_idx[c_idx]
        return cluster_primary_idx[-1]

    pred_buckets: list[dict[str, list[trimesh.Trimesh]]] = [{c: [] for c in ALL_CATS} for _ in range(n_st)]
    ref_buckets: list[dict[str, list[trimesh.Trimesh]]] = [{c: [] for c in ALL_CATS} for _ in range(n_st)]

    for cat in ALL_CATS:
        for inst in pred_bundle["instances_by_cat"][cat]:
            pred_buckets[_bucket_index(cat, inst)][cat].append(inst["mesh"])
        for inst in ref_bundle["instances_by_cat"][cat]:
            ref_buckets[_bucket_index(cat, inst)][cat].append(inst["mesh"])

    per_storey: dict[str, dict[str, float | None]] = {}
    for k, st_name in enumerate(names):
        cat_f1s: dict[str, float | None] = {}
        for cat in ALL_CATS:
            p_list = pred_buckets[k][cat]
            r_list = ref_buckets[k][cat]
            if not p_list and not r_list:
                cat_f1s[cat] = None
                continue
            p_mesh = trimesh.util.concatenate(p_list) if p_list else None
            r_mesh = trimesh.util.concatenate(r_list) if r_list else None
            st, _, _, _ = _compute_prf1(
                p_mesh,
                r_mesh,
                tol_mm=tol_mm,
                n_query=2000,
                ref_sample_n=30000,
            )
            cat_f1s[cat] = st["f1"]
        per_storey[st_name] = cat_f1s
    return per_storey


def _render_f1_plan_overlay(work_dir: Path, out_png: Path, case_label: str) -> None:
    """图 1：F1 原始 CAD 墙线 + 自动识别轴网 + 自动识别墙体叠图。"""
    frames_path = work_dir / "frames.json"
    parts_path = work_dir / "parts_v01.json"
    raw_segs_path = work_dir / "debug_f1_raw_wall_segs.json"
    if not (frames_path.is_file() and parts_path.is_file() and raw_segs_path.is_file()):
        return
    frames = json.loads(frames_path.read_text(encoding="utf-8"))
    parts = json.loads(parts_path.read_text(encoding="utf-8"))
    raw_segs = json.loads(raw_segs_path.read_text(encoding="utf-8"))
    spec_path = work_dir / "spec.json"
    origin_desc = "1轴×A轴"
    if spec_path.exists():
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        oa = spec.get("origin_axes") or []
        if len(oa) == 2:
            origin_desc = f"{oa[0]}轴×{oa[1]}轴"

    f1_frame = frames.get("F1")
    if f1_frame is None:
        return
    mat = f1_frame["transform_2d"]

    fig, ax = plt.subplots(figsize=(9.5, 10.5), dpi=150)
    # 1. 画原始 CAD 墙线（浅灰）
    for s in raw_segs:
        (x1, y1), (x2, y2) = s["seg_mm"]
        ax.plot([x1, x2], [y1, y2], color="#94A3B8", linewidth=0.9, zorder=1)

    # 2. 画自动识别出的双线墙矩形（深蓝半透明）
    f1_walls = [e for e in parts["elements"] if e["category"] == "wall" and e["storey_id"] == "F1"]
    for w in f1_walls:
        poly = MplPolygon(w["profile_mm"], closed=True, facecolor="#2563EB", edgecolor="#1E3A8A",
                          alpha=0.45, linewidth=0.8, zorder=2)
        ax.add_patch(poly)

    # 3. 画自动识别的轴网与轴号（绿色虚线）
    gx_list = [apply_transform_2d((x, f1_frame["origin_dxf_mm"][1]), mat)[0] for x in f1_frame["v_axes_dxf_mm"].values()]
    gy_list = [apply_transform_2d((f1_frame["origin_dxf_mm"][0], y), mat)[1] for y in f1_frame["h_axes_dxf_mm"].values()]
    if not gx_list or not gy_list:
        all_pts = [pt for w in f1_walls for pt in w["profile_mm"]]
        if not all_pts:
            all_pts = [[0.0, 0.0], [10000.0, 10000.0]]
        gx_list = gx_list or [p[0] for p in all_pts]
        gy_list = gy_list or [p[1] for p in all_pts]
    xmin, xmax = min(gx_list) - 1800, max(gx_list) + 1800
    ymin, ymax = min(gy_list) - 1800, max(gy_list) + 1800

    for lbl, dx_val in f1_frame["v_axes_dxf_mm"].items():
        gx = apply_transform_2d((dx_val, f1_frame["origin_dxf_mm"][1]), mat)[0]
        ax.plot([gx, gx], [ymin, ymax], color="#16A34A", linestyle="--", linewidth=0.7, alpha=0.8, zorder=0)
        ax.text(gx, ymin - 200, lbl, color="#15803D", fontsize=9, fontweight="bold", ha="center", va="top")

    for lbl, dy_val in f1_frame["h_axes_dxf_mm"].items():
        gy = apply_transform_2d((f1_frame["origin_dxf_mm"][0], dy_val), mat)[1]
        ax.plot([xmin, xmax], [gy, gy], color="#16A34A", linestyle="--", linewidth=0.7, alpha=0.8, zorder=0)
        ax.text(xmin - 200, gy, lbl, color="#15803D", fontsize=9, fontweight="bold", ha="right", va="center")

    # 标出全局原点 (0, 0)
    ax.scatter([0], [0], color="#DC2626", s=65, zorder=5, label=f"全局原点 (0,0)：{origin_desc}")
    ax.set_xlim(xmin - 1200, xmax + 800)
    ax.set_ylim(ymin - 1200, ymax + 800)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)
    ax.set_xlabel("全局 X (mm)")
    ax.set_ylabel("全局 Y (mm)")
    ax.set_title(f"{case_label} F1 平面识别叠图（原始墙线={len(raw_segs)}段，识别双线墙={len(f1_walls)}段）", fontsize=12, fontweight="bold")
    # 简洁图例
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [
        Line2D([0], [0], color="#94A3B8", lw=1.5, label="原始 CAD 墙线"),
        Patch(facecolor="#2563EB", edgecolor="#1E3A8A", alpha=0.45, label="自动识别墙体 (v0.1)"),
        Line2D([0], [0], color="#16A34A", lw=1.0, ls="--", label="自动识别轴网"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#DC2626", markersize=8, label="自动对齐原点 (0,0)"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8.5, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(str(out_png), dpi=150)
    plt.close(fig)


def _plot_meshes_on_ax3d(ax, meshes_by_cat: dict[str, list[trimesh.Trimesh]], title: str, limits: tuple) -> None:
    colors = {
        "wall": ("#60A5FA", 0.55),
        "slab": ("#CBD5E1", 0.35),
        "column": ("#F59E0B", 0.85),
        "beam": ("#F97316", 0.70),
        "door": ("#92400E", 0.80),
        "window": ("#38BDF8", 0.45),
        "stair": ("#A78BFA", 0.75),
        "railing": ("#10B981", 0.75),
    }
    for cat in ["slab", "wall", "column", "beam", "door", "window", "stair", "railing"]:
        mlist = meshes_by_cat.get(cat, [])
        if not mlist:
            continue
        col, alpha = colors[cat]
        tris = []
        for m in mlist:
            v = m.vertices
            f = m.faces
            # 抽样控制极端高面数网格的渲染耗时
            if len(f) > 800:
                step = max(1, len(f) // 600)
                f = f[::step]
            tris.append(v[f] / 1000.0)  # 3D 坐标轴用米更易读
        if tris:
            all_tris = np.concatenate(tris, axis=0)
            pc = Poly3DCollection(all_tris, facecolor=col, edgecolor="none", alpha=alpha)
            ax.add_collection3d(pc)

    (x0, x1), (y0, y1), (z0, z1) = limits
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_zlim(z0, z1)
    ax.set_box_aspect([x1 - x0, y1 - y0, z1 - z0])
    ax.view_init(elev=24, azim=-52)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(title, fontsize=11.5, fontweight="bold")


def _render_3d_side_by_side(pred_meshes: dict, ref_meshes: dict, out_png: Path, case_label: str) -> None:
    """图 2：左=我方自动生成 IFC，右=公开 reference.ifc（同视角、同比例尺）。"""
    all_pts = []
    for dct in (pred_meshes, ref_meshes):
        for mlist in dct.values():
            for m in mlist:
                all_pts.append(m.bounds / 1000.0)
    if not all_pts:
        return
    stacked = np.vstack(all_pts)
    mins = stacked.min(axis=0)
    maxs = stacked.max(axis=0)
    limits = ((mins[0] - 1, maxs[0] + 1), (mins[1] - 1, maxs[1] + 1), (min(mins[2], -1), maxs[2] + 1))

    fig = plt.figure(figsize=(14.5, 6.8), dpi=150)
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")

    n_pred = sum(len(v) for v in pred_meshes.values())
    n_ref = sum(len(v) for v in ref_meshes.values())
    _plot_meshes_on_ax3d(ax1, pred_meshes, f"我方自动生成 v0.1（{n_pred} 件：墙 + 简易板）", limits)
    _plot_meshes_on_ax3d(ax2, ref_meshes, f"参考模型 reference.ifc（{n_ref} 件：全部 8 类）", limits)

    fig.suptitle(f"{case_label} 三维模型同视角对照（单位：米，生成端未读取参考模型）", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.savefig(str(out_png), dpi=150)
    plt.close(fig)


def _render_wall_diff_topview(pred_pts: np.ndarray, ref_pts: np.ndarray, hit_mask: np.ndarray, stats: dict, out_png: Path) -> None:
    """图 3：墙体 50 mm 命中俯视诊断图（灰=参考墙，绿=命中≤50 mm，红=偏位/多建>50 mm）。"""
    if stats.get("precision") is None or stats.get("recall") is None or stats.get("f1") is None:
        return
    fig, ax = plt.subplots(figsize=(9.5, 10.0), dpi=150)
    if len(ref_pts) > 0:
        ax.scatter(ref_pts[:, 0], ref_pts[:, 1], s=1.2, c="#CBD5E1", label="参考墙采样点 (ref)", zorder=1)
    if len(pred_pts) > 0:
        hit = pred_pts[hit_mask]
        miss = pred_pts[~hit_mask]
        if len(hit) > 0:
            ax.scatter(hit[:, 0], hit[:, 1], s=2.2, c="#16A34A", alpha=0.75, label=f"命中 ≤50 mm ({len(hit)})", zorder=2)
        if len(miss) > 0:
            ax.scatter(miss[:, 0], miss[:, 1], s=2.8, c="#DC2626", alpha=0.80, label=f"超差/多建 >50 mm ({len(miss)})", zorder=3)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("全局 X (mm)")
    ax.set_ylabel("全局 Y (mm)")
    ax.set_title(
        f"墙体 50 mm 俯视诊断  |  精确率 P={stats['precision']*100:.1f}%  召回率 R={stats['recall']*100:.1f}%  F1={stats['f1']*100:.1f}%",
        fontsize=11.5, fontweight="bold",
    )
    if len(ref_pts) > 0 or len(pred_pts) > 0:
        ax.legend(loc="upper right", fontsize=8.8, markerscale=3.5, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(str(out_png), dpi=150)
    plt.close(fig)


def compare_v01(
    pred_ifc: str | Path,
    ref_ifc: str | Path,
    work_dir: str | Path,
    case_id: str | None = None,
) -> dict:
    _configure_cjk_font()
    pred_raw = Path(pred_ifc).resolve()
    ref_path = Path(ref_ifc).resolve()
    wdir = Path(work_dir).resolve()
    if pred_raw.is_dir():
        if case_id:
            pred_path = resolve_latest_case_ifc(pred_raw, case_id=case_id)
        else:
            try:
                pred_path = resolve_latest_case_ifc(pred_raw, case_id=None)
            except FileNotFoundError:
                inferred_cid = wdir.name or ref_path.parent.name
                pred_path = resolve_latest_case_ifc(pred_raw, case_id=inferred_cid)
    else:
        pred_path = pred_raw

    conv_meta = read_conversion_metadata(pred_path.parent, ifc_path=pred_path)
    vis_dir = wdir / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)

    pred_bundle = _extract_ifc_eval_bundle(pred_path)
    ref_bundle = _extract_ifc_eval_bundle(ref_path)
    pred_meshes = pred_bundle["meshes_by_cat"]
    ref_meshes = ref_bundle["meshes_by_cat"]
    pred_logical_meshes = pred_bundle["logical_meshes_by_cat"]
    ref_logical_meshes = ref_bundle["logical_meshes_by_cat"]

    per_cat: dict[str, dict] = {}
    instance_categories: dict[str, dict] = {}
    pred_union_meshes: dict[str, trimesh.Trimesh | None] = {}
    ref_union_meshes: dict[str, trimesh.Trimesh | None] = {}
    pred_union_indices: dict[str, dict | None] = {}
    ref_union_indices: dict[str, dict | None] = {}
    f1_scores = []
    instance_f1_scores = []
    wall_pack = None

    for cat in ALL_CATS:
        p_mesh = trimesh.util.concatenate(pred_meshes[cat]) if pred_meshes[cat] else None
        r_mesh = trimesh.util.concatenate(ref_meshes[cat]) if ref_meshes[cat] else None
        p_idx = _build_mesh_strtree(p_mesh)
        r_idx = _build_mesh_strtree(r_mesh)
        pred_union_meshes[cat] = p_mesh
        ref_union_meshes[cat] = r_mesh
        pred_union_indices[cat] = p_idx
        ref_union_indices[cat] = r_idx

        st, p_pts, r_pts, hit_mask = _compute_prf1(
            p_mesh,
            r_mesh,
            tol_mm=50.0,
            n_query=6000,
            pred_index=p_idx,
            ref_index=r_idx,
        )
        st["label_cn"] = CAT_LABELS_CN[cat]
        st["pred_count"] = len(pred_meshes[cat])
        st["ref_count"] = len(ref_meshes[cat])
        st["logical_pred_count"] = len(pred_logical_meshes[cat])
        st["logical_ref_count"] = len(ref_logical_meshes[cat])
        per_cat[cat] = st

        inst_st = compute_instance_matching_50mm(
            pred_logical_meshes[cat],
            ref_logical_meshes[cat],
            tol_mm=50.0,
            match_f1_thresh=0.5,
        )
        instance_categories[cat] = inst_st

        if st["involved"]:
            f1_scores.append(st["f1"])
            instance_f1_scores.append(inst_st["instance_f1"])
        if cat == "wall":
            wall_pack = (p_pts, r_pts, hit_mask, st)

    approx_score = round(100.0 * float(np.mean(f1_scores)), 2) if f1_scores else 0.0
    instance_approx_score = round(100.0 * float(np.mean(instance_f1_scores)), 2) if instance_f1_scores else 0.0
    coverage_categories, coverage_score_100 = _compute_coverage_categories(
        pred_logical_meshes,
        ref_logical_meshes,
        pred_union_indices,
        ref_union_indices,
        tol_mm=50.0,
        cov_thresh=0.70,
    )
    aw_cov_f1s = [
        float(v["area_weighted_coverage_f1"])
        for v in coverage_categories.values()
        if v.get("involved") and v.get("area_weighted_coverage_f1") is not None
    ]
    area_weighted_coverage_score_100 = round(100.0 * float(np.mean(aw_cov_f1s)), 2) if aw_cov_f1s else 0.0
    official_aligned = _compute_official_aligned(
        per_cat,
        pred_logical_meshes,
        ref_logical_meshes,
        pred_union_meshes,
        ref_union_meshes,
        pred_union_indices,
        ref_union_indices,
    )
    bim_edit_3axis = _compute_bim_edit_3axis(pred_bundle, ref_bundle, per_cat, approx_score)
    per_storey_f1 = _compute_per_storey_f1(pred_bundle, ref_bundle, tol_mm=50.0)

    # 生成 3 张直观对照图
    case_label = pred_path.stem
    p1 = vis_dir / "01_f1_plan_overlay.png"
    p2 = vis_dir / "02_3d_side_by_side.png"
    p3 = vis_dir / "03_wall_diff_topview.png"
    _render_f1_plan_overlay(wdir, p1, case_label)
    _render_3d_side_by_side(pred_meshes, ref_meshes, p2, case_label)
    if wall_pack is not None and wall_pack[3].get("involved"):
        _render_wall_diff_topview(*wall_pack, p3)

    report = {
        "note": "本报告采用全三角面 STRtree 精确 50 mm 双向表面距离诊断，同时输出拆分无关覆盖率与官方口径诊断，仅用于开发期比较版本与定位误差。",
        "eval_generated_at": now_local_iso(),
        "pred_run_id": conv_meta["run_id"],
        "pred_generated_at": conv_meta["generated_at"],
        "pred_generated_at_source": conv_meta["generated_at_source"],
        "pred_ifc_mtime": conv_meta["ifc_mtime"],
        "pred_ifc": str(pred_path),
        "ref_ifc": str(ref_path),
        "approx_total_score_100": approx_score,
        "involved_categories": len(f1_scores),
        "categories": per_cat,
        "instance_approx_score_100": instance_approx_score,
        "instance_categories": instance_categories,
        "coverage_score_100": coverage_score_100,
        "area_weighted_coverage_score_100": area_weighted_coverage_score_100,
        "coverage_categories": coverage_categories,
        "official_aligned": official_aligned,
        "bim_edit_3axis": bim_edit_3axis,
        "per_storey_f1": per_storey_f1,
        "visuals": [str(p1), str(p2), str(p3)],
    }
    (wdir / "eval_v01_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="独立对照可视化与 50 mm 本地近似诊断（与生成端物理隔离）")
    parser.add_argument("--pred-ifc", required=True, help="预测 IFC 文件路径，或包含最新批次的根目录")
    parser.add_argument("--ref-ifc", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--case-id", default=None, help="可选：当 --pred-ifc 传入批次根目录时用于解析题号最新 IFC")
    args = parser.parse_args()
    rep = compare_v01(args.pred_ifc, args.ref_ifc, args.work_dir, case_id=args.case_id)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
