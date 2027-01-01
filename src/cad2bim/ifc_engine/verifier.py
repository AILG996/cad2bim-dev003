# -*- coding: utf-8 -*-
"""
IFC 独立几何回读校验模块（阶段四任务 20 核心）。

原则：绝不能只看导出参数认为“肯定建对了”，必须重新用 ifcopenshell.open 打开磁盘上的
实际 .ifc 文件，再用 ifcopenshell.geom 离散为三角网格，反算全局坐标、包围盒与体积。
注意：ifcopenshell.geom 返回的顶点坐标单位固定为米（m），本模块统一乘以 1000.0 转回毫米。
"""

from __future__ import annotations

import os
from pathlib import Path

import ifcopenshell
import ifcopenshell.geom
import numpy as np


def _mesh_watertight_and_volume_m3(verts_m: np.ndarray, faces: np.ndarray) -> tuple[bool, float]:
    """用纯 NumPy 校核三角网格边流形水密性并计算有符号四面体闭合体积（m³）。

    注：OpenCASCADE 对 `IfcRelVoidsElement` 布尔扣洞离散化时可能在同一几何点（0.001 mm 内）
    产生跨面重影顶点，先按 `1e-6 m`（0.001 mm）合并严格重合顶点再做严格边流形计数（绝不补真缝）。
    """
    n_v = int(len(verts_m))
    if n_v < 4 or len(faces) < 4:
        return False, 0.0

    # 合并严格重合顶点（0.001 mm = 1e-6 m），不修补任何真实开口或裂缝
    q = np.ascontiguousarray(np.round(verts_m * 1e6).astype(np.int64))
    q_view = q.view(np.dtype((np.void, q.dtype.itemsize * 3))).ravel()
    _, inv = np.unique(q_view, return_inverse=True)
    tri_q = inv[faces]
    valid_tri = (
        (tri_q[:, 0] != tri_q[:, 1])
        & (tri_q[:, 1] != tri_q[:, 2])
        & (tri_q[:, 2] != tri_q[:, 0])
    )
    tri_q = tri_q[valid_tri]
    if len(tri_q) < 4:
        return False, 0.0

    n_u = int(inv.max()) + 1
    edges = np.vstack([tri_q[:, [0, 1]], tri_q[:, [1, 2]], tri_q[:, [2, 0]]])
    edges_sorted = np.sort(edges, axis=1)

    if n_u < (1 << 30):
        keys = edges_sorted[:, 0].astype(np.int64) * n_u + edges_sorted[:, 1].astype(np.int64)
        _, counts = np.unique(keys, return_counts=True)
    else:
        _, counts = np.unique(edges_sorted, axis=0, return_counts=True)

    is_watertight = bool(len(counts) > 0 and np.all(counts == 2))
    if not is_watertight:
        return False, 0.0

    tris = verts_m[faces]
    vol_m3 = abs(float(np.sum(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2]))) / 6.0))
    return True, vol_m3


def _summarize_element_mesh(
    ent,
    verts_m: np.ndarray,
    faces: np.ndarray,
) -> tuple[dict, np.ndarray, np.ndarray, float]:
    verts_mm = verts_m * 1000.0
    vmin = verts_mm.min(axis=0)
    vmax = verts_mm.max(axis=0)
    is_wt, vol_m3 = _mesh_watertight_and_volume_m3(verts_m, faces)
    entry = {
        "name": ent.Name,
        "class": ent.is_a(),
        "bbox_min_mm": [round(float(x), 2) for x in vmin],
        "bbox_max_mm": [round(float(x), 2) for x in vmax],
        "watertight": bool(is_wt),
        "volume_m3": round(vol_m3, 6),
    }
    return entry, vmin, vmax, vol_m3


def _is_aggregate_container(ent) -> bool:
    """判定是否为无自身几何但通过 IfcRelAggregates 聚合了子构件的 IFC4 聚合容器（如 IfcCurtainWall / IfcStair）。"""
    if getattr(ent, "Representation", None) is not None:
        return False
    decomposed = getattr(ent, "IsDecomposedBy", None) or ()
    for rel in decomposed:
        if rel.is_a("IfcRelAggregates") and getattr(rel, "RelatedObjects", None):
            return True
    return False


def verify_ifc_independent(
    ifc_path: str | Path,
    expected_count: int | None = None,
    num_threads: int | None = None,
) -> dict:
    """
    独立重开磁盘 IFC 文件并离散化全部建筑构件，核验有效实体数、包围盒（毫米）与总体积（m³）。

    使用 IfcOpenShell C++ 多线程 geometry iterator 加速离散化；对 iterator 未产出的构件
    自动回退逐件 `create_shape`，确保错误明细与历史口径完全一致。
    无自身 Representation 但具有非空 `IsDecomposedBy`（`IfcRelAggregates`）的聚合容器
    单独计入 `aggregate_container_count`，不视为几何缺失失败件。
    """
    path = Path(ifc_path).resolve()
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"IFC 文件不存在或为空：{path}")

    f = ifcopenshell.open(str(path))
    elems = f.by_type("IfcBuildingElement")
    if not elems:
        count_ok = True if expected_count is None else (expected_count == 0)
        return {
            "ifc_path": str(path),
            "schema": f.schema,
            "valid_element_count": 0,
            "geometric_element_count": 0,
            "aggregate_container_count": 0,
            "failed_element_count": 0,
            "count_matches_expected": count_ok,
            "class_counts": {},
            "global_bbox_min_mm": None,
            "global_bbox_max_mm": None,
            "total_watertight_volume_m3": 0.0,
            "failed_elements": [],
            "sample_elements": [],
        }

    agg_containers = [ent for ent in elems if _is_aggregate_container(ent)]
    geom_elems = [ent for ent in elems if not _is_aggregate_container(ent)]

    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)

    elem_by_id = {ent.id(): ent for ent in geom_elems}
    order_map = {ent.id(): idx for idx, ent in enumerate(geom_elems)}
    seen_ids: set[int] = set()

    indexed_summaries: list[tuple[int, dict]] = []
    failed_elements: list[dict] = []
    all_mins: list[np.ndarray] = []
    all_maxs: list[np.ndarray] = []
    total_volume_m3 = 0.0
    class_counts: dict[str, int] = {}

    for ent in agg_containers:
        cls = ent.is_a()
        class_counts[cls] = class_counts.get(cls, 0) + 1

    if geom_elems:
        threads = num_threads if num_threads is not None else max(1, min(os.cpu_count() or 4, 8))
        try:
            it = ifcopenshell.geom.iterator(settings, f, threads, include=geom_elems)
            if it.initialize():
                while True:
                    shape = it.get()
                    sid = int(shape.id)
                    ent = elem_by_id.get(sid)
                    if ent is not None and sid not in seen_ids:
                        seen_ids.add(sid)
                        cls = ent.is_a()
                        try:
                            verts_m = np.asarray(shape.geometry.verts, dtype=float).reshape(-1, 3)
                            faces = np.asarray(shape.geometry.faces, dtype=int).reshape(-1, 3)
                            if len(verts_m) == 0 or len(faces) == 0:
                                failed_elements.append({"name": ent.Name, "class": cls, "reason": "空网格"})
                            else:
                                entry, vmin, vmax, vol_m3 = _summarize_element_mesh(ent, verts_m, faces)
                                all_mins.append(vmin)
                                all_maxs.append(vmax)
                                total_volume_m3 += vol_m3
                                class_counts[cls] = class_counts.get(cls, 0) + 1
                                indexed_summaries.append((order_map[sid], entry))
                        except Exception as exc:
                            failed_elements.append({"name": ent.Name, "class": cls, "reason": str(exc)})
                    if not it.next():
                        break
        except Exception:
            # 多线程迭代器异常时自动回退至逐件 create_shape
            pass

        for ent in geom_elems:
            sid = ent.id()
            if sid in seen_ids:
                continue
            cls = ent.is_a()
            try:
                shape = ifcopenshell.geom.create_shape(settings, ent)
                verts_m = np.asarray(shape.geometry.verts, dtype=float).reshape(-1, 3)
                faces = np.asarray(shape.geometry.faces, dtype=int).reshape(-1, 3)
                if len(verts_m) == 0 or len(faces) == 0:
                    failed_elements.append({"name": ent.Name, "class": cls, "reason": "空网格"})
                    continue
                entry, vmin, vmax, vol_m3 = _summarize_element_mesh(ent, verts_m, faces)
                all_mins.append(vmin)
                all_maxs.append(vmax)
                total_volume_m3 += vol_m3
                class_counts[cls] = class_counts.get(cls, 0) + 1
                indexed_summaries.append((order_map[sid], entry))
            except Exception as exc:
                failed_elements.append({"name": ent.Name, "class": cls, "reason": str(exc)})

    indexed_summaries.sort(key=lambda item: item[0])
    elements_summary = [item[1] for item in indexed_summaries]

    global_min = np.min(np.vstack(all_mins), axis=0).tolist() if all_mins else None
    global_max = np.max(np.vstack(all_maxs), axis=0).tolist() if all_maxs else None
    geometric_count = len(elements_summary)
    aggregate_count = len(agg_containers)
    valid_total = geometric_count + aggregate_count
    count_ok = True if expected_count is None else (valid_total == expected_count)

    return {
        "ifc_path": str(path),
        "schema": f.schema,
        "valid_element_count": valid_total,
        "geometric_element_count": geometric_count,
        "aggregate_container_count": aggregate_count,
        "failed_element_count": len(failed_elements),
        "count_matches_expected": count_ok,
        "class_counts": class_counts,
        "global_bbox_min_mm": [round(x, 2) for x in global_min] if global_min else None,
        "global_bbox_max_mm": [round(x, 2) for x in global_max] if global_max else None,
        "total_watertight_volume_m3": round(total_volume_m3, 4),
        "failed_elements": failed_elements,
        "sample_elements": elements_summary[:5],
    }
