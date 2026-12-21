# -*- coding: utf-8 -*-
"""
IFC 独立几何回读校验模块（阶段四任务 20 核心）。

原则：绝不能只看导出参数认为“肯定建对了”，必须重新用 ifcopenshell.open 打开磁盘上的
实际 .ifc 文件，再用 ifcopenshell.geom 离散为三角网格，反算全局坐标、包围盒与体积。
注意：ifcopenshell.geom 返回的顶点坐标单位固定为米（m），本模块统一乘以 1000.0 转回毫米。
"""

from __future__ import annotations

from pathlib import Path

import ifcopenshell
import ifcopenshell.geom
import numpy as np
import trimesh


def verify_ifc_independent(ifc_path: str | Path, expected_count: int | None = None) -> dict:
    """
    独立重开磁盘 IFC 文件并离散化全部建筑构件，核验有效实体数、包围盒（毫米）与总体积（m³）。
    """
    path = Path(ifc_path).resolve()
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"IFC 文件不存在或为空：{path}")

    f = ifcopenshell.open(str(path))
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)

    elements_summary = []
    failed_elements = []
    all_mins = []
    all_maxs = []
    total_volume_m3 = 0.0
    class_counts: dict[str, int] = {}

    for ent in f.by_type("IfcBuildingElement"):
        cls = ent.is_a()
        try:
            shape = ifcopenshell.geom.create_shape(settings, ent)
            verts_m = np.array(shape.geometry.verts, dtype=float).reshape(-1, 3)
            faces = np.array(shape.geometry.faces, dtype=int).reshape(-1, 3)
            if len(verts_m) == 0 or len(faces) == 0:
                failed_elements.append({"name": ent.Name, "class": cls, "reason": "空网格"})
                continue
            verts_mm = verts_m * 1000.0
            vmin = verts_mm.min(axis=0)
            vmax = verts_mm.max(axis=0)
            all_mins.append(vmin)
            all_maxs.append(vmax)

            mesh = trimesh.Trimesh(vertices=verts_m, faces=faces, process=False)
            vol_m3 = abs(float(mesh.volume)) if mesh.is_watertight else 0.0
            total_volume_m3 += vol_m3
            class_counts[cls] = class_counts.get(cls, 0) + 1
            elements_summary.append({
                "name": ent.Name,
                "class": cls,
                "bbox_min_mm": [round(float(x), 2) for x in vmin],
                "bbox_max_mm": [round(float(x), 2) for x in vmax],
                "watertight": bool(mesh.is_watertight),
                "volume_m3": round(vol_m3, 6),
            })
        except Exception as exc:
            failed_elements.append({"name": ent.Name, "class": cls, "reason": str(exc)})

    global_min = np.min(np.vstack(all_mins), axis=0).tolist() if all_mins else None
    global_max = np.max(np.vstack(all_maxs), axis=0).tolist() if all_maxs else None
    count_ok = True if expected_count is None else (len(elements_summary) == expected_count)

    return {
        "ifc_path": str(path),
        "schema": f.schema,
        "valid_element_count": len(elements_summary),
        "failed_element_count": len(failed_elements),
        "count_matches_expected": count_ok,
        "class_counts": class_counts,
        "global_bbox_min_mm": [round(x, 2) for x in global_min] if global_min else None,
        "global_bbox_max_mm": [round(x, 2) for x in global_max] if global_max else None,
        "total_watertight_volume_m3": round(total_volume_m3, 4),
        "failed_elements": failed_elements,
        "sample_elements": elements_summary[:5],
    }
