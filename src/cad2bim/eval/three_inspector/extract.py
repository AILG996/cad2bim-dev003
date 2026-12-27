# -*- coding: utf-8 -*-
"""
从转换后的 IFC 与可选 reference.ifc 提取精细化三角网、精确毫米尺寸、材质子角色与逐件尺寸对比表，
并使用本地 Three.js r180 + esbuild 打包为完全离线的单文件交互检视 HTML，同时支持批量五题统一门户
（`three_inspector_index.html` 与父目录 `LATEST_3D_INSPECTOR.html`）以及自动锁定时间最新的转换批次。

合规边界：本模块严格位于 `cad2bim.eval`，绝不被任何建模生成主流程导入。
"""

from __future__ import annotations

import base64
from collections import Counter
import html as html_lib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any

import ifcopenshell
import ifcopenshell.geom
from ifcopenshell.util.element import get_container
from ifcopenshell.util.unit import calculate_unit_scale
import numpy as np
from shapely import box as shapely_box
from shapely.geometry import MultiPoint
from shapely.strtree import STRtree

from cad2bim.pipeline.run_registry import (
    list_run_dirs,
    now_local_iso,
    read_conversion_metadata,
    resolve_latest_run_dir,
    write_json_atomic,
)

DEFAULT_THREE_DIRS = (
    Path(os.environ["THREE_BUILD"]) if os.environ.get("THREE_BUILD") else None,
    Path(tempfile.gettempdir()) / "dev003-three-r180",
)

FALLBACK_NODE_EXE = Path(r"C:\Users\lenovo\Tools\nodejs\node.exe")

CAT_LABELS = {
    "wall": "墙",
    "column": "柱",
    "beam": "梁",
    "slab": "板",
    "foundation": "基础",
    "roof": "屋面",
    "door": "门",
    "window": "窗/幕墙",
    "stair": "楼梯",
    "railing": "栏杆",
}

CAT_ORDER = ["wall", "column", "beam", "slab", "foundation", "roof", "door", "window", "stair", "railing"]

EVAL_CATS = ["wall", "slab", "column", "beam", "door", "window", "stair", "railing"]
EVAL_CAT_SHORT = {
    "wall": "墙",
    "slab": "板/基/屋",
    "column": "柱",
    "beam": "梁",
    "door": "门",
    "window": "窗/幕墙",
    "stair": "楼梯",
    "railing": "栏杆",
}

# 对比归桶：与官方规则一致，基础/屋面/楼板均归入 slab 族进行跨类匹配与覆盖判定
_MATCH_GROUP = {
    "foundation": "slab",
    "roof": "slab",
}

_CN_FLOOR = {
    "首": 1, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}


def _find_node_executable() -> str:
    """稳健定位 node 可执行文件：NODE_EXE -> PATH(node) -> 本地预装路径。"""
    env_node = os.environ.get("NODE_EXE", "").strip()
    if env_node:
        p = Path(env_node)
        if p.is_file():
            return str(p)
        resolved = shutil.which(env_node)
        if resolved:
            return resolved
    which_node = shutil.which("node")
    if which_node:
        return which_node
    if FALLBACK_NODE_EXE.is_file():
        return str(FALLBACK_NODE_EXE)
    raise FileNotFoundError(
        "未找到 node 可执行文件（已检查 NODE_EXE、PATH 及 C:\\Users\\lenovo\\Tools\\nodejs\\node.exe）。"
    )


def _find_three_build_dir(explicit: Path | None) -> Path:
    cands = ([explicit] if explicit else []) + [p for p in DEFAULT_THREE_DIRS if p is not None]
    for d in cands:
        if d and (d / "node_modules" / "three" / "package.json").is_file() and (d / "node_modules" / "esbuild").is_dir():
            return d.resolve()
    raise FileNotFoundError(
        "未找到本地 Three.js + esbuild 构建目录（需含 node_modules/three 与 node_modules/esbuild）。"
        "请设置 THREE_BUILD 或通过 --three-dir 指定。"
    )


def _bundle_viewer_js(three_dir: Path) -> tuple[str, str]:
    """用本地 esbuild 将 viewer.js 与 Three.js r180 打包为离线单文件 IIFE，返回 (code_js, license_txt)。"""
    here = Path(__file__).resolve().parent
    modules = three_dir / "node_modules"
    node_exe = _find_node_executable()
    esbuild_bin = modules / "esbuild" / "bin" / "esbuild"
    if not esbuild_bin.is_file():
        raise FileNotFoundError(f"未找到 esbuild 入口：{esbuild_bin}")

    with tempfile.TemporaryDirectory(prefix="cad2bim-inspector-") as tmp:
        bundle_path = Path(tmp) / "inspector.min.js"
        subprocess.run(
            [
                node_exe,
                str(esbuild_bin),
                str(here / "viewer.js"),
                "--bundle",
                "--minify",
                "--format=iife",
                "--legal-comments=none",
                "--outfile=" + str(bundle_path),
            ],
            env=dict(os.environ, NODE_PATH=str(modules)),
            check=True,
        )
        code_js = bundle_path.read_text(encoding="utf-8")

    license_path = modules / "three" / "LICENSE"
    license_txt = license_path.read_text(encoding="utf-8") if license_path.is_file() else "MIT License (Three.js)"
    return code_js, license_txt


def _safe_read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else None
    except Exception:
        return None


def _normalize_storey(
    container_name: str | None,
    elev_mm: float | None,
    cat: str,
    z_min_mm: float,
    z_max_mm: float,
    canonical_storeys: list[tuple[str, float]] | None = None,
) -> str:
    raw = str(container_name or "").strip()
    up = raw.upper()
    z_mid = 0.5 * (z_min_mm + z_max_mm)

    if cat == "foundation" or any(k in up for k in ("BASE", "FOUND", "RAFT")) or any(k in raw for k in ("基础", "筏板", "地下室")):
        return "BASE"
    if cat == "roof" or up in ("RF", "ROOF") or "屋面" in raw or "屋顶" in raw:
        return "RF"
    if "ATTIC" in up or "闷顶" in raw:
        return "ATTIC"

    m_f = re.fullmatch(r"F(\d+)", up)
    if m_f:
        return f"F{int(m_f.group(1))}"
    m_f2 = re.fullmatch(r"(\d+)\s*F", up)
    if m_f2:
        return f"F{int(m_f2.group(1))}"
    m_b = re.fullmatch(r"B(\d+)", up)
    if m_b:
        return f"B{int(m_b.group(1))}"
    m_cn = re.search(r"([首一二三四五六七八九十\d]+)\s*层", raw)
    if m_cn:
        tok = m_cn.group(1)
        if tok in _CN_FLOOR:
            return f"F{_CN_FLOOR[tok]}"
        if tok.isdigit():
            return f"F{int(tok)}"

    if canonical_storeys:
        ref_z = elev_mm if elev_mm is not None else z_mid
        best_sid, best_d = canonical_storeys[0][0], float("inf")
        for sid, sz in canonical_storeys:
            d = abs(sz - ref_z)
            if d < best_d:
                best_d = d
                best_sid = sid
        return best_sid

    return raw or "UNK"


def _classify_entity(ent) -> tuple[str | None, str]:
    """返回 (category, subrole)。subrole 用于精细材质区分（glass / mullion / frame / wood / default）。"""
    tag = ent.is_a()
    predef = str(getattr(ent, "PredefinedType", "") or "").upper()
    name_low = str(getattr(ent, "Name", "") or "").lower()

    if ent.is_a("IfcWall"):
        if "pp-" in name_low or "parapet" in name_low or "女儿墙" in name_low:
            return "wall", "parapet"
        if "-ln" in name_low or "lintel" in name_low or "过梁" in name_low:
            return "wall", "lintel"
        if "-sl" in name_low or "sill" in name_low or "窗下" in name_low:
            return "wall", "sill"
        return "wall", "default"

    if tag == "IfcColumn":
        return "column", "default"
    if tag == "IfcBeam":
        return "beam", "default"
    if tag == "IfcFooting":
        return "foundation", "default"
    if tag == "IfcRoof":
        return "roof", "default"
    if tag == "IfcDoor":
        return "door", "wood"
    if tag == "IfcWindow":
        return "window", "glass"
    if tag == "IfcRailing":
        if "玻璃" in name_low or "glass" in name_low:
            return "railing", "glass_rail"
        return "railing", "metal"
    if tag == "IfcStairFlight":
        return "stair", "flight"
    if tag == "IfcStair":
        return "stair", "default"
    if tag == "IfcSlab":
        parents = [
            d.RelatingObject
            for d in (getattr(ent, "Decomposes", None) or [])
            if getattr(d, "RelatingObject", None) is not None
        ]
        if any(p.is_a("IfcRoof") for p in parents):
            return "roof", "default"
        if any(p.is_a("IfcStair") for p in parents):
            return "stair", "landing"
        if predef == "ROOF" or "roof" in name_low or "屋面" in name_low or "屋顶" in name_low:
            return "roof", "default"
        if predef == "LANDING" or "landing" in name_low or "平台" in name_low:
            return "stair", "landing"
        if predef == "BASESLAB" or "raft" in name_low or "基础" in name_low or "筏" in name_low:
            return "foundation", "default"
        return "slab", "default"
    if tag == "IfcCurtainWall":
        return "window", "glass"
    if tag in ("IfcPlate", "IfcMember"):
        parents = [d.RelatingObject for d in (getattr(ent, "Decomposes", None) or [])]
        if any(p.is_a("IfcCurtainWall") for p in parents) or "curtain" in name_low or "cw" in name_low:
            if tag == "IfcMember":
                return "window", "mullion"
            return "window", "glass"
        if tag == "IfcPlate" and ("玻璃" in name_low or "glass" in name_low or "panel" in name_low):
            return "window", "glass"
    if tag == "IfcBuildingElementPart":
        parents = [d.RelatingObject for d in (getattr(ent, "Decomposes", None) or [])]
        for p in parents:
            p_cat, p_sub = _classify_entity(p)
            if p_cat:
                return p_cat, p_sub
    return None, "default"


def _mesh_metrics(verts_mm: np.ndarray, faces: np.ndarray) -> tuple[float, float, bool]:
    """计算三角网表面积 (m²)、带符号闭合体积 (m³) 与近似闭合判定（向量化一维边键加速）。"""
    if len(faces) == 0 or len(verts_mm) == 0:
        return 0.0, 0.0, False
    if not np.isfinite(verts_mm).all():
        return 0.0, 0.0, False
    v0 = verts_mm[faces[:, 0]]
    v1 = verts_mm[faces[:, 1]]
    v2 = verts_mm[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    area_m2 = 0.5 * float(np.linalg.norm(cross, axis=1).sum()) / 1e6
    vol_m3 = abs(float(np.einsum("ij,ij->i", v0, cross).sum()) / 6.0) / 1e9

    if len(faces) < 4 or vol_m3 <= 1e-9:
        return round(area_m2, 4), round(vol_m3, 6), False

    try:
        # 通过 1D 结构体视图去重顶点（量化至 0.1 mm 以合并数值接缝）与 1D 边键计数判定水密性
        q = np.ascontiguousarray(np.round(verts_mm * 10.0).astype(np.int64))
        q_view = q.view(np.dtype((np.void, q.dtype.itemsize * 3))).ravel()
        _, inv = np.unique(q_view, return_inverse=True)
        tri_q = inv[faces]
        valid_tri = (tri_q[:, 0] != tri_q[:, 1]) & (tri_q[:, 1] != tri_q[:, 2]) & (tri_q[:, 2] != tri_q[:, 0])
        tri_q = tri_q[valid_tri]
        if len(tri_q) < 4:
            return round(area_m2, 4), round(vol_m3, 6), False
        e0 = np.sort(tri_q[:, [0, 1]], axis=1)
        e1 = np.sort(tri_q[:, [1, 2]], axis=1)
        e2 = np.sort(tri_q[:, [2, 0]], axis=1)
        edges = np.vstack([e0, e1, e2]).astype(np.int64, copy=False)
        stride = int(inv.max()) + 1
        edge_keys = edges[:, 0] * stride + edges[:, 1]
        _, counts = np.unique(edge_keys, return_counts=True)
        watertight = bool(np.all(counts == 2)) and vol_m3 > 1e-6
    except Exception:
        watertight = False
    return round(area_m2, 4), round(vol_m3, 6), watertight


def _oriented_plan_dims(verts_mm: np.ndarray) -> tuple[float, float, float, float]:
    """用 XY 凸包最小外接矩形计算构件真实长/宽/高 (mm) 与旋转角 (°)，避免斜墙/斜梁尺寸虚大。"""
    if len(verts_mm) == 0 or not np.isfinite(verts_mm).all():
        return 0.0, 0.0, 0.0, 0.0
    z_min = float(verts_mm[:, 2].min())
    z_max = float(verts_mm[:, 2].max())
    hei = max(0.0, z_max - z_min)
    dx = max(0.0, float(verts_mm[:, 0].max() - verts_mm[:, 0].min()))
    dy = max(0.0, float(verts_mm[:, 1].max() - verts_mm[:, 1].min()))
    if len(verts_mm) < 3 or dx < 1e-3 or dy < 1e-3:
        return round(max(dx, dy), 1), round(min(dx, dy), 1), round(hei, 1), 0.0
    try:
        xy_q = np.ascontiguousarray(np.round(verts_mm[:, :2] * 10.0).astype(np.int64))
        xy_view = xy_q.view(np.dtype((np.void, xy_q.dtype.itemsize * 2))).ravel()
        _, uniq_idx = np.unique(xy_view, return_index=True)
        if len(uniq_idx) < 3:
            return round(max(dx, dy), 1), round(min(dx, dy), 1), round(hei, 1), 0.0
        xy_unique = xy_q[uniq_idx].astype(np.float64) * 0.1
        mrr = MultiPoint(xy_unique).minimum_rotated_rectangle
        if mrr.geom_type != "Polygon":
            return round(max(dx, dy), 1), round(min(dx, dy), 1), round(hei, 1), 0.0
        coords = list(mrr.exterior.coords)[:4]
        if len(coords) < 4:
            return round(max(dx, dy), 1), round(min(dx, dy), 1), round(hei, 1), 0.0
        e0 = (coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
        e1 = (coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
        l0 = math.hypot(*e0)
        l1 = math.hypot(*e1)
        if l0 >= l1:
            length, width = l0, l1
            ang = math.degrees(math.atan2(e0[1], e0[0]))
        else:
            length, width = l1, l0
            ang = math.degrees(math.atan2(e1[1], e1[0]))
        # 归整角度到 (-90, 90]
        while ang > 90.0:
            ang -= 180.0
        while ang <= -90.0:
            ang += 180.0
        return round(length, 1), round(width, 1), round(hei, 1), round(ang, 1)
    except Exception:
        return round(max(dx, dy), 1), round(min(dx, dy), 1), round(hei, 1), 0.0


def _b64_f32(arr: np.ndarray) -> str:
    return base64.b64encode(np.asarray(arr, dtype="<f4").tobytes()).decode("ascii")


def _b64_u32(arr: np.ndarray) -> str:
    return base64.b64encode(np.asarray(arr, dtype="<u4").tobytes()).decode("ascii")


def _extract_ifc(
    ifc_path: Path,
    *,
    role: str,
    canonical_storeys: list[tuple[str, float]] | None = None,
) -> tuple[list[dict], list[tuple[str, float]]]:
    """用 IfcOpenShell 多线程 iterator 提取所有带几何的构件及精确尺寸信息。"""
    f = ifcopenshell.open(str(ifc_path))
    unit_scale = calculate_unit_scale(f)
    raw_storeys: list[tuple[str, float]] = []
    for st in f.by_type("IfcBuildingStorey"):
        if st.Elevation is not None:
            raw_storeys.append((str(st.Name or ""), float(st.Elevation) * unit_scale * 1000.0))

    candidates = []
    meta_by_id = {}
    for ent in f.by_type("IfcElement"):
        if not ent.Representation:
            continue
        cat, subrole = _classify_entity(ent)
        if not cat:
            continue
        container = get_container(ent)
        if container is None:
            # 聚合子构件从父对象继承楼层容器
            for rel in (getattr(ent, "Decomposes", None) or []):
                pc = get_container(rel.RelatingObject)
                if pc is not None:
                    container = pc
                    break
        st_name = str(container.Name) if container is not None else ""
        st_elev_mm = (
            float(container.Elevation) * unit_scale * 1000.0
            if container is not None and container.Elevation is not None
            else None
        )
        parent_name = ""
        parent_step_id: int | None = None
        parent_cls = ""
        for rel in (getattr(ent, "Decomposes", None) or []):
            if rel.RelatingObject is not None:
                parent_name = str(rel.RelatingObject.Name or rel.RelatingObject.is_a())
                parent_step_id = int(rel.RelatingObject.id())
                parent_cls = str(rel.RelatingObject.is_a())
                break
        candidates.append(ent)
        meta_by_id[ent.id()] = (ent, cat, subrole, st_name, st_elev_mm, parent_name, parent_step_id, parent_cls)

    if not candidates:
        return [], canonical_storeys or []

    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    threads = max(1, min(os.cpu_count() or 4, 8))

    extracted: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    try:
        it = ifcopenshell.geom.iterator(settings, f, threads, include=candidates)
        if it.initialize():
            while True:
                shape = it.get()
                verts_m = np.asarray(shape.geometry.verts, dtype=np.float64).reshape(-1, 3)
                faces = np.asarray(shape.geometry.faces, dtype=np.int64).reshape(-1, 3)
                if len(verts_m) > 0 and len(faces) > 0:
                    extracted[int(shape.id)] = (verts_m * 1000.0, faces)
                if not it.next():
                    break
    except Exception:
        pass

    # 对 iterator 漏过的构件逐件回退
    for ent in candidates:
        if ent.id() in extracted:
            continue
        try:
            shape = ifcopenshell.geom.create_shape(settings, ent)
            verts_m = np.asarray(shape.geometry.verts, dtype=np.float64).reshape(-1, 3)
            faces = np.asarray(shape.geometry.faces, dtype=np.int64).reshape(-1, 3)
            if len(verts_m) > 0 and len(faces) > 0:
                extracted[int(ent.id())] = (verts_m * 1000.0, faces)
        except Exception:
            continue

    # 若调用方未提供基准楼层表，先用本文件自己的楼层建立规范表
    local_canon = canonical_storeys
    if not local_canon:
        seen_s: dict[str, float] = {}
        for s_name, s_elev in sorted(raw_storeys, key=lambda kv: kv[1]):
            norm = _normalize_storey(s_name, s_elev, "slab", s_elev, s_elev, None)
            if norm not in seen_s and norm != "BASE":
                seen_s[norm] = s_elev
        local_canon = sorted(seen_s.items(), key=lambda kv: kv[1])

    records: list[dict] = []
    for ent_id, (verts_mm, faces) in extracted.items():
        ent, cat, subrole, st_name, st_elev_mm, parent_name, parent_step_id, parent_cls = meta_by_id[ent_id]
        vmin = verts_mm.min(axis=0)
        vmax = verts_mm.max(axis=0)
        vsize = vmax - vmin
        vctr = 0.5 * (vmin + vmax)
        dim_l, dim_w, dim_h, angle_deg = _oriented_plan_dims(verts_mm)
        area_m2, vol_m3, wt = _mesh_metrics(verts_mm, faces)
        storey = _normalize_storey(st_name, st_elev_mm, cat, float(vmin[2]), float(vmax[2]), local_canon)
        raw_name = str(ent.Name or f"#{ent_id}")
        rec_id = raw_name if role == "pred" else f"REF#{ent_id}"
        records.append({
            "id": rec_id,
            "name": raw_name,
            "step_id": int(ent_id),
            "guid": str(ent.GlobalId),
            "cls": ent.is_a(),
            "predef": str(getattr(ent, "PredefinedType", "") or ""),
            "cat": cat,
            "sub": subrole,
            "storey": storey,
            "raw_storey": st_name,
            "parent": parent_name,
            "parent_step_id": parent_step_id,
            "parent_cls": parent_cls,
            "min_mm": [round(float(x), 1) for x in vmin],
            "max_mm": [round(float(x), 1) for x in vmax],
            "size_mm": [round(float(x), 1) for x in vsize],
            "ctr_mm": [round(float(x), 1) for x in vctr],
            "dim_l": dim_l,
            "dim_w": dim_w,
            "dim_h": dim_h,
            "angle": angle_deg,
            "area_m2": area_m2,
            "vol_m3": vol_m3,
            "wt": wt,
            "tris": int(len(faces)),
            "_verts_mm": verts_mm,
            "_faces": faces,
        })

    return records, local_canon


def _aabb_iou(a_min, a_max, b_min, b_max) -> float:
    ix0 = max(a_min[0], b_min[0])
    iy0 = max(a_min[1], b_min[1])
    iz0 = max(a_min[2], b_min[2])
    ix1 = min(a_max[0], b_max[0])
    iy1 = min(a_max[1], b_max[1])
    iz1 = min(a_max[2], b_max[2])
    if ix1 <= ix0 or iy1 <= iy0 or iz1 <= iz0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0) * (iz1 - iz0)
    va = max(1.0, (a_max[0] - a_min[0]) * (a_max[1] - a_min[1]) * (a_max[2] - a_min[2]))
    vb = max(1.0, (b_max[0] - b_min[0]) * (b_max[1] - b_min[1]) * (b_max[2] - b_min[2]))
    return inter / max(1.0, va + vb - inter)


def _points_within_2d_mesh_xy(pts_xy: np.ndarray, verts_mm: np.ndarray, faces: np.ndarray, tol_xy: float) -> np.ndarray:
    """精确判定 2D 点是否落在构件实际三角网格 XY 投影（含容差 tol_xy）内，彻底防止非凸/开洞楼板与斜构件 AABB 洗白。"""
    n_p = len(pts_xy)
    if n_p == 0 or len(faces) == 0 or len(verts_mm) == 0:
        return np.zeros(n_p, dtype=bool)
    tris = verts_mm[faces][:, :, :2]  # (F, 3, 2)
    a = tris[:, 0, :]
    b = tris[:, 1, :]
    c = tris[:, 2, :]
    ab = b - a
    ac = c - a
    area2 = np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0])
    # 仅保留非退化 XY 投影面（跳过纯竖直侧面）
    keep = area2 > 1e-2
    if not np.any(keep):
        # 纯竖直薄片（如无厚玻璃面）：退化为精确线段 XY 距离判定
        segs_a = np.vstack([a, b, c])
        segs_b = np.vstack([b, c, a])
        se = segs_b - segs_a
        den = np.einsum("ij,ij->i", se, se)
        valid_s = den > 1e-6
        if not np.any(valid_s):
            return np.zeros(n_p, dtype=bool)
        sa = segs_a[valid_s]
        se = se[valid_s]
        den = den[valid_s]
        hit = np.zeros(n_p, dtype=bool)
        tol_sq = tol_xy * tol_xy
        for i in range(n_p):
            ap = pts_xy[i] - sa
            t = np.clip(np.einsum("ij,ij->i", ap, se) / den, 0.0, 1.0)[:, None]
            diff = ap - t * se
            d_sq = np.einsum("ij,ij->i", diff, diff)
            if float(np.min(d_sq)) <= tol_sq:
                hit[i] = True
        return hit

    a = a[keep]
    b = b[keep]
    c = c[keep]
    ab = ab[keep]
    ac = ac[keep]
    bc = c - b
    t_min = np.minimum(np.minimum(a, b), c) - tol_xy
    t_max = np.maximum(np.maximum(a, b), c) + tol_xy
    ab_den = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-9)
    bc_den = np.maximum(np.einsum("ij,ij->i", bc, bc), 1e-9)
    ac_den = np.maximum(np.einsum("ij,ij->i", ac, ac), 1e-9)
    tol_sq = tol_xy * tol_xy
    hit = np.zeros(n_p, dtype=bool)

    for i in range(n_p):
        px, py = float(pts_xy[i, 0]), float(pts_xy[i, 1])
        cand = (t_min[:, 0] <= px) & (px <= t_max[:, 0]) & (t_min[:, 1] <= py) & (py <= t_max[:, 1])
        if not np.any(cand):
            continue
        p = pts_xy[i]
        ac_c = ac[cand]
        ab_c = ab[cand]
        a_c = a[cand]
        b_c = b[cand]
        c_c = c[cand]
        bc_c = bc[cand]
        ap = p - a_c
        bp = p - b_c
        cp = p - c_c
        # 2D 叉积同号判定点在三角形内
        c1 = ab_c[:, 0] * ap[:, 1] - ab_c[:, 1] * ap[:, 0]
        c2 = bc_c[:, 0] * bp[:, 1] - bc_c[:, 1] * bp[:, 0]
        ca_c = a_c - c_c
        c3 = ca_c[:, 0] * cp[:, 1] - ca_c[:, 1] * cp[:, 0]
        in_tri = ((c1 >= -1e-6) & (c2 >= -1e-6) & (c3 >= -1e-6)) | ((c1 <= 1e-6) & (c2 <= 1e-6) & (c3 <= 1e-6))
        if np.any(in_tri):
            hit[i] = True
            continue
        # 否则查到三条 2D 边的精确最短距离 <= tol_xy
        t1 = np.clip(np.einsum("ij,ij->i", ap, ab_c) / ab_den[cand], 0.0, 1.0)[:, None]
        d1 = np.einsum("ij,ij->i", ap - t1 * ab_c, ap - t1 * ab_c)
        t2 = np.clip(np.einsum("ij,ij->i", bp, bc_c) / bc_den[cand], 0.0, 1.0)[:, None]
        d2 = np.einsum("ij,ij->i", bp - t2 * bc_c, bp - t2 * bc_c)
        t3 = np.clip(np.einsum("ij,ij->i", ap, ac_c) / ac_den[cand], 0.0, 1.0)[:, None]
        d3 = np.einsum("ij,ij->i", ap - t3 * ac_c, ap - t3 * ac_c)
        if float(np.min(np.minimum(d1, np.minimum(d2, d3)))) <= tol_sq:
            hit[i] = True
    return hit


def _record_sample_points_3d(rec: dict) -> np.ndarray:
    """为构件生成确定性 3D 采样点（非凸板/梯取真实三角面采样，斜向长构件用定向盒，轴对齐用 AABB），用于多对多联合覆盖判定。"""
    verts_mm = rec.get("_verts_mm")
    faces = rec.get("_faces")
    if (
        rec.get("cat") in ("slab", "roof", "foundation", "stair")
        and isinstance(verts_mm, np.ndarray)
        and isinstance(faces, np.ndarray)
        and len(faces) > 0
        and len(verts_mm) > 0
    ):
        tris = verts_mm[faces]
        cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        areas = 0.5 * np.linalg.norm(cross, axis=1)
        tot = float(areas.sum())
        if tot > 1e-6:
            rng = np.random.default_rng(1000 + int(rec.get("step_id", 0)))
            n_pts = 48
            probs = areas / tot
            f_idx = rng.choice(len(faces), size=n_pts, p=probs)
            u = rng.random(n_pts)
            v = rng.random(n_pts)
            flip = (u + v) > 1.0
            u = np.where(flip, 1.0 - u, u)
            v = np.where(flip, 1.0 - v, v)
            w = 1.0 - u - v
            chosen = tris[f_idx]
            return w[:, None] * chosen[:, 0] + u[:, None] * chosen[:, 1] + v[:, None] * chosen[:, 2]

    bmin = rec["min_mm"]
    bmax = rec["max_mm"]
    x0, y0, z0 = float(bmin[0]), float(bmin[1]), float(bmin[2])
    x1, y1, z1 = float(bmax[0]), float(bmax[1]), float(bmax[2])
    dx, dy, dz = max(0.0, x1 - x0), max(0.0, y1 - y0), max(0.0, z1 - z0)
    ang = abs(float(rec.get("angle", 0.0)))
    dim_l = float(rec.get("dim_l", max(dx, dy)))
    dim_w = float(rec.get("dim_w", min(dx, dy)))

    zs = np.linspace(z0 + 0.08 * dz, z1 - 0.08 * dz, 3) if dz > 1.0 else np.array([0.5 * (z0 + z1)])

    if 5.0 < ang < 85.0 and dim_l > 1.8 * max(dim_w, 1.0):
        rad = math.radians(float(rec.get("angle", 0.0)))
        ux, uy = math.cos(rad), math.sin(rad)
        vx, vy = -uy, ux
        cx, cy = float(rec["ctr_mm"][0]), float(rec["ctr_mm"][1])
        us = np.linspace(-0.46 * dim_l, 0.46 * dim_l, 6)
        vs = np.linspace(-0.42 * dim_w, 0.42 * dim_w, 3) if dim_w > 1.0 else np.array([0.0])
        ug, vg, zg = np.meshgrid(us, vs, zs, indexing="ij")
        xs = cx + ug.ravel() * ux + vg.ravel() * vx
        ys = cy + ug.ravel() * uy + vg.ravel() * vy
        return np.column_stack([xs, ys, zg.ravel()])

    nx = 5 if dx > 1.0 else 1
    ny = 5 if dy > 1.0 else 1
    xs = np.linspace(x0 + 0.08 * dx, x1 - 0.08 * dx, nx) if nx > 1 else np.array([0.5 * (x0 + x1)])
    ys = np.linspace(y0 + 0.08 * dy, y1 - 0.08 * dy, ny) if ny > 1 else np.array([0.5 * (y0 + y1)])
    xg, yg, zg = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.column_stack([xg.ravel(), yg.ravel(), zg.ravel()])


def _compute_record_union_coverage(
    rec: dict,
    opp_recs: list[dict],
    cand_global_indices: list[int],
    tol_xy: float,
    tol_z: float,
) -> tuple[float, int, list[str]]:
    """计算单个构件被对侧多个候选构件联合覆盖的比例（0~1）及主覆盖构件 ID 列表；
    先做 3D AABB 粗筛，再对非凸楼板/屋面/基础/楼梯与斜向构件执行真实 2D 网格/定向盒精确复核，杜绝 AABB 洗白。"""
    if not cand_global_indices:
        return 0.0, -1, []
    pts = _record_sample_points_3d(rec)
    if len(pts) == 0:
        return 0.0, -1, []

    cmin = np.array([opp_recs[i]["min_mm"] for i in cand_global_indices], dtype=np.float64)
    cmax = np.array([opp_recs[i]["max_mm"] for i in cand_global_indices], dtype=np.float64)
    pad = np.array([tol_xy, tol_xy, tol_z], dtype=np.float64)
    cmin_e = cmin - pad[None, :]
    cmax_e = cmax + pad[None, :]

    inside = np.all((pts[:, None, :] >= cmin_e[None, :, :]) & (pts[:, None, :] <= cmax_e[None, :, :]), axis=2)

    # 精确几何复核：消除开洞/L 形楼板与斜墙/斜梁的 AABB 空白洗白风险
    for k, opp_idx in enumerate(cand_global_indices):
        hit_rows = np.flatnonzero(inside[:, k])
        if len(hit_rows) == 0:
            continue
        opp = opp_recs[opp_idx]
        opp_cat = opp.get("cat")
        opp_ang = abs(float(opp.get("angle", 0.0)))
        verts_mm = opp.get("_verts_mm")
        faces = opp.get("_faces")
        if (
            opp_cat in ("slab", "roof", "foundation", "stair")
            and isinstance(verts_mm, np.ndarray)
            and isinstance(faces, np.ndarray)
            and len(faces) > 0
        ):
            refined = _points_within_2d_mesh_xy(pts[hit_rows, :2], verts_mm, faces, tol_xy)
            inside[hit_rows, k] = refined
        elif 5.0 < opp_ang < 85.0:
            if isinstance(verts_mm, np.ndarray) and isinstance(faces, np.ndarray) and len(faces) > 0:
                refined = _points_within_2d_mesh_xy(pts[hit_rows, :2], verts_mm, faces, tol_xy)
                inside[hit_rows, k] = refined
            else:
                rad = math.radians(float(opp.get("angle", 0.0)))
                ux, uy = math.cos(rad), math.sin(rad)
                vx, vy = -uy, ux
                ocx, ocy = float(opp["ctr_mm"][0]), float(opp["ctr_mm"][1])
                hl = 0.5 * float(opp.get("dim_l", 0.0)) + tol_xy
                hw = 0.5 * float(opp.get("dim_w", 0.0)) + tol_xy
                dx = pts[hit_rows, 0] - ocx
                dy = pts[hit_rows, 1] - ocy
                du = np.abs(dx * ux + dy * uy)
                dv = np.abs(dx * vx + dy * vy)
                inside[hit_rows, k] = (du <= hl) & (dv <= hw)

    union_hit = np.any(inside, axis=1)
    cov_ratio = float(np.mean(union_hit))
    if cov_ratio <= 0.0:
        return 0.0, -1, []

    counts = inside.sum(axis=0)
    order = np.argsort(-counts)
    top_indices = [cand_global_indices[int(k)] for k in order if counts[int(k)] > 0][:5]
    top_primary = top_indices[0] if top_indices else -1
    cover_ids = [str(opp_recs[idx]["id"]) for idx in top_indices]
    return cov_ratio, top_primary, cover_ids


def _match_elements(pred_recs: list[dict], ref_recs: list[dict]) -> dict:
    """
    两阶段空间索引（STRtree）逐件匹配与拆分/合并覆盖引擎：
    - Phase 1（1-to-1 主匹配）：同大类 STRtree 召回 + 门窗薄边法向容差 IoU + 尺度感知物理分级（exact/minor/major）；
    - Phase 2（Many-to-Many 拆分/合并覆盖）：对未 1-to-1 匹配的构件检测对侧同组构件联合覆盖占比，
      当 `cov_ratio >= 0.55` 时标记为 `covered`（不再误判 `extra`/`missing`）；
    - 账目严格守恒：`matched + covered_pred + extra == pred` 且 `matched_ref + covered_ref + missing == ref`。
    """
    if not ref_recs:
        for p in pred_recs:
            p["match"] = {"status": "no_ref"}
        return {
            "matched": 0,
            "exact": 0,
            "minor": 0,
            "major": 0,
            "covered_pred": 0,
            "covered_ref": 0,
            "covered": 0,
            "extra": len(pred_recs),
            "missing": 0,
            "by_cat": {},
        }

    pred_by_grp: dict[str, list[int]] = {}
    for idx, p in enumerate(pred_recs):
        grp = _MATCH_GROUP.get(p["cat"], p["cat"])
        pred_by_grp.setdefault(grp, []).append(idx)

    ref_by_grp: dict[str, list[int]] = {}
    for idx, r in enumerate(ref_recs):
        grp = _MATCH_GROUP.get(r["cat"], r["cat"])
        ref_by_grp.setdefault(grp, []).append(idx)

    # 缓存每组 STRtree 与 AABB 供 Phase 1 与 Phase 2 复用
    grp_geo_cache: dict[str, dict] = {}
    pairs: list[tuple[float, float, float, int, int]] = []

    for grp, p_indices in pred_by_grp.items():
        r_indices = ref_by_grp.get(grp)
        if not r_indices:
            continue

        p_min = np.array([pred_recs[i]["min_mm"] for i in p_indices], dtype=np.float64)
        p_max = np.array([pred_recs[i]["max_mm"] for i in p_indices], dtype=np.float64)
        p_ctr = np.array([pred_recs[i]["ctr_mm"] for i in p_indices], dtype=np.float64)
        p_span = np.max(np.array([pred_recs[i]["size_mm"] for i in p_indices], dtype=np.float64), axis=1)

        r_min = np.array([ref_recs[i]["min_mm"] for i in r_indices], dtype=np.float64)
        r_max = np.array([ref_recs[i]["max_mm"] for i in r_indices], dtype=np.float64)
        r_ctr = np.array([ref_recs[i]["ctr_mm"] for i in r_indices], dtype=np.float64)
        r_span = np.max(np.array([ref_recs[i]["size_mm"] for i in r_indices], dtype=np.float64), axis=1)

        r_boxes = shapely_box(r_min[:, 0], r_min[:, 1], r_max[:, 0], r_max[:, 1])
        r_tree = STRtree(r_boxes)
        p_boxes = shapely_box(p_min[:, 0], p_min[:, 1], p_max[:, 0], p_max[:, 1])
        p_tree = STRtree(p_boxes)
        grp_geo_cache[grp] = {
            "p_indices": p_indices,
            "r_indices": r_indices,
            "p_min": p_min,
            "p_max": p_max,
            "r_min": r_min,
            "r_max": r_max,
            "r_tree": r_tree,
            "p_tree": p_tree,
        }

        p_pad = np.maximum(1200.0, 0.75 * p_span)
        p_qboxes = shapely_box(
            p_min[:, 0] - p_pad,
            p_min[:, 1] - p_pad,
            p_max[:, 0] + p_pad,
            p_max[:, 1] + p_pad,
        )
        hits = r_tree.query(p_qboxes)
        if hits.size == 0:
            continue
        q_idx = hits[0]
        t_idx = hits[1]

        z_ov = (np.minimum(p_max[q_idx, 2], r_max[t_idx, 2]) - np.maximum(p_min[q_idx, 2], r_min[t_idx, 2])) > 0.0
        dz_raw = p_ctr[q_idx, 2] - r_ctr[t_idx, 2]
        keep_z = z_ov | (np.abs(dz_raw) <= 800.0)
        if not np.any(keep_z):
            continue
        q_idx = q_idx[keep_z]
        t_idx = t_idx[keep_z]

        dx = p_ctr[q_idx, 0] - r_ctr[t_idx, 0]
        dy = p_ctr[q_idx, 1] - r_ctr[t_idx, 1]
        dz = p_ctr[q_idx, 2] - r_ctr[t_idx, 2]
        dist = np.sqrt(dx * dx + dy * dy + dz * dz)

        # 门窗在薄边法向（墙厚方向）放宽 60 mm 双向扩展，消除薄片门窗靠墙一侧偏差导致原始 3D IoU=0 的误判
        if grp in ("door", "window"):
            p_ang = np.radians(np.array([pred_recs[i].get("angle", 0.0) for i in p_indices], dtype=np.float64))
            r_ang = np.radians(np.array([ref_recs[i].get("angle", 0.0) for i in r_indices], dtype=np.float64))
            p_px = 60.0 * np.abs(np.sin(p_ang[q_idx]))
            p_py = 60.0 * np.abs(np.cos(p_ang[q_idx]))
            r_px = 60.0 * np.abs(np.sin(r_ang[t_idx]))
            r_py = 60.0 * np.abs(np.cos(r_ang[t_idx]))

            p0x, p1x = p_min[q_idx, 0] - p_px, p_max[q_idx, 0] + p_px
            p0y, p1y = p_min[q_idx, 1] - p_py, p_max[q_idx, 1] + p_py
            r0x, r1x = r_min[t_idx, 0] - r_px, r_max[t_idx, 0] + r_px
            r0y, r1y = r_min[t_idx, 1] - r_py, r_max[t_idx, 1] + r_py
        else:
            p0x, p1x = p_min[q_idx, 0], p_max[q_idx, 0]
            p0y, p1y = p_min[q_idx, 1], p_max[q_idx, 1]
            r0x, r1x = r_min[t_idx, 0], r_max[t_idx, 0]
            r0y, r1y = r_min[t_idx, 1], r_max[t_idx, 1]

        ix = np.maximum(0.0, np.minimum(p1x, r1x) - np.maximum(p0x, r0x))
        iy = np.maximum(0.0, np.minimum(p1y, r1y) - np.maximum(p0y, r0y))
        iz = np.maximum(0.0, np.minimum(p_max[q_idx, 2], r_max[t_idx, 2]) - np.maximum(p_min[q_idx, 2], r_min[t_idx, 2]))
        inter = ix * iy * iz
        va = np.maximum(1.0, (p1x - p0x) * (p1y - p0y) * np.maximum(1.0, p_max[q_idx, 2] - p_min[q_idx, 2]))
        vb = np.maximum(1.0, (r1x - r0x) * (r1y - r0y) * np.maximum(1.0, r_max[t_idx, 2] - r_min[t_idx, 2]))
        iou = np.where(inter > 0.0, inter / np.maximum(1.0, va + vb - inter), 0.0)

        keep = (iou > 0.02) | (dist <= 800.0)
        if not np.any(keep):
            continue
        q_idx = q_idx[keep]
        t_idx = t_idx[keep]
        iou = iou[keep]
        dist = dist[keep]

        max_span = np.maximum(p_span[q_idx], r_span[t_idx])
        score = iou * 2.0 - dist / np.maximum(1000.0, max_span + 500.0)

        for sc, ds, iu, qi, ti in zip(score.tolist(), dist.tolist(), iou.tolist(), q_idx.tolist(), t_idx.tolist()):
            pairs.append((sc, ds, iu, p_indices[qi], r_indices[ti]))

    pairs.sort(key=lambda t: (-t[0], t[1]))
    used_p: set[int] = set()
    used_r: set[int] = set()
    matched_map: dict[int, tuple[int, float]] = {}
    for score, dist, iou, pi, ri in pairs:
        if pi in used_p or ri in used_r:
            continue
        if iou <= 0.02 and dist > 800.0:
            continue
        used_p.add(pi)
        used_r.add(ri)
        matched_map[pi] = (ri, iou)

    # Phase 2: Many-to-Many 拆分/合并覆盖判定（cov_ratio >= 0.55 -> covered）
    covered_pred_map: dict[int, dict] = {}
    covered_ref_map: dict[int, dict] = {}
    cov_thresh = 0.55

    for grp, cache in grp_geo_cache.items():
        tol_xy = 100.0 if grp in ("door", "window", "railing") else 50.0
        tol_z = 50.0
        p_indices = cache["p_indices"]
        r_indices = cache["r_indices"]
        p_min, p_max = cache["p_min"], cache["p_max"]
        r_min, r_max = cache["r_min"], cache["r_max"]
        r_tree, p_tree = cache["r_tree"], cache["p_tree"]

        # 2a. 未 1-to-1 匹配的 pred 构件检查是否被对侧 ref 联合覆盖
        unm_p_locs = [loc for loc, pi in enumerate(p_indices) if pi not in used_p]
        if unm_p_locs:
            up_min = p_min[unm_p_locs]
            up_max = p_max[unm_p_locs]
            qboxes = shapely_box(
                up_min[:, 0] - tol_xy,
                up_min[:, 1] - tol_xy,
                up_max[:, 0] + tol_xy,
                up_max[:, 1] + tol_xy,
            )
            chits = r_tree.query(qboxes)
            cand_by_loc: dict[int, list[int]] = {}
            if chits.size > 0:
                ql = chits[0]
                rl = chits[1]
                z_ok = (r_max[rl, 2] + tol_z >= up_min[ql, 2]) & (r_min[rl, 2] - tol_z <= up_max[ql, 2])
                for q_i, r_i in zip(ql[z_ok].tolist(), rl[z_ok].tolist()):
                    cand_by_loc.setdefault(q_i, []).append(r_indices[r_i])
            for q_i, p_loc in enumerate(unm_p_locs):
                cands = cand_by_loc.get(q_i)
                if not cands:
                    continue
                pi = p_indices[p_loc]
                cov_ratio, top_ri, cover_ids = _compute_record_union_coverage(
                    pred_recs[pi], ref_recs, cands, tol_xy=tol_xy, tol_z=tol_z
                )
                if cov_ratio >= cov_thresh and top_ri >= 0:
                    covered_pred_map[pi] = {
                        "status": "covered",
                        "ref_idx": top_ri,
                        "ref_id": ref_recs[top_ri]["id"],
                        "ref_name": ref_recs[top_ri]["name"],
                        "covRatio": round(cov_ratio, 3),
                        "cover_ids": cover_ids,
                    }

        # 2b. 未 1-to-1 匹配的 ref 构件检查是否被对侧 pred 联合覆盖
        unm_r_locs = [loc for loc, ri in enumerate(r_indices) if ri not in used_r]
        if unm_r_locs:
            ur_min = r_min[unm_r_locs]
            ur_max = r_max[unm_r_locs]
            qboxes = shapely_box(
                ur_min[:, 0] - tol_xy,
                ur_min[:, 1] - tol_xy,
                ur_max[:, 0] + tol_xy,
                ur_max[:, 1] + tol_xy,
            )
            chits = p_tree.query(qboxes)
            cand_by_loc = {}
            if chits.size > 0:
                ql = chits[0]
                pl = chits[1]
                z_ok = (p_max[pl, 2] + tol_z >= ur_min[ql, 2]) & (p_min[pl, 2] - tol_z <= ur_max[ql, 2])
                for q_i, p_i in zip(ql[z_ok].tolist(), pl[z_ok].tolist()):
                    cand_by_loc.setdefault(q_i, []).append(p_indices[p_i])
            for q_i, r_loc in enumerate(unm_r_locs):
                cands = cand_by_loc.get(q_i)
                if not cands:
                    continue
                ri = r_indices[r_loc]
                cov_ratio, top_pi, cover_ids = _compute_record_union_coverage(
                    ref_recs[ri], pred_recs, cands, tol_xy=tol_xy, tol_z=tol_z
                )
                if cov_ratio >= cov_thresh and top_pi >= 0:
                    covered_ref_map[ri] = {
                        "status": "covered",
                        "pred_idx": top_pi,
                        "pred_id": pred_recs[top_pi]["id"],
                        "covRatio": round(cov_ratio, 3),
                        "cover_ids": cover_ids,
                    }

    stats: Counter[str] = Counter()
    by_cat: dict[str, dict] = {}

    def _new_cat_bucket() -> dict:
        return {
            "pred": 0,
            "ref": 0,
            "exact": 0,
            "minor": 0,
            "major": 0,
            "covered_pred": 0,
            "extra": 0,
            "matched": 0,
            "matched_ref": 0,
            "covered_ref": 0,
            "missing": 0,
            "max_d_sum": 0.0,
        }

    for cat in CAT_ORDER:
        by_cat[cat] = _new_cat_bucket()

    for pi, p in enumerate(pred_recs):
        bc = by_cat.setdefault(p["cat"], _new_cat_bucket())
        bc["pred"] += 1
        if pi not in matched_map:
            if pi in covered_pred_map:
                p["match"] = covered_pred_map[pi]
                stats["covered_pred"] += 1
                bc["covered_pred"] += 1
            else:
                p["match"] = {"status": "extra", "ref_idx": -1}
                stats["extra"] += 1
                bc["extra"] += 1
            continue
        ri, iou = matched_map[pi]
        r = ref_recs[ri]
        d_l = round(p["dim_l"] - r["dim_l"], 1)
        d_w = round(p["dim_w"] - r["dim_w"], 1)
        d_h = round(p["dim_h"] - r["dim_h"], 1)
        d_x = round(p["ctr_mm"][0] - r["ctr_mm"][0], 1)
        d_y = round(p["ctr_mm"][1] - r["ctr_mm"][1], 1)
        d_z = round(p["ctr_mm"][2] - r["ctr_mm"][2], 1)
        d_z0 = round(p["min_mm"][2] - r["min_mm"][2], 1)
        d_z1 = round(p["max_mm"][2] - r["max_mm"][2], 1)
        dist = round(math.sqrt(d_x * d_x + d_y * d_y + d_z * d_z), 1)
        d_vol = round(p["vol_m3"] - r["vol_m3"], 6)
        d_vol_pct = round(100.0 * d_vol / r["vol_m3"], 1) if r["vol_m3"] > 1e-6 else None

        is_opening = p["cat"] in ("door", "window") or r["cat"] in ("door", "window")
        max_dim_err = max(abs(d_l), abs(d_w), abs(d_h), abs(d_z0), abs(d_z1))
        opening_dim_err = max(abs(d_l), abs(d_h), abs(d_z0), abs(d_z1))
        sec_err = max(abs(d_h), abs(d_z0), abs(d_z1)) if is_opening else max(abs(d_w), abs(d_h), abs(d_z0), abs(d_z1))
        rel_l = abs(d_l) / max(float(r["dim_l"]), 1000.0)

        if (
            (max_dim_err <= 50.0 and dist <= 50.0)
            or (iou >= 0.85 and sec_err <= 50.0 and rel_l <= 0.05)
            or (
                is_opening
                and abs(d_l) <= 60.0
                and abs(d_h) <= 60.0
                and abs(d_z0) <= 50.0
                and abs(d_z1) <= 50.0
                and dist <= 120.0
            )
        ):
            status = "exact"
        elif (
            (max_dim_err <= 200.0 and dist <= 250.0)
            or (iou >= 0.60 and sec_err <= 120.0)
            or (
                is_opening
                and abs(d_l) <= 150.0
                and abs(d_h) <= 150.0
                and max(abs(d_z0), abs(d_z1)) <= 120.0
                and dist <= 250.0
            )
        ):
            status = "minor"
        else:
            status = "major"

        if status == "major":
            grp = _MATCH_GROUP.get(p["cat"], p["cat"])
            gcache = grp_geo_cache.get(grp)
            if gcache is not None:
                tol_xy_sm = 100.0 if grp in ("door", "window", "railing") else 50.0
                tol_z_sm = 50.0
                p_qbox = shapely_box(
                    p["min_mm"][0] - tol_xy_sm,
                    p["min_mm"][1] - tol_xy_sm,
                    p["max_mm"][0] + tol_xy_sm,
                    p["max_mm"][1] + tol_xy_sm,
                )
                r_hits = np.asarray(gcache["r_tree"].query(p_qbox), dtype=np.int64).ravel()
                r_cands = [
                    gcache["r_indices"][int(rl)]
                    for rl in r_hits.tolist()
                    if gcache["r_max"][rl, 2] + tol_z_sm >= p["min_mm"][2]
                    and gcache["r_min"][rl, 2] - tol_z_sm <= p["max_mm"][2]
                ]
                r_qbox = shapely_box(
                    r["min_mm"][0] - tol_xy_sm,
                    r["min_mm"][1] - tol_xy_sm,
                    r["max_mm"][0] + tol_xy_sm,
                    r["max_mm"][1] + tol_xy_sm,
                )
                p_hits = np.asarray(gcache["p_tree"].query(r_qbox), dtype=np.int64).ravel()
                p_cands = [
                    gcache["p_indices"][int(pl)]
                    for pl in p_hits.tolist()
                    if gcache["p_max"][pl, 2] + tol_z_sm >= r["min_mm"][2]
                    and gcache["p_min"][pl, 2] - tol_z_sm <= r["max_mm"][2]
                ]
                if len(r_cands) >= 2 or len(p_cands) >= 2:
                    p_cov, p_top_ri, p_cids = _compute_record_union_coverage(
                        p, ref_recs, r_cands, tol_xy=tol_xy_sm, tol_z=tol_z_sm
                    )
                    r_cov, r_top_pi, r_cids = _compute_record_union_coverage(
                        r, pred_recs, p_cands, tol_xy=tol_xy_sm, tol_z=tol_z_sm
                    )
                    if p_cov >= 0.80 and r_cov >= 0.80 and (len(p_cids) >= 2 or len(r_cids) >= 2):
                        used_r.discard(ri)
                        p["match"] = {
                            "status": "covered",
                            "ref_idx": p_top_ri if p_top_ri >= 0 else ri,
                            "ref_id": ref_recs[p_top_ri]["id"] if p_top_ri >= 0 else r["id"],
                            "ref_name": ref_recs[p_top_ri]["name"] if p_top_ri >= 0 else r["name"],
                            "covRatio": round(p_cov, 3),
                            "cover_ids": p_cids,
                        }
                        covered_ref_map[ri] = {
                            "status": "covered",
                            "pred_idx": r_top_pi if r_top_pi >= 0 else pi,
                            "pred_id": pred_recs[r_top_pi]["id"] if r_top_pi >= 0 else p["id"],
                            "covRatio": round(r_cov, 3),
                            "cover_ids": r_cids,
                        }
                        stats["covered_pred"] += 1
                        bc["covered_pred"] += 1
                        continue

        reported_err = round(opening_dim_err if is_opening else max_dim_err, 1)
        stats[status] += 1
        bc[status] += 1
        bc["matched"] += 1
        bc["max_d_sum"] += reported_err
        p["match"] = {
            "status": status,
            "ref_idx": ri,
            "ref_id": r["id"],
            "ref_name": r["name"],
            "iou": round(iou, 3),
            "dist": dist,
            "dL": d_l,
            "dW": d_w,
            "dH": d_h,
            "dX": d_x,
            "dY": d_y,
            "dZ": d_z,
            "dZ0": d_z0,
            "dZ1": d_z1,
            "dVol": d_vol,
            "dVolPct": d_vol_pct,
            "maxErr": reported_err,
            "secErr": round(sec_err, 1),
            "relL": round(rel_l, 4),
        }
        r["match"] = {
            "status": status,
            "pred_idx": pi,
            "pred_id": p["id"],
            "iou": round(iou, 3),
            "dist": dist,
            "maxErr": reported_err,
        }

    for ri, r in enumerate(ref_recs):
        bc = by_cat.setdefault(r["cat"], _new_cat_bucket())
        bc["ref"] += 1
        if ri in used_r:
            bc["matched_ref"] += 1
        elif ri in covered_ref_map:
            r["match"] = covered_ref_map[ri]
            stats["covered_ref"] += 1
            bc["covered_ref"] += 1
        else:
            r["match"] = {"status": "missing", "pred_idx": -1}
            stats["missing"] += 1
            bc["missing"] += 1

    for bc in by_cat.values():
        bc["avg_max_err"] = round(bc["max_d_sum"] / bc["matched"], 1) if bc["matched"] else None
        del bc["max_d_sum"]

    return {
        "matched": stats["exact"] + stats["minor"] + stats["major"],
        "exact": stats["exact"],
        "minor": stats["minor"],
        "major": stats["major"],
        "covered_pred": stats["covered_pred"],
        "covered_ref": stats["covered_ref"],
        "covered": stats["covered_pred"] + stats["covered_ref"],
        "extra": stats["extra"],
        "missing": stats["missing"],
        "by_cat": {k: v for k, v in by_cat.items() if v["pred"] > 0 or v["ref"] > 0},
    }


def _pack_records(recs: list[dict], origin_mm: np.ndarray) -> tuple[list[dict], str, str]:
    """将全部三角网拼入共享 Base64 Float32/Uint32 缓冲区，并把顶点归零到建筑中心（米单位，WebGL 高精度）。"""
    v_chunks: list[np.ndarray] = []
    f_chunks: list[np.ndarray] = []
    v_cursor = 0
    f_cursor = 0
    items: list[dict] = []

    for r in recs:
        verts_mm = r.pop("_verts_mm")
        faces = r.pop("_faces")
        # 转换为米并平移到中心：IFC (X, Y, Z) Z-up -> Three.js (X, Z, -Y) Y-up
        shifted = (verts_mm - origin_mm) / 1000.0
        v_three = np.empty_like(shifted, dtype=np.float32)
        v_three[:, 0] = shifted[:, 0]
        v_three[:, 1] = shifted[:, 2]
        v_three[:, 2] = -shifted[:, 1]
        f_u32 = np.asarray(faces, dtype=np.uint32)

        v_count = int(len(v_three))
        f_count = int(len(f_u32) * 3)
        v_chunks.append(v_three.reshape(-1))
        f_chunks.append(f_u32.reshape(-1))

        r["vo"] = v_cursor
        r["vc"] = v_count
        r["fo"] = f_cursor
        r["fc"] = f_count
        v_cursor += v_count * 3
        f_cursor += f_count
        items.append(r)

    if v_chunks:
        v_all = np.concatenate(v_chunks)
        f_all = np.concatenate(f_chunks)
    else:
        v_all = np.zeros(0, dtype=np.float32)
        f_all = np.zeros(0, dtype=np.uint32)
    return items, _b64_f32(v_all), _b64_u32(f_all)


def _storey_sort_key(sid: str, recs: list[dict]) -> tuple[float, int, str]:
    up = sid.upper()
    if up == "BASE":
        return (-1e9, 0, sid)
    if up.startswith("B") and up[1:].isdigit():
        return (-1000.0 * int(up[1:]), 0, sid)
    if up.startswith("F") and up[1:].isdigit():
        return (float(int(up[1:])), 0, sid)
    if up == "ATTIC":
        return (1e6, 0, sid)
    if up == "RF":
        return (1e7, 0, sid)
    zs = [r["min_mm"][2] for r in recs if r["storey"] == sid]
    return (1e5 + (min(zs) if zs else 0.0), 0, sid)


def _load_case_sidecars(case_dir: Path, pred_ifc: Path, ref_ifc: Path | None) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """读取单题的转换溯源、评测双轨评分、跨专业自检与 pipeline 摘要。"""
    conv_meta = read_conversion_metadata(case_dir, ifc_path=pred_ifc)
    eval_doc = _safe_read_json(case_dir / "eval_v01_report.json") or {}
    audit_doc = _safe_read_json(case_dir / "cross_discipline_audit.json") or {}
    pipe_doc = _safe_read_json(case_dir / "pipeline_summary.json") or {}

    inspector_ts = now_local_iso()
    provenance = {
        "caseId": conv_meta["case_id"],
        "runId": conv_meta["run_id"],
        "generatedAt": conv_meta["generated_at"],
        "generatedAtSource": conv_meta["generated_at_source"],
        "ifcMtime": conv_meta["ifc_mtime"],
        "ifcPath": str(pred_ifc),
        "refPath": str(ref_ifc) if ref_ifc else str(eval_doc.get("ref_ifc") or ""),
        "inspectorGeneratedAt": inspector_ts,
        "evidencePolicy": str(pipe_doc.get("evidence_policy") or ""),
        "elapsedSeconds": pipe_doc.get("elapsed_seconds"),
    }

    audit_status = audit_doc.get("status") or pipe_doc.get("cross_discipline_audit_status")
    audit_summary = audit_doc.get("summary") or pipe_doc.get("cross_discipline_audit_summary")
    audit_payload = (
        {"status": str(audit_status), "summary": audit_summary or {}}
        if audit_status is not None
        else None
    )

    anti_h = pipe_doc.get("anti_hallucination")
    anti_h_compact = None
    if isinstance(anti_h, dict):
        anti_h_compact = {
            "total": anti_h.get("total"),
            "t1_ratio": anti_h.get("t1_ratio"),
            "t2_ratio": anti_h.get("t2_ratio"),
            "t3_ratio": anti_h.get("t3_ratio"),
            "held_count": anti_h.get("held_count"),
            "missing_handle_count": anti_h.get("missing_handle_count"),
        }

    eval_metrics = {
        "approxTotalScore100": eval_doc.get("approx_total_score_100"),
        "instanceApproxScore100": eval_doc.get("instance_approx_score_100"),
        "officialApproxScore100": (eval_doc.get("official_aligned") or {}).get("official_approx_score_100"),
        "coverageScore100": eval_doc.get("coverage_score_100"),
        "officialAligned": eval_doc.get("official_aligned"),
        "coverageCategories": eval_doc.get("coverage_categories"),
        "bimEdit3Axis": eval_doc.get("bim_edit_3axis"),
        "evalGeneratedAt": eval_doc.get("eval_generated_at") or "",
        "crossDisciplineAudit": audit_payload,
        "antiHallucination": anti_h_compact,
    }
    raw_sidecars = {
        "eval_doc": eval_doc,
        "audit_doc": audit_doc,
        "pipe_doc": pipe_doc,
    }
    return provenance, eval_metrics, raw_sidecars


def build_inspector_html(
    *,
    pred_ifc: Path,
    ref_ifc: Path | None,
    out_html: Path,
    title: str = "CAD2BIM 精细化三维检视与尺寸对比",
    subtitle: str = "",
    three_build_dir: Path | None = None,
    bundle_cache: tuple[str, str] | None = None,
    case_links: list[dict[str, Any]] | None = None,
    index_href: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    pred_ifc = Path(pred_ifc).resolve()
    ref_ifc = Path(ref_ifc).resolve() if ref_ifc else None
    out_html = Path(out_html).resolve()

    if bundle_cache is not None:
        code_js, license_txt = bundle_cache
    else:
        three_dir = _find_three_build_dir(three_build_dir)
        code_js, license_txt = _bundle_viewer_js(three_dir)

    provenance, eval_metrics, _ = _load_case_sidecars(pred_ifc.parent, pred_ifc, ref_ifc)

    pred_recs, canon_storeys = _extract_ifc(pred_ifc, role="pred", canonical_storeys=None)
    ref_recs: list[dict] = []
    if ref_ifc and ref_ifc.is_file():
        ref_recs, _ = _extract_ifc(ref_ifc, role="ref", canonical_storeys=canon_storeys)

    match_summary = _match_elements(pred_recs, ref_recs)

    # 统一世界坐标原点：以预测模型 XY 中心与 Z=0 为基准
    all_mins = [r["min_mm"] for r in (pred_recs + ref_recs)]
    all_maxs = [r["max_mm"] for r in (pred_recs + ref_recs)]
    if all_mins:
        cx = 0.5 * (min(m[0] for m in all_mins) + max(m[0] for m in all_maxs))
        cy = 0.5 * (min(m[1] for m in all_mins) + max(m[1] for m in all_maxs))
        z0 = 0.0 if (min(m[2] for m in all_mins) <= 0.0 <= max(m[2] for m in all_maxs)) else min(m[2] for m in all_mins)
        bbox_mm = [
            round(min(m[0] for m in all_mins), 1),
            round(min(m[1] for m in all_mins), 1),
            round(min(m[2] for m in all_mins), 1),
            round(max(m[0] for m in all_maxs), 1),
            round(max(m[1] for m in all_maxs), 1),
            round(max(m[2] for m in all_maxs), 1),
        ]
    else:
        cx = cy = z0 = 0.0
        bbox_mm = [0, 0, 0, 1000, 1000, 1000]
    origin_mm = np.array([cx, cy, z0], dtype=np.float64)

    all_sids = sorted({r["storey"] for r in (pred_recs + ref_recs)}, key=lambda s: _storey_sort_key(s, pred_recs + ref_recs))
    canon_map = dict(canon_storeys)
    storeys_out = []
    for sid in all_sids:
        s_pred = [r for r in pred_recs if r["storey"] == sid]
        s_ref = [r for r in ref_recs if r["storey"] == sid]
        s_all = s_pred + s_ref
        sz_min = min(r["min_mm"][2] for r in s_all)
        sz_max = max(r["max_mm"][2] for r in s_all)
        storeys_out.append({
            "id": sid,
            "elev_mm": round(canon_map.get(sid, sz_min), 1),
            "z_min_mm": round(sz_min, 1),
            "z_max_mm": round(sz_max, 1),
            "pred": len(s_pred),
            "ref": len(s_ref),
        })

    pred_items, pred_vb64, pred_fb64 = _pack_records(pred_recs, origin_mm)
    ref_items, ref_vb64, ref_fb64 = _pack_records(ref_recs, origin_mm)

    data = {
        "title": title,
        "subtitle": subtitle or f"{pred_ifc.name}" + (f" vs {ref_ifc.name}" if ref_ifc else ""),
        "hasRef": bool(ref_items),
        "originMm": [round(float(x), 1) for x in origin_mm],
        "bboxMm": bbox_mm,
        "catOrder": CAT_ORDER,
        "catLabels": CAT_LABELS,
        "storeys": storeys_out,
        "summary": match_summary,
        "provenance": provenance,
        "evalMetrics": eval_metrics,
        "nav": {
            "indexHref": index_href,
            "cases": case_links or [],
        },
        "pred": {"items": pred_items, "v": pred_vb64, "f": pred_fb64},
        "ref": {"items": ref_items, "v": ref_vb64, "f": ref_fb64},
    }

    here = Path(__file__).resolve().parent
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    html_tpl = (here / "template.html").read_text(encoding="utf-8")
    html_out = (
        html_tpl.replace("/*TITLE*/", html_lib.escape(title))
        .replace("/*LICENSE*/", license_txt)
        .replace("/*DATA*/", payload)
        .replace("/*CODE*/", code_js)
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html_out, encoding="utf-8")
    return out_html, {
        "pred_count": len(pred_items),
        "ref_count": len(ref_items),
        "matched_count": match_summary["matched"],
        "exact_count": match_summary["exact"],
        "minor_count": match_summary["minor"],
        "major_count": match_summary["major"],
        "covered_pred_count": match_summary.get("covered_pred", 0),
        "covered_ref_count": match_summary.get("covered_ref", 0),
        "covered_count": match_summary.get("covered", 0),
        "extra_count": match_summary["extra"],
        "missing_ref_count": match_summary["missing"],
        "html_bytes": out_html.stat().st_size,
        "run_id": provenance["runId"],
        "generated_at": provenance["generatedAt"],
        "inspector_generated_at": provenance["inspectorGeneratedAt"],
    }


def _render_latest_redirect_html(
    *,
    rel_target: str,
    run_id: str,
    conversion_generated_at: str,
    inspector_generated_at: str,
    resolved_out_root: str,
) -> str:
    safe_target = html_lib.escape(rel_target, quote=True)
    js_target = json.dumps(rel_target, ensure_ascii=False).replace("<", r"\u003c")
    safe_run = html_lib.escape(run_id)
    safe_conv = html_lib.escape(conversion_generated_at or "—")
    safe_insp = html_lib.escape(inspector_generated_at)
    safe_root = html_lib.escape(resolved_out_root)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<meta http-equiv="refresh" content="0; url={safe_target}" />
<title>CAD2BIM 最新 3D 验收门户 · {safe_run}</title>
<style>
  body {{
    margin: 0; min-height: 100vh; display: flex; align-items: center; justify-content: center;
    background: #0f172a; color: #e2e8f0;
    font-family: "PingFang SC", "Microsoft YaHei", "Segoe UI", system-ui, sans-serif;
  }}
  .card {{
    max-width: 560px; width: 92%; background: #1e293b; border: 1px solid #334155;
    border-radius: 14px; padding: 24px 28px; box-shadow: 0 20px 50px rgba(0,0,0,0.45);
  }}
  h1 {{ margin: 0 0 8px; font-size: 18px; color: #f8fafc; }}
  p {{ margin: 6px 0; font-size: 13px; color: #94a3b8; word-break: break-all; }}
  .kv {{ margin: 14px 0 18px; padding: 12px; background: #0f172a; border-radius: 10px; border: 1px solid #334155; font-family: ui-monospace, Consolas, monospace; font-size: 12px; }}
  .kv div {{ margin: 4px 0; }}
  .kv span {{ color: #64748b; }}
  a.btn {{
    display: inline-block; padding: 10px 18px; border-radius: 9px;
    background: #2563eb; color: #fff; text-decoration: none; font-weight: 600; font-size: 14px;
  }}
  a.btn:hover {{ background: #1d4ed8; }}
</style>
</head>
<body>
  <div class="card">
    <h1>正在进入最新一次转换的 Three.js r180 3D 验收门户…</h1>
    <p>已自动锁定时间最新的有效转换批次，无需手动查找时间戳目录。</p>
    <div class="kv">
      <div><span>最新批次：</span>{safe_run}</div>
      <div><span>转换时间：</span>{safe_conv}</div>
      <div><span>检视生成：</span>{safe_insp}</div>
      <div><span>目标门户：</span>{safe_target}</div>
      <div><span>批次目录：</span>{safe_root}</div>
    </div>
    <a class="btn" href="{safe_target}">立即打开最新 3D 验收门户 →</a>
  </div>
  <script>window.location.replace({js_target});</script>
</body>
</html>
"""


PORTAL_HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>/*TITLE*/</title>
<style>
  :root {
    --bg: #eef2f7;
    --card: #ffffff;
    --card-soft: #f8fafc;
    --border: #dce3ee;
    --text: #0f172a;
    --muted: #5b687c;
    --accent: #1d5fd6;
    --accent-soft: #e8f0fe;
    --ok: #138a52;
    --ok-bg: #dcfce7;
    --warn: #b45309;
    --warn-bg: #fef3c7;
    --bad: #c4302b;
    --bad-bg: #fee2e2;
    --font: "PingFang SC", "Microsoft YaHei", "Segoe UI", system-ui, sans-serif;
    --mono: ui-monospace, "Cascadia Code", Consolas, monospace;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font-family: var(--font); font-size: 13px; line-height: 1.5;
  }
  .topbar {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 65%, #162a47 100%);
    color: #f8fafc; padding: 14px 22px; border-bottom: 1px solid #334155;
  }
  .topbar-inner {
    max-width: 1640px; margin: 0 auto;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
  }
  .brand h1 { margin: 0; font-size: 18px; font-weight: 700; letter-spacing: 0.2px; }
  .brand .sub { font-size: 12px; color: #94a3b8; margin-top: 2px; }
  .meta-pills { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .mpill {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 4px 10px; border-radius: 999px; font-size: 11px; font-family: var(--mono);
    background: rgba(148,163,184,0.16); border: 1px solid rgba(148,163,184,0.28); color: #e2e8f0;
  }
  .mpill.lock { background: rgba(16,185,129,0.20); border-color: rgba(52,211,153,0.5); color: #a7f3d0; font-family: var(--font); font-weight: 600; }
  .mpill.time { background: rgba(56,189,248,0.18); border-color: rgba(56,189,248,0.45); color: #bae6fd; }

  .wrap { max-width: 1640px; margin: 0 auto; padding: 16px 20px 44px; display: flex; flex-direction: column; gap: 14px; }

  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 10px; }
  .kpi-card {
    background: var(--card); border: 1px solid var(--border); border-radius: 11px;
    padding: 12px 15px; box-shadow: 0 2px 8px rgba(15,23,42,0.04);
  }
  .kpi-card .k-label { font-size: 11px; color: var(--muted); font-weight: 600; }
  .kpi-card .k-val { font-size: 22px; font-weight: 800; font-family: var(--mono); margin: 3px 0 2px; }
  .kpi-card .k-note { font-size: 11px; color: var(--muted); }
  .k-ok { color: var(--ok); }
  .k-warn { color: var(--warn); }
  .k-bad { color: var(--bad); }

  .hero-card {
    background: var(--card); border: 2px solid #2563eb; border-radius: 12px;
    padding: 14px 16px 16px; box-shadow: 0 8px 26px rgba(29,95,214,0.09);
  }
  .hero-head {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; margin-bottom: 10px;
  }
  .hero-title { display: flex; align-items: center; gap: 8px; }
  .p1-tag {
    background: #1d5fd6; color: #fff; font-size: 11px; font-weight: 700;
    padding: 2px 8px; border-radius: 6px;
  }
  .hero-title h2 { margin: 0; font-size: 15px; }
  .hero-actions { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .btn {
    display: inline-flex; align-items: center; gap: 4px;
    padding: 6px 11px; border-radius: 7px; font-size: 12px; font-weight: 600;
    border: 1px solid var(--border); background: var(--card-soft); color: var(--text);
    text-decoration: none; cursor: pointer;
  }
  .btn:hover { border-color: var(--accent); color: var(--accent); }
  .btn.primary { background: #1d5fd6; border-color: #1d5fd6; color: #fff; }
  .btn.primary:hover { background: #174eb4; color: #fff; }

  .case-tabs {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 8px; margin-bottom: 10px;
  }
  .case-tab {
    text-align: left; padding: 9px 11px; border-radius: 9px; cursor: pointer;
    border: 1px solid var(--border); background: var(--card-soft);
    transition: border-color 0.14s, background 0.14s, box-shadow 0.14s;
  }
  .case-tab:hover { border-color: var(--accent); background: #f0f6ff; }
  .case-tab.active {
    border-color: var(--accent); background: var(--accent-soft);
    box-shadow: 0 0 0 2px rgba(29,95,214,0.18);
  }
  .ct-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
  .ct-id { font-size: 14px; font-weight: 800; font-family: var(--mono); }
  .ct-scores { font-family: var(--mono); font-size: 11px; font-weight: 700; color: var(--accent); }
  .ct-mid { font-size: 11px; color: var(--muted); font-family: var(--mono); margin-top: 3px; }
  .ct-bot { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 5px; }

  .badge {
    display: inline-block; padding: 1px 7px; border-radius: 999px;
    font-size: 10px; font-weight: 700; font-family: var(--mono);
  }
  .b-ok { background: var(--ok-bg); color: var(--ok); }
  .b-cov { background: #ccfbf1; color: #0f766e; }
  .b-warn { background: var(--warn-bg); color: var(--warn); }
  .b-bad { background: var(--bad-bg); color: var(--bad); }
  .b-neu { background: #e2e8f0; color: #334155; }

  .active-meta {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 8px; padding: 7px 11px; margin-bottom: 10px;
    background: #f1f5f9; border: 1px solid var(--border); border-radius: 8px;
    font-size: 11px; color: #334155; font-family: var(--mono);
  }
  .active-meta .path { color: var(--muted); word-break: break-all; }

  .portal-review-bar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 8px; padding: 8px 12px; margin-bottom: 10px;
    background: #fff7ed; border: 1px solid #fdba74; border-radius: 9px;
    font-size: 12px; color: #9a3412;
  }
  .portal-review-bar .pr-left { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
  .portal-review-bar .pr-right { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
  .portal-review-bar .pr-chip {
    display: inline-flex; align-items: center; gap: 4px;
    padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700;
    background: #fff; border: 1px solid #fb923c; color: #c2410c; cursor: pointer;
    font-family: var(--mono);
  }
  .portal-review-bar .pr-chip:hover { background: #ea580c; color: #fff; }
  .portal-review-bar .btn-orange {
    background: #ea580c; border-color: #ea580c; color: #fff; font-weight: 700;
  }
  .portal-review-bar .btn-orange:hover { background: #c2410c; border-color: #c2410c; }
  .portal-copy-modal {
    display: none; position: fixed; inset: 0; z-index: 1000;
    background: rgba(15, 23, 42, 0.72); align-items: center; justify-content: center; padding: 18px;
  }
  .portal-copy-modal.open { display: flex; }
  .portal-copy-box {
    width: min(760px, 95vw); background: #fff; border-radius: 12px; padding: 14px 16px;
    box-shadow: 0 18px 48px rgba(0, 0, 0, 0.35); display: flex; flex-direction: column; gap: 8px;
  }
  .portal-copy-box textarea {
    width: 100%; height: 340px; font-family: var(--mono); font-size: 11px;
    padding: 8px; border: 1px solid var(--border); border-radius: 8px; resize: vertical;
  }
  #portalToast {
    display: none; position: fixed; bottom: 20px; left: 50%; transform: translateX(-50%);
    z-index: 1001; background: #0f172a; color: #fff; padding: 8px 16px;
    border-radius: 999px; font-size: 12px; font-weight: 600;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.3);
  }
  #portalToast.show { display: block; }

  #inspector-frame {
    width: 100%; height: 780px; border: 1px solid #cbd5e1; border-radius: 10px;
    background: #0f172a; display: block;
  }
  #inspector-frame.tall { height: 920px; }

  details.panel {
    background: var(--card); border: 1px solid var(--border); border-radius: 11px;
    padding: 12px 16px;
  }
  details.panel summary {
    cursor: pointer; font-weight: 700; font-size: 14px; list-style: none;
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
  }
  details.panel summary::-webkit-details-marker { display: none; }
  .panel-body { margin-top: 12px; }
  .scroll-x { overflow-x: auto; }

  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { padding: 6px 8px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }
  th:first-child, td:first-child, th.left, td.left { text-align: left; }
  th { background: #f1f5f9; color: #334155; font-weight: 700; }
  tr.row-case { cursor: pointer; }
  tr.row-case:hover { background: #f0f6ff; }
  tr.row-case.active { background: #dbeafe; }
  .sub-val { display: block; font-size: 10px; color: var(--muted); font-family: var(--mono); }
  .ifc-cell { max-width: 240px; overflow: hidden; text-overflow: ellipsis; font-family: var(--mono); font-size: 11px; color: var(--muted); }

  .mode-switch { display: inline-flex; gap: 4px; }
  .mode-switch button {
    padding: 3px 9px; border-radius: 6px; border: 1px solid var(--border);
    background: #fff; font-size: 11px; cursor: pointer; font-weight: 600;
  }
  .mode-switch button.active { background: var(--accent); color: #fff; border-color: var(--accent); }

  .vis-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; }
  .vis-box { border: 1px solid var(--border); border-radius: 8px; overflow: hidden; background: #fff; }
  .vis-box .vh { padding: 6px 10px; background: #f8fafc; border-bottom: 1px solid var(--border); font-size: 12px; font-weight: 600; }
  .vis-box img { display: block; width: 100%; height: auto; cursor: zoom-in; }

  .modal {
    display: none; position: fixed; inset: 0; background: rgba(15,23,42,0.86);
    z-index: 999; align-items: center; justify-content: center; padding: 20px; cursor: zoom-out;
  }
  .modal.open { display: flex; }
  .modal img { max-width: 96vw; max-height: 94vh; border-radius: 8px; background: #fff; }
</style>
</head>
<body>
<div class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <h1>CAD2BIM · 旗舰 Three.js r180 离线三维验收门户</h1>
      <div class="sub">100% 离线单文件 · PBR 材质与软阴影 · 并排对比 / 同坐标叠合 / 6 色误差（含拆合覆盖） / 分层炸开 / 逐件毫米尺寸线</div>
    </div>
    <div class="meta-pills" id="topMeta"></div>
  </div>
</div>

<div class="wrap">
  <section class="kpi-grid" id="kpiGrid"></section>

  <section class="hero-card">
    <div class="hero-head">
      <div class="hero-title">
        <span class="p1-tag">P1 最高优先级</span>
        <h2>交互式 Three.js r180 三维验收区</h2>
      </div>
      <div class="hero-actions">
        <a id="btnOpenFull" class="btn primary" href="#" target="_blank">全屏新窗口打开当前题 Three.js 检视器 ↗</a>
        <button id="btnTall" class="btn" type="button">增高画布</button>
        <button id="btnReload" class="btn" type="button">刷新当前 3D</button>
      </div>
    </div>
    <div class="case-tabs" id="caseTabs"></div>
    <div class="portal-review-bar" id="portalReviewBar">
      <div class="pr-left" id="portalReviewSummary">
        <b>📍 3D 选点评价与反馈：</b>
        <span>在下方三维窗口点「📍 选点评价」（或按 C / Alt+单击）即可在任意大概位置插针留言，这里自动汇总全部题目。</span>
      </div>
      <div class="pr-right">
        <button id="btnPortalCopyAll" class="btn btn-orange" type="button">📋 一键复制全部反馈发给AI</button>
        <button id="btnPortalExportAll" class="btn" type="button">💾 导出全部 JSON</button>
      </div>
    </div>
    <div class="active-meta" id="activeMeta"></div>
    <iframe id="inspector-frame" title="Three.js r180 离线三维检视器"></iframe>
  </section>

  <details class="panel" open>
    <summary>
      <span>五题多口径量化对照表（8 大类精确 50mm / 官方口径 / 拆分无关覆盖 / Instance · 3-Axis · 跨专业自检）</span>
      <span class="mode-switch" onclick="event.stopPropagation()">
        <button type="button" data-tmode="dual" class="active">精确+官方</button>
        <button type="button" data-tmode="pooled">仅精确50mm</button>
        <button type="button" data-tmode="cov">拆分无关覆盖</button>
        <button type="button" data-tmode="inst">1-to-1实例</button>
      </span>
    </summary>
    <div class="panel-body scroll-x">
      <table id="quantTable"></table>
    </div>
  </details>

  <details class="panel" id="visualsDrawer" style="display:none">
    <summary>
      <span id="visualsTitle">当前题静态对照图抽屉</span>
      <span style="font-size:11px;color:var(--muted);font-weight:400;">点击展开 / 放大查看</span>
    </summary>
    <div class="panel-body">
      <div class="vis-grid" id="visGrid"></div>
    </div>
  </details>
</div>

<div class="modal" id="imgModal" onclick="this.classList.remove('open')">
  <img id="modalImg" src="" alt="放大预览" />
</div>
<div class="portal-copy-modal" id="portalCopyModal">
  <div class="portal-copy-box">
    <div style="display:flex;justify-content:space-between;align-items:center">
      <b style="font-size:14px">📋 全部题目三维反馈汇总（直接全选复制发给 AI 即可定位修改）</b>
      <button id="btnPortalCopyClose" class="btn" type="button">关闭</button>
    </div>
    <textarea id="portalCopyText" readonly></textarea>
  </div>
</div>
<div id="portalToast"></div>

<script>
const PORTAL = /*PORTAL_DATA*/;
const EVAL_CATS = ["wall", "slab", "column", "beam", "door", "window", "stair", "railing"];
const EVAL_CN = { wall: "墙", slab: "板/基/屋", column: "柱", beam: "梁", door: "门", window: "窗/幕墙", stair: "楼梯", railing: "栏杆" };

let activeCaseId = PORTAL.cases[0] ? PORTAL.cases[0].case_id : null;
let tableMode = "dual";
const PORTAL_REVIEW_KEY = `cad2bim_portal_review_v1:${PORTAL.run_id || "latest"}`;
const portalNotesByCase = Object.create(null);
let portalToastTimer = null;

function showPortalToast(msg) {
  const el = document.getElementById("portalToast");
  if (!el) return;
  el.textContent = msg;
  el.classList.add("show");
  if (portalToastTimer) clearTimeout(portalToastTimer);
  portalToastTimer = setTimeout(() => el.classList.remove("show"), 2800);
}

function loadPortalReviews() {
  try {
    const raw = window.localStorage.getItem(PORTAL_REVIEW_KEY);
    if (raw) {
      const obj = JSON.parse(raw);
      if (obj && typeof obj === "object") {
        for (const [cid, arr] of Object.entries(obj)) {
          if (Array.isArray(arr)) portalNotesByCase[cid] = arr;
        }
      }
    }
    for (const c of PORTAL.cases) {
      const k = `cad2bim_review_notes_v1:${PORTAL.run_id || "latest"}:${c.case_id}`;
      const sub = window.localStorage.getItem(k);
      if (sub) {
        const arr = JSON.parse(sub);
        if (Array.isArray(arr) && arr.length) portalNotesByCase[c.case_id] = arr;
      }
    }
  } catch (_) {}
}

function persistPortalReviews() {
  try {
    window.localStorage.setItem(PORTAL_REVIEW_KEY, JSON.stringify(portalNotesByCase));
  } catch (_) {}
}

function renderPortalReviewBar() {
  const wrap = document.getElementById("portalReviewSummary");
  if (!wrap) return;
  let total = 0;
  const chips = [];
  for (const c of PORTAL.cases) {
    const arr = portalNotesByCase[c.case_id] || [];
    if (arr.length) {
      total += arr.length;
      chips.push(`<span class="pr-chip" data-cid="${esc(c.case_id)}" title="点击切到题 ${esc(c.case_id)}">题${esc(c.case_id)} (${arr.length})</span>`);
    }
  }
  if (total === 0) {
    wrap.innerHTML = `<b>📍 3D 选点评价与反馈：</b><span>在下方三维窗口点「📍 选点评价」（或按 C / Alt+单击）即可在任意大概位置插针留言，这里自动汇总全部题目。</span>`;
  } else {
    wrap.innerHTML = `<b>📍 已汇总 ${total} 条位置反馈：</b>${chips.join("")}`;
    for (const ch of wrap.querySelectorAll(".pr-chip")) {
      ch.onclick = () => selectCase(ch.dataset.cid);
    }
  }
}

function buildPortalMarkdownAll() {
  const sevCn = { high: "高(必改)", medium: "中(优化)", low: "低(建议)" };
  const lines = [
    `# CAD2BIM 离线三维检验人工反馈汇总（批次 ${PORTAL.run_id}）`,
    `- 导出时间：${new Date().toLocaleString("zh-CN")}`,
    `- 批次目录：\`${PORTAL.resolved_out_root || ""}\``,
    "",
  ];
  let total = 0;
  for (const c of PORTAL.cases) {
    const notes = portalNotesByCase[c.case_id] || [];
    if (!notes.length) continue;
    total += notes.length;
    lines.push(`## 题 ${c.case_id}（${notes.length} 条 · IFC：\`${c.ifc_path}\`）`);
    notes.forEach((n, idx) => {
      const [x, y, z] = n.point_mm || [0, 0, 0];
      lines.push(`### 题${c.case_id}-#${idx + 1} [${n.issue_type || "问题"}]（严重度：${sevCn[n.severity] || n.severity} · 楼层：${n.storey}${n.resolved ? " · 已确认" : ""}）`);
      lines.push(`- **人工评价**：${n.comment}`);
      lines.push(`- **点击空间坐标 (BIM 全局 mm)**：\`X=${x}, Y=${y}, Z=${z}\`（视口：\`${n.viewer_mode || "pred"}\`）`);
      if (n.hit_element) {
        const h = n.hit_element;
        const errStr = h.delta_mm ? ` | 差值 dL=${h.delta_mm.dL}, dW=${h.delta_mm.dW}, dH=${h.delta_mm.dH}, dZ0=${h.delta_mm.dZ0}, dZ1=${h.delta_mm.dZ1}` : "";
        lines.push(`- **直接命中构件**：\`${h.name}\`（${h.role === "pred" ? "我方" : "答案"} · ${h.cat_cn}/${h.cls} · ${h.storey} · 状态 \`${h.status}\` · 尺寸 ${(h.size_mm || []).join("×")}mm${errStr}）`);
      } else {
        lines.push("- **直接命中构件**：无（点击在空白/缺口区域）");
      }
      if (n.nearby?.pred?.length) {
        lines.push(`- **附近我方构件（≤1.8m）**：${n.nearby.pred.map((p) => `\`${p.name}\`(${p.cat_cn},${p.storey},${p.status},距${p.dist_mm}mm)`).join("、")}`);
      }
      if (n.nearby?.ref?.length) {
        lines.push(`- **附近参考构件（≤1.8m）**：${n.nearby.ref.map((r) => `\`${r.name}\`(${r.cat_cn},${r.storey},${r.status},距${r.dist_mm}mm)`).join("、")}`);
      }
      lines.push("");
    });
  }
  return { total, text: lines.join("\n") };
}

window.addEventListener("message", (ev) => {
  const msg = ev.data;
  if (!msg || typeof msg !== "object") return;
  if (msg.type === "CAD2BIM_REVIEW_UPDATE" && msg.case_id && Array.isArray(msg.notes)) {
    portalNotesByCase[String(msg.case_id)] = msg.notes;
    persistPortalReviews();
    renderPortalReviewBar();
  } else if (msg.type === "CAD2BIM_REVIEW_READY" && msg.case_id) {
    const saved = portalNotesByCase[String(msg.case_id)];
    const frame = document.getElementById("inspector-frame");
    if (saved && saved.length && frame && frame.contentWindow) {
      try {
        frame.contentWindow.postMessage({ type: "CAD2BIM_REVIEW_LOAD", case_id: String(msg.case_id), notes: saved }, "*");
      } catch (_) {}
    }
  }
});

function esc(s) {
  return String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function fmtScore(v) {
  return (typeof v === "number" && Number.isFinite(v)) ? v.toFixed(2) : "—";
}
function fmtPct(v) {
  return (typeof v === "number" && Number.isFinite(v)) ? (v * 100).toFixed(1) + "%" : "—";
}
function shortTime(iso) {
  if (!iso) return "—";
  return String(iso).replace("T", " ").replace(/([+-]\d{2}:\d{2}|Z)$/, "");
}
function auditBadgeClass(st) {
  const s = String(st || "").toUpperCase();
  if (!s || s === "NONE") return "b-neu";
  if (s === "PASS" || s === "OK" || s === "CLEAN") return "b-ok";
  if (s.includes("WARN") || s.includes("MEDIUM")) return "b-warn";
  return "b-bad";
}
function scoreBadgeClass(v) {
  if (typeof v !== "number") return "b-neu";
  if (v >= 0.70) return "b-ok";
  if (v >= 0.40) return "b-warn";
  return "b-bad";
}

function renderTopMeta() {
  const lockText = PORTAL.latest_only
    ? `自动锁定最新转换（共 ${PORTAL.history_run_count || 1} 个批次）`
    : `指定批次模式（共 ${PORTAL.history_run_count || 1} 个批次）`;
  document.getElementById("topMeta").innerHTML = `
    <span class="mpill lock">● ${esc(lockText)}</span>
    <span class="mpill">批次 ${esc(PORTAL.run_id)}</span>
    <span class="mpill time">转换时间 ${esc(PORTAL.conversion_generated_at || "—")}</span>
    <span class="mpill">检视生成 ${esc(PORTAL.inspector_generated_at)}</span>
  `;
}

function renderKPIs() {
  const k = PORTAL.kpis || {};
  const auditCls = k.audit_high_total > 0 ? "k-bad" : (k.audit_medium_total > 0 ? "k-warn" : "k-ok");
  const cards = [
    {
      label: "批量跑通率",
      val: `${k.ok_cases ?? PORTAL.cases.length} / ${k.total_cases ?? PORTAL.cases.length}`,
      cls: (k.failed_cases || 0) === 0 ? "k-ok" : "k-bad",
      note: `有效构件总计 ${(k.total_pred_elements || 0).toLocaleString()} 件 · 0 外部依赖`,
    },
    {
      label: "精确 50mm F1 均分",
      val: fmtScore(k.avg_pooled_100),
      cls: (k.avg_pooled_100 || 0) >= 75 ? "k-ok" : "k-warn",
      note: `STRtree 零采样误差 · 涉及 ${k.eval_case_count || 0} 题八类表面 F1`,
    },
    {
      label: "官方口径均分",
      val: fmtScore(k.avg_official_100),
      cls: (k.avg_official_100 || 0) >= 80 ? "k-ok" : "k-warn",
      note: "门窗 120mm 洞口包络 · 栏杆 20cm 净空连续防护",
    },
    {
      label: "拆分无关覆盖分",
      val: fmtScore(k.avg_coverage_100),
      cls: (k.avg_coverage_100 || 0) >= 80 ? "k-ok" : "k-warn",
      note: `Many-to-Many 拆合覆盖 · 1-to-1 Inst ${fmtScore(k.avg_instance_100)}`,
    },
    {
      label: "BIM-Edit 三轴均值",
      val: fmtScore(k.avg_3axis_overall),
      cls: (k.avg_3axis_overall || 0) >= 75 ? "k-ok" : "",
      note: `几何 ${fmtScore(k.avg_3axis_geo)} · 语义 ${fmtScore(k.avg_3axis_sem)} · 拓扑 ${fmtScore(k.avg_3axis_topo)}`,
    },
    {
      label: "跨专业错位自检总状态",
      val: k.audit_overall_status || "未生成",
      cls: auditCls,
      note: `HIGH ${k.audit_high_total || 0} · MEDIUM ${k.audit_medium_total || 0} · LOW ${k.audit_low_total || 0}`,
    },
  ];
  document.getElementById("kpiGrid").innerHTML = cards.map((c) => `
    <div class="kpi-card">
      <div class="k-label">${esc(c.label)}</div>
      <div class="k-val ${c.cls}">${esc(c.val)}</div>
      <div class="k-note">${esc(c.note)}</div>
    </div>
  `).join("");
}

function renderTabs() {
  const wrap = document.getElementById("caseTabs");
  wrap.innerHTML = PORTAL.cases.map((c) => {
    const active = c.case_id === activeCaseId ? " active" : "";
    const pSc = c.eval_metrics?.approxTotalScore100;
    const oSc = c.eval_metrics?.officialApproxScore100;
    const covSc = c.eval_metrics?.coverageScore100;
    const scoreTxt = pSc != null
      ? `50mm ${pSc.toFixed(1)}` + (oSc != null ? ` · 官方 ${oSc.toFixed(1)}` : "") + (covSc != null ? ` · 覆 ${covSc.toFixed(1)}` : "")
      : "无评测分";
    const auditSt = c.cross_discipline_audit?.status || "";
    const covCnt = c.covered_count || 0;
    const errPart = c.ref_count > 0
      ? `<span class="badge b-ok">精确 ${c.exact_count}</span>`
        + (covCnt > 0 ? `<span class="badge b-cov">拆合 ${covCnt}</span>` : "")
        + `<span class="badge ${c.major_count > 0 ? "b-bad" : "b-neu"}">大偏 ${c.major_count}</span>`
        + `<span class="badge ${c.missing_ref_count > 0 ? "b-warn" : "b-neu"}">缺失 ${c.missing_ref_count}</span>`
      : `<span class="badge b-neu">无参考模型</span>`;
    return `<button type="button" class="case-tab${active}" data-cid="${esc(c.case_id)}">
      <div class="ct-top">
        <span class="ct-id">题 ${esc(c.case_id)}</span>
        <span class="ct-scores">${esc(scoreTxt)}</span>
      </div>
      <div class="ct-mid">转换 ${esc(shortTime(c.generated_at))} · PBR ${c.pred_count.toLocaleString()} 件</div>
      <div class="ct-bot">
        ${errPart}
        ${auditSt ? `<span class="badge ${auditBadgeClass(auditSt)}">${esc(auditSt)}</span>` : ""}
      </div>
    </button>`;
  }).join("");

  for (const btn of wrap.querySelectorAll(".case-tab")) {
    btn.onclick = () => selectCase(btn.dataset.cid);
  }
}

function renderQuantTable() {
  const head = `<tr>
    <th class="left">题号</th>
    <th class="left">转换时间</th>
    <th>构件(我/参)</th>
    ${EVAL_CATS.map((k) => `<th>${EVAL_CN[k]}</th>`).join("")}
    <th title="STRtree 全三角面精确 50mm 双向表面 F1">精确50mm</th>
    <th title="贴合 instruction.md 门窗洞口法向120mm与栏杆20cm净空规则">官方口径</th>
    <th title="Many-to-Many 拆分/合并无关实例覆盖 F1">拆合覆盖</th>
    <th title="BIM-Edit 几何/语义/拓扑三轴均分">三轴分</th>
    <th>跨专业自检</th>
    <th class="left">来源 IFC</th>
    <th>3D 检视</th>
  </tr>`;

  const body = PORTAL.cases.map((c) => {
    const active = c.case_id === activeCaseId ? " active" : "";
    const pCats = c.categories || {};
    const oCats = c.eval_metrics?.officialAligned?.categories || {};
    const cCats = c.eval_metrics?.coverageCategories || {};
    const iCats = c.instance_categories || {};
    const catCells = EVAL_CATS.map((k) => {
      const pf = pCats[k]?.f1;
      const of1 = oCats[k]?.f1;
      const cf = cCats[k]?.coverage_f1;
      const inf = iCats[k]?.instance_f1;
      if (tableMode === "pooled") {
        return `<td><span class="badge ${scoreBadgeClass(pf)}">${fmtPct(pf)}</span></td>`;
      }
      if (tableMode === "cov") {
        return `<td><span class="badge ${scoreBadgeClass(cf)}">${fmtPct(cf)}</span></td>`;
      }
      if (tableMode === "inst") {
        return `<td><span class="badge ${scoreBadgeClass(inf)}">${fmtPct(inf)}</span></td>`;
      }
      return `<td><span class="badge ${scoreBadgeClass(pf)}">${fmtPct(pf)}</span><span class="sub-val">官:${fmtPct(of1 != null ? of1 : pf)}</span></td>`;
    }).join("");
    const ax = c.eval_metrics?.bimEdit3Axis;
    const axTxt = ax && typeof ax.overall_3axis_score === "number" ? ax.overall_3axis_score.toFixed(1) : "—";
    const auditSt = c.cross_discipline_audit?.status || "—";
    return `<tr class="row-case${active}" data-cid="${esc(c.case_id)}">
      <td class="left"><strong>${esc(c.case_id)}</strong></td>
      <td class="left" style="font-family:var(--mono);font-size:11px">${esc(shortTime(c.generated_at))}</td>
      <td style="font-family:var(--mono)">${c.pred_count}/${c.ref_count}</td>
      ${catCells}
      <td style="font-family:var(--mono);font-weight:700">${fmtScore(c.eval_metrics?.approxTotalScore100)}</td>
      <td style="font-family:var(--mono);font-weight:700;color:var(--accent)">${fmtScore(c.eval_metrics?.officialApproxScore100)}</td>
      <td style="font-family:var(--mono)">${fmtScore(c.eval_metrics?.coverageScore100)}</td>
      <td style="font-family:var(--mono)">${esc(axTxt)}</td>
      <td><span class="badge ${auditBadgeClass(auditSt)}">${esc(auditSt)}</span></td>
      <td class="left ifc-cell" title="${esc(c.ifc_path)}">${esc(c.ifc_path)}</td>
      <td onclick="event.stopPropagation()"><a class="btn" style="padding:2px 8px;font-size:11px" href="${esc(c.html_rel)}" target="_blank">新窗打开 ↗</a></td>
    </tr>`;
  }).join("");

  const tbl = document.getElementById("quantTable");
  tbl.innerHTML = `<thead>${head}</thead><tbody>${body}</tbody>`;
  for (const tr of tbl.querySelectorAll("tr.row-case")) {
    tr.onclick = () => selectCase(tr.dataset.cid);
  }
}

function renderActiveVisuals(c) {
  const drawer = document.getElementById("visualsDrawer");
  const grid = document.getElementById("visGrid");
  const vis = c?.visuals_rel || [];
  if (!vis.length) {
    drawer.style.display = "none";
    grid.innerHTML = "";
    return;
  }
  drawer.style.display = "block";
  document.getElementById("visualsTitle").textContent = `题 ${c.case_id} 静态对照图抽屉（${vis.length} 张）`;
  const titles = {
    "01_f1_plan_overlay.png": "F1 平面识别叠图",
    "02_3d_side_by_side.png": "3D 同视角静态对照",
    "03_wall_diff_topview.png": "墙体 50mm 俯视命中诊断",
    "04_cat_overlay_struct.png": "主体结构 2×2 蓝/橙叠加",
    "05_cat_overlay_arch.png": "门窗梯栏 2×2 蓝/橙叠加",
  };
  grid.innerHTML = vis.map((rel) => {
    const fname = rel.split("/").pop();
    return `<div class="vis-box">
      <div class="vh">${esc(titles[fname] || fname)}</div>
      <img src="${esc(rel)}" alt="${esc(fname)}" onclick="openZoom(this.src)" />
    </div>`;
  }).join("");
}

function openZoom(src) {
  document.getElementById("modalImg").src = src;
  document.getElementById("imgModal").classList.add("open");
}

function selectCase(cid) {
  const c = PORTAL.cases.find((x) => x.case_id === cid);
  if (!c) return;
  activeCaseId = cid;
  renderTabs();
  renderQuantTable();
  const frame = document.getElementById("inspector-frame");
  if (frame.getAttribute("src") !== c.html_rel) {
    frame.setAttribute("src", c.html_rel);
  }
  document.getElementById("btnOpenFull").setAttribute("href", c.html_rel);
  const auditSt = c.cross_discipline_audit?.status || "未生成";
  document.getElementById("activeMeta").innerHTML = `
    <div>
      <strong>题 ${esc(c.case_id)}</strong>
      · 批次 ${esc(c.run_id || PORTAL.run_id)}
      · 转换时间 ${esc(c.generated_at || "—")}
      · 构件 ${c.pred_count} / ${c.ref_count}
      · 自检 <span class="badge ${auditBadgeClass(auditSt)}">${esc(auditSt)}</span>
    </div>
    <div class="path">来源 IFC：${esc(c.ifc_path)}</div>
  `;
  renderActiveVisuals(c);
}

for (const btn of document.querySelectorAll(".mode-switch button[data-tmode]")) {
  btn.onclick = () => {
    tableMode = btn.dataset.tmode;
    for (const b of document.querySelectorAll(".mode-switch button[data-tmode]")) {
      b.classList.toggle("active", b.dataset.tmode === tableMode);
    }
    renderQuantTable();
  };
}
document.getElementById("btnTall").onclick = () => {
  const frame = document.getElementById("inspector-frame");
  const tall = frame.classList.toggle("tall");
  document.getElementById("btnTall").textContent = tall ? "标准高度" : "增高画布";
};
document.getElementById("btnReload").onclick = () => {
  const frame = document.getElementById("inspector-frame");
  const cur = frame.getAttribute("src");
  if (cur) frame.setAttribute("src", cur);
};

document.getElementById("btnPortalCopyClose").onclick = () => {
  document.getElementById("portalCopyModal").classList.remove("open");
};
document.getElementById("btnPortalCopyAll").onclick = () => {
  const { total, text } = buildPortalMarkdownAll();
  if (!total) {
    showPortalToast("目前还没有任何位置评价，请先在下方 3D 画面中点「📍 选点评价」");
    return;
  }
  const openModal = () => {
    const ta = document.getElementById("portalCopyText");
    ta.value = text;
    document.getElementById("portalCopyModal").classList.add("open");
    setTimeout(() => ta.select(), 30);
  };
  const fallbackExecCopy = () => {
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      if (ok) showPortalToast(`📋 已复制全部 ${total} 条位置反馈，直接粘贴发给 AI 即可定位修改！`);
      else openModal();
    } catch (_) {
      openModal();
    }
  };
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    navigator.clipboard.writeText(text).then(
      () => showPortalToast(`📋 已复制全部 ${total} 条位置反馈，直接粘贴发给 AI 即可定位修改！`),
      fallbackExecCopy
    );
  } else {
    fallbackExecCopy();
  }
};
document.getElementById("btnPortalExportAll").onclick = () => {
  const casesOut = [];
  let total = 0;
  for (const c of PORTAL.cases) {
    const arr = portalNotesByCase[c.case_id] || [];
    if (arr.length) {
      total += arr.length;
      casesOut.push({ case_id: c.case_id, ifc_path: c.ifc_path, notes: arr });
    }
  }
  if (!total) {
    showPortalToast("目前还没有任何位置评价可导出");
    return;
  }
  const payload = {
    schema_version: 1,
    kind: "cad2bim_3d_review_feedback",
    exported_at: new Date().toISOString(),
    run_id: PORTAL.run_id,
    resolved_out_root: PORTAL.resolved_out_root || "",
    cases: casesOut,
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `review_feedback_all_${PORTAL.run_id || "latest"}.json`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
  showPortalToast(`💾 已导出 review_feedback_all_${PORTAL.run_id || "latest"}.json（共 ${total} 条）`);
};

loadPortalReviews();
renderPortalReviewBar();
renderTopMeta();
renderKPIs();
if (activeCaseId) {
  selectCase(activeCaseId);
}
</script>
</body>
</html>
"""


def _render_batch_index_html(portal_data: dict[str, Any]) -> str:
    title = f"CAD2BIM Three.js r180 离线三维验收门户 · {portal_data['run_id']}"
    payload = json.dumps(portal_data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    return (
        PORTAL_HTML_TEMPLATE
        .replace("/*TITLE*/", html_lib.escape(title))
        .replace("/*PORTAL_DATA*/", payload)
    )


def build_batch_inspector(
    *,
    out_root: str | Path,
    pack_dir: str | Path | None = None,
    case_ids: list[str] | None = None,
    three_build_dir: Path | None = None,
    latest_only: bool = True,
) -> dict[str, Any]:
    """
    批量构建旗舰 Three.js r180 单题检视器与五题统一离线门户：
    - 默认 `latest_only=True` 时通过 `resolve_latest_run_dir(out_root)` 自动锁定时间最新的有效转换批次；
    - 编译一次 `viewer.js` 并复用，逐题生成 `<resolved_root>/<cid>/three_inspector.html`；
    - 生成 `<resolved_root>/three_inspector_index.html` 与 `three_inspector_manifest.json`；
    - 若传入父目录 `base_root != resolved_root`，同步写入 `<base_root>/LATEST_3D_INSPECTOR.html` 固定入口页。
    """
    base_root = Path(out_root).resolve()
    resolved_root = resolve_latest_run_dir(base_root) if latest_only else base_root
    if not resolved_root.is_dir():
        raise FileNotFoundError(f"未找到有效转换输出目录：{resolved_root}")

    run_history = list_run_dirs(base_root)
    batch_doc = _safe_read_json(resolved_root / "batch_v01_summary.json") or {}
    run_meta_doc = _safe_read_json(resolved_root / "run_meta.json") or {}

    # 推断 pack_dir（若调用方未显式提供，则从 batch_v01_summary.json 回读）
    pack_path: Path | None = None
    if pack_dir is not None:
        pack_path = Path(pack_dir).resolve()
    elif batch_doc.get("pack_dir"):
        cand_pack = Path(str(batch_doc["pack_dir"])).resolve()
        if cand_pack.is_dir():
            pack_path = cand_pack

    # 发现题号列表
    if case_ids:
        selected_cids = [str(c) for c in case_ids]
    elif isinstance(batch_doc.get("cases"), list) and batch_doc["cases"]:
        selected_cids = [
            str(r["case_id"])
            for r in batch_doc["cases"]
            if isinstance(r, dict) and r.get("case_id") and (resolved_root / str(r["case_id"]) / f"{r['case_id']}.ifc").is_file()
        ]
        if not selected_cids:
            selected_cids = sorted(
                p.name for p in resolved_root.iterdir()
                if p.is_dir() and (p / f"{p.name}.ifc").is_file()
            )
    else:
        selected_cids = sorted(
            p.name for p in resolved_root.iterdir()
            if p.is_dir() and (p / f"{p.name}.ifc").is_file()
        )

    if not selected_cids:
        raise FileNotFoundError(f"在批次目录 {resolved_root} 下未发现任何 <cid>/<cid>.ifc 转换结果")

    # 预读各题摘要分数，以便生成顶栏切题导航
    pre_scores: dict[str, float | None] = {}
    pre_refs: dict[str, Path | None] = {}
    for cid in selected_cids:
        cdir = resolved_root / cid
        ev = _safe_read_json(cdir / "eval_v01_report.json") or {}
        sc = ev.get("approx_total_score_100")
        pre_scores[cid] = float(sc) if isinstance(sc, (int, float)) else None
        ref_cand: Path | None = None
        if pack_path is not None and (pack_path / cid / "reference.ifc").is_file():
            ref_cand = (pack_path / cid / "reference.ifc").resolve()
        elif ev.get("ref_ifc"):
            ev_ref = Path(str(ev["ref_ifc"])).resolve()
            if ev_ref.is_file():
                ref_cand = ev_ref
        pre_refs[cid] = ref_cand

    # 仅编译一次 esbuild bundle，所有题目共享
    three_dir = _find_three_build_dir(three_build_dir)
    bundle_cache = _bundle_viewer_js(three_dir)

    inspector_generated_at = now_local_iso()
    cases_manifest: list[dict[str, Any]] = []
    case_gen_times: list[str] = []

    for cid in selected_cids:
        cdir = resolved_root / cid
        pred_ifc = cdir / f"{cid}.ifc"
        if not pred_ifc.is_file():
            raise FileNotFoundError(f"缺少生成 IFC 文件：{pred_ifc}")
        ref_ifc = pre_refs[cid]
        out_html = cdir / "three_inspector.html"

        case_links = [
            {
                "case_id": other_cid,
                "href": f"../{other_cid}/three_inspector.html",
                "active": other_cid == cid,
                "score": pre_scores[other_cid],
            }
            for other_cid in selected_cids
        ]

        _, stats = build_inspector_html(
            pred_ifc=pred_ifc,
            ref_ifc=ref_ifc,
            out_html=out_html,
            title=f"题 {cid} · CAD2BIM Three.js r180 精细三维检视",
            subtitle=f"{pred_ifc.name}" + (f" vs {ref_ifc.name}" if ref_ifc else ""),
            three_build_dir=three_dir,
            bundle_cache=bundle_cache,
            case_links=case_links,
            index_href="../three_inspector_index.html",
        )

        prov, eval_metrics, raw_sidecars = _load_case_sidecars(cdir, pred_ifc, ref_ifc)
        eval_doc = raw_sidecars["eval_doc"]
        pipe_doc = raw_sidecars["pipe_doc"]
        if prov["generatedAt"]:
            case_gen_times.append(prov["generatedAt"])

        visuals_rel = [
            f"{cid}/visuals/{fn}"
            for fn in (
                "01_f1_plan_overlay.png",
                "02_3d_side_by_side.png",
                "03_wall_diff_topview.png",
                "04_cat_overlay_struct.png",
                "05_cat_overlay_arch.png",
            )
            if (cdir / "visuals" / fn).is_file()
        ]

        cases_manifest.append({
            "case_id": cid,
            "run_id": prov["runId"],
            "generated_at": prov["generatedAt"],
            "ifc_path": str(pred_ifc),
            "ref_path": str(ref_ifc) if ref_ifc else "",
            "html_path": str(out_html),
            "html_rel": f"{cid}/three_inspector.html",
            "pred_count": stats["pred_count"],
            "ref_count": stats["ref_count"],
            "matched_count": stats["matched_count"],
            "exact_count": stats["exact_count"],
            "minor_count": stats["minor_count"],
            "major_count": stats["major_count"],
            "covered_pred_count": stats.get("covered_pred_count", 0),
            "covered_ref_count": stats.get("covered_ref_count", 0),
            "covered_count": stats.get("covered_count", 0),
            "extra_count": stats["extra_count"],
            "missing_ref_count": stats["missing_ref_count"],
            "html_bytes": stats["html_bytes"],
            "elapsed_seconds": pipe_doc.get("elapsed_seconds"),
            "eval_metrics": eval_metrics,
            "categories": eval_doc.get("categories") or {},
            "instance_categories": eval_doc.get("instance_categories") or {},
            "cross_discipline_audit": eval_metrics.get("crossDisciplineAudit"),
            "visuals_rel": visuals_rel,
        })

    # 汇总批次级元数据
    batch_meta = read_conversion_metadata(resolved_root)
    batch_run_id = (
        str(batch_doc.get("run_id") or "")
        or str(run_meta_doc.get("run_id") or "")
        or str(batch_meta.get("run_id") or "")
        or (cases_manifest[0]["run_id"] if cases_manifest else resolved_root.name)
    )
    conversion_generated_at = (
        str(batch_doc.get("generated_at") or "")
        or str(run_meta_doc.get("generated_at") or "")
        or str(batch_meta.get("generated_at") or "")
        or (max(case_gen_times) if case_gen_times else "")
    )

    # 计算门户顶部 KPI
    pooled_scores = [
        c["eval_metrics"]["approxTotalScore100"]
        for c in cases_manifest
        if isinstance(c["eval_metrics"].get("approxTotalScore100"), (int, float))
    ]
    inst_scores = [
        c["eval_metrics"]["instanceApproxScore100"]
        for c in cases_manifest
        if isinstance(c["eval_metrics"].get("instanceApproxScore100"), (int, float))
    ]
    official_scores = [
        c["eval_metrics"]["officialApproxScore100"]
        for c in cases_manifest
        if isinstance(c["eval_metrics"].get("officialApproxScore100"), (int, float))
    ]
    coverage_scores = [
        c["eval_metrics"]["coverageScore100"]
        for c in cases_manifest
        if isinstance(c["eval_metrics"].get("coverageScore100"), (int, float))
    ]
    axes_list = [
        c["eval_metrics"]["bimEdit3Axis"]
        for c in cases_manifest
        if isinstance(c["eval_metrics"].get("bimEdit3Axis"), dict)
    ]

    audit_high = 0
    audit_med = 0
    audit_low = 0
    audit_statuses: list[str] = []
    for c in cases_manifest:
        au = c.get("cross_discipline_audit")
        if isinstance(au, dict):
            audit_statuses.append(str(au.get("status") or ""))
            sm = au.get("summary") or {}
            audit_high += int(sm.get("high_count") or 0)
            audit_med += int(sm.get("medium_count") or 0)
            audit_low += int(sm.get("low_count") or 0)

    if not audit_statuses:
        audit_overall = "未生成"
    elif audit_high > 0 or any("CRITICAL" in s.upper() for s in audit_statuses):
        audit_overall = "CRITICAL_DRIFT"
    elif audit_med > 0 or any("WARN" in s.upper() for s in audit_statuses):
        audit_overall = "WARN"
    else:
        audit_overall = "PASS"

    kpis = {
        "ok_cases": int(batch_doc.get("ok_cases", len(cases_manifest))),
        "total_cases": int(batch_doc.get("total_cases", len(cases_manifest))),
        "failed_cases": int(batch_doc.get("failed_cases", 0)),
        "eval_case_count": len(pooled_scores),
        "total_pred_elements": sum(c["pred_count"] for c in cases_manifest),
        "avg_pooled_100": round(sum(pooled_scores) / len(pooled_scores), 2) if pooled_scores else None,
        "avg_official_100": round(sum(official_scores) / len(official_scores), 2) if official_scores else None,
        "avg_coverage_100": round(sum(coverage_scores) / len(coverage_scores), 2) if coverage_scores else None,
        "avg_instance_100": round(sum(inst_scores) / len(inst_scores), 2) if inst_scores else None,
        "avg_3axis_overall": round(sum(a.get("overall_3axis_score", 0.0) for a in axes_list) / len(axes_list), 2) if axes_list else None,
        "avg_3axis_geo": round(sum(a.get("geometry_score", 0.0) for a in axes_list) / len(axes_list), 2) if axes_list else None,
        "avg_3axis_sem": round(sum(a.get("semantic_score", 0.0) for a in axes_list) / len(axes_list), 2) if axes_list else None,
        "avg_3axis_topo": round(sum(a.get("topology_score", 0.0) for a in axes_list) / len(axes_list), 2) if axes_list else None,
        "audit_overall_status": audit_overall,
        "audit_high_total": audit_high,
        "audit_medium_total": audit_med,
        "audit_low_total": audit_low,
    }

    portal_data = {
        "schema_version": 1,
        "run_id": batch_run_id,
        "conversion_generated_at": conversion_generated_at,
        "inspector_generated_at": inspector_generated_at,
        "base_out_root": str(base_root),
        "resolved_out_root": str(resolved_root),
        "latest_only": bool(latest_only),
        "history_run_count": max(1, len(run_history)),
        "kpis": kpis,
        "cases": cases_manifest,
    }

    index_html = resolved_root / "three_inspector_index.html"
    index_html.write_text(_render_batch_index_html(portal_data), encoding="utf-8")

    latest_redirect_html: Path | None = None
    if base_root != resolved_root:
        try:
            rel_index = index_html.relative_to(base_root).as_posix()
        except ValueError:
            rel_index = index_html.name
        latest_redirect_html = base_root / "LATEST_3D_INSPECTOR.html"
        latest_redirect_html.write_text(
            _render_latest_redirect_html(
                rel_target=rel_index,
                run_id=batch_run_id,
                conversion_generated_at=conversion_generated_at,
                inspector_generated_at=inspector_generated_at,
                resolved_out_root=str(resolved_root),
            ),
            encoding="utf-8",
        )

    manifest = {
        "schema_version": 1,
        "run_id": batch_run_id,
        "conversion_generated_at": conversion_generated_at,
        "inspector_generated_at": inspector_generated_at,
        "base_out_root": str(base_root),
        "resolved_out_root": str(resolved_root),
        "latest_only": bool(latest_only),
        "history_run_count": max(1, len(run_history)),
        "index_html": str(index_html),
        "latest_redirect_html": str(latest_redirect_html) if latest_redirect_html else None,
        "kpis": kpis,
        "cases": [
            {
                "case_id": c["case_id"],
                "run_id": c["run_id"],
                "generated_at": c["generated_at"],
                "ifc_path": c["ifc_path"],
                "ref_path": c["ref_path"],
                "html_path": c["html_path"],
                "html_rel": c["html_rel"],
                "pred_count": c["pred_count"],
                "ref_count": c["ref_count"],
                "matched_count": c["matched_count"],
                "exact_count": c["exact_count"],
                "minor_count": c["minor_count"],
                "major_count": c["major_count"],
                "covered_pred_count": c.get("covered_pred_count", 0),
                "covered_ref_count": c.get("covered_ref_count", 0),
                "covered_count": c.get("covered_count", 0),
                "extra_count": c["extra_count"],
                "missing_ref_count": c["missing_ref_count"],
                "html_bytes": c["html_bytes"],
                "approx_total_score_100": c["eval_metrics"].get("approxTotalScore100"),
                "official_approx_score_100": c["eval_metrics"].get("officialApproxScore100"),
                "coverage_score_100": c["eval_metrics"].get("coverageScore100"),
                "instance_approx_score_100": c["eval_metrics"].get("instanceApproxScore100"),
                "cross_discipline_audit_status": (c.get("cross_discipline_audit") or {}).get("status"),
            }
            for c in cases_manifest
        ],
    }
    write_json_atomic(resolved_root / "three_inspector_manifest.json", manifest)
    return manifest
