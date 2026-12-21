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
import json
from pathlib import Path

import ifcopenshell
import ifcopenshell.geom
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import PolyCollection
from matplotlib.patches import Polygon as MplPolygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.spatial import cKDTree
import trimesh

from cad2bim.defaults import CJK_FONT_CANDIDATES
from cad2bim.geo.grid_aligner import apply_transform_2d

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


def _extract_meshes_by_category(ifc_path: Path) -> dict[str, list[trimesh.Trimesh]]:
    """读取 IFC 文件并按 8 类提取全局毫米坐标系下的三角网格。

    口径校准：
    - 遍历 `IfcRelAggregates` 分解关系，使无直接分类的 `IfcBuildingElementPart`、
      `IfcMember`、`IfcPlate` 继承其父构件分类（例如装配式空心板、幕墙构件等）；
    - 将 `IfcSlab(PredefinedType="LANDING")` 或作为 `IfcStair` 分解子件的 `IfcSlab`
      统一归入 `stair` 桶，而非 `slab` 桶。
    """
    f = ifcopenshell.open(str(ifc_path))
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)

    parent_of: dict[int, object] = {}
    for rel in f.by_type("IfcRelAggregates"):
        parent = getattr(rel, "RelatingObject", None)
        if parent is None:
            continue
        for child in (getattr(rel, "RelatedObjects", None) or []):
            parent_of[child.id()] = parent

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
        if cls in ("IfcBuildingElementPart", "IfcMember", "IfcPlate"):
            seen: set[int] = {ent.id()}
            cur = parent_of.get(ent.id())
            while cur is not None and cur.id() not in seen:
                seen.add(cur.id())
                pcat = _resolve_category(cur)
                if pcat is not None:
                    return pcat
                cur = parent_of.get(cur.id())
        return None

    meshes: dict[str, list[trimesh.Trimesh]] = {c: [] for c in ALL_CATS}
    for ent in f.by_type("IfcProduct"):
        if getattr(ent, "Representation", None) is None:
            continue
        cat = _resolve_category(ent)
        if cat is None:
            continue
        try:
            shape = ifcopenshell.geom.create_shape(settings, ent)
            verts_mm = np.array(shape.geometry.verts, dtype=float).reshape(-1, 3) * 1000.0
            faces = np.array(shape.geometry.faces, dtype=int).reshape(-1, 3)
            if len(verts_mm) == 0 or len(faces) == 0:
                continue
            m = trimesh.Trimesh(vertices=verts_mm, faces=faces, process=False)
            meshes[cat].append(m)
        except Exception:
            continue
    return meshes


def _exact_p2mesh_dist(query_pts: np.ndarray, target_mesh: trimesh.Trimesh, ref_sample_n: int = 120000, k: int = 8) -> np.ndarray:
    """
    计算采样点到目标三角网格表面的真实最近距离（毫米）。
    先用密集采样点 + cKDTree 召回 k 个最近邻候选三角面，再做精确的点到三角面几何距离投影，
    彻底消除稀疏点云（如 450 mm 点距）误判 50 mm 容差的假红点偏差。
    """
    np.random.seed(0)
    t_pts, t_face_idx = trimesh.sample.sample_surface(target_mesh, ref_sample_n)
    tree = cKDTree(t_pts)
    _, idxs = tree.query(query_pts, k=min(k, len(t_pts)))
    if idxs.ndim == 1:
        idxs = idxs[:, None]
    best = np.full(len(query_pts), np.inf, dtype=float)
    tris_all = target_mesh.triangles

    for j in range(idxs.shape[1]):
        tri = tris_all[t_face_idx[idxs[:, j]]]
        a, b, c = tri[:, 0, :], tri[:, 1, :], tri[:, 2, :]
        ab = b - a
        ac = c - a
        ap = query_pts - a
        bp = query_pts - b
        cp = query_pts - c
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
        nl = np.linalg.norm(n, axis=1, keepdims=True)
        nl = np.where(nl < 1e-12, 1.0, nl)
        n_unit = n / nl
        inside = (va >= 0) & (vb >= 0) & (vc >= 0)
        dist_plane = np.abs(np.einsum("ij,ij->i", query_pts - a, n_unit))

        def _seg_d(p, s, e):
            se = e - s
            den = np.einsum("ij,ij->i", se, se)
            den = np.where(den < 1e-12, 1.0, den)
            t = np.clip(np.einsum("ij,ij->i", p - s, se) / den, 0.0, 1.0)[:, None]
            return np.linalg.norm(p - (s + t * se), axis=1)

        d_edge = np.minimum(_seg_d(query_pts, a, b), np.minimum(_seg_d(query_pts, b, c), _seg_d(query_pts, c, a)))
        cand_d = np.where(inside, dist_plane, d_edge)
        best = np.minimum(best, cand_d)
    return best


def _compute_prf1(
    pred_mesh: trimesh.Trimesh | None,
    ref_mesh: trimesh.Trimesh | None,
    tol_mm: float = 50.0,
    n_query: int = 6000,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    has_p = pred_mesh is not None and pred_mesh.area > 0 and len(pred_mesh.faces) > 0
    has_r = ref_mesh is not None and ref_mesh.area > 0 and len(ref_mesh.faces) > 0
    empty_pts = np.zeros((0, 3), dtype=float)
    empty_mask = np.zeros(0, dtype=bool)
    if not has_p and not has_r:
        return {"involved": False, "precision": None, "recall": None, "f1": None, "pred_pts": 0, "ref_pts": 0}, empty_pts, empty_pts, empty_mask
    if not has_p or not has_r:
        return {"involved": True, "precision": 0.0, "recall": 0.0, "f1": 0.0, "pred_pts": n_query if has_p else 0, "ref_pts": n_query if has_r else 0}, empty_pts, empty_pts, empty_mask

    np.random.seed(42)
    pred_pts, _ = trimesh.sample.sample_surface(pred_mesh, n_query)
    ref_pts, _ = trimesh.sample.sample_surface(ref_mesh, n_query)

    d_p2r = _exact_p2mesh_dist(pred_pts, ref_mesh)
    d_r2p = _exact_p2mesh_dist(ref_pts, pred_mesh)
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


def _render_f1_plan_overlay(work_dir: Path, out_png: Path, case_label: str) -> None:
    """图 1：F1 原始 CAD 墙线 + 自动识别轴网 + 自动识别墙体叠图。"""
    frames = json.loads((work_dir / "frames.json").read_text(encoding="utf-8"))
    parts = json.loads((work_dir / "parts_v01.json").read_text(encoding="utf-8"))
    raw_segs = json.loads((work_dir / "debug_f1_raw_wall_segs.json").read_text(encoding="utf-8"))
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
    ax.legend(loc="upper right", fontsize=8.8, markerscale=3.5, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(str(out_png), dpi=150)
    plt.close(fig)


def compare_v01(pred_ifc: str | Path, ref_ifc: str | Path, work_dir: str | Path) -> dict:
    _configure_cjk_font()
    pred_path = Path(pred_ifc).resolve()
    ref_path = Path(ref_ifc).resolve()
    wdir = Path(work_dir).resolve()
    vis_dir = wdir / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)

    pred_meshes = _extract_meshes_by_category(pred_path)
    ref_meshes = _extract_meshes_by_category(ref_path)

    per_cat: dict[str, dict] = {}
    f1_scores = []
    wall_pack = None

    for cat in ALL_CATS:
        p_mesh = trimesh.util.concatenate(pred_meshes[cat]) if pred_meshes[cat] else None
        r_mesh = trimesh.util.concatenate(ref_meshes[cat]) if ref_meshes[cat] else None
        st, p_pts, r_pts, hit_mask = _compute_prf1(p_mesh, r_mesh, tol_mm=50.0, n_query=6000)
        st["label_cn"] = CAT_LABELS_CN[cat]
        st["pred_count"] = len(pred_meshes[cat])
        st["ref_count"] = len(ref_meshes[cat])
        per_cat[cat] = st
        if st["involved"]:
            f1_scores.append(st["f1"])
        if cat == "wall":
            wall_pack = (p_pts, r_pts, hit_mask, st)

    approx_score = round(100.0 * float(np.mean(f1_scores)), 2) if f1_scores else 0.0

    # 生成 3 张直观对照图
    case_label = pred_path.stem
    p1 = vis_dir / "01_f1_plan_overlay.png"
    p2 = vis_dir / "02_3d_side_by_side.png"
    p3 = vis_dir / "03_wall_diff_topview.png"
    _render_f1_plan_overlay(wdir, p1, case_label)
    _render_3d_side_by_side(pred_meshes, ref_meshes, p2, case_label)
    if wall_pack is not None:
        _render_wall_diff_topview(*wall_pack, p3)

    report = {
        "note": "本报告为本地 50 mm 双向表面采样近似诊断，仅用于比较版本与定位误差，不等价于官方最终评分。",
        "pred_ifc": str(pred_path),
        "ref_ifc": str(ref_path),
        "approx_total_score_100": approx_score,
        "involved_categories": len(f1_scores),
        "categories": per_cat,
        "visuals": [str(p1), str(p2), str(p3)],
    }
    (wdir / "eval_v01_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="独立对照可视化与 50 mm 本地近似诊断（与生成端物理隔离）")
    parser.add_argument("--pred-ifc", required=True)
    parser.add_argument("--ref-ifc", required=True)
    parser.add_argument("--work-dir", required=True)
    args = parser.parse_args()
    rep = compare_v01(args.pred_ifc, args.ref_ifc, args.work_dir)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
