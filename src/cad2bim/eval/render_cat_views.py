# -*- coding: utf-8 -*-
"""
隔离的全 8 类分品类 3D 蓝/橙叠加诊断图渲染器（严格位于 cad2bim.eval，仅供视觉复核）。

单题输出：
    `<work_dir>/visuals/04_cat_overlay_struct.png`（2x2：wall / slab / column / beam）
    `<work_dir>/visuals/05_cat_overlay_arch.png`（2x2：door / window / stair / railing）

命令行示例：
    python -m cad2bim.eval.render_cat_views --pred-ifc ... --ref-ifc ... --work-dir ...
    python -m cad2bim.eval.render_cat_views --out-root D:\\开发003\\artifacts\\sample --pack-dir D:\\开发003\\data\\sample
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
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from cad2bim.defaults import CJK_FONT_CANDIDATES
from cad2bim.eval.compare_v01 import ALL_CATS, IFC_CLASS_TO_CAT
from cad2bim.pipeline.run_registry import (
    read_conversion_metadata,
    resolve_latest_case_ifc,
    resolve_latest_run_dir,
)

STRUCT_CATS = [
    ("wall", "墙 (Wall)"),
    ("slab", "板/基础/屋面 (Slab)"),
    ("column", "柱 (Column)"),
    ("beam", "梁 (Beam)"),
]

ARCH_CATS = [
    ("door", "门 (Door)"),
    ("window", "窗/幕墙 (Window)"),
    ("stair", "楼梯 (Stair)"),
    ("railing", "栏杆 (Railing)"),
]


def _configure_cjk_font() -> None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((name for name in CJK_FONT_CANDIDATES if name in available), "DejaVu Sans")
    plt.rcParams["font.sans-serif"] = [chosen]
    plt.rcParams["axes.unicode_minus"] = False


def _extract_tris_all_cats(ifc_path: Path, max_tris: int = 8000) -> dict[str, np.ndarray]:
    f = ifcopenshell.open(str(ifc_path))
    s = ifcopenshell.geom.settings()
    s.set("use-world-coords", True)
    it = ifcopenshell.geom.iterator(s, f, 8)
    buckets: dict[str, list[np.ndarray]] = {k: [] for k in ALL_CATS}
    if it.initialize():
        while True:
            sh = it.get()
            cat = IFC_CLASS_TO_CAT.get(sh.type)
            if cat in buckets:
                verts = np.asarray(sh.geometry.verts, dtype=np.float32).reshape(-1, 3)
                faces = np.asarray(sh.geometry.faces, dtype=np.int32).reshape(-1, 3)
                if len(verts) and len(faces):
                    buckets[cat].append(verts[faces])
            if not it.next():
                break
    out: dict[str, np.ndarray] = {}
    for k in ALL_CATS:
        if not buckets[k]:
            out[k] = np.empty((0, 3, 3), dtype=np.float32)
            continue
        arr = np.concatenate(buckets[k], axis=0)
        if len(arr) > max_tris:
            step = int(np.ceil(len(arr) / max_tris))
            arr = arr[::step]
        out[k] = arr
    return out


def _render_grid(
    cid: str,
    group_title: str,
    cats: list[tuple[str, str]],
    p_tris: dict[str, np.ndarray],
    r_tris: dict[str, np.ndarray],
    out_path: Path,
) -> Path:
    fig = plt.figure(figsize=(14, 11), facecolor="#0f172a")
    fig.suptitle(f"题 {cid} · {group_title}（蓝=我方 pred ｜ 橙=参考 ref）", color="#f8fafc", fontsize=15, y=0.98)

    for idx, (cat, label) in enumerate(cats, start=1):
        ax = fig.add_subplot(2, 2, idx, projection="3d", facecolor="#0f172a")
        pt, rt = p_tris[cat], r_tris[cat]
        pts_all = []
        if len(rt):
            ax.add_collection3d(Poly3DCollection(rt, facecolors=(0.98, 0.45, 0.09, 0.35), edgecolors="none"))
            pts_all.append(rt.reshape(-1, 3))
        if len(pt):
            ax.add_collection3d(Poly3DCollection(pt, facecolors=(0.23, 0.51, 0.96, 0.55), edgecolors="none"))
            pts_all.append(pt.reshape(-1, 3))
        if pts_all:
            cat_all = np.vstack(pts_all)
            mn, mx = cat_all.min(0), cat_all.max(0)
            mid = 0.5 * (mn + mx)
            span = max(float((mx - mn).max()) * 0.55, 1.0)
            ax.set_xlim(mid[0] - span, mid[0] + span)
            ax.set_ylim(mid[1] - span, mid[1] + span)
            ax.set_zlim(mid[2] - span, mid[2] + span)
        ax.view_init(elev=24, azim=-48)
        ax.set_title(f"{label}  (pred={len(pt)} tris | ref={len(rt)} tris)", color="#e2e8f0", fontsize=12)
        ax.tick_params(colors="#94a3b8", labelsize=7)
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_facecolor((0.1, 0.14, 0.22, 0.6))
            pane.set_edgecolor((0.25, 0.32, 0.42, 0.4))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(str(out_path), dpi=130, facecolor="#0f172a")
    plt.close(fig)
    return out_path


def render_cat_overlay_grid(pred_ifc: str | Path, ref_ifc: str | Path, work_dir: str | Path) -> list[Path]:
    _configure_cjk_font()
    p_tris = _extract_tris_all_cats(Path(pred_ifc))
    r_tris = _extract_tris_all_cats(Path(ref_ifc))
    wdir = Path(work_dir)
    cid = wdir.name
    vis = wdir / "visuals"
    p_struct = _render_grid(cid, "主体结构 3D 蓝/橙叠加诊断", STRUCT_CATS, p_tris, r_tris, vis / "04_cat_overlay_struct.png")
    p_arch = _render_grid(cid, "门窗梯栏 3D 蓝/橙叠加诊断", ARCH_CATS, p_tris, r_tris, vis / "05_cat_overlay_arch.png")
    return [p_struct, p_arch]


def main() -> None:
    parser = argparse.ArgumentParser(description="渲染全 8 类分品类 3D 蓝/橙叠加诊断图（单题或批量）")
    parser.add_argument("--pred-ifc", default=None)
    parser.add_argument("--ref-ifc", default=None)
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--case-id", default=None, help="可选：当 --pred-ifc 为批次目录时指定题号")
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument("--pack-dir", type=Path, default=None)
    parser.add_argument("--cases", nargs="*", default=None)
    args = parser.parse_args()

    if args.out_root and args.pack_dir:
        root = resolve_latest_run_dir(args.out_root)
        pack = args.pack_dir.resolve()
        run_meta = read_conversion_metadata(root)
        print(
            f"[cat_views] 自动锁定最新转换批次：{root} | "
            f"run_id={run_meta['run_id']} | conversion_generated_at={run_meta['generated_at'] or '-'}"
        )
        if args.cases:
            cids = list(args.cases)
        else:
            batch_p = root / "batch_v01_summary.json"
            if batch_p.exists():
                cids = [r["case_id"] for r in json.loads(batch_p.read_text(encoding="utf-8"))["cases"]]
            else:
                cids = sorted(p.name for p in root.iterdir() if p.is_dir() and (p / f"{p.name}.ifc").exists())
        for cid in cids:
            outs = render_cat_overlay_grid(root / cid / f"{cid}.ifc", pack / cid / "reference.ifc", root / cid)
            for o in outs:
                print(o)
    elif args.pred_ifc and args.ref_ifc and args.work_dir:
        pred_p = Path(args.pred_ifc).resolve()
        if pred_p.is_dir():
            pred_p = resolve_latest_case_ifc(pred_p, case_id=args.case_id or Path(args.work_dir).resolve().name)
        for o in render_cat_overlay_grid(pred_p, args.ref_ifc, args.work_dir):
            print(o)
    else:
        parser.error("请提供 (--pred-ifc --ref-ifc --work-dir) 或 (--out-root --pack-dir)")


if __name__ == "__main__":
    main()
