# -*- coding: utf-8 -*-
"""
开发003 本地验收环境自检脚本（严格位于隔离评测模块 cad2bim.eval）。

命令行示例：
    python -m cad2bim.eval.env_check
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REQUIRED_PACKAGES = [
    "ifcopenshell",
    "ezdxf",
    "shapely",
    "scipy",
    "numpy",
    "matplotlib",
    "trimesh",
    "pytest",
    "cad2bim",
]

SAMPLE_CASE_IDS = ["001", "002", "003", "004", "005"]


def find_bimvision() -> Path | None:
    candidates = [
        Path(r"C:\Program Files\Datacomp\BIMvision\BIMvision.exe"),
        Path(r"C:\Program Files (x86)\Datacomp\BIMvision\BIMvision.exe"),
    ]
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.append(Path(local_app) / "Programs" / "Datacomp" / "BIMvision" / "BIMvision.exe")
        candidates.append(Path(local_app) / "BIMvision" / "BIMvision.exe")
    for p in candidates:
        if p.exists():
            return p
    for root_str in (r"C:\Program Files", r"C:\Program Files (x86)"):
        root = Path(root_str)
        if not root.exists():
            continue
        for pat in ("*BIMvision*/BIMvision.exe", "*Datacomp*/*/BIMvision.exe"):
            try:
                for hit in root.glob(pat):
                    return hit
            except PermissionError:
                continue
    return None


def find_blender() -> Path | None:
    roots = [
        Path(r"C:\Program Files\Blender Foundation"),
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "BlenderPortable",
    ]
    for r in roots:
        if r.exists():
            for hit in sorted(r.glob("*/blender.exe")):
                return hit
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="检查开发003本地 CAD2BIM 与三维验收环境")
    parser.add_argument("--out-root", type=Path, default=Path(r"D:\开发003\artifacts\sample"))
    args = parser.parse_args()
    out_root = args.out_root.resolve()

    all_ok = True
    rows: list[tuple[str, str, str]] = []

    rows.append(("Python", "OK", f"{sys.version.split()[0]} ({sys.executable})"))

    for pkg in REQUIRED_PACKAGES:
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "installed")
            rows.append((f"包: {pkg}", "OK", str(ver)))
        except Exception as exc:
            rows.append((f"包: {pkg}", "MISSING", str(exc)))
            all_ok = False

    bimvision = find_bimvision()
    if bimvision:
        rows.append(("桌面查看器: BIMvision", "OK", str(bimvision)))
    else:
        rows.append(("桌面查看器: BIMvision", "WARN", "可选桌面查看器，未安装；浏览器离线 3D 已就绪"))

    blender = find_blender()
    if blender:
        rows.append(("桌面查看器: Blender", "OK", str(blender)))
    else:
        rows.append(("桌面查看器: Blender", "WARN", "未检测到 blender.exe（可选）"))

    report_html = out_root / "v09_验收报告.html"
    if report_html.exists() and report_html.stat().st_size > 0:
        rows.append(("验收报告: v09_验收报告.html", "OK", f"{report_html.stat().st_size:,} bytes"))
    else:
        rows.append(("验收报告: v09_验收报告.html", "MISSING", str(report_html)))
        all_ok = False

    for cid in SAMPLE_CASE_IDS:
        cdir = out_root / cid
        required_files = [
            cdir / f"{cid}.ifc",
            cdir / "visuals" / "01_f1_plan_overlay.png",
            cdir / "visuals" / "02_3d_side_by_side.png",
            cdir / "visuals" / "03_wall_diff_topview.png",
            cdir / "3d_viewer.html",
        ]
        missing = [str(p.relative_to(out_root)) for p in required_files if not p.exists() or p.stat().st_size == 0]
        if not missing:
            rows.append((f"样本产物: {cid}", "OK", "5/5 齐全 (IFC + 3PNG + 3D页)"))
        else:
            rows.append((f"样本产物: {cid}", "MISSING", "缺: " + ", ".join(missing)))
            all_ok = False

    print("=" * 78)
    print(f"{'检查项':<28} {'状态':<8} 详情")
    print("-" * 78)
    for name, status, detail in rows:
        print(f"{name:<28} {status:<8} {detail}")
    print("=" * 78)
    print("总结：", "全部就绪，可直接验收！" if all_ok else "存在缺失项，请按上表补齐。")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
