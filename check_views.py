# -*- coding: utf-8 -*-
"""视图检测总览：15 题（初赛 10 + 样题 5）建筑图视图数与楼层覆盖。"""
from __future__ import annotations

import sys
from pathlib import Path

import ezdxf

sys.path.insert(0, str(Path(__file__).parent / "src"))
from cad2bim.views.plan_splitter import detect_floor_plan_views  # noqa: E402

ezdsf_logger = None


def run_pack(root: Path, tag: str) -> tuple[int, int]:
    ok, tot = 0, 0
    for case in sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdigit()):
        p = case / "input" / "architecture.dxf"
        if not p.exists():
            continue
        tot += 1
        try:
            doc = ezdxf.readfile(str(p))
            v = detect_floor_plan_views(doc, discipline="arch")
            ids = [x["view_id"] for x in v]
            gl = sum(x["grid_line_count"] for x in v)
            gc = sum(x["grid_circle_count"] for x in v)
            inferred = sum(1 for x in v if x["frame_layer"].startswith("inferred"))
            print(f"  {tag}{case.name}: {len(v):2d} 视图 {ids}  轴{gl}/圆{gc}  自建{inferred}")
            ok += 1 if v else 0
        except Exception as e:  # noqa: BLE001
            print(f"  {tag}{case.name}: ERROR {e!r}")
    return ok, tot


if __name__ == "__main__":
    print("=== 初赛 preliminary ===")
    a, b = run_pack(Path("data/preliminary"), "P")
    print(f"  有视图题数 {a}/{b}")
    print("=== 样题 sample ===")
    c, d = run_pack(Path("data/sample"), "S")
    print(f"  有视图题数 {c}/{d}")
