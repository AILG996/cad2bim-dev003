# -*- coding: utf-8 -*-
"""标题落点 vs 图框覆盖关系：确认是"框没认出来"还是"标题在框外"。"""
from __future__ import annotations

import sys
from pathlib import Path

import ezdxf

sys.path.insert(0, str(Path(__file__).parent / "src"))

from cad2bim.views.dxf_utils import get_text_anchor_xy, get_text_content  # noqa: E402
from cad2bim.views.plan_splitter import (  # noqa: E402
    _collect_candidate_frames,
    parse_floor_plan_title,
)


def probe(path: str, label: str) -> None:
    doc = ezdxf.readfile(path)
    msp = doc.modelspace()
    frames = _collect_candidate_frames(msp, 15000.0, 10000.0)
    titles = []
    for ent in msp.query("TEXT MTEXT"):
        t = get_text_content(ent)
        if parse_floor_plan_title(t):
            x, y = get_text_anchor_xy(ent)
            titles.append((t, x, y, ent.dxf.layer))

    print(f"\n===== {label} =====")
    xs = [f[0] for f in frames] + [f[2] for f in frames]
    ys = [f[1] for f in frames] + [f[3] for f in frames]
    print(f"图框范围 X[{min(xs)/1000:.0f},{max(xs)/1000:.0f}]m Y[{min(ys)/1000:.0f},{max(ys)/1000:.0f}]m  共{len(frames)}个")
    print(f"标题范围 X[{min(t[1] for t in titles)/1000:.0f},{max(t[1] for t in titles)/1000:.0f}]m "
          f"Y[{min(t[2] for t in titles)/1000:.0f},{max(t[2] for t in titles)/1000:.0f}]m  共{len(titles)}个")
    for t, x, y, ly in titles:
        owner = [i for i, (x0, y0, x1, y1, _) in enumerate(frames) if x0 <= x <= x1 and y0 <= y <= y1]
        print(f"  {t:14s} @({x/1000:7.1f},{y/1000:7.1f})m layer={ly[:16]:16s} 落入框: {owner if owner else '★无'}")

    print("  --- 图框清单 ---")
    for i, (x0, y0, x1, y1, ly) in enumerate(frames):
        print(f"  F{i:02d} ({x0/1000:8.1f},{y0/1000:7.1f})-({x1/1000:8.1f},{y1/1000:7.1f}) "
              f"{(x1-x0)/1000:6.0f}x{(y1-y0)/1000:5.0f}m {ly[:24]}")


if __name__ == "__main__":
    for case, kind in (("P001", "arch"), ("P002", "arch")):
        p = Path("data/_cmp") / case / "input" / "architecture.dxf"
        if p.exists():
            probe(str(p), f"{case}/arch")
