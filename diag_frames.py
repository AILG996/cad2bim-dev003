# -*- coding: utf-8 -*-
"""逐图框定位 detect_floor_plan_views 的丢弃原因。"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import ezdxf

sys.path.insert(0, str(Path(__file__).parent / "src"))

from cad2bim.views.dxf_utils import (  # noqa: E402
    get_text_anchor_xy,
    get_text_content,
    is_grid_bubble_layer,
    is_grid_line_layer,
    iter_grid_entities,
)
from cad2bim.views.plan_splitter import (  # noqa: E402
    _collect_candidate_frames,
    _dedupe_titles_in_frame,
    _split_multi_plan_frame,
    parse_floor_plan_title,
)


def _height(ent) -> float:
    try:
        if ent.dxftype() == "MTEXT":
            return float(ent.dxf.get("char_height", 0.0) or 0.0)
        return float(ent.dxf.get("height", 0.0) or 0.0)
    except Exception:  # noqa: BLE001
        return 0.0


def run(path: str, label: str) -> None:
    doc = ezdxf.readfile(path)
    msp = doc.modelspace()
    frames = _collect_candidate_frames(msp, 15000.0, 10000.0)

    titles = []
    for ent in msp.query("TEXT MTEXT"):
        t = get_text_content(ent)
        parsed = parse_floor_plan_title(t)
        if parsed is None:
            continue
        x, y = get_text_anchor_xy(ent)
        titles.append(
            {**parsed, "x": x, "y": y, "layer": ent.dxf.layer, "height": _height(ent), "title_text": t}
        )

    gl, gc = [], []
    for ent in iter_grid_entities(doc):
        et, ly = ent.dxftype(), ent.dxf.layer
        if et == "LINE" and is_grid_line_layer(ly):
            s, e = ent.dxf.start, ent.dxf.end
            if math.hypot(e.x - s.x, e.y - s.y) >= 2000.0:
                gl.append(((s.x + e.x) / 2, (s.y + e.y) / 2))
        elif et == "CIRCLE" and is_grid_bubble_layer(ly):
            r = float(ent.dxf.radius)
            if 120.0 <= r <= 1500.0:
                c = ent.dxf.center
                gc.append((float(c.x), float(c.y)))

    print(f"\n######## {label} ########")
    print(f"候选图框 {len(frames)} | 命中标题 {len(titles)} -> {[t['title_text'] for t in titles]}")
    print(f"轴线中点(>=2m) {len(gl)} | 轴号圆(120-1500mm) {len(gc)}")

    for i, (x0, y0, x1, y1, layer) in enumerate(frames):
        inside = [t for t in titles if x0 <= t["x"] <= x1 and y0 <= t["y"] <= y1]
        if not inside:
            continue
        dd = _dedupe_titles_in_frame(inside)
        g = sum(1 for gx, gy in gl if x0 <= gx <= x1 and y0 <= gy <= y1)
        c = sum(1 for cx, cy in gc if x0 <= cx <= x1 and y0 <= cy <= y1)
        vids = [d["view_id"] for d in dd]
        if len(dd) >= 4:
            verdict = f"跳过·疑似目录（{len(dd)}个 {vids}）"
        elif len(dd) == 1:
            ok = (g + c) >= 4
            verdict = f"整框 -> {'OK' if ok else '丢弃·轴网不足'} g={g} c={c}"
        else:
            sp = _split_multi_plan_frame((x0, y0, x1, y1), dd)
            if not sp:
                verdict = f"丢弃·多标题切分失败（{len(dd)}个，间距判为目录）"
            else:
                sub = []
                for (sx0, sy0, sx1, sy1), t in sp:
                    sg = sum(1 for gx, gy in gl if sx0 <= gx <= sx1 and sy0 <= gy <= sy1)
                    sc = sum(1 for cx, cy in gc if sx0 <= cx <= sx1 and sy0 <= cy <= sy1)
                    sub.append(f"{t['view_id']}:g{sg}+c{sc}{'' if (sg + sc) >= 4 else '=丢'}")
                verdict = "切分 " + " ".join(sub)
        w, h = (x1 - x0) / 1000, (y1 - y0) / 1000
        print(f"  F{i:02d} {w:5.0f}x{h:4.0f}m {layer[:20]:20s} 题{len(dd)} g={g:3d} c={c:3d} | {verdict}")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for case in sorted(p for p in root.iterdir() if p.is_dir()):
        for kind, f in (("arch", "architecture.dxf"), ("struct", "structure.dxf")):
            p = case / "input" / f
            if p.exists():
                try:
                    run(str(p), f"{case.name}/{kind}")
                except Exception as e:  # noqa: BLE001
                    print(f"  !! {case.name}/{kind} {e!r}")
