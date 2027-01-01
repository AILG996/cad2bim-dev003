# -*- coding: utf-8 -*-
"""R259 追证：001 F1 帧里 13@221176/14@240858 是真轴还是邻框/详图污染。
查 (a) 这两个 x 处有没有网格层长竖线+多段 (b) 轴号气泡文字 y 分布 (c) 帧 bbox 边界。"""
import json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import ezdxf
from cad2bim.views.dxf_utils import iter_grid_entities, is_grid_line_layer, get_text_content, get_text_candidate_points

q = "001"
root = os.path.join(os.path.dirname(__file__), "..", "data", "preliminary", q, "input")
doc = ezdxf.readfile(os.path.join(root, "architecture.dxf"))
v6 = os.path.join(os.path.dirname(__file__), "..", "artifacts", "prelim_v6", q)
frames = json.load(open(os.path.join(v6, "frames.json"), encoding="utf-8"))
if isinstance(frames, dict):
    frames = list(frames.values())
fr = next((f for f in frames if f.get("view_id") == "F1"), frames[0])
va = fr["v_axes_dxf_mm"]
print("F1 v_axes:", va)
print("frame bbox:", fr.get("origin_dxf_mm"), "check frames.json keys:", [k for k in fr if "bbox" in k.lower()])

xs = sorted(va.values())
span = xs[-1] - xs[0]
print("axis coord span=%.0f, median gap=%.0f" % (span, float(np.median(np.diff(xs)))))

# 视图框边界：用 frames 的轴集合最小包络 + 检查 13/14 气泡位置
OUT = open(os.path.join(os.path.dirname(__file__), "_mono_001.out.txt"), "w", encoding="utf-8")
targets = {"13", "14"}
for ent in iter_grid_entities(doc):
    et = ent.dxftype()
    ly = ent.dxf.layer
    if et in ("TEXT", "MTEXT"):
        t = get_text_content(ent).strip()
        if t in targets:
            pts = get_text_candidate_points(ent)
            if pts:
                mx = sum(p[0] for p in pts) / len(pts)
                my = sum(p[1] for p in pts) / len(pts)
                OUT.write("text %r @(%0.0f, %0.0f) layer=%s h=%0.1f\n" % (t, mx, my, ly, (pts[0][1] if False else 0)))
    elif et == "LINE" and is_grid_line_layer(ly):
        s, e = ent.dxf.start, ent.dxf.end
        if abs(e.x - s.x) < 10 and abs(e.y - s.y) >= 4000:
            mx = (s.x + e.x) / 2
            for want in (221176, 240858, 202381, 233881):
                if abs(mx - want) < 300:
                    OUT.write("vline x=%.0f len=%.0f ymid=%.0f layer=%s (near %d)\n" % (mx, abs(e.y - s.y), (s.y+e.y)/2, ly, want))
OUT.close()
print(open(os.path.join(os.path.dirname(__file__), "_mono_001.out.txt"), encoding="utf-8").read()[:3000])
