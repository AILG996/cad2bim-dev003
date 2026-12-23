"""008：核对 1/0A 轴号气泡中心与真实轴线位置的偏差。"""

import math
import sys
from collections import defaultdict

import ezdxf

sys.path.insert(0, "src")
from cad2bim.geo.grid_aligner import _extract_axes_in_view  # noqa: E402
from cad2bim.views.dxf_utils import (  # noqa: E402
    get_text_anchor_xy,
    get_text_content,
    is_grid_bubble_layer,
    is_grid_line_layer,
    iter_grid_entities,
)

doc = ezdxf.readfile("data/preliminary/008/input/architecture.dxf")
views = __import__("json").loads(open("artifacts/prelim/008/views.json", encoding="utf-8").read())
f1 = next(v for v in views if v["view_id"] == "F1")
x0, y0, x1, y1 = f1["bbox_mm"]
print("F1 bbox(mm)", [round(a) for a in (x0, y0, x1, y1)])

v_axes, h_axes = _extract_axes_in_view(doc, f1["bbox_mm"])
print("extracted v(横坐标/数字轴)", {k: round(v) for k, v in sorted(v_axes.items(), key=lambda kv: kv[1])[:10]})
print("extracted h(纵坐标/字母轴)", {k: round(v) for k, v in sorted(h_axes.items(), key=lambda kv: kv[1])[:10]})

# 轴号气泡（CIRCLE + TEXT）位置
bub = []
for ent in iter_grid_entities(doc):
    if ent.dxftype() == "CIRCLE" and is_grid_bubble_layer(ent.dxf.layer):
        c = ent.dxf.center
        if x0 <= c.x <= x1 and y0 <= c.y <= y1:
            bub.append((float(c.x), float(c.y), float(ent.dxf.radius)))
print("bubbles in F1:", len(bub))

# 找标着 1/0A / A / 1/01 / 1 的文字位置
want = {"1/0A", "A", "1/01", "1", "B", "1/D", "D"}
for ent in iter_grid_entities(doc):
    if ent.dxftype() in ("TEXT", "MTEXT"):
        t = (get_text_content(ent) or "").strip()
        if t in want:
            x, y = get_text_anchor_xy(ent)
            if x0 <= x <= x1 and y0 <= y <= y1:
                print(f"   label {t:6s} @({round(x)},{round(y)})")
    elif ent.dxftype() == "INSERT" and ent.attribs:
        for a in ent.attribs:
            t = (a.dxf.text or "").strip()
            if t in want:
                p = ent.dxf.insert
                if x0 <= p.x <= x1 and y0 <= p.y <= y1:
                    print(f"   attrib {t:6s} @({round(p.x)},{round(p.y)})")
