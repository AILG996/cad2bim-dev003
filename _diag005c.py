"""005：图名、两套轴网（主区 vs D 区）的空间分布，判断视图框选错了哪一片。"""

import math
import re
import sys
from collections import defaultdict

import ezdxf

sys.path.insert(0, "src")
from cad2bim.geo.grid_aligner import _extract_axes_in_view  # noqa: E402
from cad2bim.io.spec_parser import parse_instruction  # noqa: E402
from cad2bim.views.dxf_utils import get_text_anchor_xy, get_text_content  # noqa: E402
from cad2bim.views.plan_splitter import detect_floor_plan_views, parse_floor_plan_title  # noqa: E402

doc = ezdxf.readfile("data/preliminary/005/input/architecture.dxf")
spec = parse_instruction(__import__("pathlib").Path("data/preliminary/005/instruction.md"))
print("origin_axes", spec.get("origin_axes"), "pos_x", spec.get("pos_x_axes"), "pos_y", spec.get("pos_y_axes"))
for s in spec.get("axis_spacings_mm", [])[:6]:
    print("  spec", s.get("from_axis"), "->", s.get("to_axis"), s.get("distance_mm"))

views = detect_floor_plan_views(doc, "arch")
print("\nviews:")
for v in views:
    x0, y0, x1, y1 = v["bbox_mm"]
    va, ha = _extract_axes_in_view(doc, v["bbox_mm"])
    print(f"  {v['view_id']:8s} bbox=({x0/1000:.0f},{y0/1000:.0f})-({x1/1000:.0f},{y1/1000:.0f}) "
          f"axes_v={sorted(va)[:9]} axes_h={sorted(ha)[:9]}")

print("\n顶层图名:")
for e in doc.modelspace().query("TEXT MTEXT"):
    t = (get_text_content(e) or "").strip()
    p = parse_floor_plan_title(t)
    if p:
        x, y = get_text_anchor_xy(e)
        print(f"  {t:26s} -> {p['view_id']:6s} @({x/1000:.1f},{y/1000:.1f})")

print("\nD 区轴号标签出现位置（块内）:")
loc = defaultdict(list)
for e in doc.modelspace().query("INSERT"):
    try:
        subs = list(e.virtual_entities())
    except Exception:  # noqa: BLE001
        continue
    for s in subs:
        if s.dxftype() == "INSERT" and getattr(s, "attribs", None):
            for a in s.attribs:
                lbl = (a.dxf.text or "").strip()
                if re.fullmatch(r"D-[0-9A-Z]+", lbl):
                    try:
                        p = s.dxf.insert
                        loc[lbl].append((round(p.x / 1000), round(p.y / 1000)))
                    except Exception:  # noqa: BLE001
                        pass
for k in sorted(loc)[:14]:
    print(f"  {k:7s} n={len(loc[k]):2d} first={loc[k][:3]}")
