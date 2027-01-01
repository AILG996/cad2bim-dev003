# -*- coding: utf-8 -*-
"""探针2：005 F1/F2 框内全部合法轴号文字 + 气泡圈配对 + 贴线距离。"""
import sys, math, re
sys.path.insert(0, 'src')
import ezdxf
from cad2bim.views.plan_splitter import detect_floor_plan_views
from cad2bim.views.dxf_utils import (
    iter_grid_entities, is_grid_line_layer, is_grid_bubble_layer,
    get_text_content, get_text_candidate_points,
)
from cad2bim.geo.grid_aligner import VALID_AXIS_LABEL_RE

OUT = open('tools/_probe_005_f2.out.txt', 'w', encoding='utf-8')
def p(*args):
    OUT.write(" ".join(str(a) for a in args) + "\n"); OUT.flush()

doc = ezdxf.readfile('data/preliminary/005/input/architecture.dxf')
views = detect_floor_plan_views(doc)
for v in views:
    if v['view_id'] not in ('F1', 'F2'):
        continue
    x0, y0, x1, y1 = v['bbox_mm']
    p(f"===== {v['view_id']} =====")
    texts, circles, hlines, vlines = [], [], [], []
    for ent in iter_grid_entities(doc):
        et = ent.dxftype(); ly = ent.dxf.layer
        if et in ('TEXT', 'MTEXT'):
            pts = get_text_candidate_points(ent)
            if not pts or not any(x0 <= a <= x1 and y0 <= b <= y1 for a, b in pts):
                continue
            t = get_text_content(ent).strip()
            if VALID_AXIS_LABEL_RE.match(t):
                texts.append((t, ly, sum(a for a, _ in pts)/len(pts), sum(b for _, b in pts)/len(pts)))
        elif et == 'CIRCLE' and is_grid_bubble_layer(ly):
            c = ent.dxf.center
            if x0 <= c.x <= x1 and y0 <= c.y <= y1 and 120.0 <= float(ent.dxf.radius) <= 1500.0:
                circles.append((float(c.x), float(c.y), float(ent.dxf.radius)))
        elif et == 'LINE' and is_grid_line_layer(ly):
            s, e = ent.dxf.start, ent.dxf.end
            mx, my = (s.x+e.x)/2, (s.y+e.y)/2
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            dx, dy = abs(e.x-s.x), abs(e.y-s.y)
            if dy < 10.0 and dx >= 4000.0:
                hlines.append(my)
            elif dx < 10.0 and dy >= 4000.0:
                vlines.append(mx)
    p(f"  合法轴号文字 {len(texts)} 个 / 气泡圈 {len(circles)} 个 / 横线 {len(hlines)} / 竖线 {len(vlines)}")
    # 每个气泡圈找 1.6r 内最近文字
    used = set()
    for (cx, cy, r) in circles:
        best, bd = None, r * 1.6 + 1
        for i, (t, ly, tx, ty) in enumerate(texts):
            d = math.hypot(tx - cx, ty - cy)
            if d <= r * 1.6 and d < bd:
                best, bd = (i, t, ly), d
        if best:
            used.add(best[0])
            dh = min((abs(cy - y) for y in hlines), default=9e9)
            dv = min((abs(cx - x) for x in vlines), default=9e9)
            p(f"  圈({cx:.0f},{cy:.0f}) r={r:.0f} -> {best[1]!r} @{best[2]} 距横轴{dh:.0f} 距竖轴{dv:.0f}")
    p("  未配对文字:")
    for i, (t, ly, tx, ty) in enumerate(texts):
        if i not in used:
            p(f"    {t!r} @{ly} ({tx:.0f},{ty:.0f})")
OUT.close()
print("PROBE2_DONE")
