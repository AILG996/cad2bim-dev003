# -*- coding: utf-8 -*-
"""探针：005 F1/F2 视图内水平轴（A-E）提取失败原因。输出到 tools/_probe_005_f1.out.txt"""
import sys
sys.path.insert(0, 'src')
import ezdxf
from cad2bim.views.plan_splitter import detect_floor_plan_views
from cad2bim.views.dxf_utils import (
    iter_grid_entities, is_grid_line_layer, is_grid_bubble_layer,
    get_text_content, get_text_candidate_points,
)

OUT = open('tools/_probe_005_f1.out.txt', 'w', encoding='utf-8')
def p(*args):
    line = " ".join(str(a) for a in args)
    OUT.write(line + "\n")
    OUT.flush()

doc = ezdxf.readfile('data/preliminary/005/input/architecture.dxf')
views = detect_floor_plan_views(doc)
for v in views:
    if v['view_id'] not in ('F1', 'F2'):
        continue
    x0, y0, x1, y1 = v['bbox_mm']
    p(f"===== {v['view_id']} bbox=({x0:.0f},{y0:.0f})-({x1:.0f},{y1:.0f}) =====")
    txt_hits = []
    circ = []
    h_lines = []
    for ent in iter_grid_entities(doc):
        et = ent.dxftype()
        ly = ent.dxf.layer
        if et in ('TEXT', 'MTEXT'):
            pts = get_text_candidate_points(ent)
            if not pts or not any(x0 <= px <= x1 and y0 <= py <= y1 for px, py in pts):
                continue
            t = get_text_content(ent).strip()
            if t in ('A', 'B', 'C', 'D', 'E', '1', '2', '23'):
                mx = sum(q[0] for q in pts) / len(pts)
                my = sum(q[1] for q in pts) / len(pts)
                txt_hits.append((t, ly, round(mx), round(my)))
        elif et == 'CIRCLE' and is_grid_bubble_layer(ly):
            c = ent.dxf.center
            if x0 <= c.x <= x1 and y0 <= c.y <= y1:
                r = float(ent.dxf.radius)
                if 120.0 <= r <= 1500.0:
                    circ.append((round(c.x), round(c.y), round(r)))
        elif et == 'LINE' and is_grid_line_layer(ly):
            s, e = ent.dxf.start, ent.dxf.end
            mx, my = (s.x + e.x) / 2, (s.y + e.y) / 2
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            dx, dy = abs(e.x - s.x), abs(e.y - s.y)
            if dy < 10.0 and dx >= 4000.0:
                h_lines.append(round(my))
    p(f"  气泡圈(grid层,120<=r<=1500): {len(circ)}  样例: {circ[:8]}")
    hs = sorted(set(h_lines))
    p(f"  水平长轴线(>=4000): n={len(h_lines)} 去重 ys={hs[:14]}")
    from collections import Counter
    p(f"  轴号文字计数: {dict(Counter(t for t, *_ in txt_hits))}")
    for t, ly, mx, my in txt_hits[:50]:
        p(f"    {t!r} layer={ly} @({mx},{my})")
OUT.close()
print("PROBE_DONE")
