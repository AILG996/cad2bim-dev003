"""010 视图分区（bbox）真因量化：轴号气泡的空间分布 vs 三个视图框的覆盖关系。

要回答的三个问题（按 RUNBOOK 8.3 定的方向）：
1. 010 建筑图的轴号气泡一共聚成几簇？每簇（= 一张图的轴网）占据什么 X/Y 范围？
2. 现有三个视图框落在哪：是**整体偏移**到别的位置，还是**尺寸过小**只盖住一角？
3. 每簇气泡所在区域里，网格层的**长线段（>=4000）**有多少条？—— 决定「把框修正后能不能真取到轴线」

只读诊断。跑法： python _010_bbox.py [010]
"""

import collections
import json
import sys

import ezdxf

sys.path.insert(0, "src")

from cad2bim.geo.grid_aligner import VALID_AXIS_LABEL_RE  # noqa: E402
from cad2bim.views.dxf_utils import (  # noqa: E402
    get_text_candidate_points,
    is_grid_bubble_layer,
    is_grid_line_layer,
    iter_grid_entities,
)

case = sys.argv[1] if len(sys.argv) > 1 else "010"


def text_of(e):
    try:
        return e.text if e.dxftype() == "MTEXT" else (e.dxf.get("text", "") or "")
    except Exception:  # noqa: BLE001
        return ""


for kind in ("architecture",):
    doc = ezdxf.readfile(f"data/preliminary/{case}/input/{kind}.dxf")
    flat = list(iter_grid_entities(doc))

    # 1) 取全部轴号气泡：bubble 层 CIRCLE + 1.6r 内合法轴号文字（与通道 B 同口径）
    circles, texts = [], []
    for e in flat:
        try:
            ly = e.dxf.layer
        except Exception:  # noqa: BLE001
            ly = ""
        if e.dxftype() == "CIRCLE" and is_grid_bubble_layer(ly):
            try:
                r = float(e.dxf.radius)
                c = e.dxf.center
            except Exception:  # noqa: BLE001
                continue
            if 120.0 <= r <= 1500.0:
                circles.append((float(c.x), float(c.y), r, ly))
        elif e.dxftype() in ("TEXT", "MTEXT"):
            pts = get_text_candidate_points(e)
            t = text_of(e).strip()
            if pts and t and VALID_AXIS_LABEL_RE.match(t):
                texts.append((t, pts))

    bubbles = []
    for cx, cy, r, ly in circles:
        lim = r * 1.6
        best, bd = None, lim + 1.0
        for t, pts in texts:
            d = min(((px - cx) ** 2 + (py - cy) ** 2) ** 0.5 for px, py in pts)
            if d <= lim and d < bd:
                bd, best = d, t
        if best is not None:
            bubbles.append((best, cx, cy, r, ly))
    print(f"[{kind}] circle_candidates={len(circles)} bubbles(labelled)={len(bubbles)}")
    print("  bubble layers:", dict(collections.Counter(b[4] for b in bubbles).most_common(6)))
    lab = collections.Counter(b[0] for b in bubbles)
    print(f"  distinct labels={len(lab)} top:", dict(lab.most_common(12)))

    # 2) 气泡空间聚类（简单网格法：先按 X 分簇，簇内再按 Y 分）
    def cluster(vals, tol):
        vs = sorted(vals)
        out, cur = [], [vs[0]]
        for v in vs[1:]:
            if v - cur[-1] <= tol:
                cur.append(v)
            else:
                out.append(cur)
                cur = [v]
        out.append(cur)
        return out

    xs = cluster([b[1] for b in bubbles], 12000.0)
    groups = []
    for gx in xs:
        sub = [b for b in bubbles if any(abs(b[1] - v) <= 1 for v in gx)]
        ys = cluster([b[2] for b in sub], 12000.0) if sub else []
        for gy in ys:
            members = [b for b in sub if any(abs(b[2] - v) <= 1 for v in gy)]
            if len(members) >= 4:
                groups.append(members)
    print(f"\n  bubble spatial groups(>=4) = {len(groups)}")

    # 3) 每簇：范围、标签数、该范围内网格层长线段数
    def seg_iter():
        for e in flat:
            try:
                ly = e.dxf.layer
            except Exception:  # noqa: BLE001
                ly = ""
            if not is_grid_line_layer(ly):
                continue
            et = e.dxftype()
            if et == "LINE":
                yield ((e.dxf.start.x, e.dxf.start.y), (e.dxf.end.x, e.dxf.end.y), ly)
            elif et == "LWPOLYLINE":
                pts = [(float(p[0]), float(p[1])) for p in e.get_points()]
                for a, b in zip(pts, pts[1:]):
                    yield (a, b, ly)

    allsegs = list(seg_iter())
    print(f"  grid-layer segments total = {len(allsegs)}")

    def count_long(x0, y0, x1, y1, minlen=4000.0):
        lv = lh = sv = sh = 0
        for (ax, ay), (bx, by), _ in allsegs:
            mx, my = (ax + bx) / 2, (ay + by) / 2
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            dx, dy = abs(bx - ax), abs(by - ay)
            if dx < 10 and dy >= minlen:
                lv += 1
            elif dy < 10 and dx >= minlen:
                lh += 1
            elif dx <= 10:
                sv += 1
            elif dy <= 10:
                sh += 1
        return lv, lh, sv, sh

    for gi, g in enumerate(groups):
        gx0 = min(b[1] for b in g) - 4000
        gx1 = max(b[1] for b in g) + 4000
        gy0 = min(b[2] for b in g) - 4000
        gy1 = max(b[2] for b in g) + 4000
        lv, lh, sv, sh = count_long(gx0, gy0, gx1, gy1)
        labs = sorted({b[0] for b in g})
        print(f"  G{gi}: n={len(g)} X[{gx0:.0f},{gx1:.0f}] Y[{gy0:.0f},{gy1:.0f}] "
              f"size={gx1-gx0:.0f}x{gy1-gy0:.0f} longV={lv} longH={lh} shortV={sv} shortH={sh}")
        print(f"       labels({len(labs)}): {labs[:18]}")

    # 4) 现有视图框与各簇的空间关系
    try:
        views = json.load(open(f"artifacts/prelim/{case}/views.json", encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        print("  views.json fail", e)
        views = []
    print(f"\n  现有视图框 {len(views)} 个：")
    for v in views:
        x0, y0, x1, y1 = v["bbox_mm"]
        inside = [b for b in bubbles if x0 <= b[1] <= x1 and y0 <= b[2] <= y1]
        lv, lh, sv, sh = count_long(x0, y0, x1, y1)
        # 框内气泡的标签集合 vs 全图气泡最近簇
        near_g = None
        for gi, g in enumerate(groups):
            gx0 = min(b[1] for b in g) - 4000
            gx1 = max(b[1] for b in g) + 4000
            gy0 = min(b[2] for b in g) - 4000
            gy1 = max(b[2] for b in g) + 4000
            if x0 < gx1 and x1 > gx0 and y0 < gy1 and y1 > gy0:
                near_g = gi
                break
        print(f"   {v['view_id']} bbox[{x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f}] size={x1-x0:.0f}x{y1-y0:.0f} "
              f"frame_layer={v.get('frame_layer')} 框内气泡={len(inside)} longV={lv} longH={lh} "
              f"shortV={sv} shortH={sh} 重叠簇={'G'+str(near_g) if near_g is not None else 'None'}")
        if inside:
            print("       labels:", sorted({b[0] for b in inside})[:16])
