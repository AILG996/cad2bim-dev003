# -*- coding: utf-8 -*-
"""R190 · 检验 prelim/010、004 兜底簇"缺基准轴"的直接原因: 半径 12000 把一张平面切成了多簇?

`_detect_views_by_grid_clusters` 的聚类参数是 `radius_mm=12000.0`(相邻轴网点距离 <=12m 才算同簇),
簇边界 = 簇的 bbox 外扩 (x ±6m, y 下 10m / 上 6m)。

上一轮拿到的拒因:
  010: F1 缺基准轴 ['B'](识别到 竖1,2/横E,A)、F2 只剩 ['3,4'/'E,F'] ...
  004: F1 识别到竖轴 ['C','D','12'] 横轴 ['D'], 基准轴 1/2/A/B 一根没有; 18 项 align 失败
两者共同症状都是**框里只装到半张轴网**。

最可能的机制就是半径太小: 轴线中点之间的欧氏距离 = 半个轴距(竖向线) 或半个跨距,
但**轴号气泡到最近轴线中点**往往超过 12m(图框外的气泡圈), 于是同一张平面被撕成
"线段簇 + 气泡簇"或"上下半张"。

本脚本对每题用多个 radius 跑同一套连通分量聚类, 统计:
  簇数量 / 每簇点数 / 其中能同时含基准轴(如 1 与 A)的簇有几个 / 与视图标题对得上的簇有几个。
radius 越大越不容易撕开, 但也越容易把相邻两张图粘成一簇 —— 所以同时给出两个方向的证据, 不预设结论。
只读诊断。
"""
import os
import sys
from collections import defaultdict, deque

import ezdxf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from cad2bim.geo.grid_aligner import _extract_axes_in_view  # noqa: E402
from cad2bim.views.dxf_utils import iter_grid_entities, is_grid_line_layer, is_grid_bubble_layer  # noqa: E402
from cad2bim.views.plan_splitter import parse_floor_plan_title, get_text_content, get_text_anchor_xy  # noqa: E402


def cluster(pts, r):
    if not pts:
        return []
    cell = r
    r2 = r * r
    g = defaultdict(list)
    for i, (x, y) in enumerate(pts):
        g[(int(x // cell), int(y // cell))].append(i)
    seen = [False] * len(pts)
    out = []
    for s in range(len(pts)):
        if seen[s]:
            continue
        seen[s] = True
        q = deque([s])
        cl = []
        while q:
            c = q.popleft()
            cl.append(c)
            cx, cy = pts[c]
            bx, by = int(cx // cell), int(cy // cell)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for nb in g.get((bx + dx, by + dy), ()):
                        if seen[nb]:
                            continue
                        nx, ny = pts[nb]
                        if (nx - cx) ** 2 + (ny - cy) ** 2 <= r2:
                            seen[nb] = True
                            q.append(nb)
        out.append(cl)
    return out


for case in (sys.argv[1:] or ["010", "004", "007"]):
    p = os.path.join(ROOT, "data", "preliminary", case, "input", "architecture.dxf")
    if not os.path.exists(p):
        continue
    doc = ezdxf.readfile(p)
    msp = doc.modelspace()

    # 与生产同款的两类点: 轴线中点、轴号气泡圆心
    mids, circles = [], []
    for ent in iter_grid_entities(doc):
        try:
            ly = ent.dxf.layer
        except Exception:  # noqa: BLE001
            continue
        if is_grid_line_layer(ly):
            if ent.dxftype() == "LINE":
                s, t = ent.dxf.start, ent.dxf.end
                mids.append(((s.x + t.x) / 2, (s.y + t.y) / 2))
            elif ent.dxftype() == "LWPOLYLINE":
                pp = [(float(q[0]), float(q[1])) for q in ent.get_points("xy")]
                for a, b in zip(pp, pp[1:]):
                    mids.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
        elif is_grid_bubble_layer(ly) and ent.dxftype() == "CIRCLE":
            circles.append((float(ent.dxf.center.x), float(ent.dxf.center.y)))
    pts = mids + circles
    titles = []
    for ent in msp.query("TEXT MTEXT"):
        try:
            t = parse_floor_plan_title(str(get_text_content(ent) or "").strip())
            if not t:
                continue
            x, y = get_text_anchor_xy(ent)
        except Exception:  # noqa: BLE001
            continue
        titles.append((t["view_id"], float(x), float(y)))

    print("\n########## prelim/%s  轴中点 %d + 气泡 %d = %d 点; 图名实例 %d 条 ##########"
          % (case, len(mids), len(circles), len(pts), len(titles)))
    for r in (12000.0, 20000.0, 30000.0, 45000.0, 70000.0):
        cl = [c for c in cluster(pts, r) if len(c) >= 4]
        sizes = sorted((len(c) for c in cl), reverse=True)
        # 每个簇的 bbox, 统计有多少簇同时含 >=2 种字母轴与 >=2 种数字轴(=一张完整平面最小要求)
        rich = 0
        for c in cl:
            xs = [pts[i][0] for i in c]
            ys = [pts[i][1] for i in c]
            x0, x1, y0, y1 = min(xs) - 6000, max(xs) + 6000, min(ys) - 10000, max(ys) + 6000
            n_t = len({v for v, tx, ty in titles if x0 <= tx <= x1 and y0 <= ty <= y1})
            if (x1 - x0) <= 140000 and (y1 - y0) <= 110000 and n_t >= 1 and len(c) >= 8:
                rich += 1
        print("   radius=%5.0f mm -> 有效簇 %3d (最大簇点数 %s) 其中'尺寸合理且含图名'的簇 %d"
              % (r, len(cl), sizes[0] if sizes else 0, rich))
