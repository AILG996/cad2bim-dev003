# -*- coding: utf-8 -*-
"""R152 · RF 建框到底能不能靠"修正提取"救回来? 一测定生死。

背景链: R139/R140 发现 005 RF 的字母轴被归到 v 侧且间距序列(19000/19112/4000)
        与 F1~F5(7500/4000/7500)完全不符 => 提取到的不是真实轴线位置;
        R151 又证明 005 railing 的 1004 段合格线全因 RF 无 frame 而被丢,
        RF 一个视图同时压住 005 的 slab(7.4%)/wall(6.0%)/railing(全类)。
R100 定下的原则: 只能"修正提取", 不能"放宽门禁"。所以先验证提取是否可修:

  Q1 RF 视图框内, 网格线图层(is_grid_line_layer)能聚出多少条竖线/横线? 间距序列是什么?
  Q2 该序列与 spec 的轴间距(axis_spacings_mm)能否对齐(允许整体平移, 只看间距序列)?
  Q3 同题 F1~F5 用同一函数能得到正确序列吗(作为方法有效性的对照)?

  Q1/Q2 成立 -> 说明"轴线在图上、只是提取器抓错了", 修正提取可行, 下一轮实施;
  Q1 成立但序列对不上 spec -> 说明 RF 的轴网本身与题规不同(如只画了部分轴),
                              原 alignment gate 拒得对, 维持 held;
  Q1 不成立(框内几乎无网格线) -> RF 视图根本没画轴网, 无法建框, 归人工判读。
只读诊断, 不改生产代码。
"""
import json
import os
import sys

import ezdxf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from cad2bim.geo.grid_aligner import _cluster_coords  # noqa: E402
from cad2bim.views.dxf_utils import iter_grid_entities, is_grid_line_layer  # noqa: E402


def grid_lines(doc, bbox):
    x0, y0, x1, y1 = bbox
    v, h = [], []
    for ent in iter_grid_entities(doc):
        try:
            ly = ent.dxf.layer
        except Exception:  # noqa: BLE001
            continue
        if not is_grid_line_layer(ly):
            continue
        et = ent.dxftype()
        segs = []
        if et == "LINE":
            s, t = ent.dxf.start, ent.dxf.end
            segs = [((float(s.x), float(s.y)), (float(t.x), float(t.y)))]
        elif et == "LWPOLYLINE":
            p = [(float(q[0]), float(q[1])) for q in ent.get_points("xy")]
            segs = list(zip(p, p[1:]))
        for a, b in segs:
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
            if dx < 10.0 and dy >= 4000.0:
                v.append(mx)
            elif dy < 10.0 and dx >= 4000.0:
                h.append(my)
    return _cluster_coords(v), _cluster_coords(h)


def gaps(a):
    a = sorted(a)
    return [round(a[i + 1] - a[i]) for i in range(len(a) - 1)]


case = sys.argv[1] if len(sys.argv) > 1 else "005"
doc = ezdxf.readfile(os.path.join(ROOT, "data", "sample", case, "input", "architecture.dxf"))
art = os.path.join(ROOT, "artifacts", "sample_v2", case)
views = json.load(open(os.path.join(art, "views.json"), encoding="utf-8"))
views = views if isinstance(views, list) else views.get("views", [])
frames = json.load(open(os.path.join(art, "frames.json"), encoding="utf-8"))
if isinstance(frames, dict):
    frames = frames.get("frames") or list(frames.values())
have = {f.get("view_id") for f in frames if isinstance(f, dict)}
spec = json.load(open(os.path.join(art, "spec.json"), encoding="utf-8"))
sp = spec.get("axis_spacings_mm") or []
print("case=%s  有frame=%s" % (case, sorted(have)))
print("spec.axis_spacings_mm =", json.dumps(sp, ensure_ascii=False)[:300])

for v in views:
    vid, bb = v.get("view_id"), v.get("bbox_mm")
    if not bb:
        continue
    vc, hc = grid_lines(doc, bb)
    print("\n%-6s (%s)  竖线聚类 %d 条, 横线聚类 %d 条"
          % (vid, "有frame" if vid in have else "**无frame**", len(vc), len(hc)))
    print("   竖线间距序列: %s" % gaps(vc)[:12])
    print("   横线间距序列: %s" % gaps(hc)[:12])
