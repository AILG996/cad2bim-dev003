# -*- coding: utf-8 -*-
"""R143 · 校验 _rail_geom 的 0% 是不是坐标系用反造成的假数字。

R142 三题全部"框内栏杆线 0% 落在候选 railing 件 300mm 内"—— 0% 太绝对, 高度怀疑
`transform_2d` 的方向我用反了(它是 图面->全局 还是 全局->图面)。
做法: 同一批栏杆线, 分别用 **原坐标** 与 **transform 后坐标** 去匹配候选 railing 件中心,
      哪个命中率明显更高, 就说明候选 profile_mm 处在哪一系; 若两者都 0, 再考虑别的解释
      (比如候选件来自别的视图/别的图层)。
只读验证, 不下任何结论。
"""
import json
import math
import os
import sys

import ezdxf
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
from cad2bim.elements.stair_railing_detector import _is_railing_layer  # noqa: E402
from cad2bim.geo.grid_aligner import apply_transform_2d  # noqa: E402

case = sys.argv[1] if len(sys.argv) > 1 else "001"
art = os.path.join(ROOT, "artifacts", "sample_v2", case)
doc = ezdxf.readfile(os.path.join(ROOT, "data", "sample", case, "input", "architecture.dxf"))
views = json.load(open(os.path.join(art, "views.json"), encoding="utf-8"))
views = views if isinstance(views, list) else views.get("views", [])
frames = json.load(open(os.path.join(art, "frames.json"), encoding="utf-8"))
if isinstance(frames, dict):
    frames = frames.get("frames") or list(frames.values())
fmap = {f.get("view_id"): f for f in frames if isinstance(f, dict)}

d = json.load(open(os.path.join(art, "parts_v01.json"), encoding="utf-8"))
rp, wp = [], []
for e in d.get("elements", []):
    if not isinstance(e, dict):
        continue
    prof = e.get("profile_mm")
    if not prof or len(prof) < 3:
        continue
    try:
        p = Polygon(prof)
        c = p.centroid
    except Exception:  # noqa: BLE001
        continue
    if e.get("category") == "railing":
        rp.append((c.x, c.y))
    elif e.get("category") == "wall":
        wp.append((c.x, c.y))
print("候选 railing 件 %d, wall 件 %d" % (len(rp), len(wp)))
if rp:
    A = np.array(rp)
    print("railing 件中心 x 范围 %.0f..%.0f  y 范围 %.0f..%.0f"
          % (A[:, 0].min(), A[:, 0].max(), A[:, 1].min(), A[:, 1].max()))
if wp:
    B = np.array(wp)
    print("wall 件中心   x 范围 %.0f..%.0f  y 范围 %.0f..%.0f"
          % (B[:, 0].min(), B[:, 0].max(), B[:, 1].min(), B[:, 1].max()))

raw, tr = [], []
for e in doc.modelspace():
    try:
        if not _is_railing_layer(e.dxf.layer):
            continue
    except Exception:  # noqa: BLE001
        continue
    et = e.dxftype()
    segs = []
    if et == "LINE":
        s, t = e.dxf.start, e.dxf.end
        segs = [((float(s.x), float(s.y)), (float(t.x), float(t.y)))]
    elif et == "LWPOLYLINE":
        p = [(float(q[0]), float(q[1])) for q in e.get_points("xy")]
        segs = list(zip(p, p[1:]))
    for pa, pb in segs:
        mx, my = (pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2
        for v in views:
            bb = v.get("bbox_mm")
            if not bb or not (bb[0] <= mx <= bb[2] and bb[1] <= my <= bb[3]):
                continue
            fr = fmap.get(v.get("view_id"))
            if not fr or fr.get("transform_2d") is None:
                continue
            raw.append((mx, my))
            ga, gb = apply_transform_2d(pa, fr["transform_2d"]), apply_transform_2d(pb, fr["transform_2d"])
            tr.append(((ga[0] + gb[0]) / 2, (ga[1] + gb[1]) / 2))
            break
print("\n框内栏杆线中点 %d 个" % len(raw))
for tag, arr in (("原始(未变换)", raw), ("transform 后", tr)):
    if not arr:
        continue
    X = np.array(arr)
    print("   %-14s x 范围 %9.0f..%-9.0f  y 范围 %9.0f..%-9.0f"
          % (tag, X[:, 0].min(), X[:, 0].max(), X[:, 1].min(), X[:, 1].max()))
    if rp:
        t2 = cKDTree(np.array(rp))
        d1 = t2.query(X, k=1)[0]
        print("      到最近候选 railing 件: p10/50/90 = %.0f / %.0f / %.0f mm ; <=300mm 占比 %.0f%%"
              % (np.percentile(d1, 10), np.percentile(d1, 50), np.percentile(d1, 90), (d1 <= 300).mean() * 100))
    if wp:
        t3 = cKDTree(np.array(wp))
        d2 = t3.query(X, k=1)[0]
        print("      到最近候选 wall 件   : p50=%.0f mm ; <=300mm 占比 %.0f%%"
              % (np.percentile(d2, 50), (d2 <= 300).mean() * 100))
