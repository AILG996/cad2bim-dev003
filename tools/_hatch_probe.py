# -*- coding: utf-8 -*-
"""R80b · A-FLOR-RAIL 那 108 个 HATCH 到底在哪、多大、什么图案?

动机(R80 实测): 参考件 slab 池里有 17/80(001) 与 44/133(002) 件 `系统嵌板:玻璃:*`,
  厚仅 20~25mm、高 1250~2900mm 的竖向玻璃栏板嵌板; 而我方对同一批位置
  要么建成 1100mm 高的 IfcRailing(002 有 16 件)、要么完全没建(002 另 16 件只剩梁)。
  而 `A-FLOR-RAIL` 图层的 108 个实体在视图框内**一条 LINE/LWPOLYLINE 都没有** ——
  因为它们是 **HATCH**, 而通道 A 的取实体条件是 `et not in ("LINE","LWPOLYLINE"): continue`
  (stair_railing_detector.py:1275 同源写法) -> **整个图层被静默丢弃**。
本探针把 HATCH 的外环边界捞出来, 判断"能不能直接当栏板轮廓用"。只读, 不改代码。
"""
import json
import os
import sys

import numpy as np
import ezdxf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))

case = sys.argv[1] if len(sys.argv) > 1 else "001"
doc = ezdxf.readfile(os.path.join(ROOT, "data", "sample", case, "input", "architecture.dxf"))

d = json.load(open(os.path.join(ROOT, "artifacts", "sample_v2", case, "views.json"), encoding="utf-8"))
vl = d if isinstance(d, list) else d.get("views", [])
vb = {v.get("view_id") or v.get("id"): (v.get("bbox_mm") or v.get("bbox")) for v in vl}

hatches = []
for blk in doc.blocks:
    for e in blk:
        try:
            lay = e.dxf.layer
        except Exception:  # noqa: BLE001
            continue
        if e.dxftype() == "HATCH" and "FLOR-RAIL" in lay.upper():
            hatches.append((blk.name, e))

print("HATCH 总数=%d  所在块: %s" % (len(hatches), sorted({b for b, _ in hatches})))

def outer_pts(h):
    """取 HATCH 第一条边界路径的点(外环), 兼容 polyline / edge 两种路径。"""
    try:
        paths = h.paths
    except Exception:  # noqa: BLE001
        return []
    for p in paths:
        pts = []
        if hasattr(p, "vertices") and len(p.vertices):
            pts = [(float(v[0]), float(v[1])) for v in p.vertices]
        else:
            try:
                for edge in p.edges:
                    et = edge.__class__.__name__
                    if "Line" in et:
                        pts += [(float(edge.start.x), float(edge.start.y)),
                                (float(edge.end.x), float(edge.end.y))]
                    elif "Arc" in et:
                        pts += [(float(edge.center.x), float(edge.center.y))]
            except Exception:  # noqa: BLE001
                pass
        if pts:
            return pts, getattr(p, "path_type_flags", None)
    return [], None

pat = {}
inside = {k: 0 for k in vb}
sizes = []
for bn, h in hatches:
    try:
        pat[h.pattern_name] = pat.get(h.pattern_name, 0) + 1
    except Exception:  # noqa: BLE001
        pat["?"] = pat.get("?", 0) + 1
    pts, _f = outer_pts(h)
    if not pts:
        continue
    A = np.asarray(pts, dtype=float)
    w = A[:, 0].max() - A[:, 0].min()
    dep = A[:, 1].max() - A[:, 1].min()
    sizes.append((w, dep, len(pts)))
    cx, cy = A[:, 0].mean(), A[:, 1].mean()
    for vid, bb in vb.items():
        if bb and bb[0] <= cx <= bb[2] and bb[1] <= cy <= bb[3]:
            inside[vid] += 1

print("图案名分布:", pat)
print("各视图框内的 HATCH 数:", inside)
if sizes:
    W = np.array([s[0] for s in sizes]); D = np.array([s[1] for s in sizes])
    print("外环包围盒 宽 p10/50/90 = %.0f / %.0f / %.0f mm" % tuple(np.percentile(W, [10, 50, 90])))
    print("外环包围盒 深 p10/50/90 = %.0f / %.0f / %.0f mm" % tuple(np.percentile(D, [10, 50, 90])))
    print("外环点数 p10/50/90 = %.0f / %.0f / %.0f"
          % tuple(np.percentile([s[2] for s in sizes], [10, 50, 90])))
    print("=> 若宽是米级、深只有 20~50mm, 则它是**栏板的剖面/平面窄条**, 可直接当栏板中线轮廓用")
