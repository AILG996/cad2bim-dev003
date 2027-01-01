# -*- coding: utf-8 -*-
"""R76 · 参考件 IfcRailing 到底长什么样(件数/包围盒/点数/竖还是斜)。

起因: 工单里我判断"ST-IN/OUT 把梯段高差当栏杆高度拉成斜墙"——读码后**这条判断是错的**:
  `_make_sloped_prism_railing` 生成的是**沿坡的斜棱柱**, parts_v01 里记的 z_bottom/z_top
  是它的**包围盒**, 包围盒高 2683 = 梯段高差 1950 + 护栏净高 950, 是正确表现, 不是 bug。
  => 必须先测参考件真实形态, 才能判断我方 railing F1=0.174 的根因是"太厚/太满"还是"位置错"。
用法: python tools/_ref_railing.py [case ...]
"""
import os
import sys

import numpy as np
import ifcopenshell
from ifcopenshell import geom

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import cad2bim_eval as EV  # noqa: E402

ST = geom.settings()
ST.set(ST.USE_WORLD_COORDS, True)

for cs in (sys.argv[1:] or ["001"]):
    for tag, path in (("REF", os.path.join(ROOT, "data", "sample", cs, "reference.ifc")),
                      ("CAND", os.path.join(ROOT, "artifacts", "sample_v2", cs, cs + ".ifc"))):
        if not os.path.exists(path):
            continue
        m = ifcopenshell.open(path)
        rows = []
        for e in m:
            if e.is_a() not in ("IfcRailing",):
                continue
            try:
                shp = geom.create_shape(ST, e)
                V = np.asarray(shp.geometry.verts, dtype=float).reshape(-1, 3) * 1000.0
            except Exception:  # noqa: BLE001
                continue
            if not len(V):
                continue
            lo, hi = V.min(0), V.max(0)
            d = hi - lo
            rows.append((len(V), lo, d, getattr(e, "Name", None)))
        print("\n===== %s %s : IfcRailing 件数=%d =====" % (cs, tag, len(rows)))
        if not rows:
            continue
        tot = sum(r[0] for r in rows)
        print("总顶点=%d  平均/件=%.0f" % (tot, tot / len(rows)))
        print("件 | npts | bbox dx dy dz | zmin..zmax | name")
        for i, (n, lo, d, nm) in enumerate(rows[:18], 1):
            print("%3d | %5d | %7.0f %7.0f %7.0f | %7.0f..%-7.0f | %s"
                  % (i, n, d[0], d[1], d[2], lo[2], lo[2] + d[2], str(nm)[:34]))
        dz = np.array([r[2][2] for r in rows])
        dxy = np.array([max(r[2][0], r[2][1]) for r in rows])
        print("竖向尺寸 dz: p10/50/90 = %.0f / %.0f / %.0f mm"
              % tuple(np.percentile(dz, [10, 50, 90])))
        print("平面尺寸 max(dx,dy): p10/50/90 = %.0f / %.0f / %.0f mm"
              % tuple(np.percentile(dxy, [10, 50, 90])))
