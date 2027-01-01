# -*- coding: utf-8 -*-
"""R83b · 0A-S-WALL 图层的线段长度谱 + 各最短门槛会筛掉多少(定位外墙漏建的判据点)。

R83 反查已确认: 漏建点附近最常出现的图层是 `0A-S-WALL`, 且 **113/113 全部被
`_is_wall_layer` 认可** -> 不是图层白名单问题, 是判据把线段筛掉了; 该层线段长度中位仅 350mm。
本脚本量出该层完整的长度分布, 并列出几档最短门槛各能留下多少长度,
用来判断"外墙被切碎后过不了 min_len"这一假设是否成立。
"""
import os
import sys

import numpy as np
import ezdxf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

case = sys.argv[1] if len(sys.argv) > 1 else "001"
doc = ezdxf.readfile(os.path.join(ROOT, "data", "sample", case, "input", "architecture.dxf"))

want = sys.argv[2].upper() if len(sys.argv) > 2 else "0A-S-WALL"
segs = []
for blk in doc.blocks:
    for e in blk:
        try:
            lay = e.dxf.layer.upper()
        except Exception:  # noqa: BLE001
            continue
        if lay != want:
            continue
        et = e.dxftype()
        if et == "LINE":
            s, t = e.dxf.start, e.dxf.end
            segs.append(float(np.hypot(t.x - s.x, t.y - s.y)))
        elif et == "LWPOLYLINE":
            p = [(float(q[0]), float(q[1])) for q in e.get_points("xy")]
            segs.extend(float(np.hypot(p[i + 1][0] - p[i][0], p[i + 1][1] - p[i][1]))
                        for i in range(len(p) - 1))
L = np.array([x for x in segs if x > 0])
print("%s 段数=%d 总长=%.1f m" % (want, len(L), L.sum() / 1000.0))
print("长度 p10/25/50/75/90/max = " + " / ".join("%.0f" % v for v in np.percentile(L, [10, 25, 50, 75, 90]))
      + " / %.0f mm" % L.max())
for th in (50, 100, 200, 300, 500, 800, 1000, 1500, 2000):
    keep = L >= th
    print("  >=%5dmm: 段数 %4d (%3.0f%%)  保留长度 %7.1f m (%3.0f%%)"
          % (th, keep.sum(), 100 * keep.mean(), L[keep].sum() / 1000.0,
             100 * L[keep].sum() / L.sum()))
