# -*- coding: utf-8 -*-
"""R137 · 上一轮发现"005 有 1016.9m 栏杆线一段都不在视图框内"。这轮查清为什么。

三种可能, 改法完全不同:
  (a) **视图分幅没覆盖到**: 栏杆线集中在图纸的详图/大样区, 而 views.json 只切了平面分幅
      -> 需要把详图区纳入取线范围, 或按图层直接全局取线(不按 bbox);
  (b) **bbox 偏小/偏移**: 平面分幅识别正确但边界算窄了(如只框了图框内线, 轴号气泡/栏板在图框外)
      -> 修 bbox 外扩;
  (c) **坐标系不一致**: 我在外面用原始 DXF 坐标比 bbox, 而检测器可能先做了别的处理
      -> 上一轮的"框内 0 段"就是假数字, 必须重算。
判据: 把栏杆线中心画成散点, 与所有视图 bbox 画成矩形, 输出坐标范围与命中率的数值对照,
      并给出"到最近 bbox 的距离分布" —— 若普遍只差几百 mm 就是 (b), 差几米到几十米就是 (a)。
只读诊断。
用法: python tools/_bbox_gap.py [case ...]
"""
import json
import math
import os
import sys

import ezdxf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from cad2bim.elements.stair_railing_detector import _is_railing_layer  # noqa: E402


def run(case):
    art = os.path.join(ROOT, "artifacts", "sample_v2", case)
    dxfp = os.path.join(ROOT, "data", "sample", case, "input", "architecture.dxf")
    if not os.path.exists(dxfp):
        print("skip", case)
        return
    doc = ezdxf.readfile(dxfp)
    views = json.load(open(os.path.join(art, "views.json"), encoding="utf-8"))
    views = views if isinstance(views, list) else views.get("views", [])
    bb = [(v.get("view_id"), v.get("bbox_mm")) for v in views if v.get("bbox_mm")]
    if not bb:
        print("%s 无视图 bbox" % case)
        return
    print("\n########## %s ##########" % case)
    for vid, b in bb:
        print("   %-6s bbox = [%9.0f, %9.0f, %9.0f, %9.0f]  (%.0f x %.0f m)"
              % (vid, b[0], b[1], b[2], b[3], (b[2] - b[0]) / 1000, (b[3] - b[1]) / 1000))
    U = np.array([[b[0], b[1], b[2], b[3]] for _v, b in bb], dtype=float)

    pts, lens, lays = [], [], []
    for e in doc.modelspace():
        try:
            lay = e.dxf.layer
        except Exception:  # noqa: BLE001
            continue
        if not _is_railing_layer(lay):
            continue
        et = e.dxftype()
        raw = []
        if et == "LINE":
            s, t = e.dxf.start, e.dxf.end
            raw = [((float(s.x), float(s.y)), (float(t.x), float(t.y)))]
        elif et == "LWPOLYLINE":
            p = [(float(q[0]), float(q[1])) for q in e.get_points("xy")]
            raw = list(zip(p, p[1:]))
        for pa, pb in raw:
            L = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
            if L <= 1.0:
                continue
            pts.append(((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2))
            lens.append(L)
            lays.append(lay)
    if not pts:
        print("   无栏杆线段")
        return
    P = np.array(pts)
    L = np.array(lens)
    print("   栏杆线 %d 段 / %.1f m" % (len(P), L.sum() / 1000))
    print("   中心点 x 范围 %.0f..%.0f   y 范围 %.0f..%.0f"
          % (P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()))
    print("   视图并集 x %.0f..%.0f   y %.0f..%.0f"
          % (U[:, 0].min(), U[:, 2].max(), U[:, 1].min(), U[:, 3].max()))

    def inside(p):
        return any(b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3] for b in U)

    ins = np.array([inside(p) for p in P])
    print("   落在任一 bbox 内: %d/%d 段 (%.0f%%), 长度 %.1f m"
          % (ins.sum(), len(P), 100 * ins.mean(), L[ins].sum() / 1000))

    # 框外点到最近 bbox 的距离(点到矩形距离)
    def d2box(p, b):
        dx = max(b[0] - p[0], 0.0, p[0] - b[2])
        dy = max(b[1] - p[1], 0.0, p[1] - b[3])
        return math.hypot(dx, dy)

    out = P[~ins]
    if len(out):
        dd = np.array([min(d2box(p, b) for _v, b in bb) for p in out])
        print("   框外点到最近 bbox 的距离 p10/50/90/max = %.0f / %.0f / %.0f / %.0f mm"
              % (np.percentile(dd, 10), np.percentile(dd, 50), np.percentile(dd, 90), dd.max()))
        for th in (500, 1000, 3000, 10000, 50000):
            print("      <= %6d mm 的框外点: %4d (%.0f%%)" % (th, (dd <= th).sum(), 100 * (dd <= th).mean()))
        # 按图层看框外点集中在哪
        lo = [lays[i] for i in range(len(lays)) if not ins[i]]
        import collections
        print("   框外点图层分布:", dict(collections.Counter(lo).most_common(5)))
        # 外扩多少能把它们包进来
        for pad in (1000, 3000, 8000, 20000):
            E = U.copy()
            E[:, 0] -= pad; E[:, 1] -= pad; E[:, 2] += pad; E[:, 3] += pad
            n = sum(1 for p in out if any(e[0] <= p[0] <= e[2] and e[1] <= p[1] <= e[3] for e in E))
            print("      bbox 各边外扩 %6d mm -> 额外纳入 %4d 段" % (pad, n))


if __name__ == "__main__":
    for c in (sys.argv[1:] or ["005", "001", "003"]):
        run(c)
