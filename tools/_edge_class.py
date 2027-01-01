# -*- coding: utf-8 -*-
"""R88 · 外圈漏建点三分类定论: 无墙层线 / 有线配不成对 / 有线且能配对。

本轮 wall 攻坚的收口实验。已排除的四个假设(每个都有实测):
  ① 图层白名单漏了外墙 -> R86 对照: 外圈漏建处 0A-S-WALL 命中最多且全部被认可;
  ② 外墙线藏在 INSERT 块内、墙检测器只遍历 modelspace -> R84 重放四视图块展开增量 **+0**;
  ③ 外墙线太短过不了 min_len -> R86: 外圈墙层线长度中位 440mm, 与"已建对"的对照组完全相同;
  ④ 放宽 ln>10000 可救 railing -> R77 打穿散水线守卫测试, 已回退。
而 R87 定点打印里出现关键一行: `点(-120,15848): 600mm 内墙层段仅 0 条`。
=> 必须量化: 外圈漏建处到底多少比例是"墙层根本没线"。这一数字直接决定下一刀改哪里。
用法: python tools/_edge_class.py [case ...]
"""
import json
import math
import os
import sys

import ezdxf
import numpy as np
import ifcopenshell
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
import cad2bim_eval as EV  # noqa: E402
from cad2bim.elements.wall_detector import _is_wall_layer  # noqa: E402

RADIUS = 600.0


def pairable(a, b, ang_tol=1.5, tmin=80.0, tmax=420.0, ovmin=120.0):
    a0, a1 = a
    b0, b1 = b
    La = math.hypot(a1[0] - a0[0], a1[1] - a0[1])
    Lb = math.hypot(b1[0] - b0[0], b1[1] - b0[1])
    if La <= 1.0 or Lb <= 1.0:
        return False
    aa = math.degrees(math.atan2(a1[1] - a0[1], a1[0] - a0[0])) % 180.0
    ab = math.degrees(math.atan2(b1[1] - b0[1], b1[0] - b0[0])) % 180.0
    da = abs(aa - ab) % 180.0
    da = min(da, 180.0 - da)
    if da > ang_tol:
        return False
    ux, uy = (a1[0] - a0[0]) / La, (a1[1] - a0[1]) / La
    nx, ny = -uy, ux
    off = abs((b0[0] - a0[0]) * nx + (b0[1] - a0[1]) * ny)
    if not (tmin <= off <= tmax):
        return False
    sb = (b0[0] - a0[0]) * ux + (b0[1] - a0[1]) * uy
    sb2 = (b1[0] - a0[0]) * ux + (b1[1] - a0[1]) * uy
    ov = min(La, max(sb, sb2)) - max(0.0, min(sb, sb2))
    return ov >= ovmin


def run(case):
    art = os.path.join(ROOT, "artifacts", "sample_v2", case)
    rif = os.path.join(ROOT, "data", "sample", case, "reference.ifc")
    cif = os.path.join(art, case + ".ifc")
    dxfp = os.path.join(ROOT, "data", "sample", case, "input", "architecture.dxf")
    if not (os.path.exists(rif) and os.path.exists(cif) and os.path.exists(dxfp)):
        print("skip", case)
        return
    R = EV.collect_union(ifcopenshell.open(rif)).get("wall")
    C = EV.collect_union(ifcopenshell.open(cif)).get("wall")
    if R is None or C is None or not len(R):
        print("skip", case, "无墙点云")
        return
    dd = cKDTree(C).query(R, k=1)[0]
    miss = R[dd > 100.0]
    lo, hi = R[:, :2].min(0), R[:, :2].max(0)
    e = 800.0
    A = miss[((miss[:, 0] < lo[0] + e) | (miss[:, 0] > hi[0] - e)
              | (miss[:, 1] < lo[1] + e) | (miss[:, 1] > hi[1] - e))]
    B = miss[~(((miss[:, 0] < lo[0] + e) | (miss[:, 0] > hi[0] - e)
                | (miss[:, 1] < lo[1] + e) | (miss[:, 1] > hi[1] - e)))]

    doc = ezdxf.readfile(dxfp)
    frames = json.load(open(os.path.join(art, "frames.json"), encoding="utf-8"))
    if isinstance(frames, dict):
        frames = frames.get("frames") or list(frames.values())
    segs = []
    for f in frames:
        if not isinstance(f, dict) or f.get("transform_2d") is None:
            continue
        mat = np.asarray(f["transform_2d"], dtype=float)
        for ent in doc.modelspace():
            try:
                if not _is_wall_layer(ent.dxf.layer):
                    continue
            except Exception:  # noqa: BLE001
                continue
            et = ent.dxftype()
            raw = []
            if et == "LINE":
                s, t = ent.dxf.start, ent.dxf.end
                raw = [((float(s.x), float(s.y)), (float(t.x), float(t.y)))]
            elif et == "LWPOLYLINE":
                p = [(float(q[0]), float(q[1])) for q in ent.get_points("xy")]
                raw = list(zip(p, p[1:]))
            for pa, pb in raw:
                M = np.array([[pa[0], pa[1], 1], [pb[0], pb[1], 1]]) @ mat.T
                if math.hypot(M[1][0] - M[0][0], M[1][1] - M[0][1]) <= 1.0:
                    continue
                segs.append((M[0][:2], M[1][:2]))
    if not segs:
        print("skip", case, "无墙层段")
        return
    mids = np.array([[(s[0][0] + s[1][0]) / 2, (s[0][1] + s[1][1]) / 2] for s in segs])
    st = cKDTree(mids)

    def classify(pts, tag):
        if not len(pts):
            print("  [%s] 无点" % tag)
            return
        sel = pts[::max(1, len(pts) // 30000)][:120]
        c = {"no_seg": 0, "no_pair": 0, "has_pair": 0}
        for p in sel:
            idx = st.query_ball_point(p[:2], r=RADIUS)
            if len(idx) < 2:
                c["no_seg" if not idx else "no_pair"] += 1
                continue
            ok = False
            for i in range(len(idx)):
                for j in range(i + 1, len(idx)):
                    if pairable(segs[idx[i]][:2], segs[idx[j]][:2]):
                        ok = True
                        break
                if ok:
                    break
            c["has_pair" if ok else "no_pair"] += 1
        t = sum(c.values())
        print("  [%s] n=%d | 600mm内无墙层线 %d(%.0f%%) | 有但配不成对 %d(%.0f%%) | 能配成对 %d(%.0f%%)"
              % (tag, t, c["no_seg"], 100 * c["no_seg"] / t,
                 c["no_pair"], 100 * c["no_pair"] / t,
                 c["has_pair"], 100 * c["has_pair"] / t))

    print("\n########## %s  参考墙点=%d 漏建=%d (%.1f%%) ##########"
          % (case, len(R), len(miss), 100 * len(miss) / len(R)))
    classify(A, "外圈漏建")
    classify(B, "内圈漏建")


if __name__ == "__main__":
    for c in (sys.argv[1:] or ["001", "002", "003"]):
        run(c)
