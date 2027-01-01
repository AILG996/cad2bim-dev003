# -*- coding: utf-8 -*-
"""R87 · 最后一环: 外圈漏建处的墙层线段, 两两配对到底卡在哪一条判据。

已排除(全部实测): ① 图层白名单(A 组墙层认可 50.9%, 与对照组 70.2% 同量级, 且 0A-S-WALL 就在那);
② INSERT 块展开(R84 四视图增量 +0); ③ 线段太短(A 组墙层线中位 440mm, 与已建对的对照组完全相同);
④ 散水线放宽(有测试禁止, 已回退)。
剩下唯一可能: 线段在, 但 `pair_wall_edges` 的 angle_tol=1.5° / min_thick=80 / max_thick=420 /
min_overlap=120 四条判据把它们判成"不是墙对"。本脚本取外圈 6 个代表位置,
列出 600mm 内所有墙层线段, 并对每一对打印**具体是哪条判据没过** —— 直接读出该放宽哪一条、
以及放宽会不会误伤(同时看内圈对照)。
用法: python tools/_pairwhy.py [case]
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

case = sys.argv[1] if len(sys.argv) > 1 else "001"
art = os.path.join(ROOT, "artifacts", "sample_v2", case)
doc = ezdxf.readfile(os.path.join(ROOT, "data", "sample", case, "input", "architecture.dxf"))
R = EV.collect_union(ifcopenshell.open(
    os.path.join(ROOT, "data", "sample", case, "reference.ifc"))).get("wall")
C = EV.collect_union(ifcopenshell.open(os.path.join(art, case + ".ifc"))).get("wall")
d = cKDTree(C).query(R, k=1)[0]
miss, hit = R[d > 100.0], R[d <= 100.0]
lo, hi = R[:, :2].min(0), R[:, :2].max(0)
edge = 800.0
A = miss[((miss[:, 0] < lo[0] + edge) | (miss[:, 0] > hi[0] - edge)
          | (miss[:, 1] < lo[1] + edge) | (miss[:, 1] > hi[1] - edge))]

views = json.load(open(os.path.join(art, "views.json"), encoding="utf-8"))
views = views if isinstance(views, list) else (views.get("views") or [])
frames = json.load(open(os.path.join(art, "frames.json"), encoding="utf-8"))
if isinstance(frames, dict):
    frames = frames.get("frames") or list(frames.values())

# 墙层线段(全局坐标), 按视图 frame 变换
segs = []
for f in frames:
    mat = np.asarray(f["transform_2d"], dtype=float) if isinstance(f, dict) else None
    if mat is None:
        continue
    for e in doc.modelspace():
        try:
            if not _is_wall_layer(e.dxf.layer):
                continue
        except Exception:  # noqa: BLE001
            continue
        et = e.dxftype()
        raw = []
        if et == "LINE":
            s, t = e.dxf.start, e.dxf.end
            raw = [((s.x, s.y), (t.x, t.y))]
        elif et == "LWPOLYLINE":
            p = [(float(q[0]), float(q[1])) for q in e.get_points("xy")]
            raw = list(zip(p, p[1:]))
        for a, b in raw:
            M = np.array([[a[0], a[1], 1], [b[0], b[1], 1]]) @ mat.T
            L = float(np.hypot(M[1][0] - M[0][0], M[1][1] - M[0][1]))
            if L <= 1.0:
                continue
            segs.append((M[0][:2], M[1][:2], L, math.degrees(math.atan2(M[1][1] - M[0][1],
                                                                        M[1][0] - M[0][0]) % 180.0)))
if not segs:
    print("无墙层段")
    sys.exit(0)
mids = np.array([[(s[0][0] + s[1][0]) / 2, (s[0][1] + s[1][1]) / 2] for s in segs])
st = cKDTree(mids)
print("墙层段(全局)=%d" % len(segs))


def why(i, j):
    """按 pair_wall_edges 的四条判据逐项给出数值与是否通过。"""
    a0, a1, La, aa = segs[i]
    b0, b1, Lb, ab = segs[j]
    # 注意: aa/ab 已经是"度", 不能再 radians()。
    # (第一版写成 math.radians(abs(aa-ab)), 于是打印出 1.57/3.14/6.28 这种 π 的整数倍,
    #  差点把 54.9% 的失败归因到 angle 判据上 —— 数值过于整齐就是 bug 信号。)
    da = abs(aa - ab) % 180.0
    da = min(da, 180.0 - da)
    ux, uy = (a1[0] - a0[0]) / La, (a1[1] - a0[1]) / La
    nx, ny = -uy, ux
    off = abs((b0[0] - a0[0]) * nx + (b0[1] - a0[1]) * ny)
    sb = (b0[0] - a0[0]) * ux + (b0[1] - a0[1]) * uy
    sb2 = (b1[0] - a0[0]) * ux + (b1[1] - a0[1]) * uy
    lo2, hi2 = min(sb, sb2), max(sb, sb2)
    ov = min(La, hi2) - max(0.0, lo2)
    return dict(ang=da, thick=off, ov=ov,
                ok_ang=da <= 1.5, ok_th=80.0 <= off <= 420.0, ok_ov=ov >= 120.0)


# 取外圈 6 个分散代表点
sel = A[::max(1, len(A) // 4000)][:60]
sel = sel[np.lexsort((sel[:, 1], sel[:, 0]))][::10][:6]
print("\n外圈漏建代表点: 每点列出 600mm 内墙层段两两判据")
failmix = {"angle": 0, "thick": 0, "overlap": 0, "pass": 0}
for p in sel:
    idx = st.query_ball_point(p[:2], r=600.0)
    if len(idx) < 2:
        print("  点(%0.0f,%0.0f): 600mm 内墙层段仅 %d 条 -> 单线画法" % (p[0], p[1], len(idx)))
        continue
    print("  点(%0.0f,%0.0f): %d 条段, 长度 %s" % (p[0], p[1], len(idx),
                                                  [round(segs[i][2]) for i in idx[:6]]))
    shown = 0
    for ii in range(len(idx)):
        for jj in range(ii + 1, len(idx)):
            w = why(idx[ii], idx[jj])
            k = ("pass" if (w["ok_ang"] and w["ok_th"] and w["ok_ov"])
                 else "angle" if not w["ok_ang"]
                 else "thick" if not w["ok_th"] else "overlap")
            failmix[k] += 1
            if shown < 4:
                print("      pair ang=%.2f° thick=%.0f ov=%.0f -> %s"
                      % (w["ang"], w["thick"], w["ov"], "OK" if k == "pass" else "FAIL:" + k))
                shown += 1
print("\n判据失败构成统计:", failmix)
tot = sum(failmix.values())
for k, v in failmix.items():
    print("   %-8s %6d  %5.1f%%" % (k, v, 100 * v / max(1, tot)))
