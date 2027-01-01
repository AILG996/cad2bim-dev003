# -*- coding: utf-8 -*-
"""R82 · 把逐类点云投成 XY 栅格图, 一眼看出"漏建在哪、多建在哪"。

为什么要图: z 带/位移场这些标量能告诉我"漏了多少", 但定位不了"漏在哪一片"。
wall recall 只有 0.24~0.29 且量比 0.68(漏建型), 到底是整片区域没建、还是墙线偏移半个墙厚、
还是只漏了内隔墙 —— 这三种改法完全不同, 一张叠加图直接分辨。
配色: 白=两侧 50mm 内都有 | 红=只有参考有(我方漏建) | 蓝=只有候选有(我方多建) | 绿=位置近似但类别不同
用法: python tools/_wall_map.py [case] [cat]
"""
import os
import sys

import numpy as np
import ifcopenshell
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import cad2bim_eval as EV  # noqa: E402

CASE = sys.argv[1] if len(sys.argv) > 1 else "001"
CAT = sys.argv[2] if len(sys.argv) > 2 else "wall"
PX = 100.0          # 每像素 100mm
PAD = 300.0


def raster(P, W, H, ox, oy):
    m = np.zeros((H, W), dtype=bool)
    if P is None or not len(P):
        return m
    xs = np.floor((P[:, 0] - ox) / PX).astype(int)
    ys = np.floor((P[:, 1] - oy) / PX).astype(int)
    ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    m[ys[ok], xs[ok]] = True
    return m


def dilate(m, it=1):
    a = m.copy()
    for _ in range(it):
        b = a.copy()
        b[1:, :] |= a[:-1, :]
        b[:-1, :] |= a[1:, :]
        b[:, 1:] |= a[:, :-1]
        b[:, :-1] |= a[:, 1:]
        a = b
    return a


def main():
    rp = os.path.join(ROOT, "data", "sample", CASE, "reference.ifc")
    cp = os.path.join(ROOT, "artifacts", "sample_v2", CASE, CASE + ".ifc")
    R = EV.collect_union(ifcopenshell.open(rp)).get(CAT)
    C = EV.collect_union(ifcopenshell.open(cp)).get(CAT)
    if R is None or C is None:
        print("缺一侧点云", CAT)
        return 1
    allp = np.vstack([R, C])
    ox, oy = allp[:, 0].min() - PAD, allp[:, 1].min() - PAD
    W = int((allp[:, 0].max() - ox) / PX) + 1
    H = int((allp[:, 1].max() - oy) / PX) + 1
    print("case=%s cat=%s 栅格 %dx%d px (每格 %.0fmm)" % (CASE, CAT, W, H, PX))

    mr = raster(R, W, H, ox, oy)
    mc = raster(C, W, H, ox, oy)
    # 50mm 容差在 100mm 栅格上 -> 用一次膨胀近似(±1 格 = ±100mm, 略宽于官方, 只用于分区可视化)
    dr, dc = dilate(mr, 1), dilate(mc, 1)
    both = mr & dc
    only_r = mr & ~dc          # 我方漏建
    only_c = mc & ~dr          # 我方多建

    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[~(mr | mc)] = (18, 18, 22)          # 背景
    rgb[both] = (235, 235, 235)             # 白=对上
    rgb[only_r] = (210, 60, 60)             # 红=参考有、我方无
    rgb[only_c] = (60, 120, 230)            # 蓝=我方有、参考无
    img = Image.fromarray(rgb, "RGB")
    out = os.path.join(ROOT, "artifacts", "map_%s_%s.png" % (CASE, CAT))
    img.save(out)

    nr, nc, nb = int(only_r.sum()), int(only_c.sum()), int(both.sum())
    tot = nr + nc + nb
    print("格子统计: 对上 %d (%.1f%%) | 漏建(红) %d (%.1f%%) | 多建(蓝) %d (%.1f%%)"
          % (nb, 100 * nb / max(1, tot), nr, 100 * nr / max(1, tot), nc, 100 * nc / max(1, tot)))
    print("WROTE", out)

    # 按行/列分块统计漏建聚集区, 指出"漏在哪一片"
    gh = max(1, H // 6)
    print("\n纵向分带(自上而下)漏建占比:")
    for i in range(6):
        s = slice(i * gh, (i + 1) * gh)
        a = int(only_r[s].sum()); b_ = int(both[s].sum()); c_ = int(only_c[s].sum())
        t = a + b_ + c_
        if t == 0:
            continue
        print("  带%d y=%6.0f..%-6.0f mm : 漏 %5.1f%% 对 %5.1f%% 多 %5.1f%%"
              % (i + 1, oy + i * gh * PX, oy + min(H, (i + 1) * gh) * PX,
                 100 * a / t, 100 * b_ / t, 100 * c_ / t))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
