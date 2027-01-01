# -*- coding: utf-8 -*-
"""R211 · 门弧第三步: 连通域整拟合已被否, 改 RANSAC 在复合结构里找 1/4 弧。

本轮两条决定性实测:
  (1) Hough 必须喂**原灰度**(二值掩膜 0 个圆 / 原灰度 35 个圆), 修好极性后十题仍只有 doors=3,
      A/B 0.4889->0.4888 净负, 已关闭(R207);
  (2) 改走"连通域 + 最小二乘整域拟合"更糟: **三题合格弧全部为 0**。
      分解计数(001): 域 195 -> 太小 78 / 拟合差 34 / **半径不符 83** / 跨度不符 0 / 合格 **0**;
      进一步看那 83 个"拟合良好"的域, 半径 p10..p90 = 3/4/5/5/6, **全部 <15px**,
      r in [22,55] 的**一个都没有**(005 同: 199 个 <15, 3 个 15~22, 22~55 为 0)。

原因很清楚: **门弧不是独立连通域** —— 它的一端接门扇直边、另一端接墙线断口,
和整片墙网连成一个大域, 拿整个域去拟圆必然不是圆(残差大)或被判成小半径杂件。
所以必须**在复合结构里把弧的局部点集找出来**, 这就是 RANSAC 的用场:
  在所有墨点上迭代: 随机 3 点拟圆 -> 统计 |dist-r|<=1.5 的内点数 -> 保留内点占比高的圆;
  再要求内点构成的角度跨度在 [55,130] 度、半径在 [22,55]、且**内点只覆盖该圆约 1/4 周长**。
本脚本只在 001/005/010 上做可行性验证: 数 RANSAC 找到的合格弧数量,
与参考件真实门数对照(001: double 60 + single 4 = 64 件), 决定是否接入生产。
"""
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from png2svg import extract as E  # noqa: E402

rng = np.random.default_rng(20261226)


def ransac_arcs(pts, iters=60000, tol=1.6, rmin=22.0, rmax=55.0,
                span_min=55.0, span_max=135.0, min_inliers=18):
    n = len(pts)
    if n < min_inliers * 3:
        return []
    found = []
    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)
    taken = np.zeros(n, dtype=bool)
    for it in range(iters):
        idx = rng.choice(n, size=3, replace=False)
        if taken[idx].all():
            continue
        ax, ay = x[idx[0]], y[idx[0]]
        bx, by = x[idx[1]], y[idx[1]]
        cx, cy = x[idx[2]], y[idx[2]]
        d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        if abs(d) < 1e-6:
            continue
        ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay)
              + (cx * cx + cy * cy) * (ay - by)) / d
        uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx)
              + (cx * cx + cy * cy) * (bx - ax)) / d
        r = math.hypot(ax - ux, ay - uy)
        if not (rmin <= r <= rmax):
            continue
        dd = np.abs(np.hypot(x - ux, y - uy) - r)
        inl = dd <= tol
        k = int(inl.sum())
        if k < min_inliers:
            continue
        ang = np.arctan2(y[inl] - uy, x[inl] - ux)
        a = np.sort(ang)
        gaps = np.diff(np.concatenate([a, [a[0] + 2 * math.pi]]))
        span = math.degrees(2 * math.pi - float(gaps.max()))
        if not (span_min <= span <= span_max):
            continue
        # 覆盖率: 内点应只占该圆周长的一小段(1/4 弧), 若是整圆则 span 接近 360 已被排除
        found.append((ux, uy, r, k, span, inl))
        taken |= inl
        if len(found) >= 200:
            break
    # 去重(圆心接近)
    out = []
    for f in found:
        if any(math.hypot(f[0] - g[0], f[1] - g[1]) < 8.0 for g in out):
            continue
        out.append(f)
    return out


for case in (sys.argv[1:] or ["001", "005", "010"]):
    png = "data/sample_png2svg/%s/input/drawing.png" % case
    img = cv2.imread(png, cv2.IMREAD_GRAYSCALE)
    if img is None:
        img = cv2.imdecode(np.frombuffer(open(png, "rb").read(), np.uint8), cv2.IMREAD_GRAYSCALE)
    dark = int((img < 128).sum())
    ink = (img < 128 if dark <= img.size - dark else img >= 128).astype(np.uint8)
    ys, xs = np.where(ink > 0)
    pts = np.column_stack([xs, ys])
    if len(pts) > 400000:
        sel = rng.choice(len(pts), 400000, replace=False)
        pts = pts[sel]
    print("\n########## %s  墨点 %d ##########" % (case, len(pts)))
    arcs = ransac_arcs(pts)
    print("   RANSAC 合格弧 = %d" % len(arcs))
    if arcs:
        R = np.array([a[2] for a in arcs])
        K = np.array([a[3] for a in arcs])
        S = np.array([a[4] for a in arcs])
        print("   半径 p10/50/90 %.0f/%.0f/%.0f | 内点 p50=%.0f | 跨度 p50=%.0f 度"
              % (np.percentile(R, 10), np.median(R), np.percentile(R, 90), np.median(K), np.median(S)))
        for a in arcs[:8]:
            print("      @(%7.1f,%7.1f) r=%5.1f 内点=%4d 跨度=%5.1f 度" % (a[0], a[1], a[2], a[3], a[4]))
