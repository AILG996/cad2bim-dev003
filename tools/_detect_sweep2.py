# -*- coding: utf-8 -*-
"""R228 · detect 召回扫描(精简版, 复用中间结果)。

上一版 81 组合 x 5 题每次都重做"抹直线 + 连通域", 太慢被终止。
本版按 dilate 缓存 curve 图与连通域标注, 只在标注上重跑圆拟合(纯 numpy, 快),
扫 dilate(3/5/7) x 半径窗口(3 档) x min_pts(2 档), 共 18 个组合, 5 题 = 90 次拟合。
"""
import math
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from png2svg import extract as E  # noqa: E402


def prep(case):
    png = "data/sample_png2svg/%s/input/drawing.png" % case
    img = cv2.imread(png, cv2.IMREAD_GRAYSCALE)
    if img is None:
        img = cv2.imdecode(np.frombuffer(open(png, "rb").read(), np.uint8), cv2.IMREAD_GRAYSCALE)
    dark = int((img < 128).sum())
    ink = (img < 128 if dark <= img.size - dark else img >= 128).astype(np.uint8) * 255
    line_img, cols, nrem, nglyph = E.split_components(ink)
    mseg, hmask, vmask = E.detect_morph_lines(line_img)
    hseg = E.detect_lines(line_img)

    def ang(s):
        return math.degrees(math.atan2(s[3] - s[1], s[2] - s[0])) % 180.0
    diag = [s for s in hseg if min(ang(s), abs(ang(s) - 90), abs(ang(s) - 180)) > 8]
    segs = list(mseg) + diag
    H, W = ink.shape
    mask = np.zeros((H, W), np.uint8)
    for (x1, y1, x2, y2) in segs:
        L = math.hypot(x2 - x1, y2 - y1)
        if L < 1:
            continue
        k = max(2, int(L))
        for t in range(k + 1):
            f = t / float(k)
            px = int(round(x1 + (x2 - x1) * f))
            py = int(round(y1 + (y2 - y1) * f))
            if 0 <= px < W and 0 <= py < H:
                mask[py, px] = 255
    return img, ink, segs, mask


def count(curve, rmin, rmax, min_pts, tol=2.0, span_min=45.0, span_max=150.0):
    n, lab = cv2.connectedComponents(curve, connectivity=8)
    if n <= 1:
        return 0
    # R229: 上一版对每个域做全图 np.where(lab==i), 域数上千时 O(n*H*W) 直接跑不完(已终止)。
    # 改成一次性按 label 排序分组, 只扫有效像素。
    flat = lab.ravel()
    order = np.argsort(flat, kind="stable")
    sorted_lab = flat[order]
    bounds = np.searchsorted(sorted_lab, np.arange(1, n))
    bounds = np.append(bounds, len(sorted_lab))
    hit = 0
    for i in range(1, n):
        lo, hi = int(bounds[i - 1]), int(bounds[i])
        if hi - lo < min_pts:
            continue
        idx = order[lo:hi]
        ys = idx // curve.shape[1]
        xs = idx % curve.shape[1]
        x = xs.astype(np.float64)
        y = ys.astype(np.float64)
        A = np.column_stack([x, y, np.ones(len(x))])
        b = -(x * x + y * y)
        try:
            sol = np.linalg.lstsq(A, b, rcond=None)[0]
        except Exception:  # noqa: BLE001
            continue
        cx, cy = -sol[0] / 2.0, -sol[1] / 2.0
        q = (cx * cx + cy * cy) - sol[2]
        if q <= 0:
            continue
        r = float(np.sqrt(q))
        if not (rmin <= r <= rmax):
            continue
        if float(np.median(np.abs(np.hypot(x - cx, y - cy) - r))) > tol:
            continue
        a = np.sort(np.arctan2(y - cy, x - cx))
        gaps = np.diff(np.concatenate([a, [a[0] + 2 * math.pi]]))
        span = math.degrees(2 * math.pi - float(gaps.max()))
        if not (span_min <= span <= span_max):
            continue
        hit += 1
    return hit


cases = sys.argv[1:] or ["005", "001", "008", "007", "006"]
prepped = {}
for c in cases:
    print("预处理", c, flush=True)
    prepped[c] = prep(c)

print("\ndilate  radius        minpts | " + " ".join("%5s" % c for c in cases))
for dilate in (3, 5, 7):
    curves = {}
    for c in cases:
        img, ink, segs, mask = prepped[c]
        m = cv2.dilate(mask, np.ones((dilate, dilate), np.uint8)) if dilate > 0 else mask
        curves[c] = cv2.bitwise_and(ink, cv2.bitwise_not(m)).astype(np.uint8)
    for (rmin, rmax) in ((22.0, 55.0), (20.0, 60.0), (18.0, 65.0)):
        for mp in (10, 14):
            row = [count(curves[c], rmin, rmax, mp) for c in cases]
            zero_ok = all(row[i] == 0 for i, c in enumerate(cases) if c in ("006", "007", "008"))
            print("%5d  [%3.0f,%3.0f]  %6d | %s   %s"
                  % (dilate, rmin, rmax, mp, " ".join("%5d" % v for v in row),
                     "OK 误检=0" if zero_ok else "误检回来"))
