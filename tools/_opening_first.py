# -*- coding: utf-8 -*-
"""R232 · 断口驱动的门弧检测可行性: 先从墙线找断口, 再在断口附近定向拟合 1/4 弧。

R229 已判死"全图找弧 + 调参数": 005 的 detect 天花板 59~66 条弧 vs 参考 390 件门,
且半径下限 22 是硬临界(放到 20 则 008 误检 0->5, 放到 18 ->86), 没有组合能让误检同时归零。

本脚本验证 R230 提的新策略。物理依据: 门必须开在墙线的断口上, 且
  断口宽度 ≈ 门扇宽度 ≈ 开启弧半径 (R203 实测门弧半径 25~48px, 即断口也该在 25~48px 量级)
做法:
  1. 把所有直线段按方向(水平/竖直/斜)与法向坐标分桶, 同桶内按轴向排序;
  2. 相邻两段间隙 gap ∈ [18, 70] 且法向偏移 <=3px -> 记为一个"墙线断口"(中心点 + 轴向);
  3. 在断口中心 ±(rmax+12) 窗口内的**曲线残点**(抹掉直线后的点)上做最小二乘圆拟合;
     要求半径 ∈ [18,60]、跨度 ∈ [40,150] 度、残差 <=2.2;
  4. 命中即门候选, 记录断口宽度与弧半径之比(应接近 1) —— 这个比值本身还能再当一道校验。
对照: 005 参考门 390+10 件 / 001 64 件 / 008 0 件 / 007 0 件 / 006 0 件。
只读实验, 不改生产代码。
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
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    curve = cv2.bitwise_and(ink, cv2.bitwise_not(mask))
    ys, xs = np.where(curve > 0)
    return img, segs, np.column_stack([xs, ys]).astype(float)


def find_openings(segs, gap_min=18.0, gap_max=70.0, off_tol=3.0, bucket=4.0):
    """同向共线段之间的间隙 -> 墙线断口。返回 [(cx, cy, width, axis)]"""
    groups = defaultdict(list)
    for (x1, y1, x2, y2) in segs:
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy)
        if L < 10.0:
            continue
        a = math.degrees(math.atan2(dy, dx)) % 180.0
        if a < 10.0 or a > 170.0:                      # 水平
            key = ("h", round(((y1 + y2) / 2) / bucket))
            s1, s2 = sorted([x1, x2])
            groups[key].append((s1, s2, (y1 + y2) / 2))
        elif abs(a - 90.0) < 10.0:                     # 竖直
            key = ("v", round(((x1 + x2) / 2) / bucket))
            s1, s2 = sorted([y1, y2])
            groups[key].append((s1, s2, (x1 + x2) / 2))
    out = []
    for (axis, _k), items in groups.items():
        items.sort()
        cur_end = items[0][1]
        cur_lat = items[0][2]
        for (s1, s2, lat) in items[1:]:
            gap = s1 - cur_end
            if 0.0 <= gap <= 2.0:                      # 连续, 延伸
                cur_end = max(cur_end, s2)
                continue
            if gap_min <= gap <= gap_max and abs(lat - cur_lat) <= off_tol * 2:
                c = (cur_end + s1) / 2.0
                out.append((c, cur_lat, gap, axis) if axis == "h" else (cur_lat, c, gap, axis))
            cur_end = s2
            cur_lat = lat
    return out


def fit_arc_near(pts, cx, cy, win, rmin=18.0, rmax=60.0, tol=2.2,
                 span_min=40.0, span_max=150.0, need=12):
    m = (np.abs(pts[:, 0] - cx) <= win) & (np.abs(pts[:, 1] - cy) <= win)
    q = pts[m]
    if len(q) < need:
        return None
    x, y = q[:, 0], q[:, 1]
    A = np.column_stack([x, y, np.ones(len(x))])
    b = -(x * x + y * y)
    try:
        sol = np.linalg.lstsq(A, b, rcond=None)[0]
    except Exception:  # noqa: BLE001
        return None
    ux, uy = -sol[0] / 2.0, -sol[1] / 2.0
    s = (ux * ux + uy * uy) - sol[2]
    if s <= 0:
        return None
    r = float(np.sqrt(s))
    if not (rmin <= r <= rmax):
        return None
    d = np.abs(np.hypot(x - ux, y - uy) - r)
    inl = d <= tol
    k = int(inl.sum())
    if k < need:
        return None
    a = np.sort(np.arctan2(y[inl] - uy, x[inl] - ux))
    gaps = np.diff(np.concatenate([a, [a[0] + 2 * math.pi]]))
    span = math.degrees(2 * math.pi - float(gaps.max()))
    if not (span_min <= span <= span_max):
        return None
    return ux, uy, r, k, span


for case in (sys.argv[1:] or ["005", "001", "008", "007", "006"]):
    img, segs, pts = prep(case)
    # R233 追加的最小验证: 上一版把**所有**线段都拿去找出口(008 竟有 255 个"断口"),
    # 于是家具边线/标注线之间的缝隙全被当成墙线断口 => 误检 0->36。
    # 这里先用生产的 classify 拿到每段的类别, 只用 wall 段找断口, 复核失败原因是否如此。
    line_cls, _cc = E.classify(segs, [], img.shape[1], img.shape[0])
    wall_segs = [s for s, c in zip(segs, line_cls) if c == "wall"]
    for tag, use in (("全部线段", segs), ("仅 wall 段", wall_segs)):
        op = find_openings(use)
        hit = 0
        ratios = []
        for (cx, cy, w, axis) in op:
            a = fit_arc_near(pts, cx, cy, w + 40.0)
            if a:
                hit += 1
                ratios.append(a[2] / max(1.0, w))
        rr = ("  弧半径/断口宽 p25/50/75 = %.2f/%.2f/%.2f"
              % tuple(np.percentile(ratios, [25, 50, 75]))) if ratios else ""
        print("%s: [%s] 线段 %d, 断口 %d, **命中弧 %d**%s"
              % (case, tag, len(use), len(op), hit, rr), flush=True)
