# -*- coding: utf-8 -*-
"""R215 · 按 R213 的顺序实现"抹掉直线 -> 剩余曲线域拟合", 验证门弧召回能否起来。

R212 已用眼睛确认门弧在 PNG 上清晰存在(001 裁图: 31px 半径的 1/4 弧 + 门扇直边),
而 R210/R211 两种方法归零的真实原因是:
  - 弧与墙线/门扇连成同一个大连通域 => 整域拟合不是圆;
  - 全局 RANSAC 在 19 万点里赌三点共弧, 概率 ~1e-10, 原理上不可能命中。
所以正确顺序是先把直线成分从墨图里抹掉, 剩下的就是纯曲线, 每条弧自己成域。

验证目标(001): 参考件带弧的门元素 32 个 => 合格弧数量应当接近这个量级才算召回可用;
同时打印被半径/跨度筛掉的分布, 判断阈值该往哪边调。只读实验, 不改生产代码。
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


def fit(pts):
    x = pts[:, 0].astype(float)
    y = pts[:, 1].astype(float)
    A = np.column_stack([x, y, np.ones(len(x))])
    b = -(x * x + y * y)
    try:
        sol = np.linalg.lstsq(A, b, rcond=None)[0]
    except Exception:  # noqa: BLE001
        return None
    cx, cy = -sol[0] / 2.0, -sol[1] / 2.0
    q = (cx * cx + cy * cy) - sol[2]
    if q <= 0:
        return None
    r = float(np.sqrt(q))
    res = float(np.median(np.abs(np.hypot(x - cx, y - cy) - r)))
    a = np.sort(np.arctan2(y - cy, x - cx))
    gaps = np.diff(np.concatenate([a, [a[0] + 2 * math.pi]]))
    span = math.degrees(2 * math.pi - float(gaps.max()))
    return cx, cy, r, res, span


for case in (sys.argv[1:] or ["001", "005", "010"]):
    png = "data/sample_png2svg/%s/input/drawing.png" % case
    img = cv2.imread(png, cv2.IMREAD_GRAYSCALE)
    if img is None:
        img = cv2.imdecode(np.frombuffer(open(png, "rb").read(), np.uint8), cv2.IMREAD_GRAYSCALE)
    dark = int((img < 128).sum())
    ink = (img < 128 if dark <= img.size - dark else img >= 128).astype(np.uint8) * 255
    line_img, cols, nremoved, nglyph = E.split_components(ink)

    # 1) 直线段(与生产同款: 形态学轴对齐 + Hough 斜线)
    mseg, hmask, vmask = E.detect_morph_lines(line_img)
    hseg = E.detect_lines(line_img)
    segs = list(mseg) + [s for s in hseg
                         if min(abs(math.degrees(math.atan2(s[3] - s[1], s[2] - s[0])) % 180.0),
                                 abs(math.degrees(math.atan2(s[3] - s[1], s[2] - s[0])) % 180.0 - 90),
                                 abs(math.degrees(math.atan2(s[3] - s[1], s[2] - s[0])) % 180.0 - 180)) > 8]

    # 2) 把直线覆盖像素抹掉(沿段密采点 + 2px 膨胀)
    H, W = ink.shape
    mask = np.zeros((H, W), np.uint8)
    for (x1, y1, x2, y2) in segs:
        L = math.hypot(x2 - x1, y2 - y1)
        if L < 1:
            continue
        k = max(2, int(L))
        for t in range(k + 1):
            f = t / float(k)
            mask[int(round(y1 + (y2 - y1) * f)), int(round(x1 + (x2 - x1) * f))] = 255
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    curve = cv2.bitwise_and(ink, cv2.bitwise_not(mask))
    print("\n########## %s  直线段 %d 条; 墨点 %d -> 抹掉直线后剩 %d 个曲线点 ##########"
          % (case, len(segs), int((ink > 0).sum()), int((curve > 0).sum())))

    # 3) 曲线域拟合
    n, lab = cv2.connectedComponents((curve > 0).astype(np.uint8), connectivity=8)
    ok, near_r, near_s = [], 0, 0
    for i in range(1, n):
        ys, xs = np.where(lab == i)
        if len(xs) < 10:
            continue
        out = fit(np.column_stack([xs, ys]))
        if out is None:
            continue
        cx, cy, r, res, span = out
        if res > 2.0:
            continue
        if not (18.0 <= r <= 70.0):
            near_r += 1
            continue
        if not (45.0 <= span <= 150.0):
            near_s += 1
            continue
        ok.append((cx, cy, r, res, span, len(xs)))
    print("   残差<=2 的圆: 半径不符 %d, 跨度不符 %d, **合格弧 %d**" % (near_r, near_s, len(ok)))
    if ok:
        R = np.array([o[2] for o in ok])
        S = np.array([o[4] for o in ok])
        print("   半径 p10/50/90 = %.0f/%.0f/%.0f | 跨度 p10/50/90 = %.0f/%.0f/%.0f 度"
              % (np.percentile(R, 10), np.median(R), np.percentile(R, 90),
                 np.percentile(S, 10), np.median(S), np.percentile(S, 90)))
        for o in ok[:8]:
            print("      @(%7.1f,%7.1f) r=%5.1f 残差=%.2f 跨度=%5.1f 点=%d" % (o[0], o[1], o[2], o[3], o[4], o[5]))
        cv2.imwrite("artifacts/crops/%s_curve.png" % case, cv2.resize(curve, None, fx=0.5, fy=0.5))
        print("      曲线残图存 artifacts/crops/%s_curve.png" % case)
