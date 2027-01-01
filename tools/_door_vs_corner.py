# -*- coding: utf-8 -*-
"""R219 · 找"门弧 vs 家具圆角弧"的可分特征: 邻接直线的长度形态。

R216 的 A/B 已把损失精确定位: 检出 237 件门后, 参考有门的五题全部上升(001 +0.0094 / 004 +0.0076 /
005 +0.0048), 而参考 ref=0 的三题下降(008 -0.0096 误检 35 / 007 -0.0038 误检 26 / 006 -0.0105),
损失全部来自**家具/洁具的圆角弧被当成门**(bed 弧半径 29~48、table 27~35 与门 25~48 重叠)。
所以只差一条能把两者分开的结构判据。

假设(几何上必然不同):
  门   = 1/4 弧 + 一条**长度≈r 的直边(门扇)** 共端点, 另一端接墙线(墙线长, 且有≈门宽的断口);
  圆角 = 1/4 弧 两端各接一条**长边**(家具轮廓), 两侧都远长于 r, 没有"≈r 的短直边"。
本脚本对每题的每条检出弧, 找两端邻接的直线段, 打印:
  端点 A 侧最长邻接线长度 / 端点 B 侧最长邻接线长度 / 与 r 的比值,
以及"是否存在一条长度在 [0.6r, 1.6r] 的邻接直边"(门扇特征)。
对照 001(参考有 64 件门) 与 008(参考 0 件门却误检 35) 两组分布, 若可分就接进生产。
只读实验。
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


def arcs_and_segs(case):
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
    # 复用生产里的新 detect_door_arcs(当前 _DOOR_ON=False 不影响函数本身)
    arcs = E.detect_door_arcs(img, segs)
    return arcs, segs


for case in (sys.argv[1:] or ["001", "008", "007", "004"]):
    arcs, segs = arcs_and_segs(case)
    Ls = [(math.hypot(s[2] - s[0], s[3] - s[1]), s) for s in segs]
    rows = []
    for a in arcs:
        cx, cy, r, a0, a1, sx, sy, ex, ey = a
        best = []
        for (px, py) in ((sx, sy), (ex, ey)):
            b = 0.0
            for L, (x1, y1, x2, y2) in Ls:
                d = min(math.hypot(x1 - px, y1 - py), math.hypot(x2 - px, y2 - py))
                if d <= 8.0 and L > b:
                    b = L
            best.append(b)
        short = min(best) if best else 0.0
        rows.append((r, best[0], best[1], short / max(1.0, r)))
    print("\n########## %s  检出弧 %d 条 ##########" % (case, len(arcs)))
    if not rows:
        continue
    R = np.array([x[0] for x in rows])
    S = np.array([x[3] for x in rows])
    print("   半径 p10/50/90 = %.0f/%.0f/%.0f" % (np.percentile(R, 10), np.median(R), np.percentile(R, 90)))
    print("   邻接最短边 / 半径 比值 p10/25/50/75/90 = %s"
          % "/".join("%.1f" % v for v in np.percentile(S, [10, 25, 50, 75, 90])))
    for th in (1.0, 1.6, 2.5):
        k = int((S <= th).sum())
        print("      存在长度 <= %.1f r 的邻接直边: %d/%d (%.0f%%)" % (th, k, len(rows), 100 * k / len(rows)))
    print("   样例(r, 边A, 边B, 短边/r):")
    for x in sorted(rows, key=lambda z: z[3])[:8]:
        print("      r=%5.1f  A=%7.1f  B=%7.1f  ratio=%.2f" % (x[0], x[1], x[2], x[3]))
