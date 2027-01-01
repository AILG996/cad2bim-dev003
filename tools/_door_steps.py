# -*- coding: utf-8 -*-
"""R222 · 分步计数: 门检测的召回到底掉在哪一环?

R220 的事实: 加过滤后门数从 v7 的 237 降到 v8 的 92, B 组误检被切断(006/007/008 归 0),
净 +0.0007 保留; 但 A 组召回也掉了(001 从 17 -> 6, 而 _door_vs_corner 里 001 检出弧是 31 条)。
疑点: 按 R219 数据, 001 的弧邻接边 A=32~43 对 r=29~36 比值约 1.1, 本该落在 [0.5r, 2.2r] 放行,
      为什么最后只剩 6 件门? 三种可能:
        (a) filter 就把它砍了(端点距离 dmax=8px 太严, 或 segs 与探针用的 segs 不同);
        (b) filter 之后 label_doors 的配对/统计口径让 doors 不等于弧数;
        (c) 生产 run_one 里的 segs 与我探针里的 segs 构造不同(生产还多了 dash/重标注等步骤)。
本脚本把三段计数一次打全, 直接分辨。只读诊断。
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


def seg_stats(segs):
    ax = sum(1 for s in segs if abs(s[0] - s[2]) < 2 or abs(s[1] - s[3]) < 2)
    return "%d 条(轴对齐 %d, 斜线 %d)" % (len(segs), ax, len(segs) - ax)


for case in (sys.argv[1:] or ["001", "004", "005", "008"]):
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

    raw = E.detect_door_arcs(img, segs)
    flt = E.filter_arcs_with_leaf(segs, raw)
    cls = ["annotation"] * len(segs)
    ns, nd = E.label_doors(list(flt), segs, cls)
    print("\n########## %s ##########" % case)
    print("   segs %s" % seg_stats(segs))
    print("   ① detect_door_arcs      -> %d 条弧" % len(raw))
    print("   ② filter_arcs_with_leaf -> %d 条弧  (砍掉 %d)" % (len(flt), len(raw) - len(flt)))
    print("   ③ label_doors           -> 单开 %d + 双开 %d = %d 件" % (ns, nd, ns + nd))
    if raw and flt:
        R = np.array([a[2] for a in raw])
        F = np.array([a[2] for a in flt])
        print("   半径: 过滤前 p10/50/90 = %.0f/%.0f/%.0f ; 过滤后 = %.0f/%.0f/%.0f"
              % (np.percentile(R, 10), np.median(R), np.percentile(R, 90),
                 np.percentile(F, 10), np.median(F), np.percentile(F, 90)))
        # 被砍掉的弧, 逐条看它两端邻接边的最长值(判断是 dmax 太严还是长度区间太窄)
        killed = [a for a in raw if not any(abs(a[0] - b[0]) < 1 and abs(a[1] - b[1]) < 1 for b in flt)]
        info = []
        for a in killed[:8]:
            cx, cy, r, sx, sy, ex, ey = a[0], a[1], a[2], a[5], a[6], a[7], a[8]
            best = 0.0
            bestd = 1e9
            for (px, py) in ((sx, sy), (ex, ey)):
                for (x1, y1, x2, y2) in segs:
                    d = min(math.hypot(x1 - px, y1 - py), math.hypot(x2 - px, y2 - py))
                    L = math.hypot(x2 - x1, y2 - y1)
                    if d < bestd:
                        bestd = d
                    if d <= 8.0 and L > best:
                        best = L
            info.append("(r=%.0f 最近边距=%.1f 端点处最长邻边=%.0f 比值=%.2f)"
                        % (r, bestd, best, best / max(1.0, r)))
        if killed:
            print("   被砍样例 %d/%d: %s" % (len(killed), len(raw), " ".join(info[:5])))
