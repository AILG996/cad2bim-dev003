# -*- coding: utf-8 -*-
"""R210 · 门弧第二步: 用"连通域 + 最小二乘圆拟合 + 角度跨度"替代 Hough(整圆投票召回上限)。

R207 的结论: HoughCircles 按整圆投票, 1/4 圆弧只有约 1/4 边缘支持度, 十题只出 3 件
(参考六题就有 single 504 + double 257 = 761 件), 属方法上限, 不是阈值问题。

本脚本验证替代方案能否把召回拉起来, 判据全部来自 R203 实测:
  1. 对二值线图做连通域;
  2. 筛"曲线型"域: 非轴对齐(主方向角不在 0/90 附近)、bbox 填充率低(线状但拐弯);
  3. 域内点做最小二乘圆拟合(Taubin 或代数法), 看残差中位数 <= 1.5 px 视为圆弧;
  4. 半径落在 [22, 55]; 角度跨度在 [60, 120] 度(门扇开启轨迹约 90 度);
  5. 同域内若还含直边(门扇), 记为候选门。
参考件对照: 001 的 double_leaf_door ref=60 + single_leaf_door ref=4 = 64 件门,
所以"检出弧数"若明显低于 64, 说明还有召回问题; 若远高于 64, 说明误检(床/桌圆角)。
只读实验, 不写生产代码。
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from png2svg import extract as E  # noqa: E402


def fit_circle(pts):
    """代数法最小二乘圆拟合, 返回 (cx, cy, r, 残差中位数, 角度跨度)。失败返回 None。"""
    x = pts[:, 0].astype(float)
    y = pts[:, 1].astype(float)
    A = np.column_stack([x, y, np.ones(len(x))])
    b = -(x * x + y * y)
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except Exception:  # noqa: BLE001
        return None
    cx = -sol[0] / 2.0
    cy = -sol[1] / 2.0
    q = (cx * cx + cy * cy) - sol[2]
    if q <= 0:
        return None
    r = float(np.sqrt(q))
    d = np.abs(np.hypot(x - cx, y - cy) - r)
    ang = np.arctan2(y - cy, x - cx)
    # 角度跨度: 处理跨 ±pi 的情况
    a = np.sort(ang)
    gaps = np.diff(np.concatenate([a, [a[0] + 2 * np.pi]]))
    biggest = float(gaps.max())
    span = 2 * np.pi - biggest
    return float(cx), float(cy), r, float(np.median(d)), float(np.degrees(span))


for case in (sys.argv[1:] or ["001", "005", "010"]):
    png = "data/sample_png2svg/%s/input/drawing.png" % case
    img = cv2.imread(png, cv2.IMREAD_GRAYSCALE)
    if img is None:
        _b = open(png, "rb").read()
        img = cv2.imdecode(np.frombuffer(_b, np.uint8), cv2.IMREAD_GRAYSCALE)
    dark = int((img < 128).sum())
    ink = (img < 128 if dark <= img.size - dark else img >= 128).astype(np.uint8) * 255
    line_img, cols, nremoved, nglyph = E.split_components(ink)
    binm = (line_img > 0).astype(np.uint8)
    n, lab = cv2.connectedComponents(binm, connectivity=8)
    print("\n########## %s  连通域 %d 个 (glyph=%d) ##########" % (case, n - 1, nglyph))
    hits = []
    stat = Counter = {"small": 0, "straight": 0, "badfit": 0, "radius": 0, "span": 0, "ok": 0}
    for i in range(1, n):
        ys, xs = np.where(lab == i)
        if len(xs) < 12:
            stat["small"] += 1
            continue
        pts = np.column_stack([xs, ys])
        c, r, res, span = None, None, None, None
        out = fit_circle(pts)
        if out is None:
            stat["badfit"] += 1
            continue
        c, cc, r, res, span = out[0], None, out[2], out[3], out[4]
        cy = out[1]
        if res > 1.5:
            stat["badfit"] += 1
            continue
        if not (22.0 <= r <= 55.0):
            stat["radius"] += 1
            continue
        if not (55.0 <= span <= 130.0):
            stat["span"] += 1
            continue
        stat["ok"] += 1
        hits.append((c, cy, r, res, span, len(xs)))
    print("   判定: 太小=%d 圆拟合差=%d 半径不符=%d 跨度不符=%d **合格弧=%d**"
          % (stat["small"], stat["badfit"], stat["radius"], stat["span"], stat["ok"]))
    if hits:
        R = np.array([h[2] for h in hits])
        S = np.array([h[4] for h in hits])
        print("   弧半径 p10/50/90 = %.0f/%.0f/%.0f  跨度 p10/50/90 = %.0f/%.0f/%.0f 度"
              % (np.percentile(R, 10), np.median(R), np.percentile(R, 90),
                 np.percentile(S, 10), np.median(S), np.percentile(S, 90)))
        for h in hits[:6]:
            print("      @(%7.1f,%7.1f) r=%5.1f 残差=%.2f 跨度=%.0f 点数=%d" % (h[0], h[1], h[2], h[3], h[4], h[5]))
