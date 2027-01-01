# -*- coding: utf-8 -*-
"""R206 · 门检测十题全 doors=0, 分级定位是哪一道把候选杀光。

按 detect_door_arcs 的执行顺序逐级报数: Hough 原始圆数 -> 半径窗口 -> 越界剔除
-> 有命中扇区 -> 恰好一个连续扇区段 -> 段长占比区间 -> 弦长比例 -> 贴直线段端点。
另外单独打印一次"不带任何后置判据"的 Hough 结果, 用来区分:
  (i) Hough 本身在二值线图上找不到圆(=> 输入图像形态问题, 需要喂 ink 而非 line_img);
  (ii) 判据过严(=> 放宽特定阈值)。
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))          # .../cad2bim/tools (一级)
ROOT = os.path.abspath(os.path.join(HERE, ".."))            # .../cad2bim
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

case = sys.argv[1] if len(sys.argv) > 1 else "001"
# 中文绝对路径会让 cv2.imread 在 Windows 上返回 None(与 extract.py 用相对路径能读成功不同),
# 所以这里先 chdir 到仓库根并用相对路径。
os.chdir(ROOT)
png = "data/sample_png2svg/%s/input/drawing.png" % case
print("读取", png, os.path.exists(png))
img = cv2.imread(png, cv2.IMREAD_GRAYSCALE)
if img is None:
    # 兜底: 用 imdecode 绕过路径编码问题
    _b = open(png, "rb").read()
    img = cv2.imdecode(np.frombuffer(_b, np.uint8), cv2.IMREAD_GRAYSCALE)
    print("   imread 失败, 已用 imdecode 兜底 (bytes=%d)" % len(_b))
print("尺寸", img.shape)

from png2svg import extract as E  # noqa: E402

ink = (img > 160).astype(np.uint8) * 255
line_img, cols, nremoved, nglyph = E.split_components(ink)
print("split_components -> line_img 非零=%d  glyph=%d  删除=%d" % ((line_img > 0).sum(), nglyph, nremoved))

for tag, src in (("line_img", line_img), ("原灰度", img), ("ink二值", ink)):
    if src.dtype != np.uint8:
        src = src.astype(np.uint8)
    for p2 in (26, 40, 60):
        c = cv2.HoughCircles(src, cv2.HOUGH_GRADIENT, dp=1, minDist=30,
                             param1=100, param2=p2, minRadius=22, maxRadius=55)
        n = 0 if c is None else len(c[0])
        print("   Hough(%-9s param2=%2d) -> %d 个圆" % (tag, p2, n))
    print()
