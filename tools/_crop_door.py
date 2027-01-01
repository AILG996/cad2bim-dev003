# -*- coding: utf-8 -*-
"""R212 · 最直接的验证: 参考件里一个"门"的坐标, 裁 PNG 对应区域出来**亲眼看**。

为什么要做这一步: 三种方法全部找不到 22~55px 的 1/4 圆弧 ——
  Hough(原灰度) 修好输入后十题合计 doors=3 / A/B 净负(R207);
  连通域整拟合: 三题合格弧 0, 且 83 个拟合良好的域半径全部 <15px(R210);
  全局 RANSAC 六万次迭代: 合格弧 0(R211)。
三个独立方法同时归零, 通常说明**前提有问题**, 而不是"三次都实现错了"。
两种可能必须分辨:
  (i)  门弧在参考 SVG 里有, 但 PNG 渲染时门是"空心/淡色/断线", 图上根本没有那条弧
       => 那 PNG2SVG 里门的判据必须换成别的特征(断口 + 短双线), 而不是找弧;
  (ii) 弧其实在图上, 只是我的采样/阈值不对(比如 RANSAC 全局取 3 点命中率本就极低)
       => 换"先分域再域内 RANSAC"。
把参考件里一个门的 bbox 从 PNG 上裁下来放大存图, 用眼睛判定, 一次就能分掉这个岔路。
"""
import os
import re
import sys
import io

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
os.chdir(ROOT)

case = sys.argv[1] if len(sys.argv) > 1 else "001"
svg = "data/sample_png2svg/%s/reference.svg" % case
png = "data/sample_png2svg/%s/input/drawing.png" % case
s = io.open(svg, encoding="utf-8", errors="ignore").read()

TAG = re.compile(r"<([a-zA-Z]+)([^>]*)>")
AT = re.compile(r'([a-zA-Z-]+)\s*=\s*"([^"]*)"')

targets = []
for m in TAG.finditer(s):
    at = dict(AT.findall(m.group(2)))
    cls = at.get("data-semantic-name", "")
    if cls not in ("double_leaf_door", "single_leaf_door"):
        continue
    d = at.get("d", "")
    if "A" not in d and "a" not in d:
        continue
    # R213: 只取**坐标**, 不能把 A 的 rx ry rot large sweep 也当成坐标
    #   (第一版 `nums[0::2]` 把半径 31.43 与 flag 0 混进来, 算出 bbox=(0,0)-(3543,1998) 的整图假框)
    # d 形态: "M x y A rx ry rot large sweep x y [A ...]"
    seg = re.findall(r"([MmLlAa])\s*([^MmLlAaZz]+)", d)
    xs, ys, radii = [], [], []
    for cmd, args in seg:
        nums = [float(v) for v in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", args)]
        if cmd in ("M", "m", "L", "l"):
            xs += nums[0::2]
            ys += nums[1::2]
        elif cmd in ("A", "a"):
            # 每 7 个一组: rx ry rot largeArc sweep x y
            for i in range(0, len(nums) - 6, 7):
                radii.append((nums[i] + nums[i + 1]) / 2.0)
                xs.append(nums[i + 5])
                ys.append(nums[i + 6])
    if not xs or not ys:
        continue
    targets.append((cls, d[:120], min(xs), min(ys), max(xs), max(ys),
                    radii[0] if radii else 0.0))

print("参考件 %s 里带弧的门元素 %d 个" % (case, len(targets)))
img = cv2.imread(png, cv2.IMREAD_GRAYSCALE)
if img is None:
    img = cv2.imdecode(np.frombuffer(open(png, "rb").read(), np.uint8), cv2.IMREAD_GRAYSCALE)
print("PNG 尺寸", img.shape)

os.makedirs("artifacts/crops", exist_ok=True)
for k, (cls, d, x0, y0, x1, y1, rr) in enumerate(targets[:4]):
    pad = 14
    X0 = max(0, int(min(x0, x1) - pad)); X1 = min(img.shape[1], int(max(x0, x1) + pad) + 1)
    Y0 = max(0, int(min(y0, y1) - pad)); Y1 = min(img.shape[0], int(max(y0, y1) + pad) + 1)
    crop = img[Y0:Y1, X0:X1]
    if crop.size == 0:
        continue
    big = cv2.resize(crop, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    out = "artifacts/crops/%s_door%d.png" % (case, k)
    cv2.imwrite(out, big)
    dark = int((big < 128).sum())
    print("  [%s] 弧半径=%.1f bbox=(%.0f,%.0f)-(%.0f,%.0f) 区域 %dx%d 放大8x -> %s  暗像素占比 %.3f"
          % (cls, rr, X0, Y0, X1, Y1, X1 - X0, Y1 - Y0, out, dark / max(1, big.size)))
    print("      d = %s" % d)
