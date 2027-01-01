# -*- coding: utf-8 -*-
"""门弧第二条路线：轮廓子段最小二乘圆拟合(专检部分圆弧)。隔离验证，判 recall 是否 >> Hough 的0.125。"""
import sys, importlib.util, math
import numpy as np
import cv2

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

ext = _load("ext", "tools/png2svg/extract.py")
ev = _load("ev", "tools/png2svg_eval.py")

case = sys.argv[1] if len(sys.argv) > 1 else "001"
png = f"data/sample_png2svg/{case}/input/drawing.png"
svg = f"data/sample_png2svg/{case}/reference.svg"

img, ink = ext.load_ink(png, 160)
line_img, cols, nr, ng = ext.split_components(ink)

def fit_circle(pts):
    x, y = pts[:, 0], pts[:, 1]
    A = np.c_[x, y, np.ones(len(x))]
    b = -(x * x + y * y)
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except Exception:
        return None
    a, c_ = sol[0] / 2.0, sol[1] / 2.0
    r2 = a * a + c_ * c_ - sol[2]
    if r2 <= 0:
        return None
    return (-a, -c_, math.sqrt(r2))

arcs = []
cnts, _ = cv2.findContours((line_img > 0).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
# 预建线像素集 + 门框结构约束用：弧端点须接一条"沿半径方向、长≈r"的直线笔画（=门扇开启线/门框），
# 否则判为圆角矩形/装饰弧等误报（006/009 无门题造 221/278 假门的元凶）。
ys, xs = np.where(line_img > 0)
pix = np.stack([xs, ys], 1).astype(float) if len(xs) else np.zeros((0, 2))
from scipy.spatial import cKDTree
pix_tree = cKDTree(pix) if len(pix) else None

def frame_line_ok(p, c, r, thr=0.6):
    """端点 p、圆心 c：沿 (p-c) 方向、长度 [0.6r,1.4r] 的直线上应有足够 ink（门框垂线）。"""
    if pix_tree is None:
        return False
    ux, uy = p[0] - c[0], p[1] - c[1]
    ln = math.hypot(ux, uy) or 1.0
    ux, uy = ux / ln, uy / ln
    hit = 0
    tot = 0
    for t in np.arange(4.0, 1.5 * r, 4.0):
        q = (p[0] - ux * t, p[1] - uy * t)  # 向铰链/门扇侧
        tot += 1
        if pix_tree.query(q, k=1, distance_upper_bound=3.0)[0] <= 3.0:
            hit += 1
    return bool(tot) and (hit / tot) >= thr

for C in cnts:
    if len(C) < 12:
        continue
    arr = C[:, 0, :].astype(float)
    w = 20
    for s in range(0, max(1, len(arr) - w), 8):
        sub = arr[s:s + w]
        if len(sub) < 12:
            continue
        fc = fit_circle(sub)
        if not fc:
            continue
        cx, cy, r = fc
        if not (18.0 <= r <= 70.0):
            continue
        d = np.hypot(sub[:, 0] - cx, sub[:, 1] - cy)
        resid = float(np.mean(np.abs(d - r)))
        if resid > 4.0:
            continue
        ang = math.degrees(math.atan2(sub[-1, 1] - cy, sub[-1, 0] - cx)
                          - math.atan2(sub[0, 1] - cy, sub[0, 0] - cx))
        ang = abs((ang + 180) % 360 - 180)
        if not (45.0 <= ang <= 160.0):
            continue
        chord = math.hypot(sub[-1, 0] - sub[0, 0], sub[-1, 1] - sub[0, 1])
        # 弦长≈√2·r（约90°门扇开启弧），滤圆角矩形/装饰弧
        if not (1.0 * r <= chord <= 1.55 * r):
            continue
        # 结构约束：门弧端点须接门框/门扇直线（沿半径方向 ink），收紧 ≥0.85 压无门题假门
        if not (frame_line_ok(sub[0], (cx, cy), r, 0.85) or frame_line_ok(sub[-1], (cx, cy), r, 0.85)):
            continue
        arcs.append((float(np.mean(sub[:, 0])), float(np.mean(sub[:, 1]))))

# 去重（弧中点距<20 合并）
uniq = []
for p in arcs:
    if all(math.hypot(p[0] - q[0], p[1] - q[1]) > 20.0 for q in uniq):
        uniq.append(p)

W, H, ref = ev._elements(svg)
door_paths = [e for e in ref if e.get("cls") in ("double_leaf_door", "single_leaf_door") and e["kind"] == "path"]
dpts = []
for e in door_paths:
    sm = ev._samples(e["geom"])
    if len(sm):
        dpts.append(sm)
dpts = np.vstack(dpts) if dpts else np.zeros((0, 2))

print(f"case {case}: 候选弧中点={len(uniq)}  参考door_path={len(door_paths)}")
if uniq and len(dpts):
    U = np.array(uniq)
    # recall: 每个 door path 质心 是否被某候选弧中点(其质心附近)覆盖
    rec = 0
    for e in door_paths:
        sm = ev._samples(e["geom"])
        if not len(sm):
            continue
        pc = sm.mean(0)
        if np.min(np.hypot(U[:, 0] - pc[0], U[:, 1] - pc[1])) <= 35.0:
            rec += 1
    # precision: 候选弧中点落在 door 点云附近比例
    pr = float(np.mean([np.min(np.hypot(dpts[:, 0] - u[0], dpts[:, 1] - u[1])) <= 30.0 for u in U]))
    print(f"  RANSAC door_path recall={rec}/{len(door_paths)}={rec/len(door_paths):.3f}  precision≈{pr:.3f}")
