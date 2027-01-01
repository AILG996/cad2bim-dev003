# -*- coding: utf-8 -*-
"""门弧可行性原型：HoughCircles 检门开启弧，比对参考 door 类几何命中率。纯离线验证，不接生产。"""
import sys, importlib.util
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
g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
g = cv2.medianBlur(g, 3)
circ = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=25,
                        param2=40, minRadius=18, maxRadius=70)
cand = np.rint(circ[0]).astype(int) if circ is not None else np.zeros((0, 3), int)

# 参考 door 类元素采样点云（double+single leaf door）
W, H, ref = ev._elements(svg)
dpts = []
for e in ref:
    if e["kind"] != "text" and e.get("cls") in ("double_leaf_door", "single_leaf_door"):
        dpts.append(ev._samples(e["geom"]))
dpts = np.vstack(dpts) if dpts else np.zeros((0, 2))
# 参考门弧圆心：door path 的质心近似
dt, _, _ = ev._elements(svg)[2], 0, 0
door_centers = []
for e in ref:
    if e.get("cls") in ("double_leaf_door", "single_leaf_door") and e["kind"] == "path":
        sm = ev._samples(e["geom"])
        if len(sm):
            door_centers.append(sm.mean(0))
door_centers = np.array(door_centers)

print(f"case {case}: 参考door元素={sum(1 for e in ref if e.get('cls') in ('double_leaf_door','single_leaf_door'))} "
      f"door_path弧={len(door_centers)}  Hough圆候选={len(cand)}")

def hit_rate(centers, cand, tol=45.0):
    if len(centers) == 0 or len(cand) == 0:
        return 0.0, 0
    cc = cand[:, :2].astype(float)
    hit = 0
    for p in centers:
        d = np.min(np.hypot(cc[:, 0] - p[0], cc[:, 1] - p[1]))
        if d <= tol:
            hit += 1
    return hit / len(centers), hit

# 用门 path 弧质心 对 Hough 圆心：召回上限
rc, n = hit_rate(door_centers, cand)
print(f"  Hough 命中参考门弧圆心(recall上限) @45px: {rc:.3f} ({n}/{len(door_centers)})")
# 候选圆里有多少落在任意 door 采样点附近（precision 粗估）
if len(dpts) and len(cand):
    dtree = dpts
    prec = np.mean([float(np.min(np.hypot(dtree[:, 0] - c[0], dtree[:, 1] - c[1])) <= 45.0) for c in cand])
    print(f"  候选圆落在门点云附近(precision粗估): {prec:.3f} (候选总数 {len(cand)})")
