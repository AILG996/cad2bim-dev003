# -*- coding: utf-8 -*-
"""R86 · 定点取证: 外圈漏建 vs 内圈漏建, 各自附近到底有什么 DXF 实体(带对照组)。

为什么要重做: R85 得到"未配对段 100% 落在漏建点 300mm 内", 但仔细看未配对段长度
  p50 只有 120~240mm、max 350mm —— 那是墙端头封口线/填充短线, 不是 14m 外墙;
  而且漏建点占参考墙点 45.6%、密度极高, 任何"墙附近"的点都能落进 300mm —— **没有对照组, 这个 100% 无区分力**。
  这正是"先测后判"该拦住的一次假确认。

本脚本做有对照的定点取证:
  A 组 = 建筑外圈(整体 bbox 边缘 800mm 内)的漏建点;
  B 组 = 内部的漏建点;
  C 组 = 已建对(非漏建)的参考墙点, 作基线对照。
  三组分别逆映射回 DXF, 统计 500mm 半径内实体图层分布与 _is_wall_layer 认可率。
  若 A 组墙层认可率显著低于 C 组 => 外墙画在别的图层(白名单问题成立);
  若 A 与 C 相当 => 外墙线在墙层里但配对/筛选环节丢了(判据问题), 下一步查 pair 参数。
用法: python tools/_edge_probe.py [case]
"""
import json
import os
import sys

import ezdxf
import numpy as np
import ifcopenshell
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
import cad2bim_eval as EV  # noqa: E402
from cad2bim.elements.wall_detector import _is_wall_layer  # noqa: E402

case = sys.argv[1] if len(sys.argv) > 1 else "001"
art = os.path.join(ROOT, "artifacts", "sample_v2", case)
doc = ezdxf.readfile(os.path.join(ROOT, "data", "sample", case, "input", "architecture.dxf"))

R = EV.collect_union(ifcopenshell.open(
    os.path.join(ROOT, "data", "sample", case, "reference.ifc"))).get("wall")
C = EV.collect_union(ifcopenshell.open(os.path.join(art, case + ".ifc"))).get("wall")
d = cKDTree(C).query(R, k=1)[0]
miss = R[d > 100.0]
hit = R[d <= 100.0]

lo, hi = R[:, :2].min(0), R[:, :2].max(0)
edge = 800.0
is_edge = ((miss[:, 0] < lo[0] + edge) | (miss[:, 0] > hi[0] - edge)
           | (miss[:, 1] < lo[1] + edge) | (miss[:, 1] > hi[1] - edge))
A = miss[is_edge]
B = miss[~is_edge]
Cg = hit[::max(1, len(hit) // 400)][:400]
print("参考墙点 %d | 漏建 %d (外圈 %d / 内部 %d) | 对照组(已对上) %d"
      % (len(R), len(miss), len(A), len(B), len(Cg)))

views = json.load(open(os.path.join(art, "views.json"), encoding="utf-8"))
views = views if isinstance(views, list) else (views.get("views") or [])
frames = json.load(open(os.path.join(art, "frames.json"), encoding="utf-8"))
if isinstance(frames, dict):
    frames = frames.get("frames") or list(frames.values())

# DXF 图面线段(仅 modelspace, 与墙检测器同源)
ents = []
for e in doc.modelspace():
    try:
        lay, et = e.dxf.layer, e.dxftype()
    except Exception:  # noqa: BLE001
        continue
    pts = []
    if et == "LINE":
        s, t = e.dxf.start, e.dxf.end
        pts = [((s.x, s.y), (t.x, t.y))]
    elif et == "LWPOLYLINE":
        p = [(float(q[0]), float(q[1])) for q in e.get_points("xy")]
        pts = list(zip(p, p[1:]))
    for a, b in pts:
        L = float(np.hypot(b[0] - a[0], b[1] - a[1]))
        if L <= 0:
            continue
        ents.append(((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, lay, et, L))
ex = np.array([[p[0], p[1]] for p in ents])
tree = cKDTree(ex)
print("modelspace 线段中点 %d 个" % len(ents))


def probe(pts, tag):
    if not len(pts):
        print("\n[%s] 无点" % tag)
        return
    acc = {}
    matched = 0
    for f in frames:
        if not isinstance(f, dict):
            continue
        mat = f.get("transform_2d")
        if mat is None:
            continue
        Ainv = np.linalg.inv(np.asarray(mat, dtype=float))
        P = np.hstack([pts[:, :2], np.ones((len(pts), 1))])
        loc = (Ainv @ P.T).T[:, :2]
        dd, ii = tree.query(loc, k=1)
        for dist, j in zip(dd, ii):
            if dist <= 500.0:
                lay = ents[j][2]
                r = acc.setdefault(lay, [0, 0, []])
                r[0] += 1
                r[2].append(ents[j][4])
                if _is_wall_layer(lay):
                    r[1] += 1
                matched += 1
    print("\n[%s] 命中 %d 次; 图层分布(命中/其中墙层认可/长度中位):" % (tag, matched))
    for lay, (n, ok, Ls) in sorted(acc.items(), key=lambda x: -x[1][0])[:8]:
        print("    %-34r n=%-5d wall_ok=%-5d len中位=%7.0f"
              % (lay[:34], n, ok, float(np.median(Ls))))
    tot = sum(v[0] for v in acc.values())
    wok = sum(v[1] for v in acc.values())
    print("    => 墙层认可率 %.1f%% (%d/%d)" % (100 * wok / max(1, tot), wok, tot))


probe(A, "A 外圈漏建")
probe(B, "B 内部漏建")
probe(Cg, "C 对照:已对上")
