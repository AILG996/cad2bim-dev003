# -*- coding: utf-8 -*-
"""R85 · 定论实验: 那些"没配成双线对"的墙层线段, 是不是正好就是漏建的外墙?

前情(全部实测, 两次假设已被推翻):
  - R83 猜"外墙画在 看线 图层" -> 反查数据显示漏建点旁 113/120 命中 `0A-S-WALL`(墙层本身),
    看线仅 25 -> 白名单假设不成立;
  - R84 猜"外墙线藏在 INSERT 块里, 墙检测器只遍历 modelspace 所以取不到" ->
    重放对比四个视图块展开增量全部 **+0**, 段数/配对数一字不变 -> 块展开假设也不成立。
  现存事实: 001 四视图墙层共 626 段, 只有 276 段参与成了双线配对(82+119+75), **约 350 段没配成对**;
  栅格图又显示"多建仅 0.2%、外圈一整圈漏建"。
本实验直接验证剩下的假设: **未配对线段的空间位置是否与漏建点重合**。
  取每个视图的未配对段中点, 与"参考墙点中我方 100mm 内无对应"的漏建点集算最近距离,
  统计 <=300mm 的比例。比例高 => 外墙是单线画法(配不出双线对), 需要"单线墙退化通道";
  比例低 => 漏建另有原因(如参考外墙根本不在墙层, 或 view 分幅把它们切到框外)。
用法: python tools/_unpaired_vs_miss.py [case]
"""
import json
import os
import sys

import ezdxf
import numpy as np
import ifcopenshell
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from shapely.strtree import STRtree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
import cad2bim_eval as EV  # noqa: E402
from cad2bim.elements.wall_detector import (  # noqa: E402
    _is_wall_layer, pair_wall_edges, _extract_wall_segments_global,
)

case = sys.argv[1] if len(sys.argv) > 1 else "001"
art = os.path.join(ROOT, "artifacts", "sample_v2", case)
doc = ezdxf.readfile(os.path.join(ROOT, "data", "sample", case, "input", "architecture.dxf"))

R = EV.collect_union(ifcopenshell.open(
    os.path.join(ROOT, "data", "sample", case, "reference.ifc"))).get("wall")
C = EV.collect_union(ifcopenshell.open(os.path.join(art, case + ".ifc"))).get("wall")
miss = R[cKDTree(C).query(R, k=1)[0] > 100.0]
print("参考墙点=%d  漏建点=%d (%.1f%%)" % (len(R), len(miss), 100 * len(miss) / len(R)))
mt = cKDTree(miss[:, :2])   # 只比水平位置(墙是竖向构件, 层高由视图本身决定)

views = json.load(open(os.path.join(art, "views.json"), encoding="utf-8"))
views = views if isinstance(views, list) else (views.get("views") or [])
frames = json.load(open(os.path.join(art, "frames.json"), encoding="utf-8"))
if isinstance(frames, dict):
    frames = frames.get("frames") or list(frames.values())
by_view = {f.get("view_id") or f.get("id") or f.get("storey_id"): f for f in frames if isinstance(f, dict)}

tot_un = 0
tot_near = 0
print("\n视图 | 段数 已配对段 未配对段 | 未配对段中点距漏建点<=300mm 的比例")
for v in views:
    vid = v.get("view_id") or v.get("id")
    fr = by_view.get(vid)
    if not fr or not v.get("bbox_mm"):
        continue
    segs = _extract_wall_segments_global(doc, v, fr)
    if len(segs) < 2:
        continue
    tree = STRtree([s["geom"] for s in segs])
    used = set()
    for i, sa in enumerate(segs):
        for j in tree.query(sa["geom"].buffer(440.0)):
            j = int(j)
            if j <= i:
                continue
            if pair_wall_edges(sa["seg_mm"], segs[j]["seg_mm"], angle_tol_deg=1.5,
                               min_thick_mm=80.0, max_thick_mm=420.0,
                               min_overlap_mm=120.0) is not None:
                used.add(i)
                used.add(j)
    un = [s for i, s in enumerate(segs) if i not in used]
    tot_un += len(un)
    if not un:
        print("%-6s | %d 全配对" % (vid, len(segs)))
        continue
    mids = np.array([[(s["seg_mm"][0][0] + s["seg_mm"][1][0]) / 2.0,
                      (s["seg_mm"][0][1] + s["seg_mm"][1][1]) / 2.0] for s in un])
    d = mt.query(mids, k=1)[0]
    near = int((d <= 300.0).sum())
    tot_near += near
    lens = np.array([np.hypot(s["seg_mm"][1][0] - s["seg_mm"][0][0],
                               s["seg_mm"][1][1] - s["seg_mm"][0][1]) for s in un])
    print("%-6s | %-4d %-8d %-9d | %d/%d = %.0f%%   未配对段长度 p50=%.0f p90=%.0f max=%.0f"
          % (vid, len(segs), len(used), len(un), near, len(un), 100 * near / len(un),
             np.percentile(lens, 50), np.percentile(lens, 90), lens.max()))

print("\n合计: 未配对段 %d, 其中落在漏建点 300mm 内 %d = %.0f%%"
      % (tot_un, tot_near, 100 * tot_near / max(1, tot_un)))
print("判读: 该比例高(>60%) => 外墙是单线画法, 需加'单线墙退化通道';"
      " 低(<30%) => 漏建另有原因(图层/分幅), 不可据此改。")
