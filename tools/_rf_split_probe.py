# -*- coding: utf-8 -*-
"""R153 · 分幅修正可行性判定: RF 那块 163x409m 的大框里, 到底有没有图框能把子图切开?

R152 已证: 005 的 RF 视图 bbox 是 163 x 409 m, 而同题 F1~F5 都是 84 x 42 m(高差 10 倍),
RF 横线间距序列 [15000, 221178, 7500, 4000, 7500] 里后三项与题规/F1~F5 一致,
前面那 221m 巨隙就是"框进了别的图幅"的铁证。

本脚本只回答一个问题: **能不能把 RF 切成正常尺寸的子框?**
两条切分依据(都只用图面自身, 不读参考件):
  A) 图框/图签图层(is_title_layer)的矩形或 INSERT 外框 —— 出图时每张图都有图框;
  B) 若无可用图框, 退而用"轴号气泡密度": 真正的平面图区域轴号气泡成排密集,
     立面/详图区域稀疏或呈竖排, 按气泡的 y 分布找空隙切带。
判定输出: 切出的候选子框尺寸 + 每个子框内网格线间距序列是否干净(与 spec 7500/4000 对齐)。
若 A 或 B 能得到"尺寸 ~84x42m 且间距序列干净"的子框 -> 分幅修正可行, 下一轮实施;
否则归人工判读。
"""
import json
import math
import os
import sys
from collections import defaultdict

import ezdxf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from cad2bim.geo.grid_aligner import _cluster_coords  # noqa: E402
from cad2bim.views.dxf_utils import (  # noqa: E402
    iter_grid_entities,
    is_grid_line_layer,
    is_grid_bubble_layer,
)


def is_title_layer(name):
    """图框/图签层判据。本仓未提供该函数, 此处按常见命名匹配, 仅供诊断使用。"""
    n = (name or "").upper()
    return any(k in n for k in ("TITLE", "图框", "图签", "外框", "FRAME", "BORDER"))


def bbox_of(e):
    try:
        if e.dxftype() == "INSERT":
            ins = e.dxf.insert
            w = float(e.dxf.get("xscale", 1.0) or 1.0)
            blk = e.doc.blocks.get(e.dxf.name)
            mn = [1e18, 1e18]
            mx = [-1e18, -1e18]
            for s in blk:
                try:
                    if s.dxftype() == "LINE":
                        for p in (s.dxf.start, s.dxf.end):
                            mn[0] = min(mn[0], p.x); mn[1] = min(mn[1], p.y)
                            mx[0] = max(mx[0], p.x); mx[1] = max(mx[1], p.y)
                except Exception:  # noqa: BLE001
                    continue
            if mn[0] > 1e17:
                return None
            return (ins.x + mn[0] * w, ins.y + mn[1] * w, ins.x + mx[0] * w, ins.y + mx[1] * w)
        if e.dxftype() == "LWPOLYLINE":
            p = [(float(q[0]), float(q[1])) for q in e.get_points("xy")]
            if len(p) < 3:
                return None
            xs = [a for a, _ in p]; ys = [b for _, b in p]
            return (min(xs), min(ys), max(xs), max(ys))
    except Exception:  # noqa: BLE001
        return None
    return None


def grid_seq(doc, b):
    x0, y0, x1, y1 = b
    v, h = [], []
    for ent in iter_grid_entities(doc):
        try:
            if not is_grid_line_layer(ent.dxf.layer):
                continue
        except Exception:  # noqa: BLE001
            continue
        et = ent.dxftype()
        segs = []
        if et == "LINE":
            s, t = ent.dxf.start, ent.dxf.end
            segs = [((float(s.x), float(s.y)), (float(t.x), float(t.y)))]
        elif et == "LWPOLYLINE":
            p = [(float(q[0]), float(q[1])) for q in ent.get_points("xy")]
            segs = list(zip(p, p[1:]))
        for a, c in segs:
            mx, my = (a[0] + c[0]) / 2, (a[1] + c[1]) / 2
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            dx, dy = abs(c[0] - a[0]), abs(c[1] - a[1])
            if dx < 10.0 and dy >= 4000.0:
                v.append(mx)
            elif dy < 10.0 and dx >= 4000.0:
                h.append(my)
    def gaps(a):
        a = sorted(a)
        return [round(a[i + 1] - a[i]) for i in range(len(a) - 1)]
    return gaps(v), gaps(h)


case = sys.argv[1] if len(sys.argv) > 1 else "005"
doc = ezdxf.readfile(os.path.join(ROOT, "data", "sample", case, "input", "architecture.dxf"))
art = os.path.join(ROOT, "artifacts", "sample_v2", case)
views = json.load(open(os.path.join(art, "views.json"), encoding="utf-8"))
views = views if isinstance(views, list) else views.get("views", [])
frames = json.load(open(os.path.join(art, "frames.json"), encoding="utf-8"))
if isinstance(frames, dict):
    frames = frames.get("frames") or list(frames.values())
have = {f.get("view_id") for f in frames if isinstance(f, dict)}
rf = next((v for v in views if v.get("view_id") == "RF"), None)
if not rf:
    print("无 RF 视图")
    sys.exit(0)
RB = rf["bbox_mm"]
print("case=%s RF bbox=%s (%.0f x %.0f m) 有frame=%s"
      % (case, [round(x) for x in RB], (RB[2]-RB[0])/1000, (RB[3]-RB[1])/1000, sorted(have)))
for v in views:
    b = v.get("bbox_mm")
    if b and v.get("view_id") != "RF":
        print("   %-6s %.0f x %.0f m" % (v["view_id"], (b[2]-b[0])/1000, (b[3]-b[1])/1000))

print("\n=== A) 图框/图签层实体(与 RF 有交集) ===")
cand = []
for e in doc.modelspace():
    try:
        ly = e.dxf.layer
    except Exception:  # noqa: BLE001
        continue
    if not is_title_layer(ly):
        continue
    b = bbox_of(e)
    if not b:
        continue
    if b[2] < RB[0] or b[0] > RB[2] or b[3] < RB[1] or b[1] > RB[3]:
        continue
    w, h = b[2] - b[0], b[3] - b[1]
    if w < 20000 or h < 20000:
        continue
    cand.append((ly, b, w, h))
print("命中 %d 个 >=20x20m 的图框候选" % len(cand))
for ly, b, w, h in sorted(cand, key=lambda x: -x[2]*x[3])[:10]:
    print("   %-22r %.0f x %.0f m  @(%0.0f, %0.0f)" % (ly[:22], w/1000, h/1000, b[0], b[1]))

print("\n=== A2) 逐个图框候选内的网格线间距序列(能否对齐 spec 7500/4000/9000) ===")
for ly, b, w, h in sorted(cand, key=lambda x: x[1][1]):
    gv, gh = grid_seq(doc, b)
    okv = any(abs(x - 5000) <= 60 for x in gv) or any(abs(x - 9000) <= 60 for x in gv)
    okh = any(abs(x - 7500) <= 60 for x in gh)
    print("   @y=%9.0f %3.0fx%3.0fm 竖隙%s 横隙%s -> %s"
          % (b[1], w / 1000, h / 1000, gv[:8], gh[:6],
             "★轴网完整" if (okv and okh) else ("数字向有轴" if okv else ("字母向有轴" if okh else "无有效轴网"))))

print("\n=== B) 轴号气泡 y 分布找空隙 ===")
ys, xs = [], []
for blk in doc.blocks:
    for e in blk:
        try:
            if e.dxftype() != "TEXT":
                continue
            if not is_grid_bubble_layer(e.dxf.layer):
                continue
            p = e.dxf.insert
        except Exception:  # noqa: BLE001
            continue
        if RB[0] <= p.x <= RB[2] and RB[1] <= p.y <= RB[3]:
            ys.append(float(p.y)); xs.append(float(p.x))
ys = np.array(ys); xs = np.array(xs)
print("RF 框内轴号文字 %d 个" % len(ys))
if len(ys) >= 4:
    cu = sorted(_cluster_coords(list(ys), tol_mm=3000.0))
    gaps = [round(cu[i+1] - cu[i]) for i in range(len(cu)-1)]
    print("   气泡 y 聚类中心 %s" % [round(c) for c in cu][:14])
    print("   相邻簇间距 %s" % gaps[:14])
    big = [i for i, g in enumerate(gaps) if g > 20000]
    print("   >20m 空隙位置: %s -> 可切出 %d 个带" % (big, len(big)+1))
