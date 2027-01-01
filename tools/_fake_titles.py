# -*- coding: utf-8 -*-
"""R182 · 取证 prelim/010 与 004 的"假标题": 原文/图层/字号/等间距特征, 用于设计表格行判据。

上一轮已定位: 010 有 26 个候选框但建框率 0%, 因为九个"图名"距最近框 40~50m,
且距离构成**严格等差数列 公差 1440mm** => 是一张表格里逐行排列的文字被当成图名。
004 同样有 3/5 标题距框 56m。

本脚本要把判据的**具体阈值**量出来, 不靠猜:
  Q1 这些文字到底是哪些原文(会不会本身是"层高表/做法表/门窗表"的行首列);
  Q2 它们的 x 是否几乎相同(同列) / y 是否严格等差(同行距);
  Q3 它们的图层与字号与"真图名"是否不同(真图名通常字号大、在图框附近);
  Q4 对照: 同一张图里哪些标题是"真图名"(距框近的), 用来定区分度。
"""
import os
import sys

import ezdxf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from cad2bim.views.plan_splitter import _collect_candidate_frames, parse_floor_plan_title  # noqa: E402
from cad2bim.views.dxf_utils import get_text_content, get_text_anchor_xy  # noqa: E402


def d2box(b, x, y):
    dx = max(b[0] - x, 0.0, x - b[2])
    dy = max(b[1] - y, 0.0, y - b[3])
    return (dx * dx + dy * dy) ** 0.5


for case in (sys.argv[1:] or ["010", "004", "005"]):
    p = os.path.join(ROOT, "data", "preliminary", case, "input", "architecture.dxf")
    if not os.path.exists(p):
        continue
    doc = ezdxf.readfile(p)
    msp = doc.modelspace()
    allf = list(_collect_candidate_frames(msp, 15000.0, 10000.0))
    rows = []
    seen = set()
    for ent in msp.query("TEXT MTEXT"):
        try:
            raw = str(get_text_content(ent) or "").strip()
            t = parse_floor_plan_title(raw)
            if not t:
                continue
            x, y = get_text_anchor_xy(ent)
        except Exception:  # noqa: BLE001
            continue
        h = float(getattr(ent.dxf, "height", 0.0) or 0.0)
        dmin = min((d2box(f, float(x), float(y)) for f in allf), default=float("inf"))
        key = (t["view_id"], round(float(x), 1))
        if key in seen:
            continue
        seen.add(key)
        rows.append({"vid": t["view_id"], "raw": raw[:30], "layer": str(ent.dxf.layer),
                     "h": h, "x": float(x), "y": float(y), "d": dmin, "et": ent.dxftype()})

    print("\n########## prelim/%s  候选框 %d  识别到的标题实例 %d ##########" % (case, len(allf), len(rows)))
    print("   view  原文                       图层                     字号   x        y       距最近框")
    for r in sorted(rows, key=lambda z: z["y"]):
        print("   %-5s %-28s %-24s %6.0f %9.0f %9.0f %9.0f"
              % (r["vid"], r["raw"][:28], r["layer"][:24], r["h"], r["x"], r["y"], r["d"]))

    far = [r for r in rows if r["d"] > 8000.0]
    near = [r for r in rows if r["d"] <= 8000.0]
    print("   -- 距框>8m(疑似表格行) %d 条, 距框<=8m(像真图名) %d 条" % (len(far), len(near)))
    if len(far) >= 3:
        ys = np.array([r["y"] for r in far]); xs = np.array([r["x"] for r in far])
        sy = np.sort(ys); dy = np.diff(sy)
        sx = np.sort(xs); dx = np.diff(sx)
        print("   疑似表格行: x 跨度 %.0f mm (同列? %s) | y 步长 p50=%.0f 是否近等差(std/mean=%.3f)"
              % (sx.max() - sx.min(), "是" if (sx.max() - sx.min()) < 3000 else "否",
                 np.median(dy) if len(dy) else -1,
                 float(np.std(dy) / np.mean(dy)) if len(dy) and np.mean(dy) else -1))
        hs = np.array([r["h"] for r in far]); hn = np.array([r["h"] for r in near]) if near else np.array([0.0])
        print("   字号: 疑似表格行 p50=%.0f | 真图名 p50=%.0f | 比值 %.2f"
              % (np.median(hs), np.median(hn), np.median(hs) / max(1.0, np.median(hn))))
        import collections
        print("   疑似表格行图层分布:", dict(collections.Counter(r["layer"] for r in far).most_common(4)))
        if near:
            print("   真图名图层分布:", dict(collections.Counter(r["layer"] for r in near).most_common(4)))
