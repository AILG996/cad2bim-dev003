# -*- coding: utf-8 -*-
"""R156 · RF 那块 409m 的"图框"到底是哪来的? 它内部包住了几个真图框?

已知(本轮实测):
  - 005 views.json 里 F1~F5 的 frame_layer = "图框", bbox 全是 84x42 m;
  - 唯独 RF 的 frame_layer = **"0#split"**, bbox 163x409 m => 它来自图层 0 上的一个巨型矩形,
    经 _split_multi_plan_frame 竖向切分后, RF 作为 y 最小(排首)的标题拿到了 sy0=y0..sy1=下一个标题y,
    也就是整块 409m 高的区域;
  - 而 R154 已证: RF 那块大框内部有 16 个来自 `图框` 图层的 84x42 m 矩形, 沿 y 以 48m 间距纵向排开。
所以可疑点很具体: **图层 0 上被当成了图框的东西, 其实是多张图纸的公共外包络(或整幅底图边框),
真图框在 `图框` 图层上。** 若成立, 修法就是"图框候选里, 若某框内部包含 >=2 个其它候选图框,
则把它判为容器而非图框" —— 这是收紧, 不是放宽, 不碰任何对齐/镜像门禁。
本脚本只验证这个前提: 列出 005 所有被当作图框的矩形(含图层), 算两两包含关系与内部标题数。
"""
import json
import os
import sys

import ezdxf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import re

FRAME_RE = re.compile(r"(图框|TITLE|BORDER|FRAME|外框|图签)", re.I)


def rects(doc):
    out = []
    for blk in doc.blocks:
        for e in blk:
            try:
                if e.dxftype() != "LWPOLYLINE":
                    continue
                ly = e.dxf.layer
                pts = [(float(q[0]), float(q[1])) for q in e.get_points("xy")]
            except Exception:  # noqa: BLE001
                continue
            if len(pts) < 4:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            w, h = max(xs) - min(xs), max(ys) - min(ys)
            if w < 30000 or h < 20000:
                continue
            if w * h > 4e10:      # >40000 m2 的先看
                pass
            out.append((ly, (min(xs), min(ys), max(xs), max(ys)), w, h, len(pts)))
    return out


case = sys.argv[1] if len(sys.argv) > 1 else "005"
doc = ezdxf.readfile(os.path.join(ROOT, "data", "sample", case, "input", "architecture.dxf"))
R = [r for r in rects(doc) if r[1][0] < 2400000 and r[1][1] < -600000]  # 只看 RF 所在 x 带附近
print("case=%s  大矩形(30x20m 以上)共 %d 个" % (case, len(R)))

def contains(a, b, tol=200.0):
    """a, b 均为 (x0, y0, x1, y1) 形式的 bbox 元组。"""
    return (a[0] - tol <= b[0] and a[1] - tol <= b[1]
            and a[2] + tol >= b[2] and a[3] + tol >= b[3])

rows = []
for ly, bb, w, h, npts in R:
    inner = sum(1 for ly2, bb2, w2, h2, _ in R if (ly2, bb2) != (ly, bb) and contains(bb, bb2))
    rows.append((ly, bb, w, h, npts, inner))

print("\n图层                    尺寸(m)      点数  内部还包含几个更大框外的候选")
for ly, bb, w, h, npts, inner in sorted(rows, key=lambda x: -x[2] * x[3])[:18]:
    star = "  <= RF 的 409m 大框" if (abs(w - 162789) < 3000 and abs(h - 409010) < 5000) else ""
    print("  %-22r %5.0f x %5.0f  %4d  内含 %d%s" % (ly[:22], w / 1000, h / 1000, npts, inner, star))

named = [r for r in rows if FRAME_RE.search(r[0])]
unnamed = [r for r in rows if not FRAME_RE.search(r[0])]
print("\n命名图框图层命中 %d 个; 非命名(含图层 0) %d 个" % (len(named), len(unnamed)))
for ly, bb, w, h, npts, inner in sorted(unnamed, key=lambda x: -x[2] * x[3])[:6]:
    print("   非命名: %-22r %5.0f x %5.0f m  点数=%d  内含候选=%d"
          % (ly[:22], w / 1000, h / 1000, npts, inner))
