# -*- coding: utf-8 -*-
"""R242 · 轴号污染的取证: prelim/004 那个读出 [1,10,2,20,3,4,40,5,6,7] 的框, 这些文字到底是什么?

R239 判定 prelim/004 的真根因是"轴号识别在标准图框内失效":
  6 个 94x59m 的 A1 标准图框只读出 0/1/1/1/10/2 个轴号(正常一张平面应有 15~20 个),
  而那个"10 个"里混着 20 和 40 —— 高度怀疑是**尺寸数字被当成轴号**(轴号 2 后面跟着 0 被拼成 20)。

要设计分离判据, 必须先看这些文字的真实属性, 而不是猜。本脚本对指定框打印每条候选轴号文字的:
  图层 / 原文 / 高度 / 位置 / 是否落在某个轴号气泡圆内(以及圆半径) / 与最近轴线条目端点的距离
并统计"该题全部气泡圆数量 vs 读出的轴号数量", 直接看出是"气泡没被认出来"还是"文字没被配上"。
只读取证。
"""
import json
import math
import os
import re
import sys

import ezdxf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from cad2bim.views.dxf_utils import (  # noqa: E402
    iter_grid_entities, is_grid_bubble_layer, is_grid_line_layer,
    get_text_content, get_text_anchor_xy, _AXIS_LABEL_RE,
)

case = sys.argv[1] if len(sys.argv) > 1 else "004"
doc = ezdxf.readfile(os.path.join(ROOT, "data", "preliminary", case, "input", "architecture.dxf"))

# 目标框: R239 里那个读出 10 个轴号的 94x59 标准框
BX = [522002.0, -23409.0, 522002.0 + 94000.0, -23409.0 + 59000.0]
if len(sys.argv) > 4:
    BX = [float(sys.argv[i]) for i in range(2, 6)]
print("case=%s 目标框 %s" % (case, [round(v) for v in BX]))

circles, lines = [], []
for ent in iter_grid_entities(doc):
    try:
        ly = ent.dxf.layer
    except Exception:  # noqa: BLE001
        continue
    et = ent.dxftype()
    if et == "CIRCLE" and is_grid_bubble_layer(ly):
        c = ent.dxf.center
        circles.append((float(c.x), float(c.y), float(ent.dxf.radius), ly))
    elif et == "LINE" and is_grid_line_layer(ly):
        s, t = ent.dxf.start, ent.dxf.end
        lines.append(((s.x, s.y), (t.x, t.y), ly))
    elif et == "LWPOLYLINE" and is_grid_line_layer(ly):
        pp = [(float(q[0]), float(q[1])) for q in ent.get_points("xy")]
        for a, b in zip(pp, pp[1:]):
            lines.append((a, b, ly))

in_c = [c for c in circles if BX[0] <= c[0] <= BX[2] and BX[1] <= c[1] <= BX[3]]
print("全图气泡圆 %d 个(气泡层), 其中落在该框内 %d 个" % (len(circles), len(in_c)))
if in_c:
    R = sorted(c[2] for c in in_c)
    print("  框内气泡半径: min=%.0f p50=%.0f max=%.0f  样例 %s"
          % (R[0], R[len(R) // 2], R[-1], ["%.0f" % x for x in R[:8]]))
print("全图轴线条 %d 条" % len(lines))

# 该框内所有被 _AXIS_LABEL_RE 认作轴号的文字
rows = []
for blk in doc.blocks:
    for ent in blk:
        if ent.dxftype() not in ("TEXT", "MTEXT"):
            continue
        try:
            raw = str(get_text_content(ent) or "").strip()
            x, y = get_text_anchor_xy(ent)
            ly = ent.dxf.layer
            h = float(getattr(ent.dxf, "height", 0.0) or 0.0)
        except Exception:  # noqa: BLE001
            continue
        if not raw or len(raw) > 4:
            continue
        if not _AXIS_LABEL_RE.match(raw):
            continue
        if not (BX[0] - 3000 <= x <= BX[2] + 3000 and BX[1] - 3000 <= y <= BX[3] + 3000):
            continue
        # 是否在气泡圆内
        inb, br = None, None
        for (cx, cy, r, _l) in circles:
            if math.hypot(x - cx, y - cy) <= r * 1.3:
                inb, br = (cx, cy), r
                break
        # 到最近轴线条目端点的距离
        dmin = min((min(math.hypot(x - p[0], y - p[1]), math.hypot(x - q[0], y - q[1]))
                    for p, q, _l in lines), default=float("inf"))
        rows.append((raw, ly, h, x, y, inb is not None, br, dmin))

print("\n该框附近被认作轴号的文字 %d 条:" % len(rows))
print("  原文  图层                        字高     在气泡内  气泡半径   到最近轴线端点")
for t in sorted(rows, key=lambda z: (not z[5], z[0]))[:26]:
    print("  %-5s %-26r %6.0f   %-6s  %8s  %10.0f"
          % (t[0], t[1][:26], t[2], "是" if t[5] else "否",
             ("%.0f" % t[6]) if t[6] else "-", t[7] if t[7] < 1e8 else -1))

n_in = sum(1 for t in rows if t[5])
print("\n  小结: 文字 %d 条, 其中落在气泡圆内 %d 条 (%.0f%%); 框内气泡圆 %d 个"
      % (len(rows), n_in, 100 * n_in / max(1, len(rows)), len(in_c)))
