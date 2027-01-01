# -*- coding: utf-8 -*-
"""R186 · prelim/010 建框率 0%: 26 个候选框与 23 条图名文字, 为什么一个都对不上?

已知(R182/185 实测):
  - 010 有 26 个候选图框, 六个视图全部走 GRID_CLUSTER_FALLBACK => 图框法 0 命中;
  - 23 条被 parse_floor_plan_title 认出的文字, **全部距最近候选框 >8m**(其中 8 条图层就叫`图纸目录`,
    距框 40~50m); **距框 <=8m 的"像真图名"= 0 条**;
  - 上一轮我猜"目录页假标题抢占"导致建框失败, 加了排除后 010 的 views/frames/构件一字不变 => 假设作废
    (那些文字本来就被`中心须在框内`挡住, 进不了 best_by_view)。
本轮改成直接看几何: 候选框到底分布在哪儿、有多大、图层是什么; 真图名(非目录图层)又在哪儿;
两者是不是根本不在同一片区域(比如图框来自块引用而标题在另一张图纸上, 或候选框全是非图框的东西)。
"""
import os
import sys
from collections import Counter

import ezdxf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from cad2bim.views.plan_splitter import _collect_candidate_frames, parse_floor_plan_title  # noqa: E402
from cad2bim.views.dxf_utils import get_text_content, get_text_anchor_xy  # noqa: E402

case = sys.argv[1] if len(sys.argv) > 1 else "010"
doc = ezdxf.readfile(os.path.join(ROOT, "data", "preliminary", case, "input", "architecture.dxf"))
msp = doc.modelspace()
allf = list(_collect_candidate_frames(msp, 15000.0, 10000.0))

print("########## prelim/%s ##########" % case)
print("\n=== 候选框 %d 个 (尺寸 / 图层 / 位置) ===" % len(allf))
rows = sorted(allf, key=lambda f: -((f[2] - f[0]) * (f[3] - f[1])))
for f in rows[:20]:
    print("   %7.1f x %6.1f m  @(%9.0f, %9.0f)  layer=%s"
          % ((f[2] - f[0]) / 1000, (f[3] - f[1]) / 1000, (f[0] + f[2]) / 2, (f[1] + f[3]) / 2, str(f[4])[:24]))
print("   图层分布:", dict(Counter(str(f[4])[:18] for f in allf).most_common(6)))
W = np.array([[f[0], f[1], f[2], f[3]] for f in allf])
print("   全体候选框 x 范围 %.0f..%.0f  y 范围 %.0f..%.0f" % (W[:, 0].min(), W[:, 2].max(), W[:, 1].min(), W[:, 3].max()))

titles = []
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
    k = (t["view_id"], round(float(x), 1))
    if k in seen:
        continue
    seen.add(k)
    titles.append((t["view_id"], raw[:22], str(ent.dxf.layer), float(x), float(y)))

print("\n=== 图名文字 %d 条 ===" % len(titles))
for vid, raw, lay, x, y in sorted(titles, key=lambda z: (z[2], z[4])):
    print("   %-6s %-22s %-18s @(%9.0f, %9.0f)" % (vid, raw, lay[:18], x, y))
T = np.array([[z[3], z[4]] for z in titles])
print("   文字 x 范围 %.0f..%.0f  y 范围 %.0f..%.0f" % (T[:, 0].min(), T[:, 0].max(), T[:, 1].min(), T[:, 1].max()))

print("\n=== 覆盖关系: 每个候选框内有几条图名 ===")
for f in rows[:10]:
    n = sum(1 for z in titles if f[0] <= z[3] <= f[2] and f[1] <= z[4] <= f[3])
    print("   框 %7.1fx%6.1fm @(%9.0f,%9.0f) 内含图名 %d 条 layer=%s"
          % ((f[2] - f[0]) / 1000, (f[3] - f[1]) / 1000, (f[0] + f[2]) / 2, (f[1] + f[3]) / 2, n, str(f[4])[:16]))
tot_in = sum(1 for z in titles for f in allf if f[0] <= z[3] <= f[2] and f[1] <= z[4] <= f[3])
print("   => 命中任一框的图名计数 = %d / %d 条" % (tot_in, len(titles)))
