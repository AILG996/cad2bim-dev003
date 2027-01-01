# -*- coding: utf-8 -*-
"""R159 · 查清 R158 的谜: 为什么删掉容器框会让 F1~F5 全部退化成 inferred#no-frame?

已读懂的控制流(plan_splitter.py):
  L806  for 每个候选框: 找框内标题 -> 1 个标题=整框 / >=2 个标题走 _split_multi_plan_frame 切子框
        -> 每个子框要求 g_total >= min_grid_lines 才生成 cand
  L868  同一 view_id 多来源时用 key=( _g_total, -_split, _area ) 择优
  L890  covered=已被图框法命中的 view_id; missing=标题里没被覆盖的 -> 走 inferred#no-frame 自建边界
所以"F1~F5 变成 inferred"在数学上只有一种可能: **图框循环完全没给 F1~F5 生成 cand**。
而删一个框就能造成这种后果, 说明 F1~F5 的标题与容器框的关系, 和它们与真图框的关系不一致。

本脚本回答唯一问题: **每个楼层标题的坐标, 到底落在哪些候选框内?**
  - 若 F1~F5 标题同时落在"真图框"和"容器"内 -> 删容器不该影响它们, 我的解释还缺环;
  - 若 F1~F5 标题只落在容器内(真图框没包住标题) -> 那改前它们是靠容器切分才被认领的,
    而"frame_layer=图框"是 L871 择优时被别的 cand 覆盖的假象 —— 这就完整解释了 R158 的现象。
"""
import json
import os
import sys

import ezdxf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from cad2bim.views.plan_splitter import _collect_candidate_frames, parse_floor_plan_title  # noqa: E402

case = sys.argv[1] if len(sys.argv) > 1 else "005"
doc = ezdxf.readfile(os.path.join(ROOT, "data", "sample", case, "input", "architecture.dxf"))
msp = doc.modelspace()
allf = list(_collect_candidate_frames(msp, 30000.0, 20000.0))
print("case=%s 当前候选框 %d 个" % (case, len(allf)))

titles = []
for ent in msp.query("TEXT MTEXT"):
    try:
        txt = (ent.dxf.text if ent.dxftype() == "TEXT" else ent.text) or ""
        p = ent.dxf.insert if ent.dxftype() == "TEXT" else ent.dxf.insert
        t = parse_floor_plan_title(str(txt).strip())
    except Exception:  # noqa: BLE001
        continue
    if t:
        titles.append((t["view_id"], float(p.x), float(p.y), str(txt)[:24], ent.dxf.layer))
seen = set()
uniq = []
for r in titles:
    if r[0] in seen:
        continue
    seen.add(r[0])
    uniq.append(r)
print("识别到标题 %d 个(去重后 %d): %s" % (len(titles), len(uniq), sorted(seen)))


def in_box(b, x, y, tol=0.0):
    return b[0] - tol <= x <= b[2] + tol and b[1] - tol <= y <= b[3] + tol


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


for vid, x, y, txt, lay in sorted(uniq):
    hits = [f for f in allf if in_box(f, x, y)]
    hits.sort(key=lambda f: area(f))
    print("\n  %-4s @(%0.0f, %0.0f) 层=%-14r 命中 %d 个框: %s"
          % (vid, x, y, lay[:14], len(hits),
             ["%s %.0fx%.0f" % (str(h[4])[:10], (h[2]-h[0]) / 1000, (h[3]-h[1]) / 1000) for h in hits[:4]]))
