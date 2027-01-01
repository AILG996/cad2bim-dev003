# -*- coding: utf-8 -*-
"""R272 交付验证：prelim_v3 vs prelim_v2 的门类/grid 计数对比 + 文件大小健全性。"""
import os, re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
A = os.path.join(ROOT, "artifacts", "png2svg_prelim_v2")
B = os.path.join(ROOT, "artifacts", "png2svg_prelim_v3")

tot_a = tot_b = {"door": 0, "grid": 0} if False else None
da = dg = db = dgr = 0
bad = []
print("q     v2(door,grid)  v3(door,grid)  size_v3")
for q in sorted(os.listdir(B)):
    if not q.endswith(".svg"):
        continue
    pb = os.path.join(B, q)
    pa = os.path.join(A, q)
    sb = open(pb, encoding="utf-8").read()
    sa = open(pa, encoding="utf-8").read() if os.path.isfile(pa) else ""
    b1 = len(re.findall(r"leaf_door", sb))
    b2 = len(re.findall(r'"grid"', sb))
    a1 = len(re.findall(r"leaf_door", sa))
    a2 = len(re.findall(r'"grid"', sa))
    sz = os.path.getsize(pb)
    if sz < 1000:
        bad.append(q)
    da += a1; dg += a2; db += b1; dgr += b2
    print("%s  (%4d,%4d)  ->  (%4d,%4d)   %d" % (q[:-4], a1, a2, b1, b2, sz))
print("\n合计: v2 door=%d grid=%d | v3 door=%d grid=%d | 异常小文件=%s" % (da, dg, db, dgr, bad or "无"))
