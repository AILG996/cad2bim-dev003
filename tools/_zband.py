# -*- coding: utf-8 -*-
"""R71 · 逐类"标高带 × 覆盖"分布对照: 回答"漏建发生在哪一层、哪一类"。

动机: R70 证明竖向基准没错(dz*=0), 但 slab recall 只有 0.058、wall 0.191 ——
  说明缺口是**空间上成片的**, 不是零散精度差。把参考/候选点云按 z 分箱,
  每箱再算"参考点被候选覆盖的比例", 就能直接读出:
    - 哪些标高带参考有构件而候选完全没有 -> 漏建整层/整类构件(如踏步板、基础板、屋面板);
    - 哪些带候选有而参考没有 -> 多建(会压低 precision, 官方"凭空多建"扣分项);
    - 每层都低一点 -> 才是真的逐件定位精度问题。
用法: python tools/_zband.py [case] [cats]
"""
import os
import sys

import numpy as np
from scipy.spatial import cKDTree
import ifcopenshell

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import cad2bim_eval as EV  # noqa: E402

case = sys.argv[1] if len(sys.argv) > 1 else "001"
cats = (sys.argv[2].split(",") if len(sys.argv) > 2 else ["slab", "wall"])
BIN = float(os.environ.get("BIN", "300"))

R = EV.collect_union(ifcopenshell.open(os.path.join(ROOT, "data", "sample", case, "reference.ifc")))
C = EV.collect_union(ifcopenshell.open(os.path.join(ROOT, "artifacts", "sample_v2", case, case + ".ifc")))

for cat in cats:
    rp, cp = R.get(cat), C.get(cat)
    print("\n########## %s / %s ##########" % (case, cat))
    if rp is None or cp is None or not len(rp) or not len(cp):
        print("  缺一侧: ref=%s cand=%s" % (0 if rp is None else len(rp), 0 if cp is None else len(cp)))
        continue
    ct, rt = cKDTree(cp), cKDTree(rp)
    d_cr = ct.query(rp, k=1)[0]          # 参考点 -> 候选
    d_rc = rt.query(cp, k=1)[0]          # 候选点 -> 参考
    lo = min(rp[:, 2].min(), cp[:, 2].min())
    hi = max(rp[:, 2].max(), cp[:, 2].max())
    edges = np.arange(np.floor(lo / BIN) * BIN, hi + BIN, BIN)
    ri = np.clip(np.floor((rp[:, 2] - edges[0]) / BIN).astype(int), 0, len(edges) - 2)
    ci = np.clip(np.floor((cp[:, 2] - edges[0]) / BIN).astype(int), 0, len(edges) - 2)
    cov_r = (d_cr <= EV.TOL_MM)
    cov_c = (d_rc <= EV.TOL_MM)
    print("z 带(mm)        ref点    cand点   参考被覆盖   候选被覆盖   判定")
    for b in range(len(edges) - 1):
        nr = int((ri == b).sum())
        nc = int((ci == b).sum())
        if nr == 0 and nc == 0:
            continue
        rr = float(cov_r[ri == b].mean()) if nr else 0.0
        cc = float(cov_c[ci == b].mean()) if nc else 0.0
        if nr and not nc:
            v = "整带漏建(参考有/候选无)"
        elif nc and not nr:
            v = "整带多建(候选有/参考无)"
        elif rr < 0.25 and nr > nc:
            v = "严重漏/偏"
        elif rr < 0.6:
            v = "部分覆盖"
        else:
            v = "基本对上"
        print("%6.0f..%-7.0f %7d %8d   %6.3f      %6.3f     %s" % (
            edges[b], edges[b + 1], nr, nc, rr, cc, v))
    print("  合计 ref=%d cand=%d  recall=%.3f precision=%.3f" % (
        len(rp), len(cp), float(cov_r.mean()), float(cov_c.mean())))
