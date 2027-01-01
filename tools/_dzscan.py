# -*- coding: utf-8 -*-
"""R70 · 逐类竖向偏移扫描: 定位"参考与本方在标高语义上的差"到底是不是固定量。

为什么做: R69 换成官方口径(类级点云覆盖)后, slab/railing/stair 仍然只有 0.04~0.14。
  整层水平薄板只要 z 差 >50mm 就零覆盖, 所以这三类最可能是"标高基准语义"差异而非几何漏建。
怎么用: 对每类把候选点云整体加 dz 后算 recall, 找峰值 dz。
  峰值 dz≈0  -> 该类不是整体竖向错, 失分在水平位置/漏建(下一步查水平);
  峰值 dz≈-120/-150 -> 高度怀疑"结构顶 vs 建筑完成面 vs 板底"的基准差, 修法是按图面对板厚/面层
                       做显式推断(工程依据), 而不是把这个常数写死(写死=对着 sample 调参, prelim 未必成立)。
用法: python tools/_dzscan.py [case] [cats]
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
cats = (sys.argv[2].split(",") if len(sys.argv) > 2 else
        ["slab", "railing", "stair", "wall", "column", "door", "window", "beam"])

R = EV.collect_union(ifcopenshell.open(os.path.join(ROOT, "data", "sample", case, "reference.ifc")))
C = EV.collect_union(ifcopenshell.open(os.path.join(ROOT, "artifacts", "sample_v2", case, case + ".ifc")))
print("case", case, " dz 扫描步长 50mm 范围 +-900mm; recall=参考点被候选覆盖比例")
grid = np.arange(-900, 901, 50.0)
print("cat       base_recall  best_dz  best_recall  lift   (dz:-400..+400 曲线)")
for cat in cats:
    rp, cp = R.get(cat), C.get(cat)
    if rp is None or cp is None or not len(rp) or not len(cp):
        print("%-9s 缺一侧" % cat)
        continue
    rt = cKDTree(rp)
    base = float((rt.query(cp, k=1)[0] <= EV.TOL_MM).mean())   # precision
    recs = []
    for dz in grid:
        shifted = cp + np.array([0.0, 0.0, dz])
        recs.append(float((rt.query(shifted, k=1)[0] <= EV.TOL_MM).mean()))
    recs = np.array(recs)
    k = int(recs.argmax())
    curve = " ".join("%.2f" % recs[i] for i in range(len(grid)) if grid[i] % 200 == 0)
    print("%-9s  %.3f        %+5.0f    %.3f       %+.3f  (%s)"
          % (cat, base, grid[k], recs[k], recs[k] - base, curve))
