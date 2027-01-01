# -*- coding: utf-8 -*-
"""R89 · 找"系统性小偏差": 逐类做 ±100mm 单轴偏移搜索, 看 50mm 容差下的 F1 峰值在哪。

触发这个实验的实测(R88 栅格图, 100mm 格 + ±1 格膨胀 ≈ 100mm 容差):
    beam  对上 99.1% | 漏建 0.9% | 多建 0.0%
    door  对上 84.5% | 漏建 11.8% | 多建 3.7%
  但同一批数据在**官方 50mm 容差**的点级口径下只有 beam 0.439 / door 0.412。
  => 构件位置不是"没建/建错", 而是**普遍差在 50~100mm 这一档**。
  若这种差是**有方向、有常数**的系统偏差(例如中心线取法差半个抹灰层、或厚度取法差 50mm),
  一次修正就能让多类同时从 0.4 跨到 0.8 —— 这是比抠漏建更划算的一刀。
本脚本对每题每类做 x/y/z 单轴 ±100mm(步长 25mm)偏移扫描, 报告峰值偏移与 F1 增益:
  峰值在 0 且增益≈0  => 不是系统偏移, 是逐件随机误差(只能提精度, 不能整体校正);
  峰值显著非零且增益大 => 存在可修的常数偏差, 但**必须找到工程解释才能落到生产代码**
                          (对着 sample 扫出来的常数直接写死 = 过拟合样题, 红线不允许)。
用法: python tools/_subpix.py [case ...]
"""
import itertools
import json
import os
import sys

import numpy as np
import ifcopenshell
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import cad2bim_eval as EV  # noqa: E402

GRID = [-100.0, -75.0, -50.0, -25.0, 0.0, 25.0, 50.0, 75.0, 100.0]


def f1_of(rp, cp, tol):
    rt, ct = cKDTree(rp), cKDTree(cp)
    rec = float((ct.query(rp, k=1)[0] <= tol).mean())
    prec = float((rt.query(cp, k=1)[0] <= tol).mean())
    return (0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)), prec, rec


def run(case):
    rif = os.path.join(ROOT, "data", "sample", case, "reference.ifc")
    cif = os.path.join(ROOT, "artifacts", "sample_v2", case, case + ".ifc")
    if not (os.path.exists(rif) and os.path.exists(cif)):
        print("skip", case)
        return
    R = EV.collect_union(ifcopenshell.open(rif))
    C = EV.collect_union(ifcopenshell.open(cif))
    print("\n########## %s ##########" % case)
    print("类        基线F1  | 最优轴 最优偏移  最优F1   增益    | 三轴各自最优增益")
    for cat in EV.CATS:
        rp, cp = R.get(cat), C.get(cat)
        if rp is None or cp is None or not len(rp) or not len(cp):
            continue
        base, _p, _r = f1_of(rp, cp, EV.TOL_MM)
        best = (0.0, 0.0, base)
        per_axis = {}
        for ax in range(3):
            bb = (0.0, base)
            for off in GRID:
                if off == 0.0:
                    continue
                q = cp.copy()
                q[:, ax] += off
                f, _p2, _r2 = f1_of(rp, q, EV.TOL_MM)
                if f > bb[1]:
                    bb = (off, f)
            per_axis[("x", "y", "z")[ax]] = (bb[0], round(bb[1] - base, 4))
            if bb[1] > best[2]:
                best = (("x", "y", "z")[ax], bb[0], bb[1])
        print("%-9s %.3f    | %-5s %+8.0f  %.3f   %+.3f | x%+.0f/%.3f y%+.0f/%.3f z%+.0f/%.3f"
              % (cat, base, best[0], best[1], best[2], best[2] - base,
                 per_axis["x"][0], per_axis["x"][1],
                 per_axis["y"][0], per_axis["y"][1],
                 per_axis["z"][0], per_axis["z"][1]))


if __name__ == "__main__":
    for c in (sys.argv[1:] or ["001"]):
        run(c)
