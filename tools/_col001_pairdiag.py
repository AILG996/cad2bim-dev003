# -*- coding: utf-8 -*-
"""R68 诊断: CAD2BIM 评分器 001 column「画像全对却 F1=0.21」逐对打印。

先测后判(不写臆测根因)。要回答三件事:
  1) 顶点数是否超过 MAXPTS=96 触发索引降采样 -> 若触发, 两侧离散化不同即假阴性;
  2) 每个参考柱最近候选的 d1/d2 分位与双向覆盖比 -> 是位置差还是形状(高/宽)差;
  3) 若把 MAXPTS 提到不降采样, F1 是否上升(直接给出对照数字)。
用法: python tools/_col001_pairdiag.py [case] [maxpts]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import cad2bim_eval as EV  # noqa: E402

CASE = sys.argv[1] if len(sys.argv) > 1 else "001"
MAXPTS = int(sys.argv[2]) if len(sys.argv) > 2 else EV.MAXPTS
CAT = os.environ.get("CAT", "column")
EV.MAXPTS = MAXPTS

ref_ifc = os.path.join(ROOT, "data", "sample", CASE, "reference.ifc")
cand_ifc = os.path.join(ROOT, "artifacts", "sample_v2", CASE, CASE + ".ifc")
print("ref ", ref_ifc, os.path.exists(ref_ifc))
print("cand", cand_ifc, os.path.exists(cand_ifc))
print("MAXPTS =", MAXPTS, "CAT =", CAT, "TOL =", EV.TOL_MM, "COVER =", EV.COVER)

import ifcopenshell  # noqa: E402

R = EV.collect(ifcopenshell.open(ref_ifc))
C = EV.collect(ifcopenshell.open(cand_ifc))
refs, cands = R.get(CAT, []), C.get(CAT, [])
print("\ncount ref=%d cand=%d" % (len(refs), len(cands)))
if not refs or not cands:
    raise SystemExit(0)

nr = np.array([len(r) for r in refs])
nc = np.array([len(c) for c in cands])
print("npts ref p10/50/90/max = %d/%d/%d/%d   cand = %d/%d/%d/%d" % (
    np.percentile(nr, 10), np.percentile(nr, 50), np.percentile(nr, 90), nr.max(),
    np.percentile(nc, 10), np.percentile(nc, 50), np.percentile(nc, 90), nc.max()))
print("降采样触发: ref %d/%d, cand %d/%d" % ((nr >= 96).sum(), len(nr), (nc >= 96).sum(), len(nc)))

f1, p, r = EV.cat_f1(refs, cands)
print("cat_f1 = %.4f  (P=%.4f R=%.4f)" % (f1, p, r))

# 逐参考柱: 找质心最近的候选, 打印双向覆盖细节
cc = np.array([c.mean(axis=0) for c in cands])
from scipy.spatial import cKDTree  # noqa: E402

cT = [cKDTree(c) for c in cands]
rT = [cKDTree(x) for x in refs]
print("\nidx | rc(npts) best(npts) | d1 p50/p90/max | d2 p50/p90/max | cov1 cov2 | diag_rc diag_best dz dcen")
bad = 0
for i, ref in enumerate(refs):
    rc = ref.mean(axis=0)
    j = int(np.argmin(np.linalg.norm(cc - rc, axis=1)))
    cand = cands[j]
    d1, _ = cT[j].query(ref, k=1)     # 参考点 -> 候选点集
    d2, _ = rT[i].query(cand, k=1)    # 候选点 -> 参考点集
    cov1 = float(np.mean(d1 <= EV.TOL_MM))
    cov2 = float(np.mean(d2 <= EV.TOL_MM))
    ok = cov1 >= EV.COVER and cov2 >= EV.COVER
    if not ok:
        bad += 1
    drc = float(np.linalg.norm(ref.max(0) - ref.min(0)))
    dbt = float(np.linalg.norm(cand.max(0) - cand.min(0)))
    dz = float(rc[2] - cc[j][2])
    dcen = float(np.linalg.norm(rc - cc[j]))
    if i < 24 or not ok and i < 40:
        print("%3d | %4d %4d | %6.1f %7.1f %8.1f | %6.1f %7.1f %8.1f | %.2f %.2f | %7.0f %7.0f %+8.1f %8.1f  %s"
              % (i, len(ref), len(cand), np.percentile(d1, 50), np.percentile(d1, 90), d1.max(),
                 np.percentile(d2, 50), np.percentile(d2, 90), d2.max(),
                 cov1, cov2, drc, dbt, dz, dcen, "OK" if ok else "FAIL"))
print("\nnearest-candidate FAIL count = %d / %d" % (bad, len(refs)))

# 不降采样对照
if MAXPTS == 96:
    print("\n[对照] 同数据把 MAXPTS 设为 100000(不降采样)重算...")
    EV.MAXPTS = 100000
    R2 = EV.collect(ifcopenshell.open(ref_ifc))
    C2 = EV.collect(ifcopenshell.open(cand_ifc))
    f2, p2, r2 = EV.cat_f1(R2.get(CAT, []), C2.get(CAT, []))
    print("[对照] %s cat_f1 = %.4f (P=%.4f R=%.4f)  vs 96点采样 %.4f" % (CAT, f2, p2, r2, f1))
