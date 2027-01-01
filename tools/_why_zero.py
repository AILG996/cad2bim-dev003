# -*- coding: utf-8 -*-
"""R110 · 004 window 为何 partwise=0.00 而 union=0.40: 逐条判据的失败归因。

已知: 004 参考 IfcWindow 404 件 / 候选 413 件(数量几乎相等), 加上 R109 的 IfcCurtainWall
      (参考24/候选44)后仍 = 0.00, 说明不是类别漏映射, 而是三条匹配判据本身没过。
判据: 中心距<=500mm 且 底标高差<=300mm 且 洞口尺寸比∈[0.5,2.0]。
本脚本对每个候选窗, 找**最近的同类参考窗**, 分别报告三条判据各自是否满足,
统计"只卡在某一条"的比例 -> 一次定位该放宽/该修哪一条(或确认是真实错位)。
"""
import os
import sys

import numpy as np
import ifcopenshell
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import cad_partwise_eval as PW  # noqa: E402

case = sys.argv[1] if len(sys.argv) > 1 else "004"
cat = sys.argv[2] if len(sys.argv) > 2 else "window"

R = PW.part_boxes(ifcopenshell.open(os.path.join(ROOT, "data", "sample", case, "reference.ifc")))
C = PW.part_boxes(ifcopenshell.open(os.path.join(ROOT, "artifacts", "sample_v2", case, case + ".ifc")))
r, c = R.get(cat, []), C.get(cat, [])
print("%s %s: 参考 %d 件 / 候选 %d 件" % (case, cat, len(r), len(c)))
if not r or not c:
    sys.exit(0)
rc = np.array([x[0] for x in r])
t = cKDTree(rc)
dd, ii = t.query(np.array([x[0] for x in c]), k=1)

only = {"center": 0, "sill": 0, "size": 0, "all_ok": 0}
d_hist, z_hist, s_hist = [], [], []
for j, cand in enumerate(c):
    ref = r[int(ii[j])]
    d = float(dd[j])
    dz = abs(cand[2] - ref[2])
    sr = [cand[1][k] / max(1.0, ref[1][k]) for k in range(len(cand[1]))]
    ok_c = d <= PW.CENTER_TOL
    ok_z = dz <= PW.SILL_TOL
    ok_s = all(PW.SIZE_LO <= x <= PW.SIZE_HI for x in sr)
    d_hist.append(d)
    z_hist.append(dz)
    s_hist.append(sr)
    if ok_c and ok_z and ok_s:
        only["all_ok"] += 1
    elif not ok_c and ok_z and ok_s:
        only["center"] += 1
    elif ok_c and not ok_z and ok_s:
        only["sill"] += 1
    elif ok_c and ok_z and not ok_s:
        only["size"] += 1
    else:
        only.setdefault("multi", 0)
        only["multi"] += 1

S = np.array(s_hist)
print("\n最近参考件的距离分布:")
print("  中心距 p10/50/90 = %.0f / %.0f / %.0f mm  (阈值 %.0f)"
      % (np.percentile(d_hist, 10), np.percentile(d_hist, 50), np.percentile(d_hist, 90), PW.CENTER_TOL))
print("  底标高差 p10/50/90 = %.0f / %.0f / %.0f mm  (阈值 %.0f)"
      % (np.percentile(z_hist, 10), np.percentile(z_hist, 50), np.percentile(z_hist, 90), PW.SILL_TOL))
for k in range(S.shape[1]):
    print("  尺寸比[%d] p10/50/90 = %.2f / %.2f / %.2f  (阈值 [%.1f,%.1f])"
          % (k, np.percentile(S[:, k], 10), np.percentile(S[:, k], 50), np.percentile(S[:, k], 90),
             PW.SIZE_LO, PW.SIZE_HI))
print("\n只卡在某一条判据的候选件占比:")
tot = len(c)
for k in ("all_ok", "center", "sill", "size", "multi"):
    v = only.get(k, 0)
    print("   %-8s %5d  %5.1f%%" % (k, v, 100 * v / tot))
print("\n注: 这里的最近邻是 1:多 的粗略归因(真实匹配是贪心 1:1), 用于看**主因**而非精确复现 F1。")
