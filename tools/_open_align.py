# -*- coding: utf-8 -*-
"""门/窗对齐探针：参考 vs 最近候选的 2D质心距、z底/顶差、水平尺寸比，定位 50mm 级系统偏差。"""
import sys, importlib.util
import numpy as np
import ifcopenshell

spec = importlib.util.spec_from_file_location("ev", "tools/cad2bim_eval.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

case = sys.argv[1] if len(sys.argv) > 1 else "005"
cat = sys.argv[2] if len(sys.argv) > 2 else "door"
ref = ifcopenshell.open(f"data/sample/{case}/reference.ifc")
cand = ifcopenshell.open(f"artifacts/sample_v2/{case}/{case}.ifc")
R = ev.collect(ref).get(cat, [])
C = ev.collect(cand).get(cat, [])
print(f"case {case} cat {cat}: ref={len(R)} cand={len(C)}")
if not R or not C:
    sys.exit()

def bbox(w):
    lo, hi = w.min(0), w.max(0)
    return lo[:2], hi[:2], lo[2], hi[2]

rf = [bbox(w) for w in R]
cf = [bbox(w) for w in C]
cc = np.array([x[0] for x in cf])  # 2D min corner 作锚，改用质心更稳
cctr = np.array([((x[0] + x[1]) / 2) for x in cf])

dxy, dz0, dz1, dw, dh = [], [], [], [], []
for rlo, rhi, rz0, rz1 in rf:
    rc = (rlo + rhi) / 2
    j = int(np.argmin(np.hypot(cctr[:, 0] - rc[0], cctr[:, 1] - rc[1])))
    clo, chi, cz0, cz1 = cf[j]
    ccen = (clo + chi) / 2
    dxy.append(float(np.hypot(*(ccen - rc))))
    dz0.append(cz0 - rz0)
    dz1.append(cz1 - rz1)
    rw, rh = float(rhi[0] - rlo[0]), float(rhi[1] - rlo[1])
    cw, ch = float(chi[0] - clo[0]), float(chi[1] - clo[1])
    dw.append(cw / rw if rw > 0 else 0)
    dh.append(ch / rh if rh > 0 else 0)

dxy = np.array(dxy); dz0 = np.array(dz0); dz1 = np.array(dz1)
def q(a):
    return f"{np.percentile(a,25):.0f}/{np.percentile(a,50):.0f}/{np.percentile(a,75):.0f}"
print("2D质心距mm p25/50/75:", q(dxy), " <50mm:", float((dxy < 50).mean()), " <150mm:", float((dxy < 150).mean()))
print("z底差mm p25/50/75:", q(dz0))
print("z顶差mm p25/50/75:", q(dz1))
print("宽比 p50:", f"{np.percentile(dw,50):.2f}", " 高比 p50:", f"{np.percentile(dh,50):.2f}")
def zbhist(lst):
    import collections
    b = collections.Counter()
    for lo, hi in lst:
        zz = lo
        # 归到最近的 600mm 箱
        key = int(round(zz / 600.0) * 600)
        b[key] += 1
    return sorted(b.items())

ref_zb = [w[:, 2].min() for w in R]
cand_zb = [w[:, 2].min() for w in C]
print("REF z_bottom 分层:", zbhist(list(zip(ref_zb, [0]*len(ref_zb)))))
print("CAND z_bottom 分层:", zbhist(list(zip(cand_zb, [0]*len(cand_zb)))))

ref_h = [b - a for (a, b) in zip([r[2] for r in rf], [r[3] for r in rf])]
cand_h = [b - a for (a, b) in zip([c[2] for c in cf], [c[3] for c in cf])]
ref_w = [max(r[1][0]-r[0][0], r[1][1]-r[0][1]) for r in rf]
cand_w = [max(c[1][0]-c[0][0], c[1][1]-c[0][1]) for c in cf]
def hh(a):
    a = np.array(a); return f"p25/50/75={np.percentile(a,25):.0f}/{np.percentile(a,50):.0f}/{np.percentile(a,75):.0f}"
ref_th = [min(r[1][0]-r[0][0], r[1][1]-r[0][1]) for r in rf]
cand_th = [min(c[1][0]-c[0][0], c[1][1]-c[0][1]) for c in cf]
print("REF 法向厚度(水平最小跨)mm", hh(ref_th))
print("CAND 法向厚度(水平最小跨)mm", hh(cand_th))

def hh2(a):
    a = np.array(a); return f"p25/50/75={np.percentile(a,25):.0f}/{np.percentile(a,50):.0f}/{np.percentile(a,75):.0f}"
ref_w2 = [max(r[1][0]-r[0][0], r[1][1]-r[0][1]) for r in rf]
cand_w2 = [max(c[1][0]-c[0][0], c[1][1]-c[0][1]) for c in cf]
print("REF 沿墙长度(水平最大跨)mm", hh2(ref_w2))
print("CAND 沿墙长度(水平最大跨)mm", hh2(cand_w2))

f1, p, r = ev.cat_f1(R, C)
print(f"EXACT {cat} F1={f1:.4f} prec={p:.4f} rec={r:.4f}")
