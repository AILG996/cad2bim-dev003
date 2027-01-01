# -*- coding: utf-8 -*-
"""R269 复核 R92：001 缺失 wall 点到源 DXF 墨迹的距离分布。
若 <=600mm 占比低 → R92 成立(图上真没线)；若高 → 配对/提取在漏, 是最大可修杠杆。
只读。用法: python tools/_wall_evid.py [case]"""
import os, sys
import numpy as np
import ifcopenshell
import ezdxf
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cad2bim_eval as EV  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
q = sys.argv[1] if len(sys.argv) > 1 else "001"
ref_ifc = os.path.join(ROOT, "data", "sample", q, "reference.ifc")
cand_ifc = os.path.join(ROOT, "artifacts", "sample_k3", q, q + ".ifc")
dxf = os.path.join(ROOT, "data", "sample", q, "input", "architecture.dxf")
for p in (ref_ifc, cand_ifc, dxf):
    if not os.path.isfile(p):
        print("MISSING", p)
        sys.exit(1)

ru = EV.collect_union(ifcopenshell.open(ref_ifc))
cu = EV.collect_union(ifcopenshell.open(cand_ifc))
rp = ru.get("wall")
cp = cu.get("wall")
if rp is None or not len(rp):
    print("no wall pts")
    sys.exit(1)
print("ref wall pts=%d cand wall pts=%d" % (len(rp), len(cp) if cp is not None else 0))
if cp is not None and len(cp):
    ct = cKDTree(cp[:, :2])
    d, _ = ct.query(rp[:, :2], distance_upper_bound=50.0)
    miss = rp[~np.isfinite(d)]
else:
    miss = rp
print("missed ref wall points = %d / %d (%.1f%%)" % (len(miss), len(rp), 100.0 * len(miss) / len(rp)))
if not len(miss):
    sys.exit(0)

# DXF 墨迹点（所有 LINE/LWPOLYLINE, 沿线每 200mm 采样; 全图层）
doc = ezdxf.readfile(dxf)
msp = doc.modelspace()
pts = []
for e in msp:
    t = e.dxftype()
    try:
        if t == "LINE":
            a, b = (e.dxf.start.x, e.dxf.start.y), (e.dxf.end.x, e.dxf.end.y)
        elif t == "LWPOLYLINE":
            v = [(float(p[0]), float(p[1])) for p in e.get_points()]
            for a, b in zip(v, v[1:]):
                n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / 200) + 1)
                for tt in np.linspace(0, 1, n):
                    pts.append((a[0] + (b[0] - a[0]) * tt, a[1] + (b[1] - a[1]) * tt))
            if e.closed and len(v) >= 3:
                a, b = v[-1], v[0]
            else:
                continue
        else:
            continue
        n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / 200) + 1)
        for tt in np.linspace(0, 1, n):
            pts.append((a[0] + (b[0] - a[0]) * tt, a[1] + (b[1] - a[1]) * tt))
    except Exception:  # noqa: BLE001
        continue
P = np.array(pts, dtype=float)
print("dxf ink samples =", len(P))
dt = cKDTree(P)
dd, _ = dt.query(miss[:, :2], k=1)
import collections
buck = collections.Counter()
for v in dd:
    if v <= 150:
        buck["<=150"] += 1
    elif v <= 300:
        buck["150-300"] += 1
    elif v <= 600:
        buck["300-600"] += 1
    elif v <= 1500:
        buck["600-1500"] += 1
    else:
        buck[">1500"] += 1
tot = len(dd)
print("缺失 wall 点到最近 DXF 线距离:", {k: "%d(%.0f%%)" % (v, 100.0 * v / tot) for k, v in sorted(buck.items())})
print("R92 结论口径: <=600mm 占比 = %.1f%%" % (100.0 * (tot - buck["600-1500"] - buck[">1500"]) / tot))
