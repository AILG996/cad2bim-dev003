# -*- coding: utf-8 -*-
"""R258 探针：005 候选 slab 大板与参考小板的精确 z 区间对比（找整厚度错位）。"""
import sys, os
import numpy as np
import ifcopenshell
from ifcopenshell import geom

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
ST = geom.settings()
ST.set(ST.USE_WORLD_COORDS, True)

CAND = "artifacts/sample_k3/005/005.ifc"
REF = r"D:\天池赛2个\data\sample-cad2bim\005\reference.ifc"
print("CAND:", CAND, os.path.isfile(CAND))
print("REF :", REF, os.path.isfile(REF))

def slab_z(path):
    out = []
    for e in ifcopenshell.open(path):
        if e.is_a() not in ("IfcSlab", "IfcRoof", "IfcPlate"):
            continue
        if getattr(e, "ObjectPlacement", None) is None:
            continue
        try:
            shp = geom.create_shape(ST, e)
            V = np.asarray(shp.geometry.verts, dtype=float).reshape(-1, 3) * 1000.0
        except Exception:
            continue
        if not len(V):
            continue
        z0, z1 = V[:, 2].min(), V[:, 2].max()
        cx, cy = V[:, 0].mean(), V[:, 1].mean()
        out.append((float(z0), float(z1), float(cx), float(cy), len(V)))
    return out

ref = slab_z(REF)
cand = slab_z(CAND)
print("\n候选 slab %d 件:" % len(cand))
for z0, z1, cx, cy, n in sorted(cand)[:20]:
    print("  z=[%.0f,%.0f] dz=%.0f @xy(%.0f,%.0f) pts=%d" % (z0, z1, z1 - z0, cx, cy, n))
rz = sorted((z0, z1) for z0, z1, *_ in ref)
print("\n参考 slab %d 件 z0 分布直方(300mm):" % len(ref))
import collections
h = collections.Counter(int(round(z0 / 300.0) * 300) for z0, z1, *_ in ref)
for k in sorted(h):
    print("  z0~%6d : %3d 件" % (k, h[k]))
print("\n参考 dz 分布:", collections.Counter(int(z1 - z0) for z0, z1, *_ in ref).most_common(6))

# 关键判据：候选大板的 z0 是否等于参考同带小板的 z1(顶) 或 z0(底)？差多少
for z0, z1, cx, cy, n in sorted(cand):
    if not (3800 < z0 < 4300 or 7400 < z0 < 7900 or 11000 < z0 < 11500):
        continue
    peers = [(a, b) for a, b, *_ in ref if abs(a - z0) < 500 or abs(b - z0) < 500]
    if peers:
        a0 = min(x[0] for x in peers); a1 = min(x[1] for x in peers)
        print("候选板 z=[%.0f,%.0f] vs 参考近邻带 z0min=%.0f z1min=%.0f  → 候选底-参考底=%.0f 候选底-参考顶=%.0f"
              % (z0, z1, a0, a1, z0 - a0, z0 - a1))
