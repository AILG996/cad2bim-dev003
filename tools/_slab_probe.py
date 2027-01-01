# -*- coding: utf-8 -*-
"""slab 结构画像：参考 vs 候选，按 z 分层看数量/面积/xy跨度，判断切分粒度与标高。"""
import sys, importlib.util
import numpy as np
import ifcopenshell

spec = importlib.util.spec_from_file_location("ev", "tools/cad2bim_eval.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

case = sys.argv[1] if len(sys.argv) > 1 else "005"
ref = ifcopenshell.open(f"data/sample/{case}/reference.ifc")

def profile(model, tag):
    d = ev.collect(model)
    sl = d.get("slab", [])
    print(f"{tag}: slab n={len(sl)}")
    byz = {}
    for w in sl:
        z0 = round(float(w[:, 2].min()) / 300) * 300
        z1 = round(float(w[:, 2].max()) / 300) * 300
        byz.setdefault((z0, z1), []).append(w)
    for (z0, z1), grp in sorted(byz.items()):
        areas = []
        xsp, ysp = [], []
        for w in grp:
            xsp.append(w[:, 0].max() - w[:, 0].min())
            ysp.append(w[:, 1].max() - w[:, 1].min())
        print(f"   z[{z0}..{z1}] n={len(grp)}  xy跨度中位 {np.median(xsp):.0f}x{np.median(ysp):.0f} "
              f"max {max(xsp):.0f}x{max(ysp):.0f}")

profile(ref, "REF")
cand = ifcopenshell.open(f"artifacts/sample_v2/{case}/{case}.ifc")
profile(cand, "CAND")
