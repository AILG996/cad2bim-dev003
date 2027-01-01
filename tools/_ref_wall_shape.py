# -*- coding: utf-8 -*-
"""复用评分器 collect() 口径，解析参考/候选墙的水平投影长度与对角线分布。"""
import sys, importlib.util
import numpy as np
import ifcopenshell

spec = importlib.util.spec_from_file_location("ev", "tools/cad2bim_eval.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

case = sys.argv[1] if len(sys.argv) > 1 else "005"
ref = ifcopenshell.open(f"data/sample/{case}/reference.ifc")
cand = ifcopenshell.open(f"artifacts/sample_v2/{case}/{case}.ifc")

for name, model in (("REF", ref), ("CAND", cand)):
    d = ev.collect(model)
    ws = d.get("wall", [])
    if not ws:
        print(name, "wall n=0")
        continue
    diag = np.array([float(np.linalg.norm(w.max(0) - w.min(0))) for w in ws])
    zspan = np.array([float(w[:, 2].max() - w[:, 2].min()) for w in ws])
    p = np.percentile(diag, [10, 50, 90])
    print(f"{name} wall n={len(ws)} diag p10/50/90={p[0]:.0f}/{p[1]:.0f}/{p[2]:.0f} max={diag.max():.0f}")
    print(f"     >3000={int((diag>3000).sum())} >8000={int((diag>8000).sum())} "
          f"zspan p50={np.percentile(zspan,50):.0f} z>3500={int((zspan>3500).sum())}")
    for cat in ("door", "window", "slab", "column"):
        print(f"     {cat} n={len(d.get(cat, []))}")
