# -*- coding: utf-8 -*-
"""R276 交付验证: prelim_v6 十个 CAD ifc 内部健全性(可加载/schema/单元/8类计数)。"""
import os, sys, collections

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)
import ifcopenshell  # noqa: E402

MAP = {"IfcWall": "wall", "IfcSlab": "slab", "IfcBeam": "beam", "IfcColumn": "column",
       "IfcDoor": "door", "IfcWindow": "window", "IfcStair": "stair", "IfcStairFlight": "stair",
       "IfcRailing": "railing", "IfcRoof": "roof", "IfcFooting": "footing", "IfcCurtainWall": "curtain"}
CATS = ["wall", "slab", "beam", "column", "door", "window", "stair", "railing", "roof", "footing", "curtain"]

print("q     schema        project  unit   " + " ".join("%-4s" % c[:4] for c in CATS))
bad = []
for i in range(1, 11):
    q = "%03d" % i
    p = os.path.join("artifacts", "prelim_v6", q, q + ".ifc")
    if not os.path.isfile(p):
        bad.append((q, "missing"))
        continue
    try:
        f = ifcopenshell.open(p)
    except Exception as e:  # noqa: BLE001
        bad.append((q, "load:%r" % e))
        continue
    cnt = collections.Counter(e.is_a() for e in f)
    cats = collections.Counter()
    for t, c in cnt.items():
        if t in MAP:
            cats[MAP[t]] += c
    proj = any(e.is_a("IfcProject") for e in f)
    unit = any(e.is_a("IfcUnitAssignment") or e.is_a("IfcSIUnit") for e in f)
    zero_cats = [k for k in ("wall", "slab", "beam", "column", "door", "window", "stair", "railing")
                 if cats.get(k, 0) == 0]
    print("%s  %-13s %-8s %-6s %s%s" % (
        q, f.schema, proj, unit,
        " ".join("%d" % cats.get(k, 0) for k in CATS),
        ("  零类=" + ",".join(zero_cats)) if zero_cats else ""))
    if not proj or not unit:
        bad.append((q, "no-project-or-unit"))
print("\n异常:", bad or "无")
