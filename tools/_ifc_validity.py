# -*- coding: utf-8 -*-
"""核验 prelim_v2 全部 ifc 的复赛计分前提:schema / 单位声明 / 每类是否有真实3D Body(有IfcFacetedBrep或IfcExtrudedAreaSolid)。
Axis/FootPrint-only 构件不计分 → 统计'无实体几何'的构件数。"""
import glob, os
import ifcopenshell

def has_solid(el):
    # 关联到 IfcProductDefinitionShape 里的 Representation(需含 3D Body/SolidGeometry 类型)
    try:
        rep = el.Representation
    except Exception:
        return False
    if rep is None:
        return False
    for r in rep.Representations:
        rt = r.RepresentationType
        if rt in ("SolidModel", "CSG", "SweptSolid", "Clipping", "Brep"):
            return True
        for item in getattr(r, "Items", []) or []:
            try:
                it = item.is_a()
            except Exception:
                continue
            if it in ("IfcExtrudedAreaSolid", "IfcFacetedBrep", "IfcSweptAreaSolid",
                      "IfcBooleanClippingResult", "IfcAdvancedBrep", "IfcBooleanResult"):
                return True
    return False

for p in sorted(glob.glob(r'artifacts\prelim_v2\*\*.ifc')):
    q = os.path.basename(os.path.dirname(p))
    m = ifcopenshell.open(p)
    schema = m.schema
    try:
        units = [u.Name if hasattr(u, "Name") else str(u) for u in m.by_type("IfcUnitAssignment")[0].Units]
    except Exception:
        units = "NO_UNITS"
    cats = {}
    for t in ("IfcWall", "IfcWallStandardCase", "IfcColumn", "IfcBeam", "IfcSlab", "IfcDoor", "IfcWindow", "IfcStair", "IfcRailing"):
        els = m.by_type(t)
        if not els:
            continue
        n = len(els)
        sol = sum(1 for e in els if has_solid(e))
        cats[t] = (n, sol)
    no_unit = "NO_UNIT_DECL" if units == "NO_UNITS" else ""
    print(f"{q} schema={schema} units={units}")
    for t, (n, sol) in cats.items():
        flag = "  <== MISSING-SOLID!" if sol < n else ""
        print(f"    {t}: {n} n, {sol} with-solid{flag}")
