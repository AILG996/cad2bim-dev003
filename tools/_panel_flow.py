# -*- coding: utf-8 -*-
"""R80 · 参考件里的"竖向薄板(栏板)"在我们这边被建成了什么?

背景: 001 参考 IfcSlab/IfcPlate 里有 dz 高达 2900、水平面积仅 0.02 m² 的构件
      (典型"栏板/阳台边板"), 我方 slab 侧一件都没有; 同时我方 railing 又在
      楼层 0..900 带整层缺件。怀疑同一批图面证据在两个类别之间被错配。
      题规 io/requirements.py 有一条 `(.+?栏板)可建为墙或栏杆` 的解析, 说明图面对"栏板"
      给了二选一措辞 —— 而参考件实际把它建成了板类。
做法: 取参考里 dz>=600 且 水平面积<=1.0 m² 的板件(竖板), 用其中心点去我方 parts_v01 的
      构件里找同位置(水平包含 + z 区间重叠)的构件, 统计"参考竖板 -> 我方类别"的流向。
      全程只读参考(评测对照用途), 不改生产链路; 结论要落成通用工程规则才可实施。
用法: python tools/_panel_flow.py [case ...]
"""
import json
import os
import sys

import numpy as np
import ifcopenshell
from ifcopenshell import geom
from shapely.geometry import Point, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import cad2bim_eval as EV  # noqa: E402

ST = geom.settings()
ST.set(ST.USE_WORLD_COORDS, True)

CATS_OF_INTEREST = ("IfcSlab", "IfcPlate", "IfcFoundation", "IfcWall", "IfcRailing",
                    "IfcBeam", "IfcStair", "IfcStairFlight", "IfcRoof")


def boxes(path, wanted):
    out = []
    for e in ifcopenshell.open(path):
        t = e.is_a()
        if t not in wanted:
            continue
        if getattr(e, "ObjectPlacement", None) is None:
            continue
        try:
            shp = geom.create_shape(ST, e)
            V = np.asarray(shp.geometry.verts, dtype=float).reshape(-1, 3) * 1000.0
        except Exception:  # noqa: BLE001
            continue
        if not len(V):
            continue
        lo, hi = V.min(0), V.max(0)
        out.append({"t": t, "lo": lo, "hi": hi, "c": (lo + hi) / 2.0,
                    "dz": float(hi[2] - lo[2]), "axy": float((hi[0] - lo[0]) * (hi[1] - lo[1])),
                    "name": str(getattr(e, "Name", "") or "")})
    return out


def cand_index(case):
    p = os.path.join(ROOT, "artifacts", "sample_v2", case, "parts_v01.json")
    d = json.load(open(p, encoding="utf-8"))
    items = d.get("elements", []) if isinstance(d, dict) else d
    rows = []
    for it in items:
        if not isinstance(it, dict):
            continue
        cat = it.get("category")
        prof = it.get("profile_mm")
        z0, z1 = it.get("z_bottom_mm"), it.get("z_top_mm")
        if not cat or not prof or z0 is None or len(prof) < 3:
            continue
        try:
            poly = Polygon(prof)
        except Exception:  # noqa: BLE001
            continue
        if poly.is_empty or not poly.is_valid:
            continue
        rows.append({"cat": cat, "poly": poly, "z0": float(z0), "z1": float(z1),
                     "src": (it.get("provenance") or {}).get("source_type"),
                     "id": it.get("element_id")})
    return rows


def main():
    for case in (sys.argv[1:] or ["001", "002"]):
        rp = os.path.join(ROOT, "data", "sample", case, "reference.ifc")
        ip = os.path.join(ROOT, "artifacts", "sample_v2", case, case + ".ifc")
        if not (os.path.exists(rp) and os.path.exists(ip)):
            print("skip", case)
            continue
        ref_all = boxes(rp, {"IfcSlab", "IfcPlate", "IfcFoundation"})
        panels = [b for b in ref_all if b["dz"] >= 600.0 and b["axy"] <= 1.2e6]
        cands = cand_index(case)
        cand_ifc = boxes(ip, CATS_OF_INTEREST)
        print("\n########## %s ##########" % case)
        print("参考板件=%d  其中竖板(dz>=600 且 水平<=1.2m²)=%d" % (len(ref_all), len(panels)))
        if not panels:
            continue
        # 流向统计: 优先用 IFC 同位置(更可靠), parts 作补充
        flow = {}
        for b in panels:
            hits = [c for c in cand_ifc
                    if Point(b["c"][0], b["c"][1]).buffer(300).intersects(
                        Polygon([(c["lo"][0], c["lo"][1]), (c["hi"][0], c["lo"][1]),
                                 (c["hi"][0], c["hi"][1]), (c["lo"][0], c["hi"][1])]))
                    and not (c["hi"][2] < b["lo"][2] - 300 or c["lo"][2] > b["hi"][2] + 300)]
            key = tuple(sorted({h["t"] for h in hits})) or ("(无任何同位置构件)",)
            flow[key] = flow.get(key, 0) + 1
        print("参考竖板 -> 我方同位置 IFC 类型 流向:")
        for k, n in sorted(flow.items(), key=lambda x: -x[1]):
            print("   %-58s %d 件" % ("+".join(k), n))
        print("竖板样例(前 8 件, dz / 水平尺寸 / z 区间 / 名称):")
        for b in panels[:8]:
            print("   dz=%6.0f  dx=%6.0f dy=%6.0f  z %7.0f..%-7.0f  %s"
                  % (b["dz"], b["hi"][0] - b["lo"][0], b["hi"][1] - b["lo"][1],
                     b["lo"][2], b["hi"][2], b["name"][:36]))
        # 我方 railing 的 z 起点分布, 与参考竖板 z 起点对照
        rl = boxes(ip, {"IfcRailing"})
        if rl:
            zs = sorted(round(x["lo"][2]) for x in rl)
            print("我方 IfcRailing %d 件, z 底部分布: %s" % (len(rl), zs[:16]))
        rz = sorted(round(x["lo"][2]) for x in panels)
        print("参考竖板 z 底部分布: %s" % rz[:16])


if __name__ == "__main__":
    main()
