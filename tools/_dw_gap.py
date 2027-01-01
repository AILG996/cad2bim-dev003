# -*- coding: utf-8 -*-
"""R103 · door/window 失分到底是哪一种: 重复建 / 误建 / 单件过大?

实测前提(eval_union_surface.json, 001):
  door   f1=0.412  P=0.410 R=0.414  ref点=42098  cand点=98455  (候选 2.34x)
  window f1=0.671  P=0.638 R=0.708  ref点=18130  cand点=94500  (候选 5.21x)
  => 位置大体对(P/R 都不低), 但候选点量是参考的 2.3~5.2 倍。
三种可能对应三种完全不同的修法, 必须先分清:
  A 同一洞口建了多件(重复)      -> 去重即可, 立刻涨 precision;
  B 建了参考里不存在的洞口(误检) -> 要加图面证据门槛(如必须有门弧/窗线), 风险是掉 recall;
  C 单件几何比参考大(如窗做成整墙厚+通高) -> 改尺寸推导。
判据: 逐件取包围盒中心, 在**同类**内做近邻(中心距<=600mm)统计重复簇;
      再比对 ref/cand 的件数、单件点数、单件尺寸分布。
用法: python tools/_dw_gap.py [case ...]
"""
import os
import sys

import numpy as np
import ifcopenshell
from ifcopenshell import geom
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))

ST = geom.settings()
ST.set(ST.USE_WORLD_COORDS, True)
MAP = {"IfcDoor": "door", "IfcWindow": "window"}


def pieces(path):
    out = []
    for e in ifcopenshell.open(path):
        cat = MAP.get(e.is_a())
        if not cat:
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
        out.append({"cat": cat, "c": (lo + hi) / 2.0, "d": hi - lo, "n": len(V),
                    "z0": float(lo[2]), "name": str(getattr(e, "Name", "") or "")[:28]})
    return out


def dup_stats(ps, tol=600.0):
    """同类内中心距 <=tol 视为一簇(重复建), 返回 (簇数, 涉及件数, 最大簇规模)。"""
    if len(ps) < 2:
        return len(ps), len(ps), 1
    P = np.array([p["c"] for p in ps])
    t = cKDTree(P)
    seen = set()
    clusters = 0
    involved = 0
    biggest = 1
    for i in range(len(P)):
        if i in seen:
            continue
        grp = t.query_ball_point(P[i], r=tol)
        g = [j for j in grp if j not in seen]
        if not g:
            continue
        seen.update(g)
        clusters += 1
        involved += len(g)
        biggest = max(biggest, len(g))
    return clusters, involved, biggest


for case in (sys.argv[1:] or ["001", "002"]):
    rp = os.path.join(ROOT, "data", "sample", case, "reference.ifc")
    cp = os.path.join(ROOT, "artifacts", "sample_v2", case, case + ".ifc")
    if not (os.path.exists(rp) and os.path.exists(cp)):
        print("skip", case)
        continue
    R = pieces(rp)
    C = pieces(cp)
    print("\n########## %s ##########" % case)
    for cat in ("door", "window"):
        r = [p for p in R if p["cat"] == cat]
        c = [p for p in C if p["cat"] == cat]
        print("== %s ==" % cat)
        for tag, ps in (("REF", r), ("CAND", c)):
            if not ps:
                print("   %-4s 0 件" % tag)
                continue
            D = np.array([p["d"] for p in ps])
            N = np.array([p["n"] for p in ps])
            cl, inv, big = dup_stats(ps)
            print("   %-4s 件数=%-4d 点数合计=%-7d 单件点 p50=%-5d | 宽 p50=%6.0f p90=%6.0f | 高 p50=%6.0f p90=%6.0f | 厚 p50=%5.0f"
                  % (tag, len(ps), N.sum(), int(np.percentile(N, 50)),
                     np.percentile(D[:, 0], 50), np.percentile(D[:, 0], 90),
                     np.percentile(D[:, 2], 50), np.percentile(D[:, 2], 90),
                     np.percentile(D[:, 1], 50)))
            print("      重复簇: 簇数=%d 涉及件=%d 最大簇=%d  -> 同位置冗余率 %.0f%%"
                  % (cl, inv, big, 100 * (inv - cl) / max(1, len(ps))))
        # 尺寸谱对比: 候选是否比参考"厚/高"
        if r and c:
            Dr = np.array([p["d"] for p in r])
            Dc = np.array([p["d"] for p in c])
            print("   尺寸中位对比 REF vs CAND: dx %.0f/%.0f  dy(厚) %.0f/%.0f  dz(高) %.0f/%.0f"
                  % (np.median(Dr[:, 0]), np.median(Dc[:, 0]),
                     np.median(Dr[:, 1]), np.median(Dc[:, 1]),
                     np.median(Dr[:, 2]), np.median(Dc[:, 2])))
