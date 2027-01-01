# -*- coding: utf-8 -*-
"""R79 · slab 攻坚第一步: 件级(不是点级)对照, 量化"到底缺哪一类板"。

为什么先做这个: 新口径下 5 题汇总 slab 的 cand/ref 点云量比只有 **0.30**
(参考 8002862 点 / 候选 2435172 点), recall 0.112 —— 这是**整块缺失**, 不是 R28/R37
在坏仪表(元素级 1:1)下推测的"切分粒度错"。union 口径对"切几块"完全不敏感,
所以只可能是**某些板根本没建**。本脚本按 z 带统计参考/候选各自的"件数与平均尺寸",
把缺口拆成可命名的子类(屋面板 / 阳台露台板 / 楼梯踏步板 / 基础板 / 楼层板),
再决定改哪一处。全程只读, 不改生产代码。
用法: python tools/_slab_gap.py [case ...]
"""
import os
import sys

import numpy as np
import ifcopenshell
from ifcopenshell import geom

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import cad2bim_eval as EV  # noqa: E402

ST = geom.settings()
ST.set(ST.USE_WORLD_COORDS, True)
BIN = 300.0
CLASSES = ("IfcSlab", "IfcPlate", "IfcFoundation", "IfcRoof", "IfcStair", "IfcStairFlight")


def pieces(path):
    """返回 [(ifc_type, zmin, dz, dx, dy, area_xy, npts, name, pre_type)]"""
    out = []
    for e in ifcopenshell.open(path):
        t = e.is_a()
        if t not in CLASSES:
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
        d = hi - lo
        out.append({
            "type": t, "z0": float(lo[2]), "z1": float(hi[2]), "dz": float(d[2]),
            "dx": float(d[0]), "dy": float(d[1]), "area": float(d[0] * d[1]),
            "n": len(V), "name": str(getattr(e, "Name", "") or "")[:40],
            "pt": str(getattr(e, "PredefinedType", "") or ""),
        })
    return out


def band_table(ref, cand, tag):
    zs = [p["z0"] for p in ref] + [p["z0"] for p in cand]
    if not zs:
        print("  (%s) 无板件" % tag)
        return
    lo, hi = min(zs), max(zs)
    edges = np.arange(np.floor(lo / BIN) * BIN, hi + BIN, BIN)
    ri = np.array([int(np.clip(np.floor((p["z0"] - edges[0]) / BIN), 0, len(edges) - 2)) for p in ref])
    ci = np.array([int(np.clip(np.floor((p["z0"] - edges[0]) / BIN), 0, len(edges) - 2)) for p in cand])
    print("  %-6s | 参考件数 候选件数 | 参考平均dx*dy(m²) 候选平均 | 参考平均dz 候选平均dz | 判读" % "z带")
    for b in range(len(edges) - 1):
        nr, nc = int((ri == b).sum()), int((ci == b).sum())
        if nr == 0 and nc == 0:
            continue
        ra = np.mean([p["area"] for p, m in zip(ref, ri) if m == b]) / 1e6 if nr else 0
        ca = np.mean([p["area"] for p, m in zip(cand, ci) if m == b]) / 1e6 if nc else 0
        rz = np.mean([p["dz"] for p, m in zip(ref, ri) if m == b]) if nr else 0
        cz = np.mean([p["dz"] for p, m in zip(cand, ci) if m == b]) if nc else 0
        if nr and not nc:
            v = "**整带缺件**"
        elif nc and not nr:
            v = "候选多建(参考无)"
        elif nc < nr:
            v = "候选少 %d 件" % (nr - nc)
        else:
            v = "件数够"
        print("  %6.0f..%-6.0f | %-9d %-9d | %-18.2f %-11.2f | %-11.0f %-11.0f | %s"
              % (edges[b], edges[b + 1], nr, nc, ra, ca, rz, cz, v))


def main():
    cases = sys.argv[1:] or ["001", "002", "003", "004", "005"]
    for cs in cases:
        rp = os.path.join(ROOT, "data", "sample", cs, "reference.ifc")
        cp = os.path.join(ROOT, "artifacts", "sample_v2", cs, cs + ".ifc")
        if not (os.path.exists(rp) and os.path.exists(cp)):
            print("skip", cs)
            continue
        ref_all = pieces(rp)
        cand_all = pieces(cp)
        ref = [p for p in ref_all if p["type"] in ("IfcSlab", "IfcPlate", "IfcFoundation")]
        cand = [p for p in cand_all if p["type"] in ("IfcSlab", "IfcPlate", "IfcFoundation")]
        print("\n########## %s ##########" % cs)
        print("参考: slab件=%d (其中 Plate=%d Foundation=%d) 总类型计数 %s"
              % (len(ref), sum(1 for p in ref if p["type"] == "IfcPlate"),
                 sum(1 for p in ref if p["type"] == "IfcFoundation"),
                 {t: sum(1 for p in ref_all if p["type"] == t) for t in CLASSES}))
        print("候选: slab件=%d 总类型计数 %s"
              % (len(cand), {t: sum(1 for p in cand_all if p["type"] == t) for t in CLASSES}))
        band_table(ref, cand, cs)
        # 参考件里"大平面薄板" vs "小块" 的尺寸谱
        if ref:
            ar = np.array([p["area"] / 1e6 for p in ref])
            dz = np.array([p["dz"] for p in ref])
            print("  参考板面积(m²) p10/50/90/max = %.1f / %.1f / %.1f / %.1f"
                  % tuple(np.percentile(ar, [10, 50, 90]).tolist() + [ar.max()]))
            print("  参考板 dz(mm)   p10/50/90/max = %.0f / %.0f / %.0f / %.0f"
                  % tuple(np.percentile(dz, [10, 50, 90]).tolist() + [dz.max()]))
        if cand:
            ar = np.array([p["area"] / 1e6 for p in cand])
            print("  候选板面积(m²) p10/50/90/max = %.1f / %.1f / %.1f / %.1f"
                  % tuple(np.percentile(ar, [10, 50, 90]).tolist() + [ar.max()]))


if __name__ == "__main__":
    main()
