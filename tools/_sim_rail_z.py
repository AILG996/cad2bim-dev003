# -*- coding: utf-8 -*-
"""R250 · 动手前先模拟: 若把楼梯栏杆的顶标高抬到"本层楼梯间最高梯段顶 + 900",
   005/003 的 railing 中心距与 partwise/union 到底能改善多少? 值不值得改生成结构?

R248 定的根因: 参考的楼梯栏杆是"沿楼梯间整段高度"的长栏板
  005 参考 (150,5100)x4 高 4950 / (7950,12300)x4 高 4350;  003 参考 dz=4747
  而候选 RL-F1-ST01-IN 只到 z 3000(高 2825), 003 候选 dz=1973
=> 中心距 p50 因此高达 2033mm(005) / 988mm(003), partwise 归零。

但改这个要动楼梯栏杆的生成结构(把每跑一根改成整段一根, 或抬高 z_high),
风险不小。所以先做**离线模拟**: 直接把候选 railing 件的 z_top 抬到
  min(本层标高 + 层高, 现 z_top + 抬升量)  以及  参考风格的"层顶 + 900"
两种口径下, 重新量中心距 p50 与 union 覆盖, 看收益量级。
若收益显著(中心距进 500mm 内)才值得改结构; 否则说明还有别的错。
只读模拟, 不改生产代码、不改产物文件。
"""
import os
import sys

import ifcopenshell
import numpy as np
from ifcopenshell import geom
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "src"))
import cad2bim_eval as EV  # noqa: E402
import cad_partwise_eval as PW  # noqa: E402

ST = geom.settings()
ST.set(ST.USE_WORLD_COORDS, True)


def boxes(path, cat="railing"):
    o = []
    for e in ifcopenshell.open(path):
        if EV.CAT_MAP.get(e.is_a()) != cat:
            continue
        try:
            V = np.asarray(geom.create_shape(ST, e).geometry.verts, dtype=float).reshape(-1, 3) * 1000.0
        except Exception:  # noqa: BLE001
            continue
        if not len(V):
            continue
        lo, hi = V.min(0), V.max(0)
        o.append({"lo": lo, "hi": hi, "c": (lo + hi) / 2.0, "d": hi - lo, "V": V})
    return o


def nearest_stats(refs, cands):
    if not refs or not cands:
        return None
    rc = np.array([r["c"] for r in refs])
    t = cKDTree(rc)
    cc = np.array([c["c"] for c in cands])
    d = t.query(cc, k=1)[0]
    return float(np.percentile(d, 10)), float(np.median(d)), float(np.percentile(d, 90))


for case in (sys.argv[1:] or ["005", "003"]):
    rp = os.path.join(ROOT, "data", "sample", case, "reference.ifc")
    cp = os.path.join(ROOT, "artifacts", "sample_v2", case, case + ".ifc")
    ev = os.path.join(ROOT, "artifacts", "sample_v2", case, "elevations.json")
    import json
    evs = json.load(open(ev, encoding="utf-8"))
    elev = {e["storey_id"]: e.get("elevation_mm") for e in evs if isinstance(e, dict)}
    zs = sorted(v for v in elev.values() if v is not None)

    R = boxes(rp)
    C0 = boxes(cp)
    print("\n########## %s  参考 railing %d 件 / 候选 %d 件 ##########" % (case, len(R), len(C0)))
    base = nearest_stats(R, C0)
    print("   现状      中心距 p10/50/90 = %.0f / %.0f / %.0f mm" % base if base else "   现状 无")

    # 模拟: 把每件候选栏杆的 z 顶抬到"其所在层之上再一层的 +900"口径
    for tag, mode in (("抬到 层顶+900", "next"), ("抬到 本层+层高", "floor")):
        C1 = []
        for c in C0:
            lo, hi = c["lo"].copy(), c["hi"].copy()
            z0 = float(lo[2])
            # 找它属于哪层: 取 <= z0 的最近层标高
            below = [v for v in zs if v <= z0 + 1.0] or [zs[0]]
            b = max(below)
            idx = zs.index(b)
            nxt = zs[idx + 1] + 900.0 if mode == "next" and idx + 1 < len(zs) else (
                zs[idx + 1] if idx + 1 < len(zs) else zs[-1])
            if nxt > hi[2]:
                hi[2] = nxt
            C1.append({"lo": lo, "hi": hi, "c": (lo + hi) / 2.0, "d": hi - lo, "V": None})
        st = nearest_stats(R, C1)
        print("   %s  中心距 p10/50/90 = %.0f / %.0f / %.0f mm  %s"
              % (tag, st[0], st[1], st[2],
                 "** 进 500mm 阈值内 **" if st[1] <= 500 else "（仍超阈值）"))

    # union 覆盖对照(现状 vs 抬升后的近似: 用件级包围盒体积扩张模拟点云增量太粗, 这里只报中心距)
    print("   注: 中心距是 partwise 的第一道闸(阈值 500mm), 进不了 500 就不可能得分")
