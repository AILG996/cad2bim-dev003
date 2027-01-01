# -*- coding: utf-8 -*-
"""R83 · 把"漏建的外墙"从世界坐标反查回 DXF, 看那些线到底在哪个图层、被哪道判据丢掉。

R82 的栅格图已经给出非常干净的模式: **内部隔墙几乎全白(对上), 建筑最外圈一整圈是红的(漏建)**;
且"多建"只有 0.2% -> 我方建的墙位置都对, 问题是**外墙这一整类没建出来**。
本脚本做反查: 取参考墙点云里"我方 100mm 内没有对应点"的那些点(漏建点),
用 frames.json 的 transform_2d 做**逆映射**回到 DXF 图面坐标, 再列出该处附近所有实体的图层与类型,
并标注它们是否被 `_is_wall_layer` 认可 -> 直接得到"该补哪个图层白名单"或"哪道几何判据杀了它"。
只读诊断, 不改生产代码。
用法: python tools/_wall_reverse.py [case]
"""
import json
import os
import sys

import numpy as np
import ezdxf
import ifcopenshell
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
import cad2bim_eval as EV  # noqa: E402
from cad2bim.elements.wall_detector import _is_wall_layer  # noqa: E402

CASE = sys.argv[1] if len(sys.argv) > 1 else "001"
TOL = 100.0


def inv(mat):
    a = np.asarray(mat, dtype=float)
    return np.linalg.inv(a)


def main():
    art = os.path.join(ROOT, "artifacts", "sample_v2", CASE)
    R = EV.collect_union(ifcopenshell.open(
        os.path.join(ROOT, "data", "sample", CASE, "reference.ifc"))).get("wall")
    C = EV.collect_union(ifcopenshell.open(
        os.path.join(art, CASE + ".ifc"))).get("wall")
    if R is None or C is None:
        print("缺 wall 点云")
        return 1
    ct = cKDTree(C)
    d = ct.query(R, k=1)[0]
    miss = R[d > TOL]
    print("参考墙点=%d  其中我方 %0.0fmm 内无对应(漏建点)=%d (%.1f%%)"
          % (len(R), TOL, len(miss), 100 * len(miss) / len(R)))
    if not len(miss):
        return 0
    # 漏建点聚类成若干代表点(每 1500mm 网格取一个)
    key = np.floor(miss[:, :2] / 1500.0).astype(int)
    uniq, idx = np.unique(key, axis=0, return_index=True)
    reps = miss[np.sort(idx)][:400]
    print("聚成 %d 个代表点" % len(reps))

    doc = ezdxf.readfile(os.path.join(ROOT, "data", "sample", CASE, "input", "architecture.dxf"))
    frames = json.load(open(os.path.join(art, "frames.json"), encoding="utf-8"))
    fl = frames if isinstance(frames, list) else (frames.get("frames") or list(frames.values()))
    print("frames 条目=%d" % len(fl))

    # 收集 DXF 图面实体(带中点)
    ents = []
    for blk in doc.blocks:
        for e in blk:
            try:
                lay, et = e.dxf.layer, e.dxftype()
            except Exception:  # noqa: BLE001
                continue
            pts = []
            if et == "LINE":
                pts = [(e.dxf.start.x, e.dxf.start.y, e.dxf.end.x, e.dxf.end.y)]
            elif et == "LWPOLYLINE":
                p = [(float(q[0]), float(q[1])) for q in e.get_points("xy")]
                pts = [(p[i][0], p[i][1], p[i + 1][0], p[i + 1][1]) for i in range(len(p) - 1)]
            else:
                continue
            for a in pts:
                ents.append(((a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0, lay, et,
                             float(np.hypot(a[2] - a[0], a[3] - a[1]))))
    if not ents:
        print("没取到 DXF 线段")
        return 1
    ex = np.array([[p[0], p[1]] for p in ents])
    tree = cKDTree(ex)

    hits = {}
    matched = 0
    for f in fl:
        mat = f.get("transform_2d")
        if mat is None:
            continue
        try:
            A = inv(mat)
        except Exception:  # noqa: BLE001
            continue
        P = np.hstack([reps[:, :2], np.ones((len(reps), 1))])
        loc = (A @ P.T).T[:, :2]
        dd, ii = tree.query(loc, k=1)
        for dist, j in zip(dd, ii):
            if dist <= 400.0:
                lay, et, L = ents[j][2], ents[j][3], ents[j][4]
                hits.setdefault(lay, [0, 0, et, []])
                hits[lay][0] += 1
                hits[lay][3].append(round(L))
                if _is_wall_layer(lay):
                    hits[lay][1] += 1
                matched += 1
    print("\n漏建点附近命中的 DXF 图层(按命中数): 图层 / 命中 / 其中被 _is_wall_layer 认可 / 长度中位")
    for lay, (n, ok, et, Ls) in sorted(hits.items(), key=lambda x: -x[1][0])[:18]:
        med = int(np.median(Ls)) if Ls else 0
        print("   %-40r n=%-5d wall_ok=%-5d type=%-11s len中位=%6d"
              % (lay, n, ok, et, med))
    print("\n漏建代表点中, 能在任一视图坐标系里找到 400mm 内 DXF 线段的比例: %d/%d"
          % (matched, len(reps) * max(1, len(fl))))


if __name__ == "__main__":
    main()
