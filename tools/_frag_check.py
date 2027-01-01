# -*- coding: utf-8 -*-
"""R151 · 验证 R150 对 005 的猜测: 1254 段栏杆线是不是"被拆碎所以过不了 min_len"?

R150 实测: 005 有 1254 段栏杆线, 但"过了长度门槛(>=300mm)"的是 **0 段** -> 通道 A 零输入。
猜测: 同一根扶手在 CAD 里被画成一串小段, 而 `_merge_double_line_railing_segs`(共线合并)
      在长度门槛**之后**才跑, 于是每段都先被 min_len 挡掉, 合并永远没机会。
本脚本只回答两件事, 不猜结论:
  Q1 005 栏杆线的长度分布(是否普遍 <300mm);
  Q2 这些短线里, 有多少存在"同图层、同方向(<=2°)、法向对齐(<=50mm)、端点间隙<=600mm"的近邻
     —— 即**合并后能否跨过 300mm 门槛**。
若 Q1 普遍短 且 Q2 比例高 -> 顺序假设成立, 值得把合并挪到门槛前(或让门槛作用于合并后长度);
若 Q1 其实不短 -> 说明 0 段是别的原因(bbox/图层/变换), 顺序假设作废, 不动代码。
只读诊断。
"""
import json
import math
import os
import sys

import ezdxf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from cad2bim.elements.stair_railing_detector import _is_railing_layer  # noqa: E402
from cad2bim.views.dxf_utils import iter_filtered_entities  # noqa: E402


def run(case):
    dxfp = os.path.join(ROOT, "data", "sample", case, "input", "architecture.dxf")
    if not os.path.exists(dxfp):
        print("skip", case)
        return
    doc = ezdxf.readfile(dxfp)
    segs = []
    for ent in iter_filtered_entities(doc, _is_railing_layer, max_depth=2, min_hits=1):
        try:
            lay = ent.dxf.layer
        except Exception:  # noqa: BLE001
            continue
        et = ent.dxftype()
        raw = []
        if et == "LINE":
            s, t = ent.dxf.start, ent.dxf.end
            raw = [((float(s.x), float(s.y)), (float(t.x), float(t.y)))]
        elif et == "LWPOLYLINE":
            p = [(float(q[0]), float(q[1])) for q in ent.get_points("xy")]
            raw = list(zip(p, p[1:]))
        for a, b in raw:
            L = math.hypot(b[0] - a[0], b[1] - a[1])
            if L <= 0.5:
                continue
            ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 180.0
            segs.append((lay, a, b, L, ang))
    L = np.array([s[3] for s in segs])
    print("\n########## %s ##########" % case)
    print("Q1 栏杆线 %d 段; 长度 p10/25/50/75/90/max = %s / %.0f mm"
          % (len(L), " / ".join("%.0f" % v for v in np.percentile(L, [10, 25, 50, 75, 90])), L.max()))
    for th in (100, 300, 1000, 1500):
        print("     >= %4d mm: %5d 段 (%.1f%%)" % (th, (L >= th).sum(), 100 * (L >= th).mean()))

    # Q2: 可合并近邻(同图层 + 同向<=2° + 法向<=50mm + 端点间隙<=600mm)
    P = np.array([((s[1][0] + s[2][0]) / 2, (s[1][1] + s[2][1]) / 2) for s in segs])
    from scipy.spatial import cKDTree
    tree = cKDTree(P)
    short = np.where(L < 300.0)[0]
    mergeable = 0
    gain = []
    for i in short:
        lay_i, a_i, b_i, L_i, ang_i = segs[i]
        ux, uy = (b_i[0] - a_i[0]) / L_i, (b_i[1] - a_i[1]) / L_i
        nx, ny = -uy, ux
        tot = L_i
        for j in tree.query_ball_point(P[i], r=1200.0):
            if j == i:
                continue
            lay_j, a_j, b_j, L_j, ang_j = segs[j]
            if lay_j != lay_i:
                continue
            da = abs(ang_i - ang_j) % 180.0
            da = min(da, 180.0 - da)
            if da > 2.0:
                continue
            off = abs((a_j[0] - a_i[0]) * nx + (a_j[1] - a_i[1]) * ny)
            if off > 50.0:
                continue
            s1 = (a_i[0] - a_i[0]) * ux + (a_i[1] - a_i[1]) * uy
            e1 = (b_i[0] - a_i[0]) * ux + (b_i[1] - a_i[1]) * uy
            s2 = (a_j[0] - a_i[0]) * ux + (a_j[1] - a_i[1]) * uy
            e2 = (b_j[0] - a_i[0]) * ux + (b_j[1] - a_i[1]) * uy
            gap = max(min(s1, e1) - max(s2, e2), min(s2, e2) - max(s1, e1))
            if gap <= 600.0:
                tot += L_j
        if tot >= 300.0:
            mergeable += 1
            gain.append(tot)
    print("Q2 短于 300mm 的段共 %d; 其中存在'同层同向可合并近邻'且合并后 >=300mm 的: %d (%.0f%%)"
          % (len(short), mergeable, 100 * mergeable / max(1, len(short))))
    if gain:
        G = np.array(gain)
        print("     合并后长度 p50/90/max = %.0f / %.0f / %.0f mm"
              % (np.percentile(G, 50), np.percentile(G, 90), G.max()))
        print("     合并后 >=1500mm 的: %d 段" % int((G >= 1500).sum()))


if __name__ == "__main__":
    for c in (sys.argv[1:] or ["005", "003", "001"]):
        run(c)
