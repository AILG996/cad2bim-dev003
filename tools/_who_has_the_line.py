# -*- coding: utf-8 -*-
"""R92 · 外圈漏建的那 42%「墙层无线」位置, 图面上到底有没有别的线能解释?

上一轮已定论(见 docs/决策日志.md R84-R90):
  - wall 失分不是配对/去重参数问题: 按官方"允许节点交接"实施正交豁免后, 001/002/003 三题 A/B
    全在噪声级(38.96→38.95 / 33.70→33.69 / 29.33→29.33), 已回退;
  - 也不是可整体校正的系统偏差: _subpix.py 逐类 ±100mm 三轴搜索, 最大增益仅 +0.029 且各轴方向互斥;
  - 剩下的大头: `tools/_edge_class.py` 测得 **001 外圈漏建点有 42% 在 600mm 内一条墙层线都没有**,
    而 R83 反查显示这些位置附近存在 `看线`(可见轮廓线, 中位 424mm) 与 `0A-S-WALL-STONE`(剖面填充)。
本脚本判定"非墙层线能否解释这些漏建": 对每个外圈无墙层线的漏建点, 在 600mm 内找**任意图层**线段,
要求它 ① 长度 >=500mm ② 与该点最近参考墙点方向近于平行(<=5°) ③ 距该点 <=250mm。
三条同时满足才算"图面确有可当墙轮廓的证据"。
  比例高 => 外墙轮廓画在非墙层, 下一刀设计"外圈轮廓补墙"通道(带闭合/平行约束);
  比例低 => 参考的外墙在给定 DXF 里根本没有对应线(可能来自构件表/说明/三维体), 那 wall 的这块
            分数在现有输入下**取不到**, 应停止在此投入。
只读诊断, 不改生产代码。
用法: python tools/_who_has_the_line.py [case ...]
"""
import json
import math
import os
import sys

import ezdxf
import numpy as np
import ifcopenshell
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
import cad2bim_eval as EV  # noqa: E402
from cad2bim.elements.wall_detector import _is_wall_layer  # noqa: E402

RADIUS = 600.0
MIN_LEN = 500.0
MAX_OFF = 250.0
ANG_TOL = 5.0


def run(case):
    art = os.path.join(ROOT, "artifacts", "sample_v2", case)
    rif = os.path.join(ROOT, "data", "sample", case, "reference.ifc")
    cif = os.path.join(art, case + ".ifc")
    dxfp = os.path.join(ROOT, "data", "sample", case, "input", "architecture.dxf")
    if not all(os.path.exists(p) for p in (rif, cif, dxfp)):
        print("skip", case)
        return
    R = EV.collect_union(ifcopenshell.open(rif)).get("wall")
    C = EV.collect_union(ifcopenshell.open(cif)).get("wall")
    if R is None or C is None:
        print("skip", case, "无墙点云")
        return
    dd = cKDTree(C).query(R, k=1)[0]
    miss = R[dd > 100.0]
    lo, hi = R[:, :2].min(0), R[:, :2].max(0)
    e = 800.0
    A = miss[((miss[:, 0] < lo[0] + e) | (miss[:, 0] > hi[0] - e)
              | (miss[:, 1] < lo[1] + e) | (miss[:, 1] > hi[1] - e))]
    if not len(A):
        print("skip", case, "外圈无漏建点")
        return

    doc = ezdxf.readfile(dxfp)
    frames = json.load(open(os.path.join(art, "frames.json"), encoding="utf-8"))
    if isinstance(frames, dict):
        frames = frames.get("frames") or list(frames.values())

    segs = []          # (mid_x, mid_y, ang_deg, len, layer, is_wall)
    for f in frames:
        if not isinstance(f, dict) or f.get("transform_2d") is None:
            continue
        mat = np.asarray(f["transform_2d"], dtype=float)
        for ent in doc.modelspace():
            try:
                lay, et = ent.dxf.layer, ent.dxftype()
            except Exception:  # noqa: BLE001
                continue
            raw = []
            if et == "LINE":
                s, t = ent.dxf.start, ent.dxf.end
                raw = [((float(s.x), float(s.y)), (float(t.x), float(t.y)))]
            elif et == "LWPOLYLINE":
                p = [(float(q[0]), float(q[1])) for q in ent.get_points("xy")]
                raw = list(zip(p, p[1:]))
            else:
                continue
            for pa, pb in raw:
                M = np.array([[pa[0], pa[1], 1], [pb[0], pb[1], 1]]) @ mat.T
                a, b = M[0][:2], M[1][:2]
                L = float(np.hypot(b[0] - a[0], b[1] - a[1]))
                if L < MIN_LEN:
                    continue
                ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 180.0
                segs.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, ang, L, lay,
                             bool(_is_wall_layer(lay))))
    if not segs:
        print("skip", case, "图面无线段")
        return
    mids = np.array([[s[0], s[1]] for s in segs])
    st = cKDTree(mids)
    print("\n########## %s 外圈漏建点 %d 个 (图面 >=500mm 线段 %d 条) ##########"
          % (case, len(A), len(segs)))

    sel = A[::max(1, len(A) // 4000)][:200]
    explained = 0
    by_layer = {}
    no_any = 0
    for p in sel:
        idx = st.query_ball_point(p[:2], r=RADIUS)
        if not idx:
            no_any += 1
            continue
        # 该点处参考墙的局部走向: 取 400mm 内参考墙点做 PCA
        near = R[(np.abs(R[:, 0] - p[0]) < 400) & (np.abs(R[:, 1] - p[1]) < 400)]
        if len(near) < 3:
            continue
        v = near[:, :2] - near[:, :2].mean(0)
        cov = np.cov(v.T)
        wvec, wmat = np.linalg.eigh(cov)
        wall_ang = math.degrees(math.atan2(wmat[1, 1], wmat[0, 1])) % 180.0
        ok = None
        for i in idx:
            s = segs[i]
            da = abs(s[2] - wall_ang) % 180.0
            da = min(da, 180.0 - da)
            if da > ANG_TOL:
                continue
            dist = math.hypot(s[0] - p[0], s[1] - p[1])
            if dist > MAX_OFF:
                continue
            ok = s
            break
        if ok:
            explained += 1
            k = ok[4]
            by_layer[k] = by_layer.get(k, 0) + 1
            by_layer[k + "|墙层?"] = 1 if ok[5] else 0
    n = len(sel)
    print("  能被图面线段解释(平行<=5°、垂距<=250mm、长>=500mm): %d/%d = %.0f%%"
          % (explained, n, 100 * explained / max(1, n)))
    print("  600mm 内连一条 >=500mm 线段都没有: %d/%d = %.0f%%" % (no_any, n, 100 * no_any / max(1, n)))
    lay = {k: v for k, v in by_layer.items() if "|" not in k}
    print("  解释来源图层 Top:")
    for k, v in sorted(lay.items(), key=lambda x: -x[1])[:8]:
        print("     %-34r %d 件 (墙层=%s)" % (k[:34], v, by_layer.get(k + "|墙层?", 0)))


if __name__ == "__main__":
    for c in (sys.argv[1:] or ["001", "003", "004"]):
        run(c)
