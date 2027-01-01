# -*- coding: utf-8 -*-
"""R142 · 用几何而不是 handle 来量"框内栏杆线有多少真的变成了构件"。

为什么换方法: R141 想用 provenance.handles 反查证据使用率, 先后两次都得到"覆盖 0.0m / 交集 0"。
  核查后确认: 候选 railing 记录的 handle 是**父 INSERT 的句柄**
  (`dxf_utils._resolve_virtual_handle` 会回退到 source_block_reference / insert_path,
   见 dxf_utils.py:329-346), 与图面 LINE/LWPOLYLINE 实体自己的句柄**不在同一域**,
  所以"0.0%"是**度量方法失效**, 不是"证据一条没用"。已作废该指标。
改用纯几何对照: 把框内栏杆线按视图 transform 变到全局坐标, 逐条问
  "这条线的中点附近 300mm 内, 有没有候选 railing 件的轮廓?"
  覆盖率高 -> 证据基本都用上了, 003 的低分是**竖向/宽度形态**问题(参考是成片栏板, 我们是细段);
  覆盖率低 -> 证据进来后确实被丢弃, 该去插桩 detect_railings_in_view 的过滤链。
只读诊断。
用法: python tools/_rail_geom.py [case ...]
"""
import json
import math
import os
import sys

import ezdxf
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
from cad2bim.elements.stair_railing_detector import _is_railing_layer  # noqa: E402
from cad2bim.geo.grid_aligner import apply_transform_2d  # noqa: E402

TOL = 300.0


def run(case):
    art = os.path.join(ROOT, "artifacts", "sample_v2", case)
    dxfp = os.path.join(ROOT, "data", "sample", case, "input", "architecture.dxf")
    pp = os.path.join(art, "parts_v01.json")
    if not (os.path.exists(dxfp) and os.path.exists(pp)):
        print("skip", case)
        return
    doc = ezdxf.readfile(dxfp)
    views = json.load(open(os.path.join(art, "views.json"), encoding="utf-8"))
    views = views if isinstance(views, list) else views.get("views", [])
    frames = json.load(open(os.path.join(art, "frames.json"), encoding="utf-8"))
    if isinstance(frames, dict):
        frames = frames.get("frames") or list(frames.values())
    fmap = {f.get("view_id"): f for f in frames if isinstance(f, dict)}

    d = json.load(open(pp, encoding="utf-8"))
    els = d.get("elements", []) if isinstance(d, dict) else d
    pts, dims = [], []
    for e in els:
        if not isinstance(e, dict) or e.get("category") != "railing":
            continue
        prof = e.get("profile_mm")
        if not prof or len(prof) < 3:
            continue
        try:
            p = Polygon(prof)
        except Exception:  # noqa: BLE001
            continue
        if p.is_empty or not p.is_valid:
            continue
        c = p.centroid
        pts.append((c.x, c.y))
        b = p.bounds
        dims.append((b[2] - b[0], b[3] - b[1], float(e.get("z_top_mm") or 0) - float(e.get("z_bottom_mm") or 0)))
    if not pts:
        print("\n%s: 候选无 railing 轮廓" % case)
        return
    P = np.array(pts)
    tree = cKDTree(P)
    D = np.array(dims)

    segs = []
    for e in doc.modelspace():
        try:
            if not _is_railing_layer(e.dxf.layer):
                continue
        except Exception:  # noqa: BLE001
            continue
        et = e.dxftype()
        raw = []
        if et == "LINE":
            s, t = e.dxf.start, e.dxf.end
            raw = [((float(s.x), float(s.y)), (float(t.x), float(t.y)))]
        elif et == "LWPOLYLINE":
            p = [(float(q[0]), float(q[1])) for q in e.get_points("xy")]
            raw = list(zip(p, p[1:]))
        for pa, pb in raw:
            mx, my = (pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2
            for v in views:
                bb = v.get("bbox_mm")
                if not bb or not (bb[0] <= mx <= bb[2] and bb[1] <= my <= bb[3]):
                    continue
                fr = fmap.get(v.get("view_id"))
                if not fr or fr.get("transform_2d") is None:
                    continue
                ga, gb = apply_transform_2d(pa, fr["transform_2d"]), apply_transform_2d(pb, fr["transform_2d"])
                L = math.hypot(gb[0] - ga[0], gb[1] - ga[1])
                if L <= 1.0:
                    continue
                segs.append(((ga[0] + gb[0]) / 2, (ga[1] + gb[1]) / 2, L, v.get("view_id")))
                break

    print("\n########## %s ##########" % case)
    print("候选 railing %d 件; 件尺寸 dx p50=%.0f dy p50=%.0f dz p50=%.0f"
          % (len(P), np.percentile(D[:, 0], 50), np.percentile(D[:, 1], 50), np.percentile(D[:, 2], 50)))
    if not segs:
        print("框内可变换的栏杆线 = 0 段 (视图无 frame 或线全在框外)")
        return
    M = np.array([[s[0], s[1]] for s in segs])
    dd = tree.query(M, k=1)[0]
    hit = dd <= TOL
    L = np.array([s[2] for s in segs])
    print("框内栏杆线 %d 段 / %.1f m" % (len(segs), L.sum() / 1000))
    print("其中 %d 段 (%.0f%%) / %.1f m (%.0f%%) 在候选 railing 件 300mm 内"
          % (hit.sum(), 100 * hit.mean(), L[hit].sum() / 1000, 100 * L[hit].sum() / L.sum()))
    per = {}
    for s, h in zip(segs, hit):
        r = per.setdefault(s[3], [0, 0, 0.0, 0.0])
        r[0] += 1
        r[1] += int(h)
        r[2] += s[2]
        r[3] += s[2] if h else 0.0
    for vid, (n, k, lt, lk) in sorted(per.items(), key=lambda x: -x[1][2]):
        print("   %-8s 段 %3d 命中 %3d (%3.0f%%) | 长度 %6.1f m 命中 %6.1f m (%3.0f%%)"
              % (vid, n, k, 100 * k / max(1, n), lt / 1000, lk / 1000, 100 * lk / max(1.0, lt)))


if __name__ == "__main__":
    for c in (sys.argv[1:] or ["003", "005", "001"]):
        run(c)
