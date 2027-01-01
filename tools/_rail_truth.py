# -*- coding: utf-8 -*-
"""R149 · 一锤定音: 通道 A 那些"过了长度门槛"的栏杆线, 到底离参考 railing 有多远?

背景: R145 内部插桩证明 003 通道 A 的 179 段被 tight_wall_env 挡掉, 产出 0 件。
      R147 加豁免后件数 50->126 但 union 反而 0.0812->0.0722 => 放进来的是误建。
      两边都对, 说明中间缺一环: 那些线**是不是**参考栏杆的建模证据?
判据(只测这个, 不复算包络, 避免重蹈 R136 坐标系假数字):
  取 iter_filtered_entities + 视图 bbox + 长度门槛(>=min_len, <=10000) 后的线段,
  量其中点到**参考 IfcRailing 点云**的最近距离:
    中位 <=500mm  -> 线是对的, 错在建出来的形态(参考是成片栏板, 我们建细段) => 该修拉伸宽度/厚度;
    中位 >=3000mm -> 这些线不是栏杆建模证据, 通道 A 在 sample 上就该产出 0 => 低分要另找根因;
    中间         -> 部分可用, 需要再加一条区分判据(如是否贴外圈墙), 本轮不下结论。
只读诊断, 不改生产代码。
用法: python tools/_rail_truth.py [case ...]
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
from cad2bim.elements.stair_railing_detector import _is_railing_layer  # noqa: E402
from cad2bim.views.dxf_utils import iter_filtered_entities  # noqa: E402
from cad2bim.geo.grid_aligner import apply_transform_2d  # noqa: E402
from shapely.geometry import LineString  # noqa: E402


def run(case):
    art = os.path.join(ROOT, "artifacts", "sample_v2", case)
    dxfp = os.path.join(ROOT, "data", "sample", case, "input", "architecture.dxf")
    rif = os.path.join(ROOT, "data", "sample", case, "reference.ifc")
    if not (os.path.exists(dxfp) and os.path.exists(rif)):
        print("skip", case)
        return
    doc = ezdxf.readfile(dxfp)
    views = json.load(open(os.path.join(art, "views.json"), encoding="utf-8"))
    views = views if isinstance(views, list) else views.get("views", [])
    frames = json.load(open(os.path.join(art, "frames.json"), encoding="utf-8"))
    if isinstance(frames, dict):
        frames = frames.get("frames") or list(frames.values())
    fmap = {f.get("view_id"): f for f in frames if isinstance(f, dict)}

    R = EV.collect_union(ifcopenshell.open(rif))
    rail = R.get("railing")
    if rail is None or not len(rail):
        print("%s 参考无 railing 点云" % case)
        return
    rt = cKDTree(rail[:, :2])   # 只比水平位置(栏杆是竖向构件, 标高由视图本身决定)
    # 参考 railing 件级中心(用于对照"整件"距离)
    import cad_partwise_eval as PW
    pb = PW.part_boxes(ifcopenshell.open(rif)).get("railing", [])
    pc = np.array([p[0][:2] for p in pb]) if pb else None
    pt = cKDTree(pc) if pb is not None and len(pc) else None

    segs = []
    for ent in iter_filtered_entities(doc, _is_railing_layer, max_depth=2, min_hits=1):
        et = ent.dxftype()
        raw = []
        if et == "LINE":
            s, t = ent.dxf.start, ent.dxf.end
            raw = [((float(s.x), float(s.y)), (float(t.x), float(t.y)))]
        elif et == "LWPOLYLINE":
            p = [(float(q[0]), float(q[1])) for q in ent.get_points("xy")]
            raw = list(zip(p, p[1:]))
        else:
            continue
        for pa, pb2 in raw:
            mx, my = (pa[0] + pb2[0]) / 2, (pa[1] + pb2[1]) / 2
            for v in views:
                bb = v.get("bbox_mm")
                if not bb or not (bb[0] <= mx <= bb[2] and bb[1] <= my <= bb[3]):
                    continue
                fr = fmap.get(v.get("view_id"))
                if not fr or fr.get("transform_2d") is None:
                    continue
                ga, gb = apply_transform_2d(pa, fr["transform_2d"]), apply_transform_2d(pb2, fr["transform_2d"])
                ln = math.hypot(gb[0] - ga[0], gb[1] - ga[1])
                if ln < 300.0 or ln > 10000.0:
                    continue
                segs.append(((ga[0] + gb[0]) / 2, (ga[1] + gb[1]) / 2, ln))
                break

    print("\n########## %s ##########" % case)
    print("参考 railing: 点云 %d 点 / 件数 %d" % (len(rail), len(pb) if pb else 0))
    if not segs:
        print("过了长度门槛的栏杆线 = 0 段  -> 通道 A 无输入, 与包络无关")
        return
    M = np.array([[s[0], s[1]] for s in segs])
    L = np.array([s[2] for s in segs])
    d = rt.query(M, k=1)[0]
    print("过了长度门槛的栏杆线: %d 段 / %.1f m" % (len(segs), L.sum() / 1000))
    print("  到最近参考 railing **点云** 的距离 p10/50/90 = %.0f / %.0f / %.0f mm"
          % (np.percentile(d, 10), np.percentile(d, 50), np.percentile(d, 90)))
    for th in (300, 500, 1000, 3000):
        print("     <=%5d mm: %4d 段 (%.0f%%)" % (th, (d <= th).sum(), 100 * (d <= th).mean()))
    if pt is not None:
        d2 = pt.query(M, k=1)[0]
        print("  到最近参考 railing **件中心** 的距离 p10/50/90 = %.0f / %.0f / %.0f mm"
              % (np.percentile(d2, 10), np.percentile(d2, 50), np.percentile(d2, 90)))
    near = d <= 500.0
    print("  判读: 近距(<=500mm)段占 %.0f%%, 其长度中位 %.0f mm; 远距段长度中位 %.0f mm"
          % (100 * near.mean(), np.median(L[near]) if near.any() else -1,
             np.median(L[~near]) if (~near).any() else -1))


if __name__ == "__main__":
    for c in (sys.argv[1:] or ["003", "001", "005"]):
        run(c)
