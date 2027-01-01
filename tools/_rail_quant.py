# -*- coding: utf-8 -*-
"""R136 · 003 railing 漏建 87.7% 的取证: 图面有多少栏杆线, 检测器又放行了多少。

上一轮已定性(纯漏建, 多建 0.0%, 参考是成片栏板 0.65~21.76 m2, 候选只有 0.01~0.11 m2 小段)。
本轮要回答三个问题, 决定改哪一处:
  Q1 图面被 `_is_railing_layer` 认可的线段, 在各视图框内总长多少? (证据总量)
  Q2 走 `detect_railings_in_view` 后 accepted 多少件/多少长? (检测器放行率)
  Q3 两道尚未排除的过滤各吃掉多少:
       a) `tight_wall_env.contains(mid_pt)` 包络内含判定 (stair_railing_detector.py:1299)
       b) `wall_union` 重叠 >50% 丢弃 (L1327-1330)
       c) `kept_polys` buffer 重叠 >0.55 去重 (L1331-1333)
     若 a 是大头 -> 栏杆被"必须贴墙"这条限制卡死(阳台临空栏板本就不与墙重叠);
     若 Q1 本身就小 -> 图面证据在别的图层, 该扩白名单。
只读诊断, 不改生产代码。
用法: python tools/_rail_quant.py [case ...]
"""
import json
import math
import os
import sys

import ezdxf
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

from cad2bim.elements.stair_railing_detector import _is_railing_layer  # noqa: E402
from cad2bim.geo.grid_aligner import apply_transform_2d  # noqa: E402


def run(case):
    art = os.path.join(ROOT, "artifacts", "sample_v2", case)
    dxfp = os.path.join(ROOT, "data", "sample", case, "input", "architecture.dxf")
    if not os.path.exists(dxfp):
        print("skip", case)
        return
    doc = ezdxf.readfile(dxfp)
    views = json.load(open(os.path.join(art, "views.json"), encoding="utf-8"))
    views = views if isinstance(views, list) else views.get("views", [])
    frames = json.load(open(os.path.join(art, "frames.json"), encoding="utf-8"))
    if isinstance(frames, dict):
        frames = frames.get("frames") or list(frames.values())
    fmap = {f.get("view_id"): f for f in frames if isinstance(f, dict)}

    # 候选墙多边形(用于复算包络与重叠)
    parts = json.load(open(os.path.join(art, "parts_v01.json"), encoding="utf-8"))
    wall_polys = []
    for it in parts.get("elements", []):
        if isinstance(it, dict) and it.get("category") == "wall" and it.get("profile_mm"):
            try:
                p = Polygon(it["profile_mm"])
                if p.is_valid and p.area > 0:
                    wall_polys.append(p)
            except Exception:  # noqa: BLE001
                pass
    wall_union = unary_union(wall_polys) if wall_polys else None
    env = None
    if wall_polys:
        try:
            bufs = unary_union([p.buffer(300.0, join_style=2) for p in wall_polys])
            if bufs.geom_type == "MultiPolygon":
                env = Polygon(max(bufs.geoms, key=lambda g: g.area).exterior)
            elif not bufs.is_empty:
                env = Polygon(bufs.exterior)
        except Exception:  # noqa: BLE001
            env = None

    print("\n########## %s  候选墙 %d 件, 包络面积 %.0f m² ##########"
          % (case, len(wall_polys), (env.area / 1e6) if env else -1))

    tot = {"layer_segs": 0, "layer_len": 0.0, "in_bbox": 0, "in_bbox_len": 0.0,
           "in_env": 0, "in_env_len": 0.0, "ov_wall": 0, "ov_wall_len": 0.0, "kept": 0, "kept_len": 0.0}
    per_layer = {}
    for e in doc.modelspace():
        try:
            lay = e.dxf.layer
        except Exception:  # noqa: BLE001
            continue
        if not _is_railing_layer(lay):
            continue
        et = e.dxftype()
        raw = []
        if et == "LINE":
            s, t = e.dxf.start, e.dxf.end
            raw = [((float(s.x), float(s.y)), (float(t.x), float(t.y)))]
        elif et == "LWPOLYLINE":
            p = [(float(q[0]), float(q[1])) for q in e.get_points("xy")]
            raw = list(zip(p, p[1:]))
        else:
            continue
        r = per_layer.setdefault(lay, {"segs": 0, "len": 0.0, "in_bbox": 0})
        for pa, pb in raw:
            L = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
            if L <= 1.0:
                continue
            r["segs"] += 1
            r["len"] += L
            tot["layer_segs"] += 1
            tot["layer_len"] += L
            mx, my = (pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2
            hit = False
            for v in views:
                bb = v.get("bbox_mm")
                if not bb:
                    continue
                if not (bb[0] <= mx <= bb[2] and bb[1] <= my <= bb[3]):
                    continue
                fr = fmap.get(v.get("view_id"))
                if not fr or fr.get("transform_2d") is None:
                    continue
                hit = True
                tot["in_bbox"] += 1
                tot["in_bbox_len"] += L
                r["in_bbox"] += 1
                ga, gb = apply_transform_2d(pa, fr["transform_2d"]), apply_transform_2d(pb, fr["transform_2d"])
                if L < 300.0:
                    continue
                if env is not None and not env.contains(Point((ga[0] + gb[0]) / 2, (ga[1] + gb[1]) / 2)):
                    continue
                tot["in_env"] += 1
                tot["in_env_len"] += L
                ls = LineString([ga, gb]).buffer(25.0)
                if wall_union is not None and wall_union.intersects(ls):
                    try:
                        ov = wall_union.intersection(ls).area / ls.area if ls.area else 0.0
                    except Exception:  # noqa: BLE001
                        ov = 0.0
                    if ov > 0.50:
                        tot["ov_wall"] += 1
                        tot["ov_wall_len"] += L
                        continue
                tot["kept"] += 1
                tot["kept_len"] += L

    print("Q1 图面栏杆线: %d 段 / %.1f m" % (tot["layer_segs"], tot["layer_len"] / 1000))
    print("   其中落在某视图框内: %d 段 / %.1f m" % (tot["in_bbox"], tot["in_bbox_len"] / 1000))
    print("Q3a 被 tight_wall_env 包络排除: %d 段 / %.1f m"
          % (tot["in_bbox"] - tot["in_env"] - tot["ov_wall"], 0.0))
    print("Q3b 与墙重叠>50%% 丢弃: %d 段 / %.1f m" % (tot["ov_wall"], tot["ov_wall_len"] / 1000))
    print("Q3 最终可进入配对/建件的: %d 段 / %.1f m" % (tot["kept"], tot["kept_len"] / 1000))
    print("\n按图层:")
    for lay, v in sorted(per_layer.items(), key=lambda x: -x[1]["len"]):
        print("   %-40r 段=%-4d 长=%6.1f m  框内=%d" % (lay[:40], v["segs"], v["len"] / 1000, v["in_bbox"]))


if __name__ == "__main__":
    for c in (sys.argv[1:] or ["003", "005", "001"]):
        run(c)
