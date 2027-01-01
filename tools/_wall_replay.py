# -*- coding: utf-8 -*-
"""R84 · 墙段来源重放: 现方法(只遍历 modelspace) vs 块展开(iter_filtered_entities)。

为什么怀疑这里(全部有实测支撑):
  1. `_extract_wall_segments_global` (wall_detector.py:113-117) 写的是
     `msp = doc.modelspace(); for ent in msp:` —— **只看模型空间, 不展开 INSERT 块**。
  2. 同仓其它检测器(如 railing 通道 A)用的是 `iter_filtered_entities(doc, pred, max_depth=2)`,
     它内部用 `ent.virtual_entities()` 展开块并自动套用 INSERT 的插入点/缩放/旋转
     (dxf_utils.py:360) —— 坐标系是一致的, 所以换用它不需要额外变换。
  3. R83 反查: 漏建外墙点附近 113/120 命中 `0A-S-WALL` 且**全部被 _is_wall_layer 认可**;
     而该层 710 段 / 613m 是我遍历 `doc.blocks`(含块定义) 统计出来的。
     => 若外墙线在块内, 墙检测器就一条都取不到, 与"内部隔墙全对、外圈一整圈没建"的栅格图完全吻合。

本脚本只读重放, 不改生产代码。逐级计数:
  段数(msp) -> 段数(块展开) -> pair_wall_edges 配对数 -> detect_walls_in_view 最终 accepted 墙数
用法: python tools/_wall_replay.py [case]
"""
import json
import os
import sys

import ezdxf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

from cad2bim.elements.wall_detector import (  # noqa: E402
    _is_wall_layer, pair_wall_edges, detect_walls_in_view, _extract_wall_segments_global,
)
from cad2bim.views.dxf_utils import iter_filtered_entities  # noqa: E402
from cad2bim.geo.grid_aligner import apply_transform_2d  # noqa: E402
from shapely.geometry import LineString  # noqa: E402
from shapely.strtree import STRtree  # noqa: E402
import math  # noqa: E402

case = sys.argv[1] if len(sys.argv) > 1 else "001"
art = os.path.join(ROOT, "artifacts", "sample_v2", case)
doc = ezdxf.readfile(os.path.join(ROOT, "data", "sample", case, "input", "architecture.dxf"))

views = json.load(open(os.path.join(art, "views.json"), encoding="utf-8"))
views = views if isinstance(views, list) else (views.get("views") or [])
frames = json.load(open(os.path.join(art, "frames.json"), encoding="utf-8"))
if isinstance(frames, dict):
    frames = frames.get("frames") or list(frames.values())
by_view = {}
for f in frames:
    if isinstance(f, dict):
        by_view[f.get("view_id") or f.get("id") or f.get("storey_id")] = f

print("views=%d frames=%d" % (len(views), len(frames)))


def extract_blockexpanded(view, frame):
    """与 _extract_wall_segments_global 同判据, 但实体来源换成块展开迭代器。"""
    x0, y0, x1, y1 = view["bbox_mm"]
    mat = frame["transform_2d"]
    segs = []
    for ent in iter_filtered_entities(doc, _is_wall_layer, max_depth=2, min_hits=1):
        et = ent.dxftype()
        raw = []
        if et == "LINE":
            s, t = ent.dxf.start, ent.dxf.end
            raw.append(((float(s.x), float(s.y)), (float(t.x), float(t.y))))
        elif et == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in ent.get_points()]
            raw.extend((pts[k], pts[k + 1]) for k in range(len(pts) - 1))
            if ent.closed and len(pts) >= 3:
                raw.append((pts[-1], pts[0]))
        for pa, pb in raw:
            mx, my = (pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5
            if not (x0 <= mx <= x1 and y0 <= my <= y1):
                continue
            ga, gb = apply_transform_2d(pa, mat), apply_transform_2d(pb, mat)
            if math.hypot(gb[0] - ga[0], gb[1] - ga[1]) < 50.0:
                continue
            segs.append({"handle": ent.dxf.get("handle", ""), "layer": ent.dxf.layer,
                         "seg_mm": (ga, gb), "geom": LineString([ga, gb])})
    return segs


def count_pairs(segs):
    if len(segs) < 2:
        return 0
    tree = STRtree([s["geom"] for s in segs])
    n = 0
    for i, sa in enumerate(segs):
        for j in tree.query(sa["geom"].buffer(440.0)):
            j = int(j)
            if j <= i:
                continue
            if pair_wall_edges(sa["seg_mm"], segs[j]["seg_mm"], angle_tol_deg=1.5,
                               min_thick_mm=80.0, max_thick_mm=420.0, min_overlap_mm=120.0) is None:
                continue
            n += 1
    return n


print("\n视图 | 段数(msp) 段数(块展开) 增量 | 配对(msp) 配对(块展开) | 现管线 accepted 墙数")
for v in views:
    vid = v.get("view_id") or v.get("id")
    fr = by_view.get(vid)
    if not fr or not v.get("bbox_mm"):
        print("%-6s 跳过(无 frame 或无 bbox)" % vid)
        continue
    try:
        s_old = _extract_wall_segments_global(doc, v, fr)
    except Exception as e:  # noqa: BLE001
        print("%-6s 取段失败 %s" % (vid, e))
        continue
    s_new = extract_blockexpanded(v, fr)
    p_old, p_new = count_pairs(s_old), count_pairs(s_new)
    try:
        walls, _ = detect_walls_in_view(doc, v, fr, 0.0, 3600.0)
        nw = len(walls)
    except Exception as e:  # noqa: BLE001
        nw = "ERR:%s" % type(e).__name__
    print("%-6s | %-11d %-14d %+8d | %-11d %-16d | %s"
          % (vid, len(s_old), len(s_new), len(s_new) - len(s_old), p_old, p_new, nw))
