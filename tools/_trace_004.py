# -*- coding: utf-8 -*-
"""R193 · prelim/004 逐段计数: 6 个合格簇为什么只出 2 个 frame?

上一轮已把范围缩到一段管线里:
  簇 → 簇bbox外扩 → 含图名 → _dedupe_titles_in_frame → (>=4 标题的密度判据) →
  _split_multi_plan_frame 切分 → g_total>=min_grid_lines → 同 view_id 择优 → best_by_view
生产入口 `_detect_views_by_grid_clusters` 直接跑一遍, 拿到它返回的 view_id 集合,
再与 artifacts/prelim_v6/004 的 views.json / frames.json 对照, 就能定位丢在哪一层:
  A) 函数返回的 view_id 就少  -> 丢在簇/切分/门槛内部;
  B) 函数返回够, 但 views.json 少 -> 被上层(图框法命中/覆盖) 顶掉;
  C) views.json 够, 但 frames.json 少 -> 丢在 align(拒因已知: 基准轴没进框)。
只读诊断, 不写生产代码。
"""
import json
import os
import sys
from collections import Counter

import ezdxf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from cad2bim.views.plan_splitter import (  # noqa: E402
    _detect_views_by_grid_clusters,
    _dedupe_titles_in_frame,
    parse_floor_plan_title,
)
from cad2bim.views.dxf_utils import (  # noqa: E402
    iter_grid_entities,
    is_grid_line_layer,
    is_grid_bubble_layer,
    get_text_content,
    get_text_anchor_xy,
)

case = sys.argv[1] if len(sys.argv) > 1 else "004"
doc = ezdxf.readfile(os.path.join(ROOT, "data", "preliminary", case, "input", "architecture.dxf"))
msp = doc.modelspace()

grid_midpoints, grid_circles = [], []
for ent in iter_grid_entities(doc):
    try:
        ly = ent.dxf.layer
    except Exception:  # noqa: BLE001
        continue
    if is_grid_line_layer(ly):
        if ent.dxftype() == "LINE":
            s, t = ent.dxf.start, ent.dxf.end
            grid_midpoints.append(((s.x + t.x) / 2, (s.y + t.y) / 2))
        elif ent.dxftype() == "LWPOLYLINE":
            pp = [(float(q[0]), float(q[1])) for q in ent.get_points("xy")]
            for a, b in zip(pp, pp[1:]):
                grid_midpoints.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
    elif is_grid_bubble_layer(ly) and ent.dxftype() == "CIRCLE":
        grid_circles.append((float(ent.dxf.center.x), float(ent.dxf.center.y)))

titles = []
for ent in msp.query("TEXT MTEXT"):
    try:
        raw = str(get_text_content(ent) or "").strip()
        t = parse_floor_plan_title(raw)
        if not t:
            continue
        x, y = get_text_anchor_xy(ent)
    except Exception:  # noqa: BLE001
        continue
    titles.append({**t, "x": float(x), "y": float(y), "layer": ent.dxf.layer, "height": 300.0})

print("########## prelim/%s ##########" % case)
print("轴中点 %d, 气泡 %d, 图名实例 %d (去重后 %d 个 view_id)"
      % (len(grid_midpoints), len(grid_circles), len(titles),
         len({t["view_id"] for t in titles})))

for min_gl in (4, 6, 8):
    out = _detect_views_by_grid_clusters(
        grid_midpoints=grid_midpoints,
        grid_circles=grid_circles,
        titles=titles,
        excl_hits=[],
        discipline="arch",
        min_grid_lines=min_gl,
    )
    print("\n  min_grid_lines=%d -> 函数返回 %d 个视图: %s"
          % (min_gl, len(out), sorted(out)))
    for vid, v in sorted(out.items()):
        print("     %-6s bbox %.0fx%.0f m  线=%d 气泡=%d split=%s"
              % (vid, v["width_mm"] / 1000, v["height_mm"] / 1000,
                 v["grid_line_count"], v["grid_circle_count"], v["_split"]))

# 与生产产物对照
art = os.path.join(ROOT, "artifacts", "prelim_v6", case)
if os.path.isdir(art):
    vs = json.load(open(os.path.join(art, "views.json"), encoding="utf-8"))
    vs = vs if isinstance(vs, list) else vs.get("views", [])
    fl = json.load(open(os.path.join(art, "frames.json"), encoding="utf-8"))
    fl = fl if isinstance(fl, list) else (fl.get("frames") or list(fl.values()))
    print("\n  === 生产产物对照 ===")
    print("  views.json: %d 个 %s  来源 %s"
          % (len(vs), sorted(v.get("view_id") for v in vs),
             dict(Counter(str(v.get("frame_layer"))[:22] for v in vs))))
    print("  frames.json: %d 个 %s" % (len(fl), sorted(f.get("view_id") for f in fl if isinstance(f, dict))))
    hd = json.load(open(os.path.join(art, "held.json"), encoding="utf-8"))
    ag = [x for x in hd.get("items", []) if x.get("reason_code") == "alignment_gate_failed"]
    print("  held=%d 其中 alignment_gate_failed=%d (视图: %s)"
          % (hd.get("held_count"), len(ag),
             sorted({(x.get("evidence_summary") or {}).get("view_id") for x in ag})))
