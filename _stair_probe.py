"""001 楼梯诊断：图层名命中情况 + 踏步段候选数量（含块内对比）。"""

import math
import re
import sys
from collections import Counter
from pathlib import Path

import ezdxf

sys.path.insert(0, "src")
from cad2bim.elements.stair_railing_detector import _is_stair_layer  # noqa: E402
from cad2bim.geo.grid_aligner import align_all_floor_views  # noqa: E402
from cad2bim.io.spec_parser import parse_instruction  # noqa: E402
from cad2bim.views.plan_splitter import detect_floor_plan_views  # noqa: E402

d = Path("data/preliminary/001")
doc = ezdxf.readfile(str(d / "input/architecture.dxf"))
views = detect_floor_plan_views(doc, "arch")
frames = align_all_floor_views(doc, views, parse_instruction(d / "instruction.md"))

print("stair-layer regex on ALL layers:")
lay = Counter(e.dxf.layer for e in doc.modelspace())
hit = [(k, v) for k, v in lay.items() if _is_stair_layer(k)]
print("  matched:", hit[:12])
print("  stair-ish by name:", [(k, v) for k, v in lay.items() if re.search("楼梯|LT|STAIR|踏步|梯", k, re.I)][:12])
print("  top layers:", lay.most_common(14))

for vid in list(frames)[:5]:
    v = next(x for x in views if x["view_id"] == vid)
    mat = frames[vid]["transform_2d"]
    x0, y0, x1, y1 = v["bbox_mm"]

    def scan(expand):
        ents = []
        for e in doc.modelspace():
            if e.dxftype() == "INSERT" and expand:
                try:
                    ents.extend(list(e.virtual_entities()))
                except Exception:  # noqa: BLE001
                    pass
            else:
                ents.append(e)
        segs = []
        for e in ents:
            if not _is_stair_layer(e.dxf.layer):
                continue
            if e.dxftype() == "LINE":
                s, t = e.dxf.start, e.dxf.end
                pts = [((s.x, s.y), (t.x, t.y))]
            elif e.dxftype() == "LWPOLYLINE":
                p = [(float(a[0]), float(a[1])) for a in e.get_points()]
                pts = list(zip(p, p[1:]))
            else:
                continue
            for pa, pb in pts:
                mx, my = (pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2
                if not (x0 <= mx <= x1 and y0 <= my <= y1):
                    continue
                ln = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
                segs.append(ln)
        return segs

    a = scan(False)
    b = scan(True)
    print(f"\nview {vid}: top-level stair segs={len(a)} (in 700-2800: {sum(1 for l in a if 700<=l<=2800)})")
    print(f"           with-block segs={len(b)} (in 700-2800: {sum(1 for l in b if 700<=l<=2800)})")
    if b:
        import statistics
        print("           len median", round(statistics.median(b)), "min", round(min(b)), "max", round(max(b)))
        print("           130-350 (踏步宽) count:", sum(1 for l in b if 130 <= l <= 350))
        print("           900-1800 (梯段宽) count:", sum(1 for l in b if 900 <= l <= 1800))
