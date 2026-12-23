"""001 stair=0 定位：看楼梯检测器在各层的输入证据与拒绝点。"""

import json
from collections import Counter
from pathlib import Path

import ezdxf

from cad2bim.elements.stair_railing_detector import build_stairs_and_railings_across_storeys
from cad2bim.geo.grid_aligner import align_all_floor_views
from cad2bim.io.spec_parser import parse_instruction
from cad2bim.views.plan_splitter import detect_floor_plan_views

d = Path("data/preliminary/001")
doc = ezdxf.readfile(str(d / "input/architecture.dxf"))
spec = parse_instruction(d / "instruction.md")
views = detect_floor_plan_views(doc, "arch")
frames = align_all_floor_views(doc, views, spec)
print("aligned views:", list(frames))

# 图面上是否真有"楼梯"字样
texts = []
for e in doc.modelspace().query("TEXT MTEXT"):
    t = (e.dxf.text if e.dxftype() == "TEXT" else (e.plain_text() or "")).strip()
    if "楼梯" in t or "LT" == t[:2] or "梯" in t:
        texts.append(t[:24])
print("楼梯相关文字数:", len(texts), Counter(texts).most_common(6))

for v in views:
    if v["view_id"] not in frames:
        continue
    x0, y0, x1, y1 = v["bbox_mm"]
    n = sum(1 for t in texts if True)
    print(f"  {v['view_id']:8s} bbox=({x0/1000:.0f},{y0/1000:.0f})-({x1/1000:.0f},{y1/1000:.0f})")

print("\n说明：stair 需由 stairwell 多边形 + 踏步线推导，见下一层诊断。")
