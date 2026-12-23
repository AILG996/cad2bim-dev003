"""P005 标高来源诊断：图名、标高数字、层高表、块内文字。"""

import re
import sys
from collections import Counter

import ezdxf

sys.path.insert(0, "src")
from cad2bim.views.dxf_utils import get_text_anchor_xy, get_text_content  # noqa: E402

path = "data/preliminary/005/input/architecture.dxf"
doc = ezdxf.readfile(path)
msp = doc.modelspace()

print("=== 实体类型分布 ===")
print(Counter(e.dxftype() for e in msp).most_common(12))

print("\n=== 含'平面/立面/剖面'的图名 ===")
titles = []
for e in msp.query("TEXT MTEXT"):
    t = (get_text_content(e) or "").strip()
    if 2 <= len(t) <= 26 and re.search(r"平面|立面|剖面|层", t):
        x, y = get_text_anchor_xy(e)
        titles.append((t, round(x / 1000), round(y / 1000), e.dxf.layer[:22]))
seen = set()
for t in titles:
    if t[0] in seen:
        continue
    seen.add(t[0])
    print("  ", t)

print("\n=== 形如标高数字的文字（含无小数点） ===")
nums = Counter()
for e in msp.query("TEXT MTEXT"):
    t = (get_text_content(e) or "").strip()
    m = re.fullmatch(r"[±+\-]?\d{1,2}(?:\.\d{1,3})?", t)
    if m:
        v = float(t.replace("±", "").replace("+", ""))
        if -20 <= v <= 120:
            nums[round(v, 3)] += 1
print(sorted(nums.items(), key=lambda kv: -kv[1])[:25])

print("\n=== '层高/标高/层数'类关键词 ===")
for e in msp.query("TEXT MTEXT"):
    t = (get_text_content(e) or "").strip()
    if re.search(r"层高|标高|地上层数|建筑高度", t) and len(t) <= 45:
        x, y = get_text_anchor_xy(e)
        print(f"   {t[:42]:44s} @({x/1000:.0f},{y/1000:.0f}) {e.dxf.layer[:20]}")

print("\n=== 图层含 ELEV/标高 ===")
lay = Counter(e.dxf.layer for e in msp)
for k, v in lay.items():
    if re.search(r"ELEV|LEVL|标高|AXIS|GRID|轴", k, re.I):
        print("  ", k, v)
