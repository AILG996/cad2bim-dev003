"""验证 P005 块内标高文字的虚拟实体坐标是否满足 1:1 链。"""

import math
import re
import sys
from collections import defaultdict

import ezdxf

sys.path.insert(0, "src")
from cad2bim.views.dxf_utils import get_text_anchor_xy, get_text_content  # noqa: E402

ELEV = re.compile(r"^(?:%%[pP]|±|\+)?(-?\d+(?:\.\d{1,3})?)(?:\s*[\(（]([^\)）]{1,12})[\)）])?$")

doc = ezdxf.readfile("data/preliminary/005/input/architecture.dxf")
msp = doc.modelspace()

pts = []
for e in msp.query("INSERT"):
    try:
        subs = list(e.virtual_entities())
    except Exception:  # noqa: BLE001
        continue
    for s in subs:
        if s.dxftype() not in ("TEXT", "MTEXT"):
            continue
        t = get_text_content(s)
        m = ELEV.match(t) if t else None
        if not m:
            continue
        v = float(m.group(1))
        if not (-20 <= v <= 120):
            continue
        try:
            x, y = get_text_anchor_xy(s)
        except Exception:  # noqa: BLE001
            continue
        pts.append((x, y, round(v * 1000), s.dxf.layer))

print("block-expanded elev candidates:", len(pts))

buckets = defaultdict(list)
for x, y, v, ly in pts:
    buckets[int(x // 3000)].append((y, v, ly))

chains = []
for b, items in buckets.items():
    items.sort()
    run = [items[0]]
    for it in items[1:]:
        dv = it[1] - run[-1][1]
        dy = it[0] - run[-1][0]
        if 2200 <= dv <= 6500 and abs(dy - dv) <= 400:
            run.append(it)
        else:
            if len(run) >= 4:
                chains.append(run)
            run = [it]
    if len(run) >= 4:
        chains.append(run)

chains.sort(key=len, reverse=True)
print("1:1 chains:", len(chains))
for ch in chains[:6]:
    print("   len", len(ch), [round(v / 1000, 2) for _, v, _ in ch], sorted({l for _, _, l in ch})[:2])

# 放宽：只要求值单调等差（不看 Y）
chains2 = []
for b, items in buckets.items():
    items.sort()
    run = [items[0]]
    for it in items[1:]:
        if 2200 <= it[1] - run[-1][1] <= 6500:
            run.append(it)
        else:
            if len(run) >= 4:
                chains2.append(run)
            run = [it]
    if len(run) >= 4:
        chains2.append(run)
chains2.sort(key=len, reverse=True)
print("value-only chains:", len(chains2))
for ch in chains2[:5]:
    ys = [round(y / 1000, 1) for y, _, _ in ch]
    vs = [round(v / 1000, 2) for _, v, _ in ch]
    print("   vals", vs, "Ys", ys[:8])
