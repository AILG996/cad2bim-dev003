"""001 F2 块内楼梯图层线段的长度/角度分布，判断踏步线到底长什么样。"""

import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import ezdxf

sys.path.insert(0, "src")
from cad2bim.views.dxf_utils import iter_filtered_entities  # noqa: E402

d = Path("data/preliminary/001")
doc = ezdxf.readfile(str(d / "input/architecture.dxf"))


def is_cand(layer: str) -> bool:
    return bool(re.search("楼梯|楼、电梯|LT|STAIR|踏步", layer, re.I))


recs = []
for ent in iter_filtered_entities(doc, is_cand):
    et = ent.dxftype()
    pairs = []
    if et == "LINE":
        s, t = ent.dxf.start, ent.dxf.end
        pairs = [((s.x, s.y), (t.x, t.y))]
    elif et == "LWPOLYLINE":
        p = [(float(a[0]), float(a[1])) for a in ent.get_points()]
        pairs = list(zip(p, p[1:]))
    elif et == "ARC":
        recs.append(("ARC", round(ent.dxf.radius), ent.dxf.layer))
        continue
    for pa, pb in pairs:
        ln = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
        ang = math.degrees(math.atan2(pb[1] - pa[1], pb[0] - pa[0])) % 180
        recs.append(("L", round(ln), round(ang), round(pa[0]), round(pa[1]), ent.dxf.layer[-18:]))

print("total segments:", len(recs))
lines = [r for r in recs if r[0] == "L"]
print("arcs:", sum(1 for r in recs if r[0] == "ARC"))

lb = Counter()
for _, ln, ang, *_ in lines:
    bucket = (int(ln // 100) * 100, int(ang // 15) * 15)
    lb[bucket] += 1
print("\n长度分桶(100mm) × 角度分桶(15°) top18:")
for (l, a), n in lb.most_common(18):
    print(f"   len {l:>5}-{l+100:<5} ang {a:>3}-{a+15:<3} n={n}")

print("\n按角度分组后，看 90°附近与 0°附近的长度中位数：")
import statistics

for name, pred in (("近似水平(ang<15 or >165)", lambda a: a < 15 or a > 165),
                   ("近似竖直(75-105)", lambda a: 75 <= a <= 105),
                   ("斜向(其余)", lambda a: 15 <= a < 75 or 105 < a <= 165)):
    sel = [ln for _, ln, ang, *_ in lines if pred(ang)]
    if sel:
        print(f"   {name:24s} n={len(sel):4d} median={statistics.median(sel):7.0f} p10={sorted(sel)[len(sel)//10]:6.0f} p90={sorted(sel)[len(sel)*9//10]:7.0f}")

# 找"等间距平行线簇"：角度近似一致 + 法向间距均匀
print("\n搜索等距平行线簇（踏步组）:")
by_ang = defaultdict(list)
for _, ln, ang, x, y, lay in lines:
    by_ang[int(ang // 5) * 5].append((ln, ang, x, y, lay))
cands = []
for abucket, items in by_ang.items():
    if len(items) < 5:
        continue
    lens = [i[0] for i in items]
    med = statistics.median(lens)
    if med < 150:
        continue
    # 用该角度方向法向投影
    a = math.radians(abucket + 2.5)
    nx, ny = -math.sin(a), math.cos(a)
    ns = sorted(x * nx + y * ny for _, _, x, y, _ in items)
    gaps = [ns[i + 1] - ns[i] for i in range(len(ns) - 1)]
    good = [g for g in gaps if 100 <= g <= 400]
    if len(good) >= 4:
        cands.append((len(good), abucket, round(med), round(statistics.median(good)), round(max(good))))
cands.sort(reverse=True)
for n, ab, medl, medg, mx in cands[:10]:
    print(f"   ang={ab:3d}° 等距对={n:3d} 线长中位={medl:5d} 间距中位={medg:4d} 最大间距={mx}")
