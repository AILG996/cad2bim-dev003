import re
from cad2bim.views import plan_splitter as ps

src = ps.__file__
t = open(src, encoding="utf-8").read()
i = t.index("def parse_floor_plan_title")
print(t[i : i + 1500])
print("=== RANGE/BASEMENT regexes ===")
for name in ("RANGE_PLAN_RE", "BASEMENT_PLAN_RE", "SINGLE_PLAN_RE", "_TRAILING_NOTE_RE", "_BUILDING_PREFIX_RE"):
    v = getattr(ps, name, None)
    print(name, getattr(v, "pattern", v))
print("=== direct core tests ===")
for s in ("三层-五层平面图", "三层~五层平面图", "地下室平面图", "05 三层-五层平面图"):
    print(repr(s), "->", ps.parse_floor_plan_title(s))
