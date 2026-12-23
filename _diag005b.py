"""P005：展开顶层 INSERT，看块内是否存在标高文字/层高表。"""

import re
import sys
from collections import Counter

import ezdxf

sys.path.insert(0, "src")
from cad2bim.views.dxf_utils import get_text_anchor_xy, get_text_content  # noqa: E402

doc = ezdxf.readfile("data/preliminary/005/input/architecture.dxf")
msp = doc.modelspace()
ins = [e for e in msp if e.dxftype() == "INSERT"]
print("top INSERT:", [(e.dxf.name[:26], e.dxf.layer[:14]) for e in ins])

total_txt = 0
elevs = Counter()
height_kw = []
for e in ins:
    try:
        subs = list(e.virtual_entities())
    except Exception as ex:  # noqa: BLE001
        print("  expand fail", e.dxf.name[:20], repr(ex)[:60])
        continue
    n = 0
    for s in subs:
        if s.dxftype() not in ("TEXT", "MTEXT"):
            continue
        t = (get_text_content(s) or "").strip()
        if not t:
            continue
        n += 1
        total_txt += 1
        m = re.fullmatch(r"[±+\-]?\d{1,2}(?:\.\d{1,3})?", t)
        if m:
            v = float(t.replace("±", "").replace("+", ""))
            if -20 <= v <= 120:
                elevs[round(v, 3)] += 1
        if re.search(r"层高|标高|地上层数|建筑高度", t) and len(t) <= 40:
            try:
                x, y = get_text_anchor_xy(s)
            except Exception:  # noqa: BLE001
                x = y = 0
            height_kw.append((t[:38], e.dxf.name[:18], round(x), round(y)))
    print(f"  {e.dxf.name[:26]:28s} sub-entities={len(subs)} texts={n}")

print("\nblock-internal total texts:", total_txt)
print("numeric candidates:", sorted(elevs.items(), key=lambda kv: -kv[1])[:28])
print("\nheight keyword texts:", height_kw[:14])
