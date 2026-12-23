"""扫描 prelim+sample 全部建筑图里"像图名但未命中"的文字，用数据驱动补正则。"""

import re
import sys
from collections import Counter
from pathlib import Path

import ezdxf

sys.path.insert(0, "src")
from cad2bim.views.dxf_utils import get_text_content  # noqa: E402
from cad2bim.views.plan_splitter import parse_floor_plan_title  # noqa: E402

CAND = re.compile(r"平面(?:布置)?图$")
miss = Counter()
hit = Counter()

for root, tag in ((Path("data/preliminary"), "P"), (Path("data/sample"), "S")):
    for case in sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdigit()):
        f = case / "input" / "architecture.dxf"
        if not f.exists():
            continue
        doc = ezdxf.readfile(str(f))
        for e in doc.modelspace().query("TEXT MTEXT INSERT"):
            if e.dxftype() == "INSERT":
                try:
                    subs = list(e.virtual_entities())
                except Exception:  # noqa: BLE001
                    continue
                ents = [s for s in subs if s.dxftype() in ("TEXT", "MTEXT")]
            else:
                ents = [e]
            for ent in ents:
                t = (get_text_content(ent) or "").strip().replace(" ", "")
                if not (2 <= len(t) <= 26 and CAND.search(t)):
                    continue
                if parse_floor_plan_title(t):
                    hit[t] += 1
                else:
                    miss[f"{tag}{case.name}:{t}"] += 1

print("=== 未命中图名（去重后） ===")
seen = set()
for k in sorted(miss):
    _, name = k.split(":", 1)
    if name in seen:
        continue
    seen.add(name)
    print("  ", repr(name))
print("distinct miss titles:", len(seen))
