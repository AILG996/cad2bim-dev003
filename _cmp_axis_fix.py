"""对比轴号几何判据改造前后的 10 题产出（基线取自 PR #2 正文表格）。"""

import json
from pathlib import Path

BASE = {
    "001": (1547, 1447.4, 5), "002": (2132, 1939.6, 4), "003": (2654, 2057.1, 6),
    "004": (9, 8.3, 5), "005": (0, 0.0, 5), "006": (5835, 3148.7, 4),
    "007": (1507, 1593.9, 5), "008": (1857, 1274.9, 4), "009": (2122, 1117.5, 6),
    "010": (166, 120.5, 1),
}

hdr = ("case", "valid_old", "valid_new", "delta", "vol_old", "vol_new", "views_new", "cats_new")
rows = [hdr]
tv = tb = 0
for c in sorted(BASE):
    d = json.loads(Path(f"artifacts/prelim/{c}/pipeline_summary.json").read_text(encoding="utf-8"))
    vr = d.get("verify_readback", {})
    cc = d.get("category_counts", {})
    v = vr.get("valid_element_count") or 0
    vol = round(vr.get("total_watertight_volume_m3") or 0.0, 1)
    ob, ovb, _ = BASE[c]
    tv += v
    tb += ob
    cats = "/".join(f"{k}:{n}" for k, n in sorted(cc.items()) if n)
    rows.append((c, ob, v, v - ob, ovb, vol, d.get("views_detected"), cats))

w = [max(len(str(r[i])) for r in rows) for i in range(len(hdr))]
for i, r in enumerate(rows):
    print("  ".join(str(x).ljust(w[j]) for j, x in enumerate(r)))
    if i == 0:
        print("  ".join("-" * x for x in w))
print(f"\nTOTAL valid: {tb} -> {tv}   delta {tv - tb:+d}")
