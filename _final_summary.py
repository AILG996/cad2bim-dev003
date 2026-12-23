"""汇总 10 题最终产出与团队基线对比。"""

import json
from pathlib import Path

rows = []
for c in sorted(p.name for p in Path("artifacts/prelim").iterdir() if p.is_dir()):
    s = Path(f"artifacts/prelim/{c}/pipeline_summary.json")
    ifc = Path(f"artifacts/prelim/{c}/{c}.ifc")
    if not s.exists():
        rows.append((c, "NO SUMMARY", None, None, None, None))
        continue
    d = json.loads(s.read_text(encoding="utf-8"))
    cc = d.get("category_counts", {})
    zero_cats = [k for k, v in cc.items() if not v]
    rows.append(
        (
            c,
            d.get("verify_readback", {}).get("valid_element_count"),
            d.get("elevation_source"),
            len(d.get("views_detected", [])),
            round(d.get("verify_readback", {}).get("total_watertight_volume_m3", 0), 1),
            zero_cats,
            {k: cc.get(k, 0) for k in ("wall", "column", "beam", "slab", "door", "window", "stair", "railing")},
            ifc.stat().st_size // 1024 if ifc.exists() else None,
        )
    )

print(f"{'case':5} {'ifcKB':>7} {'valid':>7} {'views':>6} {'vol m3':>9}  缺失类别")
tot_valid = 0
nonzero = 0
for r in rows:
    case, valid, src, nv, vol, zero, cats, kb = r
    tot_valid += valid or 0
    if valid:
        nonzero += 1
    print(f"{case:5} {str(kb):>7} {str(valid):>7} {str(nv):>6} {str(vol):>9}  {'/'.join(zero) or '—'}   [{src}]")

print()
print(f"有构件题数: {nonzero}/10   合计有效构件: {tot_valid}")
print("八类齐全(全部8类非零)的题:", [r[0] for r in rows if r[5] == []])
