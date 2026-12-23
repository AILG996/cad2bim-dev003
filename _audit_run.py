import json
import os
from pathlib import Path

root = Path("artifacts/prelim")
rows = []
for case in sorted(p for p in root.iterdir() if p.is_dir()):
    ifc = case / f"{case.name}.ifc"
    summ = case / "pipeline_summary.json"
    if ifc.exists():
        size_kb = round(ifc.stat().st_size / 1024)
        m = os.path.getmtime(ifc)
        import datetime

        mt = datetime.datetime.fromtimestamp(m).strftime("%m-%d %H:%M")
    else:
        size_kb, mt = None, "—"
    if summ.exists():
        s = json.loads(summ.read_text(encoding="utf-8"))
        cats = s.get("category_counts", {})
        valid = s.get("verify_readback", {}).get("valid_element_count")
        views = s.get("views_detected")
    else:
        cats, valid, views = {}, None, None
    rows.append((case.name, size_kb, mt, valid, cats, views))

print(f"{'case':5} {'ifc KB':>7} {'mtime':>12} {'valid':>6}  views / categories")
for name, size_kb, mt, valid, cats, views in rows:
    print(f"{name:5} {str(size_kb):>7} {mt:>12} {str(valid):>6}  {views}")
    print(f"{'':5} {'':7} {'':12} {'':6}  {cats}")
print()
print("prelim_run.json exists:", Path("artifacts/prelim_run.json").exists())
