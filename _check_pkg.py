"""仅本地验证：初赛结果包结构是否符合「zip 根目录 001.ifc..010.ifc」。

不做任何上传动作。检查项：
1) 压缩包内是否为根目录扁平结构（无嵌套外层文件夹）
2) 题号是否齐全、文件大小是否非空壳
3) 每个 ifc 能否被 ifcopenshell 解析、是否含有效 3D Body
"""

import zipfile
from pathlib import Path

import ifcopenshell

src = Path("artifacts/prelim")
out = Path("artifacts/submission_check.zip")

entries = []
for c in sorted(p.name for p in src.iterdir() if p.is_dir() and p.name.isdigit()):
    f = src / c / f"{c}.ifc"
    if not f.exists():
        entries.append((c, None, "missing"))
        continue
    size = f.stat().st_size
    entries.append((c, size, "ok" if size > 2048 else "suspicious-small"))

with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for c, size, st in entries:
        f = src / c / f"{c}.ifc"
        if f.exists() and size and size > 1000:
            z.write(f, arcname=f"{c}.ifc")

zf = zipfile.ZipFile(out)
names = zf.namelist()
print("ZIP entries:", names)
print("扁平无嵌套:", all("/" not in n and "\\" not in n for n in names))
print(f"包大小: {out.stat().st_size/1024:.1f} KB")

print("\n逐题状态：")
for c, size, st in entries:
    mark = ""
    if size and size > 1000:
        try:
            m = ifcopenshell.open(str(src / c / f"{c}.ifc"))
            nprod = len(m.by_type("IfcProduct"))
            nbody = len(m.by_type("IfcExtrudedAreaSolid")) + len(m.by_type("IfcFacetedBrep"))
            mark = f"schema={m.schema} products={nprod} 3Dgeom={nbody}"
        except Exception as e:  # noqa: BLE001
            mark = f"PARSE-FAIL {type(e).__name__}: {str(e)[:60]}"
    print(f"  {c}  {str(size and round(size/1024))+' KB':>9}  {st:18s} {mark}")
