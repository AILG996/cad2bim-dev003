"""实验：不同 CLUSTER_GAP 与图幅上限下，004/001/005 的 F5/F1 框尺寸与轴号覆盖。

目标：既不吃进纵向排列的别张图（避免 14422 碎片），又能保住本图 A/B 轴（避免整题归零）。
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, "src")

SRC = Path("src/cad2bim/views/plan_splitter.py")
ORIG = SRC.read_text(encoding="utf-8")


def set_gap(gap, cap):
    t = re.sub(r"CLUSTER_GAP = [\d.]+  #", f"CLUSTER_GAP = {gap}  #", ORIG)
    t = re.sub(r"if \(sx1 - sx0\) > [\d.]+ or \(sy1 - sy0\) > [\d.]+:", f"if (sx1 - sx0) > {cap} or (sy1 - sy0) > {cap}:", t)
    SRC.write_text(t, encoding="utf-8")


import importlib  # noqa: E402

from cad2bim.geo.grid_aligner import _extract_axes_in_view  # noqa: E402
import ezdxf  # noqa: E402


def run_case(case):
    import cad2bim.views.plan_splitter as ps

    importlib.reload(ps)
    from cad2bim.io.spec_parser import parse_instruction

    doc = ezdxf.readfile(f"data/preliminary/{case}/input/architecture.dxf")
    spec = parse_instruction(Path(f"data/preliminary/{case}/instruction.md"))
    need = set()
    for a in spec.get("origin_axes", []) or []:
        need.add(a)
    for s in spec.get("axis_spacings_mm", []) or []:
        need.add(s.get("from_axis"))
        need.add(s.get("to_axis"))
    views = ps.detect_floor_plan_views(doc, "arch")
    out = []
    for v in views:
        va, ha = _extract_axes_in_view(doc, v["bbox_mm"])
        got = set(va) | set(ha)
        missing = sorted(x for x in need if x and x not in got)
        out.append(
            f"    {v['view_id']:7s} {round(v['width_mm']/1000):>3}x{round(v['height_mm']/1000):>3}m "
            f"v{len(va)} h{len(ha)} 缺基准轴{missing[:4]}"
        )
    print(f"  case {case}: " + ("; ".join(x.strip() for x in out[:6])))


for gap, cap in ((9000.0, 200000.0), (16000.0, 200000.0), (26000.0, 200000.0), (16000.0, 120000.0)):
    set_gap(gap, cap)
    print(f"== GAP={gap/1000:.0f}m CAP={cap/1000:.0f}m")
    for c in ("004", "001", "005"):
        run_case(c)

SRC.write_text(ORIG, encoding="utf-8")
print("restored original file")
