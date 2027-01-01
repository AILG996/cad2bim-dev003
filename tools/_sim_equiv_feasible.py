# -*- coding: utf-8 -*-
"""R260 离线可行性 sim：用 axis_equivalences 给 005 各视图造虚拟 D-* 轴坐标，
判定哪些视图真能靠等价表建框（不写生产代码）。

判据（等价表: 1↔D-1 平移0; A↔D-A 平移+10000y）：
  虚拟 ox = x(1轴) ; 虚拟 oy = y(A轴) - 10000
  ux 方向需 D-1→D-2 两个竖轴可判 = 需 v_axes 有 >=2 个数字轴
  uy 方向需 D-A→D-B 两个横轴可判 = 需 h_axes 有 >=2 个字母轴
  origin 需 v 有 '1' 且 h 有 'A'
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import ezdxf
from cad2bim.io.spec_parser import parse_instruction
from cad2bim.views.plan_splitter import detect_floor_plan_views
from cad2bim.geo.grid_aligner import _extract_axes_in_view
import re

root = os.path.join(os.path.dirname(__file__), "..")
q = "005"
spec = parse_instruction(os.path.join(root, "data/preliminary", q, "instruction.md"))
eq = {e["ref_label"]: e for e in spec["axis_equivalences"]}
print("axis_equivalences:", {k: (v["local_label"], v["relation"], v["offset_mm"]) for k, v in eq.items()})
doc = ezdxf.readfile(os.path.join(root, "data/preliminary", q, "input/architecture.dxf"))
views = detect_floor_plan_views(doc)

def numaxes(d): return [k for k in d if re.fullmatch(r"[0-9]{1,2}", k)]
def alphaaxes(d): return [k for k in d if re.fullmatch(r"[A-K]", k)]

for v in views:
    va, ha = _extract_axes_in_view(doc, v["bbox_mm"])
    need = {"D-1": None, "D-2": None, "D-A": None, "D-B": None}
    # 虚拟映射：ref_label -> local 坐标
    vmap = {}
    for ref, e in eq.items():
        loc = e["local_label"]
        if loc in va:
            vmap[ref] = ("v", va[loc], e["offset_mm"])
        elif loc in ha:
            vmap[ref] = ("h", ha[loc], e["offset_mm"])
    has_o1 = "D-1" in vmap and vmap["D-1"][0] == "v"
    has_oA = "D-A" in vmap and vmap["D-A"][0] == "h"
    ux_ok = len(numaxes(va)) >= 2          # 数字竖轴判 ux 方向
    uy_ok = len(alphaaxes(ha)) >= 2        # 字母横轴判 uy 方向
    verdict = "可建框" if (has_o1 and has_oA and ux_ok and uy_ok) else "held"
    why = []
    if not has_o1: why.append("缺D-1(竖1)")
    if not has_oA: why.append("缺D-A(横A)")
    if not ux_ok: why.append("竖轴<2:%s" % numaxes(va))
    if not uy_ok: why.append("字母横轴<2:%s" % alphaaxes(ha))
    print("%-6s v=%s h=%s => %s %s"
          % (v["view_id"], list(va.keys()), list(ha.keys()), verdict, "" if verdict=="可建框" else "("+",".join(why)+")"))
