# -*- coding: utf-8 -*-
"""R258 · 全 preliminary 题扫 axis_equivalences 提取，确认无误触发。"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cad2bim.io.spec_parser import parse_instruction

base = os.path.join(os.path.dirname(__file__), "..", "data", "preliminary")
for q in sorted(os.listdir(base)):
    p = os.path.join(base, q, "instruction.md")
    if not os.path.isfile(p):
        continue
    try:
        sp = parse_instruction(p)
        eq = sp.get("axis_equivalences", [])
        items = [(e["local_label"], e["relation"], e["ref_label"], e["offset_mm"]) for e in eq][:4]
        print(q, "n_eq=", len(eq), items)
    except Exception as ex:  # noqa: BLE001
        print(q, "ERR", repr(ex)[:90])
