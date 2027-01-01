# -*- coding: utf-8 -*-
"""R274 交叉验证: prelim_v3 每题 door 数 vs 结构图信号(glyphs/cols/text) + instruction 里的图种线索。"""
import os, re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)
log = open("artifacts/prelim_v3b.log", encoding="utf-8", errors="ignore").read()
rows = {}
for m in re.finditer(r"(\d{3}) \d+x\d+ lines=(\d+) circles=(\d+) cols=(\d+) glyphs=(\d+) text=(\d+) doors=(\d+) OK", log):
    rows[m.group(1)] = tuple(int(x) for x in m.groups()[1:])

print("q    circles cols glyphs  text  doors  图种判断(instruction)")
for q in sorted(rows):
    _lines, circles, cols, glyphs, text, doors = rows[q]
    ins = ""
    p = os.path.join("data", "preliminary_png2svg", q, "instruction.md")
    if os.path.isfile(p):
        s = open(p, encoding="utf-8", errors="ignore").read(2000)
        tags = []
        for kw in ("建筑", "结构", "给排水", "电气", "暖通", "梁", "板配筋", "柱"):
            if kw in s:
                tags.append(kw)
        ins = ",".join(tags[:4])
    print("%s  %5d %4d %6d %5d %6d   %s" % (q, circles, cols, glyphs, text, doors, ins))
