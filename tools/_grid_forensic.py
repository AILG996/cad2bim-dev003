# -*- coding: utf-8 -*-
"""R266 取证：reference grid 元素粒度 + 我方 v29 grid 候选形态对比（009=得分组, 001/005=零分组）。"""
import os, re, sys, math

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
LINE_RE = re.compile(r"<line\b[^>]*?/>")


def attrs(blob, k):
    m = re.search(r'\b%s="(-?[\d.]+)"' % k, blob)
    return float(m.group(1)) if m else None


def grid_lines(path):
    s = open(path, encoding="utf-8", errors="ignore").read()
    out = []
    for mo in LINE_RE.finditer(s):
        b = mo.group(0)
        if 'data-semantic-name="grid"' not in b:
            continue
        x1, y1 = attrs(b, "x1"), attrs(b, "y1")
        x2, y2 = attrs(b, "x2"), attrs(b, "y2")
        if None in (x1, y1, x2, y2):
            continue
        out.append((x1, y1, x2, y2, math.hypot(x2 - x1, y2 - y1)))
    return out

for q in ("009", "001", "005", "003"):
    rp = os.path.join(ROOT, "data", "sample_png2svg", q, "reference.svg")
    cp = os.path.join(ROOT, "artifacts", "png2svg_sample_v29", q + ".svg")
    for tag, p in (("REF", rp), ("CAND", cp)):
        g = grid_lines(p)
        if not g:
            print("%s %s: grid线=0" % (q, tag))
            continue
        lens = sorted(x[4] for x in g)
        horiz = sum(1 for x in g if abs(x[1] - x[3]) <= abs(x[0] - x[2]))
        print("%s %s: n=%d 长 p10/50/90/max=%.0f/%.0f/%.0f/%.0f 横竖比=%d/%d"
              % (q, tag, len(g), lens[len(lens)//10], lens[len(lens)//2],
                 lens[len(lens)*9//10], lens[-1], horiz, len(g) - horiz))
        # 共线分组：同 y(横) 的段数
        ys = {}
        for x1, y1, x2, y2, L in g:
            if abs(y1 - y2) <= 2:
                ys.setdefault(round(y1 / 6), []).append((x1, x2))
        if ys:
            per = sorted(len(v) for v in ys.values())
            print("     横向按y分桶: 桶数=%d 每桶段数中位=%d max=%d" % (len(ys), per[len(per)//2], per[-1]))
