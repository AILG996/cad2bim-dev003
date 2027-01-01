# -*- coding: utf-8 -*-
"""R267 取证：ref 里 stairs/elevator 类的线段，在我 v30 候选中同坐标处现在被标成什么类。
若大量落在 annotation/wall → '检出但错类'富矿；若候选根本没有这些线 → 检测缺失(另说)。"""
import os, re, math, collections

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
LINE_RE = re.compile(r"<line\b[^>]*?/>")


def A(b, k):
    m = re.search(r'\b%s="(-?[\d.]+)"' % k, b)
    return float(m.group(1)) if m else None


def CLS(b):
    m = re.search(r'data-semantic-name="([^"]+)"', b)
    return m.group(1) if m else ""


def lines(path, want_cls=None):
    out = []
    for mo in LINE_RE.finditer(open(path, encoding="utf-8", errors="ignore").read()):
        b = mo.group(0)
        if want_cls and CLS(b) != want_cls:
            continue
        x1, y1, x2, y2 = A(b, "x1"), A(b, "y1"), A(b, "x2"), A(b, "y2")
        if None in (x1, y1, x2, y2):
            continue
        out.append((x1, y1, x2, y2))
    return out

for q, cat in (("005", "stairs"), ("002", "stairs"), ("002", "elevator"),
               ("004", "elevator"), ("005", "elevator")):
    ref = lines(os.path.join(ROOT, "data", "sample_png2svg", q, "reference.svg"), cat)
    if not ref:
        continue
    allc = lines(os.path.join(ROOT, "artifacts", "png2svg_sample_v30", q + ".svg"))
    cls_all = []
    s = open(os.path.join(ROOT, "artifacts", "png2svg_sample_v30", q + ".svg"), encoding="utf-8").read()
    for mo in LINE_RE.finditer(s):
        b = mo.group(0)
        cls_all.append((A(b, "x1"), A(b, "y1"), A(b, "x2"), A(b, "y2"), CLS(b)))
    hit = collections.Counter()
    miss = 0
    for (x1, y1, x2, y2) in ref:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        best, bd = None, 1e9
        for (a1, b1, a2, b2, c) in cls_all:
            d = math.hypot((a1 + a2) / 2 - mx, (b1 + b2) / 2 - my)
            if d < bd:
                best, bd = c, d
        if best is not None and bd <= 12:
            hit[best] += 1
        else:
            miss += 1
    print("%s ref %s n=%d -> 候选同位现类: %s | 无线对应=%d" % (q, cat, len(ref), dict(hit), miss))
