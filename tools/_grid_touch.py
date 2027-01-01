# -*- coding: utf-8 -*-
"""R266 取证2：v29 候选里「端点贴 grid 气泡圈」的线段统计（当前类别分布）→ 估算改标 grid 的收益面。"""
import os, re, math

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
LINE_RE = re.compile(r"<line\b[^>]*?/>")
CIRC_RE = re.compile(r"<circle\b[^>]*?/>")


def A(b, k):
    m = re.search(r'\b%s="(-?[\d.]+)"' % k, b)
    return float(m.group(1)) if m else None


def CLS(b):
    m = re.search(r'data-semantic-name="([^"]+)"', b)
    return m.group(1) if m else ""


for q in ("005", "003", "001", "010", "002"):
    s = open(os.path.join(ROOT, "artifacts", "png2svg_sample_v29", q + ".svg"), encoding="utf-8").read()
    bubbles = []
    for mo in CIRC_RE.finditer(s):
        b = mo.group(0)
        if CLS(b) == "grid":
            bubbles.append((A(b, "cx"), A(b, "cy"), A(b, "r")))
    stats = {}
    nline = 0
    for mo in LINE_RE.finditer(s):
        b = mo.group(0)
        x1, y1, x2, y2 = A(b, "x1"), A(b, "y1"), A(b, "x2"), A(b, "y2")
        if None in (x1, y1, x2, y2):
            continue
        L = math.hypot(x2 - x1, y2 - y1)
        horiz = abs(y1 - y2) <= 2
        vert = abs(x1 - x2) <= 2
        if not (horiz or vert) or L < 60:
            continue
        hit = None
        for (cx, cy, r) in bubbles:
            dd = min(math.hypot(x1 - cx, y1 - cy), math.hypot(x2 - cx, y2 - cy))
            # 端点贴圈缘: 距圆心在 [r-15, r+15] 视作接气泡；或端点在圈内
            if abs(dd - r) <= 15 or dd <= r:
                hit = (cx, cy)
                break
        if hit is None:
            continue
        nline += 1
        key = (CLS(b), "h" if horiz else "v")
        stats[key] = stats.get(key, 0) + 1
    print("%s bubbles=%d 贴气泡正交段=%d  按类: %s" % (q, len(bubbles), nline, sorted(stats.items(), key=lambda x: -x[1])[:6]))
