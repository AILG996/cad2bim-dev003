# -*- coding: utf-8 -*-
"""R268 只读：005/002 ref stairs 踏步线的长度与等间距分布，对比 classify 窗口(40-500px, gap 8-45)。"""
import os, re, math, collections

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LINE_RE = re.compile(r"<line\b[^>]*?/>")


def A(b, k):
    m = re.search(r'\b%s="(-?[\d.]+)"' % k, b)
    return float(m.group(1)) if m else None


def CLS(b):
    m = re.search(r'data-semantic-name="([^"]+)"', b)
    return m.group(1) if m else ""

for q in ("005", "002", "004"):
    s = open(os.path.join(ROOT, "data", "sample_png2svg", q, "reference.svg"),
             encoding="utf-8", errors="ignore").read()
    lens = []
    # 按方向+堆叠收集，估相邻间距
    hlines = []
    vlines = []
    for mo in LINE_RE.finditer(s):
        b = mo.group(0)
        if CLS(b) != "stairs":
            continue
        x1, y1, x2, y2 = A(b, "x1"), A(b, "y1"), A(b, "x2"), A(b, "y2")
        if None in (x1, y1, x2, y2):
            continue
        L = math.hypot(x2 - x1, y2 - y1)
        lens.append(L)
        if abs(y1 - y2) <= 2:
            hlines.append(((y1 + y2) / 2, x1, x2))
        elif abs(x1 - x2) <= 2:
            vlines.append(((x1 + x2) / 2, y1, y2))
    lens.sort()
    if not lens:
        print(q, "no stairs lines"); continue
    def pct(arr, p): return arr[int(len(arr) * p)] if arr else 0
    # 找最长的一簇水平踏步的间距
    gaps_h = []
    hy = sorted(set(round(y) for y, _, _ in hlines))
    if len(hy) > 2:
        d = [hy[i] - hy[i-1] for i in range(1, len(hy)) if 5 <= hy[i]-hy[i-1] <= 120]
        gaps_h = d
    print("%s stairs n=%d len p10/50/90/max=%.0f/%.0f/%.0f/%.0f  横=%d 竖=%d 横间距中位=%s"
          % (q, len(lens), pct(lens,.1), pct(lens,.5), pct(lens,.9), lens[-1],
             len(hlines), len(vlines),
             "%.0f" % (sorted(gaps_h)[len(gaps_h)//2]) if gaps_h else "-"))
    # 落在 classify 窗口 40-500 的占比
    inw = sum(1 for L in lens if 40 <= L <= 500)
    print("      踏步长度落 40-500 窗口 = %d/%d = %.0f%%" % (inw, len(lens), 100*inw/len(lens)))
