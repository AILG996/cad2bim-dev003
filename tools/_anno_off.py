# -*- coding: utf-8 -*-
"""R275 取证: annotation 类 ref->cand 最近邻偏移分布。
若出现'固定偏移峰'(如 6px/10px)=系统性坐标 bug; 若弥散=内容不匹配。"""
import os, re, math
import numpy as np
from scipy.spatial import cKDTree

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)
LINE_RE = re.compile(r"<line\b[^>]*?/>")
CIRC_RE = re.compile(r"<circle\b[^>]*?/>")


def A(b, k):
    m = re.search(r'\b%s="(-?[\d.]+)"' % k, b)
    return float(m.group(1)) if m else None


def CLS(b):
    m = re.search(r'data-semantic-name="([^"]+)"', b)
    return m.group(1) if m else ""


def anno_pts(path):
    """annotation 元素采样点(线按 4px 步长)。"""
    s = open(path, encoding="utf-8", errors="ignore").read()
    pts = []
    for mo in LINE_RE.finditer(s):
        b = mo.group(0)
        if CLS(b) != "annotation":
            continue
        x1, y1, x2, y2 = A(b, "x1"), A(b, "y1"), A(b, "x2"), A(b, "y2")
        if None in (x1, y1, x2, y2):
            continue
        n = max(2, int(math.hypot(x2 - x1, y2 - y1) / 4) + 1)
        for t in np.linspace(0, 1, n):
            pts.append((x1 + (x2 - x1) * t, y1 + (y2 - y1) * t))
    return np.array(pts) if pts else np.zeros((0, 2))


for q in ("001", "005", "004"):
    rp = anno_pts(os.path.join("data", "sample_png2svg", q, "reference.svg"))
    cp = anno_pts(os.path.join("artifacts", "png2svg_sample_v30", q + ".svg"))
    if not len(rp) or not len(cp):
        print(q, "insufficient", len(rp), len(cp))
        continue
    ct = cKDTree(cp)
    d, _ = ct.query(rp, k=1)
    hs = np.histogram(d, bins=[0, 2, 4, 6, 8, 10, 15, 25, 50, 100, 1e9])[0]
    tot = len(d)
    print("%s refAnnoPts=%d 距离分布%%: %s" % (
        q, tot, " ".join("%d-%d:%.0f%%" % (int(a), int(b), 100 * h / tot)
                         for a, b, h in zip([0, 2, 4, 6, 8, 10, 15, 25, 50, 100],
                                            [2, 4, 6, 8, 10, 15, 25, 50, 100, 99], hs))))
    print("   中位=%.1f  p10=%.1f  p90=%.1f" % (np.median(d), np.percentile(d, 10), np.percentile(d, 90)))
