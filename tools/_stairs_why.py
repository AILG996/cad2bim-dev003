# -*- coding: utf-8 -*-
"""R270 定位：v30 005 候选里 ref-stairs 位置的 wall/annotation 段，为什么没被 classify 的楼梯检测器收走。
复刻五条件逐条统计失败原因。只读。"""
import os, re, math, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
LINE_RE = re.compile(r"<line\b[^>]*?/>")


def A(b, k):
    m = re.search(r'\b%s="(-?[\d.]+)"' % k, b)
    return float(m.group(1)) if m else None


def CLS(b):
    m = re.search(r'data-semantic-name="([^"]+)"', b)
    return m.group(1) if m else ""

q = "005"
# ref stairs 线段（真值位置）
s_ref = open(os.path.join(ROOT, "data", "sample_png2svg", q, "reference.svg"), encoding="utf-8", errors="ignore").read()
ref = []
for mo in LINE_RE.finditer(s_ref):
    b = mo.group(0)
    if CLS(b) != "stairs":
        continue
    x1, y1, x2, y2 = A(b, "x1"), A(b, "y1"), A(b, "x2"), A(b, "y2")
    if None in (x1, y1, x2, y2):
        continue
    ref.append((x1, y1, x2, y2))

# 候选 wall/annotation 段
s = open(os.path.join(ROOT, "artifacts", "png2svg_sample_v30", q + ".svg"), encoding="utf-8").read()
cand = []
for mo in LINE_RE.finditer(s):
    b = mo.group(0)
    c = CLS(b)
    if c not in ("wall", "annotation"):
        continue
    x1, y1, x2, y2 = A(b, "x1"), A(b, "y1"), A(b, "x2"), A(b, "y2")
    if None in (x1, y1, x2, y2):
        continue
    cand.append((x1, y1, x2, y2, c))

# 命中 ref stairs 的候选段（中点<=12px）
hit = []
for (x1, y1, x2, y2) in ref:
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    for (a1, b1, a2, b2, c) in cand:
        if math.hypot((a1 + a2) / 2 - mx, (b1 + b2) / 2 - my) <= 12:
            hit.append((a1, b1, a2, b2, c))
            break
print("ref stairs=%d 命中候选段=%d" % (len(ref), len(hit)))

# 按候选原类分桶看长度
for want in ("wall", "annotation"):
    L = sorted(math.hypot(x2 - x1, y2 - y1) for (x1, y1, x2, y2, c) in hit if c == want)
    if not L:
        print(want, "none"); continue
    inw = sum(1 for v in L if 40 <= v <= 500)
    print("%s: n=%d len p10/50/90=%.0f/%.0f/%.0f  落40-500窗=%d(%.0f%%)"
          % (want, len(L), L[len(L)//10], L[len(L)//2], L[len(L)*9//10], inw, 100*inw/len(L)))

# 方向占比（楼梯踏步应近水平或近垂直）
horiz = sum(1 for (x1, y1, x2, y2, c) in hit if abs(y1 - y2) <= 2)
vert = sum(1 for (x1, y1, x2, y2, c) in hit if abs(x1 - x2) <= 2)
print("命中段方向: 水平=%d 垂直=%d 其它=%d" % (horiz, vert, len(hit) - horiz - vert))

# 分组模拟: 水平段按 along 分桶, 看每桶内堆叠间距与重叠（classify 同款判据）
grouped = collections.defaultdict(list)
for (x1, y1, x2, y2, c) in hit:
    if abs(y1 - y2) > 2:
        continue
    L = math.hypot(x2 - x1, y2 - y1)
    if not (40 <= L <= 500):
        continue
    along = (x1 + x2) / 2
    grouped[int(round(along / 25))].append(((y1 + y2) / 2, L, x1, x2))
sizes = sorted((len(v) for v in grouped.values()), reverse=True)
print("水平窗内段分桶: 桶数=%d top桶大小=%s" % (len(grouped), sizes[:8]))
big = [(k, v) for k, v in grouped.items() if len(v) >= 3]
for k, v in big[:4]:
    v.sort()
    ys = [a for a, _L, _x1, _x2 in v]
    gaps = [round(ys[i] - ys[i-1], 1) for i in range(1, len(ys))]
    print("  桶%d n=%d ys间距=%s" % (k, len(v), gaps))
