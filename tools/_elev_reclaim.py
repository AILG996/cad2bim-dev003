# -*- coding: utf-8 -*-
"""R267 快速后处理：v30 SVG 里，把"含 >=minX 条角到角对角线的小矩形框"的
concrete_column 边回收为 elevator。只改 class 属性，不新增几何。写 cand_elev。
对角线用现成的斜 line（角度离轴>8°）。"""
import os, re, math, sys, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
LINE_RE = re.compile(r"<line\b[^>]*?/>")
SRC = os.path.join(ROOT, "artifacts", "png2svg_sample_v30")


def A(b, k):
    m = re.search(r'\b%s="(-?[\d.]+)"' % k, b)
    return float(m.group(1)) if m else None


def CLS(b):
    m = re.search(r'data-semantic-name="([^"]+)"', b)
    return m.group(1) if m else ""


ap = argparse.ArgumentParser()
ap.add_argument("--dst", default="cand_elev")
ap.add_argument("--min-x", type=int, default=2)
ap.add_argument("--corner-tol", type=float, default=25.0)
a = ap.parse_args()
DST = os.path.join(ROOT, "artifacts", a.dst)
os.makedirs(DST, exist_ok=True)

for q in sorted(os.listdir(SRC)):
    if not q.endswith(".svg"):
        continue
    text = open(os.path.join(SRC, q), encoding="utf-8").read()
    lms = list(LINE_RE.finditer(text))
    segs, cls = [], []
    for mo in lms:
        b = mo.group(0)
        segs.append((A(b, "x1"), A(b, "y1"), A(b, "x2"), A(b, "y2")))
        cls.append(CLS(b))
    hs = [(min(s[0], s[2]), min(s[1], s[3]), max(s[0], s[2]), max(s[1], s[3]), i)
          for i, s in enumerate(segs) if abs(s[3] - s[1]) < 2]
    vs = [(min(s[0], s[2]), min(s[1], s[3]), max(s[0], s[2]), max(s[1], s[3]), i)
          for i, s in enumerate(segs) if abs(s[2] - s[0]) < 2]
    diags = [s for s in segs if s[0] is not None and abs(s[3] - s[1]) >= 2 and abs(s[2] - s[0]) >= 2
             and min(abs(math.degrees(math.atan2(s[3]-s[1], s[2]-s[0])) % 180),
                     abs(abs(math.degrees(math.atan2(s[3]-s[1], s[2]-s[0])) % 180) - 90)) > 8]

    def corner_span(d, x1, y1, x2, y2):
        ct = a.corner_tol
        for (c0, c1) in (((x1, y1), (x2, y2)), ((x1, y2), (x2, y1))):
            p, r = (d[0], d[1]), (d[2], d[3])
            if ((math.hypot(p[0]-c0[0], p[1]-c0[1]) <= ct and math.hypot(r[0]-c1[0], r[1]-c1[1]) <= ct) or
                (math.hypot(r[0]-c0[0], r[1]-c0[1]) <= ct and math.hypot(p[0]-c1[0], p[1]-c1[1]) <= ct)):
                return True
        return False

    changed = {}
    for x1, y1, x2, y2, i in hs:
        if y1 <= x1:  # guard skip weird
            pass
        for X1, Y1, X2, Y2, j in hs:
            if j == i:
                continue
            hh = Y1 - y1
            if not (35 <= hh <= 220) or abs(X1 - x1) > 8 or abs(X2 - x2) > 8:
                continue
            # 该框至少有一条边是 concrete_column（说明被柱抢了）
            if cls[i] != "concrete_column" and not any(
                    cls[k] == "concrete_column" for (vx, vy, vw, vh, k) in vs
                    if abs(vx - x1) <= 6 and abs(vw - x2) <= 6):
                continue
            l = [k for (vx, vy1, vw, vh2, k) in vs if abs(vx - x1) <= 6 and vy1 >= y1 - 6 and vh2 <= Y2 + 6 and vh2 - vy1 >= hh * 0.6]
            r = [k for (vx, vy1, vw, vh2, k) in vs if abs(vx - x2) <= 6 and vy1 >= y1 - 6 and vh2 <= Y2 + 6 and vh2 - vy1 >= hh * 0.6]
            if not l or not r:
                continue
            inside = sum(1 for d in diags
                         if x1 + 3 < (d[0]+d[2])/2 < x2 - 3 and y1 + 3 < (d[1]+d[3])/2 < Y1 - 3
                         and corner_span(d, x1, y1, x2, Y1))
            if inside >= a.min_x:
                for k in (i, j, l[0], r[0]):
                    if cls[k] != "elevator":
                        changed[cls[k]] = changed.get(cls[k], 0) + 1
                        cls[k] = "elevator"

    # rewrite
    out, last = [], 0
    for i, mo in enumerate(lms):
        b = mo.group(0)
        m = re.search(r'data-semantic-name="([^"]+)"', b)
        old = m.group(1) if m else None
        if old is None or old == cls[i]:
            continue
        nb = b.replace('data-semantic-name="%s"' % old, 'data-semantic-name="elevator"')
        out.append(text[last:mo.start()])
        out.append(nb)
        last = mo.end()
    out.append(text[last:])
    open(os.path.join(DST, q), "w", encoding="utf-8").write("".join(out))
    print("%s elev_reclaimed_from=%s" % (q, changed))
print("WROTE", DST)
