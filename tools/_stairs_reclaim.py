# -*- coding: utf-8 -*-
"""R270 后处理：v30 SVG 上做"踏步回收"→ cand_stairs。
判据（防误伤墙，要求全部满足）：
 1) 同向、along 分桶内，先把间距 <4px 的重复段合并成代表线；
 2) 合并后连续段数 >=5、相邻间距全在 [8,45]、CV<=0.4；
 3) 每条段长 <=260px（真墙一般更长；户型纵墙成对不算 run 因为间距大/被 merge 吃掉）；
 4) 横向重叠 >=0.6；
 5) 只重标当前为 wall 的段。
用法: python tools/_stairs_reclaim.py [--dst cand_stairs]
"""
import os, re, math, collections, argparse
import numpy as np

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
ap.add_argument("--dst", default="cand_stairs")
ap.add_argument("--maxlen", type=float, default=260.0)
ap.add_argument("--minrun", type=int, default=5)
ap.add_argument("--mingap", type=float, default=8.0)
ap.add_argument("--maxgap", type=float, default=45.0)
a = ap.parse_args()
DST = os.path.join(ROOT, "artifacts", a.dst)
os.makedirs(DST, exist_ok=True)


def overlap(sa, sb, horiz):
    if horiz:
        lo = max(min(sa[0], sa[2]), min(sb[0], sb[2]))
        hi = min(max(sa[0], sa[2]), max(sb[0], sb[2]))
        lb = max(1e-9, min(abs(sa[2]-sa[0]), abs(sb[2]-sb[0])))
    else:
        lo = max(min(sa[1], sa[3]), min(sb[1], sb[3]))
        hi = min(max(sa[1], sa[3]), max(sb[1], sb[3]))
        lb = max(1e-9, min(abs(sa[3]-sa[1]), abs(sb[3]-sb[1])))
    return max(0.0, hi - lo) / lb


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

    mark = set()
    for horiz in (True, False):
        buckets = collections.defaultdict(list)
        for i, s in enumerate(segs):
            if cls[i] != "wall":
                continue
            L = math.hypot(s[2] - s[0], s[3] - s[1])
            if L > a.maxlen or L < 30:
                continue
            is_h = abs(s[3] - s[1]) <= 2
            is_v = abs(s[2] - s[0]) <= 2
            if (horiz and not is_h) or ((not horiz) and not is_v):
                continue
            along = (s[0] + s[2]) / 2 if horiz else (s[1] + s[3]) / 2
            stack = (s[1] + s[3]) / 2 if horiz else (s[0] + s[2]) / 2
            buckets[int(round(along / 25))].append((stack, i, s))
        for _k, items in buckets.items():
            # 合并重复：同 stack±4 保最小索引集合，用组代表参与 run 判定
            items.sort()
            reps = []          # (stack, [idxs], seg)
            for st, i, s in items:
                if reps and st - reps[-1][0] < 4.0:
                    reps[-1][1].append(i)
                else:
                    reps.append((st, [i], s))
            run = [reps[0]] if reps else []
            groups = []
            for r in range(1, len(reps)):
                d = reps[r][0] - reps[r-1][0]
                if a.mingap <= d <= a.maxgap and overlap(reps[r-1][2], reps[r][2], horiz) >= 0.6:
                    run.append(reps[r])
                else:
                    if len(run) >= a.minrun:
                        groups.append(run)
                    run = [reps[r]]
            if len(run) >= a.minrun:
                groups.append(run)
            for g in groups:
                poss = [p[0] for p in g]
                gaps = np.diff(poss)
                if len(gaps) < 1 or float(np.std(gaps)) > 0.4 * max(1e-9, float(np.mean(gaps))):
                    continue
                for _st, idxs, _s in g:
                    mark.update(idxs)

    out, last = [], 0
    for i, mo in enumerate(lms):
        if i not in mark:
            continue
        b = mo.group(0)
        nb = b.replace('data-semantic-name="wall"', 'data-semantic-name="stairs"')
        out.append(text[last:mo.start()])
        out.append(nb)
        last = mo.end()
    out.append(text[last:])
    open(os.path.join(DST, q), "w", encoding="utf-8").write("".join(out))
    print("%s reclaimed=%d" % (q, len(mark)))
print("WROTE", DST)
