# -*- coding: utf-8 -*-
"""R261 取证：010/006 text_f1 根因。用 png2svg_eval 的解析口径复现匹配。"""
import os, sys, math, collections

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import png2svg_eval as EV

def text_elems(svg):
    W, H, els = EV._elements(svg)
    out = []
    for e in els:
        if e["kind"] == "text":
            _, cx, cy, txt, fs = e["geom"]
            out.append((EV._norm_text(txt), cx, cy, fs))
    return out

for q in ("010", "006", "009"):
    ref_p = os.path.join(ROOT, "data", "sample_png2svg", q, "reference.svg")
    cand_p = os.path.join(ROOT, "artifacts", "png2svg_sample_v10", q + ".svg")
    rt = text_elems(ref_p)
    ct = text_elems(cand_p)
    print("\n===== %s ref_text=%d cand_text=%d =====" % (q, len(rt), len(ct)))
    # 归一化后内容交集（忽略位置）= 若位置也能量近则至少这么多能匹配
    rc = collections.Counter(t for t, *_ in rt)
    cc = collections.Counter(t for t, *_ in ct)
    common = sum(min(rc[k], cc[k]) for k in rc if k in cc)
    print("  内容可匹配上界(忽略位置) = %d / ref %d = %.0f%%" % (common, len(rt), 100 * common / len(rt)))
    # 完全空文本占比
    empty_ref = sum(1 for t, *_ in rt if not t)
    empty_cand = sum(1 for t, *_ in ct if not t)
    print("  空文本: ref=%d cand=%d" % (empty_ref, empty_cand))
    # 内容对但位置错: 对每个能内容配上的, 看最近距离
    dists = []
    for t, x, y, fs in rt:
        if not t:
            continue
        cands = [math.hypot(x - cx, y - cy) for tt, cx, cy, _ in ct if tt == t]
        if cands:
            dists.append(min(cands))
    if dists:
        d = sorted(dists)
        tol_ok = sum(1 for v in dists if v <= max(20, 24 * 0.5))
        print("  内容命中 %d 个, 其中位置也够近(<=20) = %d ; 距离 p50/p90 = %.0f/%.0f px"
              % (len(d), tol_ok, d[len(d) // 2], d[int(len(d) * 0.9)]))
    # ref/cand top 文本
    print("  ref top:", rc.most_common(6))
    print("  cand top:", cc.most_common(6))
