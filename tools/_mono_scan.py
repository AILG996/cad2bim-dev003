# -*- coding: utf-8 -*-
"""R259v2 普查：轴号-坐标**交错失序**（允许整体方向相反，抓真错绑）。
对同向组序列：按名称升序排列后取坐标序列，统计方向翻转次数。
0/1 次翻转=单调（正常）；>=2=交错失序（有轴号绑错线）。"""
import json, os, re, collections

base = os.path.join(os.path.dirname(__file__), "..", "artifacts", "prelim_v6")

def kind(lbl):
    if re.fullmatch(r"[0-9]{1,2}", lbl): return "num"
    if re.fullmatch(r"[A-K]", lbl): return "alpha"
    return None

def sortkey_num(n): return int(n)

def flips(coords):
    f = 0
    for i in range(2, len(coords)):
        if (coords[i] - coords[i-1]) * (coords[i-1] - coords[i-2]) < 0:
            f += 1
    return f

for q in sorted(os.listdir(base)):
    fp = os.path.join(base, q, "frames.json")
    if not os.path.isfile(fp):
        continue
    frames = json.load(open(fp, encoding="utf-8"))
    if isinstance(frames, dict):
        frames = list(frames.values())
    out = []
    for fr in frames:
        vid = fr.get("view_id")
        for key in ("v_axes_dxf_mm", "h_axes_dxf_mm"):
            axes = fr.get(key) or {}
            groups = collections.defaultdict(list)
            for k, v in axes.items():
                kk = kind(k)
                if kk:
                    groups[kk].append((sortkey_num(k) if kk == "num" else k, k, float(v)))
            for want, items in groups.items():
                if len(items) < 3:
                    continue
                items.sort()
                f = flips([c for _, _, c in items])
                if f >= 2:
                    seq = " ".join("%s@%.0f" % (n, c) for _, n, c in items)
                    out.append("  %s %s:%s 翻=%d  %s" % (vid, key[0], want, f, seq[:110]))
    print("=== %s ===%s" % (q, ("\n" + "\n".join(out)) if out else " 全部单调 OK"))
