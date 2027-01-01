# -*- coding: utf-8 -*-
"""R261 统计：跨 10 题 reference vs cand 的全角/半角标点差异范围。
证明这是通用 OCR 约定问题(非单题), 才动管线。"""
import os, sys, collections

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import png2svg_eval as EV

FW = "：，；（）％"   # 全角常见标点
HW = ":,;()%"

def texts(svg):
    _, _, els = EV._elements(svg)
    return ["".join(e["geom"][3:4]) for e in els if e["kind"] == "text"]

print("题  ref含全角数 cand含全角数 ref含半角数 cand含半角数  (只看标点共现)")
tot_ref_fw = tot_cand_fw = 0
for q in sorted(os.listdir(os.path.join(ROOT, "data", "sample_png2svg"))):
    rp = os.path.join(ROOT, "data", "sample_png2svg", q, "reference.svg")
    cp = os.path.join(ROOT, "artifacts", "png2svg_sample_v10", q + ".svg")
    if not (os.path.isfile(rp) and os.path.isfile(cp)):
        continue
    rt, ct = texts(rp), texts(cp)
    r_fw = sum(1 for t in rt if any(c in FW for c in t))
    c_fw = sum(1 for t in ct if any(c in FW for c in t))
    r_hw = sum(1 for t in rt if any(c in HW for c in t))
    c_hw = sum(1 for t in ct if any(c in HW for c in t))
    tot_ref_fw += r_fw
    tot_cand_fw += c_fw
    print("%s   ref全角=%-4d cand全角=%-4d  ref半角=%-4d cand半角=%-4d" % (q, r_fw, c_fw, r_hw, c_hw))
print("\n总: ref含全角文本=%d  cand含全角文本=%d  -> 候选几乎不用全角" % (tot_ref_fw, tot_cand_fw))
