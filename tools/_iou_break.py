# -*- coding: utf-8 -*-
"""geom_iou 损失分解：recall/precision + 膨胀容忍测试，定位漏线 vs 多余线 vs 位置微偏。"""
import sys, importlib.util
import numpy as np
import cv2
import ifcopenshell

spec = importlib.util.spec_from_file_location("ev", "tools/png2svg_eval.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

for case in (sys.argv[1:] or ["001", "003", "005"]):
    W, H, ref = ev._elements(f"data/sample_png2svg/{case}/reference.svg")
    W2, H2, cand = ev._elements(f"artifacts/png2svg_sample_ocr/{case}.svg")
    W, H = int(W), int(H)
    rg = [e for e in ref if e["kind"] != "text"]
    cg = [e for e in cand if e["kind"] != "text"]
    ri = np.zeros((H + 2, W + 2), np.uint8)
    ci = np.zeros((H + 2, W + 2), np.uint8)
    for e in rg:
        ev._paint(ri, e["geom"], W, H)
    for e in cg:
        ev._paint(ci, e["geom"], W, H)
    ri = (ri > 0)
    ci = (ci > 0)
    inter = np.logical_and(ri, ci).sum()
    union = np.logical_or(ri, ci).sum()
    iou = inter / union if union else 0
    recall = inter / ri.sum() if ri.sum() else 0   # 覆盖参考
    prec = inter / ci.sum() if ci.sum() else 0     # 我画的命中参考
    # 膨胀容忍：cand 膨胀 k px 后 IoU（位置微偏能否救）
    def dil_iou(k):
        ce = cv2.dilate(ci.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
        it = np.logical_and(ri, ce).sum()
        un = np.logical_or(ri, ce).sum()
        return it / un if un else 0
    print(f"{case} IoU={iou:.3f} recall(覆盖ref)={recall:.3f} prec(命中)={prec:.3f} "
          f"| dil3={dil_iou(3):.3f} dil7={dil_iou(7):.3f} dil15={dil_iou(15):.3f} "
          f"| refpx={int(ri.sum())} candpx={int(ci.sum())}")
