# -*- coding: utf-8 -*-
"""R261 决定性实验：006 含半角冒号文本行放大 2x 重 OCR，看能否读回全角"："。
中文路径用 imdecode（chdir+相对路径双保险）。只读诊断。"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools", "png2svg"))
import numpy as np
import cv2
from extract import detect_text, get_ocr

png = os.path.join("data", "sample_png2svg", "006", "input", "drawing.png")
raw = open(png, "rb").read()
img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
assert img is not None, "imdecode failed"
print("img", img.shape)

hits = [t for t in detect_text(png) if ":" in t[3]]
print("含半角冒号的 OCR 行:", len(hits))
ocr = get_ocr()
full, half, other = 0, 0, 0
for (cx, y, h, txt) in hits[:14]:
    n = max(1, len(txt))
    w_est = n * h * 0.62
    x0 = int(max(0, cx - w_est / 2 - 8)); x1 = int(min(img.shape[1], cx + w_est / 2 + 8))
    y0 = int(max(0, y - h * 1.6)); y1 = int(min(img.shape[0], y + h * 0.9))
    sub = cv2.resize(img[y0:y1, x0:x1], None, fx=2.2, fy=2.2, interpolation=cv2.INTER_CUBIC)
    res, _ = ocr(sub)
    got = " ".join(r[1] for r in (res or []))
    tag = ""
    if "：" in got:
        full += 1; tag = "→全角"
    elif ":" in got:
        half += 1; tag = "→半角"
    else:
        other += 1; tag = "→未读到冒号"
    print("  %-14s h=%.0f %s  crop_ocr=%r" % (txt, h, tag, got[:40]))
print("\n判定: 全角=%d 半角=%d 无=%d  (>=10 全角即证明放大重OCR是可靠触发)" % (full, half, other))
