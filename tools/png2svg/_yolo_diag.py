# -*- coding: utf-8 -*-
"""诊断 floorcad-yolov8n-detect 到底训练在什么类集、低 conf 能召回多少。"""
import os, sys, glob, json, time
from ultralytics import YOLO
from huggingface_hub import snapshot_download

d = snapshot_download("mudasir13cs/floorcad-yolov8n-detect")
pts = sorted(glob.glob(os.path.join(d, "*.pt")), key=os.path.getsize, reverse=True)
print("FILES", [os.path.basename(x) for x in pts])
m = YOLO(pts[0])
print("NAMES", m.names)
# 找 001 png
for cand in ["data/sample_png2svg/001/input", "data/sample-png2svg/001/input"]:
    g = glob.glob(os.path.join(cand, "*.png"))
    if g:
        png = g[0]; break
else:
    print("NO PNG"); sys.exit(1)
from PIL import Image
im = Image.open(png)
print("PNG size", im.size)
for conf in (0.01, 0.05):
    t = time.time()
    r = m.predict(png, conf=conf, imgsz=1280, verbose=False, device="cpu")[0]
    boxes = r.boxes
    cnt = {}
    for b in boxes:
        cn = m.names[int(b.cls.item())]
        cnt[cn] = cnt.get(cn, 0) + 1
    print(f"conf={conf} total={len(boxes)} secs={time.time()-t:.1f} byclass={cnt}")
