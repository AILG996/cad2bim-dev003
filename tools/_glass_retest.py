# -*- coding: utf-8 -*-
"""R265 · 在 v29 新基线上免 OCR 复测 glass 通道。
从 png2svg_sample_v29/*.svg 还原 segs+cls，只应用 _label_glass（wall/annotation→glass），
其余元素(含弧/圆/文字/其它线)字节不动，写到 cand_glass 供评测。
用法: python tools/_glass_retest.py [--max-gap 13 --min-gap 2]
"""
import os, re, sys, math, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "png2svg"))
from extract import _label_glass  # noqa: E402

SRC = os.path.join(ROOT, "artifacts", "png2svg_sample_v29")
DST = os.path.join(ROOT, "artifacts", "cand_glass")
LINE_RE = re.compile(r"<line\b[^>]*?/>")
A = lambda blob, k: float((re.search(r'\b%s="(-?[\d.]+)"' % k, blob) or [0, 0])[1])

ap = argparse.ArgumentParser()
ap.add_argument("--min-gap", type=float, default=2.0)
ap.add_argument("--max-gap", type=float, default=13.0)
ap.add_argument("--min-len", type=float, default=25.0)
ap.add_argument("--max-len", type=float, default=200.0)
a = ap.parse_args()
os.makedirs(DST, exist_ok=True)

for q in sorted(os.listdir(SRC)):
    if not q.endswith(".svg"):
        continue
    text = open(os.path.join(SRC, q), encoding="utf-8").read()
    matches = list(LINE_RE.finditer(text))
    segs, cls = [], []
    for mo in matches:
        b = mo.group(0)
        segs.append((A(b, "x1"), A(b, "y1"), A(b, "x2"), A(b, "y2")))
        cm = re.search(r'data-semantic-name="([^"]+)"', b)
        cls.append(cm.group(1) if cm else "")
    before = list(cls)
    n = _label_glass(segs, cls, a.min_gap, a.max_gap, a.min_len, a.max_len)
    # 只重写 class 变化的 line 元素
    out = []
    last = 0
    for idx, mo in enumerate(matches):
        if cls[idx] == before[idx]:
            continue
        b = mo.group(0)
        nb = b.replace('data-semantic-name="%s"' % before[idx],
                       'data-semantic-name="%s"' % cls[idx])
        out.append(text[last:mo.start()])
        out.append(nb)
        last = mo.end()
    out.append(text[last:])
    open(os.path.join(DST, q), "w", encoding="utf-8").write("".join(out))
    print("%s glass_labeled=%d" % (q, n))
print("WROTE", DST)
