# -*- coding: utf-8 -*-
"""R281: 从 train_set1 抽一个标注 SVG, 打印属性名与前 1200 字符 (核对语义键)。"""
import lzma
import tarfile
import os

P = r"D:\天池赛2个\data\floorplancad\train_set1.zip"
t = tarfile.open(fileobj=lzma.open(P))
m = t.next()
while m is not None:
    if m.name.endswith(".svg") and "/" not in m.name:
        break
    m = t.next()
if m is None:
    print("no svg found")
    raise SystemExit(1)
print("picked:", m.name, "size", m.size)
s = t.extractfile(m).read().decode("utf-8", "replace")
print("len:", len(s))
print(s[:1200])
