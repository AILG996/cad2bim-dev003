# -*- coding: utf-8 -*-
"""扫 tar 顶层结构: 每个顶层目录计数+样本文件名, 确认是否含标注/矢量。"""
import lzma, tarfile, sys, collections

p = sys.argv[1]
t = tarfile.open(fileobj=lzma.open(p))
top = collections.Counter()
sample = {}
it = t.next()
n = 0
while it is not None:
    n += 1
    parts = it.name.split("/")
    key = parts[0]
    top[key] += 1
    if key not in sample and len(parts) > 1:
        sample[key] = [it.name, it.size]
    elif key in sample and len(sample[key]) == 2 and it.name.lower().endswith((".json", ".svg", ".txt", ".csv", ".xml")):
        sample[key] = [it.name, it.size]
    it = t.next()
    if n > 400000:
        print("stop at 400k scan")
        break
print("total entries:", n)
for k, c in top.most_common(15):
    print("  %-20s n=%d  sample=%s" % (k, c, sample.get(k, "")))
