# -*- coding: utf-8 -*-
"""R282 步骤1 v2: 双向缓冲配对（tar 内 png 先于 svg）。抽 N 对 + 类统计。"""
import lzma
import os
import tarfile
import json
import re
import collections

ROOT = r"D:\天池赛2个\分支\cad2bim"
SRC = r"D:\天池赛2个\data\floorplancad\train_set1.zip"
OUT = os.path.join(ROOT, "data", "fpcad_pairs")
N = 260
os.makedirs(OUT, exist_ok=True)

PATH_RE = re.compile(r"<path\b([^>]*)>")
SEM_RE = re.compile(r'semantic-id="(\d+)"')

svg_buf = {}
last_png = None  # (stem, bytes) — 配对相邻, 只需缓存最近一张
stats = []
cls_hist = collections.Counter()
n_sem_total = n_nosem_total = 0
it = tarfile.open(fileobj=lzma.open(SRC))

for m in it:
    if len(stats) >= N:
        break
    name = m.name
    if "/" in name or m.isdir() or m.size <= 0:
        continue
    base = os.path.basename(name)
    stem = os.path.splitext(base)[0]
    if base.endswith(".svg"):
        svg = it.extractfile(m).read().decode("utf-8", "replace")
        png = None
        if last_png is not None and last_png[0] == stem:
            png = last_png[1]
            last_png = None
        else:
            svg_buf[stem] = svg
        if png is not None:
            sems = SEM_RE.findall(svg)
            n_all = len(PATH_RE.findall(svg))
            n_sem_total += len(sems)
            n_nosem_total += n_all - len(sems)
            for c in sems:
                cls_hist[int(c)] += 1
            open(os.path.join(OUT, stem + ".svg"), "w", encoding="utf-8").write(svg)
            open(os.path.join(OUT, stem + ".png"), "wb").write(png)
            stats.append({"stem": stem, "paths": n_all, "sem": len(sems)})
            if len(stats) % 50 == 0:
                print("pairs:", len(stats), flush=True)
    elif base.endswith(".png"):
        if stem in svg_buf:
            svg = svg_buf.pop(stem)
            png = it.extractfile(m).read()
            sems = SEM_RE.findall(svg)
            n_all = len(PATH_RE.findall(svg))
            n_sem_total += len(sems)
            n_nosem_total += n_all - len(sems)
            for c in sems:
                cls_hist[int(c)] += 1
            open(os.path.join(OUT, stem + ".svg"), "w", encoding="utf-8").write(svg)
            open(os.path.join(OUT, stem + ".png"), "wb").write(png)
            stats.append({"stem": stem, "paths": n_all, "sem": len(sems)})
            if len(stats) % 50 == 0:
                print("pairs:", len(stats), flush=True)
        else:
            last_png = (stem, it.extractfile(m).read())

json.dump({"files": stats, "paths_sem": n_sem_total, "paths_nosem": n_nosem_total,
           "class_hist": {str(k): v for k, v in sorted(cls_hist.items())}},
          open(os.path.join(OUT, "stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("pairs:", len(stats), "sem:", n_sem_total, "nosem:", n_nosem_total)
print("top classes:", cls_hist.most_common(14))
print("DONE ->", OUT)
