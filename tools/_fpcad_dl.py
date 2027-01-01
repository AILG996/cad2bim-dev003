# -*- coding: utf-8 -*-
"""FloorPlanCAD 三件套后台下载（.part 完成再改名; 每个失败重试 2 次）。"""
import os
import time
import urllib.request

OUT = r"D:\天池赛2个\data\floorplancad"
FILES = [
    ("train_set1.zip", "1HcyKt6qWeXog-tRfvEjdO3O3TN91PXGL"),
    ("train_set2.zip", "1kSS7OB_EEu7VJzb0W8DK9_nu1EvshioV"),
    ("test_set.zip", "1jxpYgxnLUbXEzMOsjaMPQFSuvmvHimiZ"),
]
UA = {"User-Agent": "Mozilla/5.0"}

os.makedirs(OUT, exist_ok=True)
for name, fid in FILES:
    target = os.path.join(OUT, name)
    if os.path.isfile(target) and os.path.getsize(target) > 1e8:
        print(name, "already done", flush=True)
        continue
    url = "https://drive.usercontent.google.com/download?id=%s&export=download&confirm=t" % fid
    for attempt in (1, 2, 3):
        tmp = target + ".part"
        try:
            print(name, "attempt", attempt, "start", flush=True)
            req = urllib.request.Request(url, headers=UA)
            r = urllib.request.urlopen(req, timeout=120)
            total = int(r.headers.get("Content-Length") or 0)
            got = 0
            t0 = time.time()
            with open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
                    if got % (50 << 20) == 0:
                        print("  %s %.2f/%.2f GB (%.0f KB/s)"
                              % (name, got / 1e9, total / 1e9, got / max(1, time.time() - t0) / 1e3), flush=True)
            sz = os.path.getsize(tmp)
            if total and sz < total:
                raise IOError("incomplete %d/%d" % (sz, total))
            os.replace(tmp, target)
            print(name, "DONE", round(sz / 1e9, 2), "GB", flush=True)
            break
        except Exception as e:  # noqa: BLE001
            print(name, "fail", repr(e)[:110], flush=True)
            time.sleep(15)
print("DL_ALL_DONE", flush=True)
