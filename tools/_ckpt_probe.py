# -*- coding: utf-8 -*-
"""R279 探针v2: VITA-Group/CADTransformer README 权重链接 + issue#27 答复。"""
import json
import re
import urllib.request

UA = {"User-Agent": "Mozilla/5.0"}

def fetch(url):
    req = urllib.request.Request(url, headers=UA)
    return urllib.request.urlopen(req, timeout=40).read().decode("utf-8", "replace")

try:
    t = fetch("https://raw.githubusercontent.com/VITA-Group/CADTransformer/main/README.md")
    print("README len", len(t))
    for L in re.findall(r"https?://[^\s\)\]\"']+", t):
        print("  link:", L[:150])
    i = t.lower().find("checkpoint")
    print("--- ck 上下文 ---")
    print(t[max(0, i - 200):i + 500] if i >= 0 else "(README 无 checkpoint 字样)")
except Exception as e:  # noqa: BLE001
    print("README ERR", repr(e)[:140])

try:
    iss = json.loads(fetch("https://api.github.com/repos/VITA-Group/CADTransformer/issues/27"))
    print("\n=== issue#27 ===", iss.get("title"), "| state:", iss.get("state"))
    print((iss.get("body") or "")[:400])
    cm = json.loads(fetch("https://api.github.com/repos/VITA-Group/CADTransformer/issues/27/comments"))
    for c in cm[:4]:
        print("--- comment:", (c.get("body") or "")[:300])
except Exception as e:  # noqa: BLE001
    print("issue ERR", repr(e)[:140])
