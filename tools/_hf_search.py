# -*- coding: utf-8 -*-
"""R279 探针v3: HF hub 搜 floorplancad / CADTransformer / symbol-spotting 相关的任何已发布权重。"""
import json
import urllib.request

UA = {"User-Agent": "Mozilla/5.0"}

def fetch(url):
    req = urllib.request.Request(url, headers=UA)
    return urllib.request.urlopen(req, timeout=40).read().decode("utf-8", "replace")

for q in ("floorplancad", "cadtransformer", "symbol spotting cad", "archcad"):
    try:
        arr = json.loads(fetch("https://huggingface.co/api/models?search=" + urllib.request.quote(q) + "&limit=10"))
        print("== query:", q, "hits:", len(arr))
        for m in arr:
            mid = m.get("modelId") or m.get("id")
            print("   ", mid, "| dl", m.get("downloads"), "| tags", [t for t in (m.get("tags") or []) if "." in t or "pth" in t][:3])
    except Exception as e:  # noqa: BLE001
        print(q, "ERR", repr(e)[:120])
