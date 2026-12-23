"""用已登录的 gh token 走 GitHub Search API 挖仓库（绕开 PowerShell 引号破坏）。

跑法： python _gh_mine.py
"""

import json
import subprocess
import urllib.parse
import urllib.request

QUERIES = [
    # 第二轮：宽泛关键词（第一轮过于具体的查询 total=0）
    ("矢量化通用", "image vectorization line art"),
    ("Hough线圆", "hough transform line circle detection python"),
    ("SVG转DXF", "svg to dxf converter"),
    ("图元拟合", "curve fitting polyline simplification"),
    ("户型数据集", "floorplan dataset vector"),
    ("图框解析", "dxf parse layers ezdxf"),
    ("扫描图纸矢量化", "scan vectorize potrace alternative"),
    ("结构图识别", "structural drawing recognition beam column"),
    ("图纸分割模型", "document vector graphic prediction transformer"),
    ("建筑元素检测", "floorplan detection YOLO walls doors windows"),
]

tok = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True).stdout.strip()
if not tok:
    raise SystemExit("no gh token")

for label, q in QUERIES:
    url = ("https://api.github.com/search/repositories?q="
           + urllib.parse.quote(q) + "&sort=stars&order=desc&per_page=6")
    req = urllib.request.Request(url, headers={
        "Authorization": "Bearer " + tok,
        "Accept": "application/vnd.github+json",
        "User-Agent": "cad2bim-research",
    })
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=45).read().decode("utf-8"))
    except Exception as e:  # noqa: BLE001
        print(f"[{label}] ERR {type(e).__name__} {str(e)[:70]}")
        continue
    print(f"\n### {label}  「{q}」  total={d.get('total_count')}")
    for it in d.get("items", []):
        lic = (it.get("license") or {}).get("spdx_id") or "无声明"
        desc = (it.get("description") or "")[:88]
        print(f"  ★{it['stargazers_count']:<6} {it['full_name']:<46} {it.get('language') or '-':<12} "
              f"{lic:<12} pushed={it['pushed_at'][:10]}")
        print(f"         {desc}")
