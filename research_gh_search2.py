"""第二轮：针对中国施工图习惯与我们的具体卡点做定向检索。"""

import json
import os
import urllib.parse
import urllib.request

tok = os.environ.get("GH_TOKEN") or ""
hdr = {"Accept": "application/vnd.github+json", "User-Agent": "cad2bim-research"}
if tok:
    hdr["Authorization"] = "Bearer " + tok


def search(q, n=7, sort="stars"):
    url = ("https://api.github.com/search/repositories?q=" + urllib.parse.quote(q) + f"&sort={sort}&order=desc&per_page={n}")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=40) as r:
            data = json.load(r)
    except Exception as e:  # noqa: BLE001
        return [f"  ERR {type(e).__name__}: {str(e)[:70]}"]
    if not data.get("items"):
        return ["  (无结果)"]
    return [
        f"  {it['full_name']:44s} *{it['stargazers_count']:<5} {str(it['language'])[:11]:11s} "
        f"push={it['pushed_at'][:10]} :: {(it['description'] or '')[:86]}"
        for it in data["items"]
    ]


TOPICS = [
    "天正 转 IFC",
    "天正 CAD 导出",
    "平法 识图",
    "梁配筋 识别",
    "轴号 识别 CAD",
    "建筑施工图 翻模",
    "IfcStair python 生成",
    "IfcOpenShell stair",
    "DXF proxy objects explode",
    "ACAD_PROXY_OBJECT",
    "floor plan symbol spotting",
    "wall door window DXF",
    "CAD 转 BIM",
    "G101 平法",
    "structural reinforcement drawing parsing",
    "building information modeling generation DXF",
]

for q in TOPICS:
    print("=" * 116)
    print("Q:", q)
    for line in search(q):
        print(line)
