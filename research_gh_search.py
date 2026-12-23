"""GitHub 仓库检索：找能直接解我们卡点的开源实现。"""

import json
import os
import urllib.parse
import urllib.request

tok = os.environ.get("GH_TOKEN") or ""
hdr = {"Accept": "application/vnd.github+json", "User-Agent": "cad2bim-research"}
if tok:
    hdr["Authorization"] = "Bearer " + tok


def search(q, n=8):
    url = "https://api.github.com/search/repositories?q=" + urllib.parse.quote(q) + f"&sort=stars&per_page={n}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=40) as r:
            data = json.load(r)
    except Exception as e:  # noqa: BLE001
        return f"  ERR {type(e).__name__}: {str(e)[:80]}"
    if not data.get("items"):
        return "  (无结果)"
    return [
        f"  {it['full_name']:46s} *{it['stargazers_count']:<6} {str(it['language'])[:12]:12s} "
        f"push={it['pushed_at'][:10]} :: {(it['description'] or '')[:88]}"
        for it in data["items"]
    ]


QUERIES = [
    "DXF to IFC converter",
    "CAD drawings BIM reconstruction",
    "floor plan wall detection vector",
    "building footprint vectorization",
    "reinforced concrete beam drawing recognition",
    "structural plan recognition deep learning",
    "IfcOpenShell generate model python",
    "stair detection floor plan",
    "ezdxf proxy entity",
    "axis grid detection CAD",
    "VecFloorSeg",
    "FloorPlanCAD",
    "2D23D",
    "OpenBIM FloorPlan AI",
    "bim2data",
]

for q in QUERIES:
    print("=" * 118)
    print("Q:", q)
    out = search(q)
    if isinstance(out, str):
        print(out)
    else:
        for line in out:
            print(line)
