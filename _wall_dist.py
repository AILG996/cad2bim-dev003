"""数据驱动定墙长阈值：对比异常题 004 与正常题的墙段长度/面积分布。"""

import json
from pathlib import Path


def stats(case):
    p = Path(f"artifacts/prelim/{case}/parts_v01.json")
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    ws = [e for e in d["elements"] if e.get("category") == "wall"]
    out = []
    for w in ws:
        pr = w.get("profile_mm") or []
        if len(pr) < 3:
            continue
        xs = [a[0] for a in pr]
        ys = [a[1] for a in pr]
        ln = max(max(xs) - min(xs), max(ys) - min(ys))
        th = min(max(xs) - min(xs), max(ys) - min(ys))
        out.append((ln, th))
    if not out:
        return None
    out.sort()
    n = len(out)
    qs = [0.05, 0.25, 0.5, 0.75, 0.95]
    return {
        "n": n,
        "len_q": [round(out[int(q * (n - 1))][0]) for q in qs],
        "thq": [round(out[int(q * (n - 1))][1]) for q in qs],
        "lt300": sum(1 for l, t in out if l < 300),
        "lt500": sum(1 for l, t in out if l < 500),
        "lt800": sum(1 for l, t in out if l < 800),
        "ge1000": sum(1 for l, t in out if l >= 1000),
    }


print(f"{'case':5} {'n':>6}  len 分位[5,25,50,75,95]%        <300  <500  <800  >=1000")
for c in ("001", "002", "003", "004", "006", "007", "008", "009", "010"):
    s = stats(c)
    if not s:
        continue
    print(
        f"{c:5} {s['n']:>6}  {str(s['len_q']):30s} {s['lt300']:>5} {s['lt500']:>5} {s['lt800']:>5} {s['ge1000']:>6}"
    )
    print(f"{'':5} {'':6}  thick 分位 {s['thq']}")
